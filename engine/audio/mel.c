#include "mel.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int is_pow2(uint32_t x) {
    return x >= 2u && (x & (x - 1u)) == 0u;
}

/* In-place radix-2 Cooley-Tukey FFT using precomputed stage twiddles (wlen_re/im[stage]). */
static void fft_radix2(double* re, double* im, uint32_t n,
                       const double* stage_cos, const double* stage_sin) {
    /* Bit-reversal permutation */
    for (uint32_t i = 1u, j = 0u; i < n; ++i) {
        uint32_t bit = n >> 1u;
        for (; j & bit; bit >>= 1u) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }

    uint32_t st = 0u;
    for (uint32_t len = 2u; len <= n; len <<= 1u, ++st) {
        double wlen_re = stage_cos[st];
        double wlen_im = stage_sin[st];
        uint32_t half = len >> 1u;
        for (uint32_t i = 0u; i < n; i += len) {
            double w_re = 1.0;
            double w_im = 0.0;
            for (uint32_t j = 0u; j < half; ++j) {
                uint32_t u_idx = i + j;
                uint32_t v_idx = u_idx + half;
                double vr = re[v_idx] * w_re - im[v_idx] * w_im;
                double vi = re[v_idx] * w_im + im[v_idx] * w_re;
                double ur = re[u_idx];
                double ui = im[u_idx];
                re[u_idx] = ur + vr;
                im[u_idx] = ui + vi;
                re[v_idx] = ur - vr;
                im[v_idx] = ui - vi;
                double nw_re = w_re * wlen_re - w_im * wlen_im;
                double nw_im = w_re * wlen_im + w_im * wlen_re;
                w_re = nw_re;
                w_im = nw_im;
            }
        }
    }
}

ct2vk_status_t ct2vk_mel_compute(const float* pcm,
                                 size_t n_samples,
                                 const ct2vk_mel_cfg_t* cfg,
                                 float** out_mel,
                                 uint32_t* out_total_frames,
                                 uint32_t* out_valid_frames) {
    if (!pcm || !cfg || !cfg->window || !cfg->mel_fb || !out_mel || !out_total_frames || !out_valid_frames) {
        return CT2VK_ERR_INVALID_ARG;
    }
    if (!is_pow2(cfg->n_fft) || cfg->win_length == 0u || cfg->win_length > cfg->n_fft ||
        cfg->hop_length == 0u || cfg->n_mels == 0u) {
        return CT2VK_ERR_INVALID_ARG;
    }

    uint32_t valid_frames = (uint32_t)(n_samples / cfg->hop_length);
    if (valid_frames < 2u) {
        return CT2VK_ERR_UNSUPPORTED_AUDIO;
    }
    uint32_t total_frames = valid_frames + 1u;
    uint32_t n_fft = cfg->n_fft;
    uint32_t n_bins = (n_fft >> 1u) + 1u;
    uint32_t n_mels = cfg->n_mels;
    uint32_t pad_half = n_fft >> 1u;
    uint32_t win_pad_left = (n_fft - cfg->win_length) >> 1u;

    float* pre = (float*)malloc(n_samples * sizeof(float));
    float* mel = (float*)calloc((size_t)total_frames * n_mels, sizeof(float));
    double* re = (double*)malloc(n_fft * sizeof(double));
    double* im = (double*)malloc(n_fft * sizeof(double));
    float* mag2 = (float*)malloc(n_bins * sizeof(float));
    if (!pre || !mel || !re || !im || !mag2) {
        free(pre); free(mel); free(re); free(im); free(mag2);
        return CT2VK_ERR_OOM;
    }

    /* 1. Pre-emphasis: x[0] = pcm[0], x[t] = pcm[t] - preemph * pcm[t-1] */
    pre[0] = pcm[0];
    const float preemph = cfg->preemphasis;
    for (size_t i = 1u; i < n_samples; ++i) {
        pre[i] = pcm[i] - preemph * pcm[i - 1u];
    }

    /* Precompute FFT stage twiddles and non-zero Slaney mel filterbin ranges */
    double stage_cos[24], stage_sin[24];
    {
        uint32_t st = 0u;
        for (uint32_t len = 2u; len <= n_fft && st < 24u; len <<= 1u, ++st) {
            double ang = -2.0 * M_PI / (double)len;
            stage_cos[st] = cos(ang);
            stage_sin[st] = sin(ang);
        }
    }
    uint32_t* fb_lo = (uint32_t*)malloc(n_mels * sizeof(uint32_t));
    uint32_t* fb_hi = (uint32_t*)malloc(n_mels * sizeof(uint32_t));
    if (!fb_lo || !fb_hi) {
        free(fb_lo); free(fb_hi); free(pre); free(mel); free(re); free(im); free(mag2);
        return CT2VK_ERR_OOM;
    }
    for (uint32_t m = 0u; m < n_mels; ++m) {
        const float* row = cfg->mel_fb + (size_t)m * n_bins;
        uint32_t lo = n_bins, hi = 0u;
        for (uint32_t b = 0u; b < n_bins; ++b) {
            if (row[b] != 0.0f) {
                if (lo == n_bins) lo = b;
                hi = b + 1u;
            }
        }
        fb_lo[m] = lo;
        fb_hi[m] = hi;
    }

    /* 2. Centered zero-padded STFT + power spectrum + Slaney mel filterbank + log */
    for (uint32_t t = 0u; t < valid_frames; ++t) {
        int64_t frame_origin = (int64_t)t * (int64_t)cfg->hop_length - (int64_t)pad_half;

        memset(re, 0, n_fft * sizeof(double));
        memset(im, 0, n_fft * sizeof(double));

        for (uint32_t j = 0u; j < cfg->win_length; ++j) {
            uint32_t k = win_pad_left + j;
            int64_t idx = frame_origin + (int64_t)k;
            if (idx >= 0 && (size_t)idx < n_samples) {
                re[k] = (double)pre[idx] * (double)cfg->window[j];
            }
        }

        fft_radix2(re, im, n_fft, stage_cos, stage_sin);

        for (uint32_t b = 0u; b < n_bins; ++b) {
            double p = re[b] * re[b] + im[b] * im[b];
            mag2[b] = (float)p;
        }

        float* mel_row = mel + (size_t)t * n_mels;
        for (uint32_t m = 0u; m < n_mels; ++m) {
            const float* fb_row = cfg->mel_fb + (size_t)m * n_bins;
            double acc = 0.0;
            for (uint32_t b = fb_lo[m]; b < fb_hi[m]; ++b) {
                acc += (double)fb_row[b] * (double)mag2[b];
            }
            mel_row[m] = logf((float)acc + cfg->log_zero_guard);
        }
    }
    free(fb_lo);
    free(fb_hi);

    /* 3. Per-utterance mean/std normalization across valid_frames (unbiased N-1 variance) */
    const double inv_n = 1.0 / (double)valid_frames;
    const double inv_nm1 = 1.0 / (double)(valid_frames - 1u);
    const double eps = 1e-5;

    for (uint32_t m = 0u; m < n_mels; ++m) {
        double sum = 0.0;
        for (uint32_t t = 0u; t < valid_frames; ++t) {
            sum += (double)mel[(size_t)t * n_mels + m];
        }
        double mean = sum * inv_n;

        double var_sum = 0.0;
        for (uint32_t t = 0u; t < valid_frames; ++t) {
            double d = (double)mel[(size_t)t * n_mels + m] - mean;
            var_sum += d * d;
        }
        double inv_std = 1.0 / (sqrt(var_sum * inv_nm1) + eps);

        for (uint32_t t = 0u; t < valid_frames; ++t) {
            double v = ((double)mel[(size_t)t * n_mels + m] - mean) * inv_std;
            mel[(size_t)t * n_mels + m] = (float)v;
        }
        /* Frame valid_frames remains 0.0f from calloc, matching attention_mask */
    }

    free(pre);
    free(re);
    free(im);
    free(mag2);

    *out_mel = mel;
    *out_total_frames = total_frames;
    *out_valid_frames = valid_frames;
    return CT2VK_OK;
}
