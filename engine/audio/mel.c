#include "mel.h"
#include "../pal/pal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int is_pow2(uint32_t x) {
    return x >= 2u && (x & (x - 1u)) == 0u;
}

/*
 * In-place radix-2 Cooley-Tukey FFT for real input already placed in bit-reversed order in re[0..n-1].
 * Stage 0 (len=2) and Stage 1 (len=4) are fused with zero multiplies and zero prior im[] reads.
 * Stages len=8..n use precomputed per-stage twiddles at tw_re/im[half + j] for vectorizable inner loops.
 */
static void fft_radix2_real_bitrev(double* re, double* im, uint32_t n,
                                   const double* tw_re, const double* tw_im) {
    if (n == 2u) {
        double x0 = re[0], x1 = re[1];
        re[0] = x0 + x1; im[0] = 0.0;
        re[1] = x0 - x1; im[1] = 0.0;
        return;
    }

    /* Fused Stage 0 (len=2) + Stage 1 (len=4) exploiting im[] == 0 on real input */
    for (uint32_t i = 0u; i < n; i += 4u) {
        double x0 = re[i + 0u];
        double x1 = re[i + 1u];
        double x2 = re[i + 2u];
        double x3 = re[i + 3u];
        double r0 = x0 + x1;
        double r1 = x0 - x1;
        double r2 = x2 + x3;
        double r3 = x2 - x3;
        re[i + 0u] = r0 + r2; im[i + 0u] = 0.0;
        re[i + 1u] = r1;      im[i + 1u] = -r3;
        re[i + 2u] = r0 - r2; im[i + 2u] = 0.0;
        re[i + 3u] = r1;      im[i + 3u] = r3;
    }

    for (uint32_t len = 8u; len <= n; len <<= 1u) {
        uint32_t half = len >> 1u;
        const double* wr = tw_re + half;
        const double* wi = tw_im + half;
        for (uint32_t i = 0u; i < n; i += len) {
            double* re_u = re + i;
            double* im_u = im + i;
            double* re_v = re_u + half;
            double* im_v = im_u + half;
            for (uint32_t j = 0u; j < half; ++j) {
                double w_r = wr[j];
                double w_i = wi[j];
                double rv = re_v[j];
                double iv = im_v[j];
                double vr = rv * w_r - iv * w_i;
                double vi = rv * w_i + iv * w_r;
                double ur = re_u[j];
                double ui = im_u[j];
                re_u[j] = ur + vr;
                im_u[j] = ui + vi;
                re_v[j] = ur - vr;
                im_v[j] = ui - vi;
            }
        }
    }
}

typedef struct {
    const float*           pre;
    size_t                 n_samples;
    const ct2vk_mel_cfg_t* cfg;
    const uint32_t*        bitrev;
    const double*          tw_re;
    const double*          tw_im;
    const uint32_t*        fb_lo;
    const uint32_t*        fb_hi;
    float*                 mel;
    uint32_t               t_start;
    uint32_t               t_end;
    int                    oom;
} mel_worker_ctx_t;

static void mel_stft_worker(void* arg) {
    mel_worker_ctx_t* w = (mel_worker_ctx_t*)arg;
    const ct2vk_mel_cfg_t* cfg = w->cfg;
    const uint32_t n_fft = cfg->n_fft;
    const uint32_t n_bins = (n_fft >> 1u) + 1u;
    const uint32_t n_mels = cfg->n_mels;
    const uint32_t pad_half = n_fft >> 1u;
    const uint32_t win_len = cfg->win_length;
    const uint32_t win_pad_left = (n_fft - win_len) >> 1u;
    const uint32_t hop = cfg->hop_length;
    const float log_guard = cfg->log_zero_guard;
    const float* window = cfg->window;
    const float* mel_fb = cfg->mel_fb;
    const float* pre = w->pre;
    const size_t n_samples = w->n_samples;
    const uint32_t* bitrev = w->bitrev;
    const uint32_t* fb_lo = w->fb_lo;
    const uint32_t* fb_hi = w->fb_hi;

    /* Fast L1-resident stack buffers for standard n_fft <= 1024; heap fallback for huge FFTs */
    double stack_re[1024];
    double stack_im[1024];
    float  stack_mag2[513];
    double* re = stack_re;
    double* im = stack_im;
    float*  mag2 = stack_mag2;
    int heap_alloc = 0;

    if (n_fft > 1024u) {
        re = (double*)malloc(n_fft * sizeof(double));
        im = (double*)malloc(n_fft * sizeof(double));
        mag2 = (float*)malloc(n_bins * sizeof(float));
        if (!re || !im || !mag2) {
            free(re); free(im); free(mag2);
            w->oom = 1;
            return;
        }
        heap_alloc = 1;
    }

    for (uint32_t t = w->t_start; t < w->t_end; ++t) {
        int64_t frame_origin = (int64_t)t * (int64_t)hop - (int64_t)pad_half;
        int64_t win_start = frame_origin + (int64_t)win_pad_left;

        memset(re, 0, n_fft * sizeof(double));

        if (win_start >= 0 && (size_t)win_start + (size_t)win_len <= n_samples) {
            const float* src = pre + (size_t)win_start;
            const uint32_t* br = bitrev + win_pad_left;
            for (uint32_t j = 0u; j < win_len; ++j) {
                re[br[j]] = (double)src[j] * (double)window[j];
            }
        } else {
            for (uint32_t j = 0u; j < win_len; ++j) {
                int64_t idx = win_start + (int64_t)j;
                if (idx >= 0 && (size_t)idx < n_samples) {
                    re[bitrev[win_pad_left + j]] = (double)pre[idx] * (double)window[j];
                }
            }
        }

        fft_radix2_real_bitrev(re, im, n_fft, w->tw_re, w->tw_im);

        for (uint32_t b = 0u; b < n_bins; ++b) {
            double p = re[b] * re[b] + im[b] * im[b];
            mag2[b] = (float)p;
        }

        float* mel_row = w->mel + (size_t)t * n_mels;
        for (uint32_t m = 0u; m < n_mels; ++m) {
            const float* fb_row = mel_fb + (size_t)m * n_bins;
            double acc = 0.0;
            uint32_t b_end = fb_hi[m];
            for (uint32_t b = fb_lo[m]; b < b_end; ++b) {
                acc += (double)fb_row[b] * (double)mag2[b];
            }
            mel_row[m] = logf((float)acc + log_guard);
        }
    }

    if (heap_alloc) {
        free(re);
        free(im);
        free(mag2);
    }
}

ct2vk_status_t ct2vk_mel_compute_ex(const float* pcm,
                                    size_t n_samples,
                                    const ct2vk_mel_cfg_t* cfg,
                                    uint32_t max_threads,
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

    float* pre = (float*)malloc(n_samples * sizeof(float));
    float* mel = (float*)calloc((size_t)total_frames * n_mels, sizeof(float));
    uint32_t* bitrev = (uint32_t*)malloc(n_fft * sizeof(uint32_t));
    double* tw_re = (double*)malloc(n_fft * sizeof(double));
    double* tw_im = (double*)malloc(n_fft * sizeof(double));
    uint32_t* fb_lo = (uint32_t*)malloc(n_mels * sizeof(uint32_t));
    uint32_t* fb_hi = (uint32_t*)malloc(n_mels * sizeof(uint32_t));
    double* stat_buf = (double*)malloc((size_t)n_mels * 3u * sizeof(double));
    if (!pre || !mel || !bitrev || !tw_re || !tw_im || !fb_lo || !fb_hi || !stat_buf) {
        free(pre); free(mel); free(bitrev); free(tw_re); free(tw_im);
        free(fb_lo); free(fb_hi); free(stat_buf);
        return CT2VK_ERR_OOM;
    }

    /* 1. Pre-emphasis: x[0] = pcm[0], x[t] = pcm[t] - preemph * pcm[t-1] */
    pre[0] = pcm[0];
    const float preemph = cfg->preemphasis;
    for (size_t i = 1u; i < n_samples; ++i) {
        pre[i] = pcm[i] - preemph * pcm[i - 1u];
    }

    /* Precompute bit-reversal map, full per-stage twiddles, and sparse Slaney mel bin bounds */
    {
        uint32_t log2_n = 0u;
        for (uint32_t v = n_fft; v > 1u; v >>= 1u) log2_n++;
        bitrev[0] = 0u;
        for (uint32_t i = 1u; i < n_fft; ++i) {
            bitrev[i] = (bitrev[i >> 1u] >> 1u) | ((i & 1u) << (log2_n - 1u));
        }
        tw_re[0] = 1.0;
        tw_im[0] = 0.0;
        for (uint32_t len = 2u; len <= n_fft; len <<= 1u) {
            uint32_t half = len >> 1u;
            double step = -2.0 * M_PI / (double)len;
            for (uint32_t j = 0u; j < half; ++j) {
                double ang = step * (double)j;
                tw_re[half + j] = cos(ang);
                tw_im[half + j] = sin(ang);
            }
        }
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

    /* 2. Centered zero-padded STFT + power spectrum + Slaney mel filterbank + log (multi-threaded) */
    uint32_t n_threads = (max_threads > 0u) ? max_threads : pal_cpu_count();
    if (n_threads > 8u) n_threads = 8u;
    if (valid_frames < 128u) {
        n_threads = 1u;
    } else {
        uint32_t by_frames = valid_frames / 64u;
        if (by_frames < 1u) by_frames = 1u;
        if (n_threads > by_frames) n_threads = by_frames;
    }

    mel_worker_ctx_t wctx[8];
    pal_thread_t* threads[8];
    memset(threads, 0, sizeof(threads));

    for (uint32_t ti = 0u; ti < n_threads; ++ti) {
        uint32_t t0 = (uint32_t)(((uint64_t)ti * valid_frames) / n_threads);
        uint32_t t1 = (uint32_t)(((uint64_t)(ti + 1u) * valid_frames) / n_threads);
        wctx[ti].pre       = pre;
        wctx[ti].n_samples = n_samples;
        wctx[ti].cfg       = cfg;
        wctx[ti].bitrev    = bitrev;
        wctx[ti].tw_re     = tw_re;
        wctx[ti].tw_im     = tw_im;
        wctx[ti].fb_lo     = fb_lo;
        wctx[ti].fb_hi     = fb_hi;
        wctx[ti].mel       = mel;
        wctx[ti].t_start   = t0;
        wctx[ti].t_end     = t1;
        wctx[ti].oom       = 0;
        if (ti > 0u) {
            threads[ti] = pal_thread_create(mel_stft_worker, &wctx[ti]);
            if (!threads[ti]) {
                /* Graceful single-thread fallback if OS/stub thread creation unavailable */
                mel_stft_worker(&wctx[ti]);
            }
        }
    }
    /* Main thread executes slice 0 */
    mel_stft_worker(&wctx[0]);

    int worker_oom = wctx[0].oom;
    for (uint32_t ti = 1u; ti < n_threads; ++ti) {
        if (threads[ti]) pal_thread_join(threads[ti]);
        if (wctx[ti].oom) worker_oom = 1;
    }

    free(fb_lo);
    free(fb_hi);
    free(bitrev);
    free(tw_re);
    free(tw_im);
    free(pre);

    if (worker_oom) {
        free(stat_buf);
        free(mel);
        return CT2VK_ERR_OOM;
    }

    /* 3. Per-utterance mean/std normalization across valid_frames (cache-friendly sequential [t][m] layout) */
    const double inv_n = 1.0 / (double)valid_frames;
    const double inv_nm1 = 1.0 / (double)(valid_frames - 1u);
    const double eps = 1e-5;

    double* mean    = stat_buf;
    double* var_sum = stat_buf + n_mels;
    double* inv_std = stat_buf + (size_t)n_mels * 2u;
    memset(mean, 0, (size_t)n_mels * sizeof(double));
    memset(var_sum, 0, (size_t)n_mels * sizeof(double));

    for (uint32_t t = 0u; t < valid_frames; ++t) {
        const float* row = mel + (size_t)t * n_mels;
        for (uint32_t m = 0u; m < n_mels; ++m) {
            mean[m] += (double)row[m];
        }
    }
    for (uint32_t m = 0u; m < n_mels; ++m) {
        mean[m] *= inv_n;
    }

    for (uint32_t t = 0u; t < valid_frames; ++t) {
        const float* row = mel + (size_t)t * n_mels;
        for (uint32_t m = 0u; m < n_mels; ++m) {
            double d = (double)row[m] - mean[m];
            var_sum[m] += d * d;
        }
    }
    for (uint32_t m = 0u; m < n_mels; ++m) {
        inv_std[m] = 1.0 / (sqrt(var_sum[m] * inv_nm1) + eps);
    }

    for (uint32_t t = 0u; t < valid_frames; ++t) {
        float* row = mel + (size_t)t * n_mels;
        for (uint32_t m = 0u; m < n_mels; ++m) {
            row[m] = (float)(((double)row[m] - mean[m]) * inv_std[m]);
        }
    }
    /* Frame valid_frames remains 0.0f from calloc, matching attention_mask */

    free(stat_buf);

    *out_mel = mel;
    *out_total_frames = total_frames;
    *out_valid_frames = valid_frames;
    return CT2VK_OK;
}

ct2vk_status_t ct2vk_mel_compute(const float* pcm,
                                 size_t n_samples,
                                 const ct2vk_mel_cfg_t* cfg,
                                 float** out_mel,
                                 uint32_t* out_total_frames,
                                 uint32_t* out_valid_frames) {
    return ct2vk_mel_compute_ex(pcm, n_samples, cfg, 0u, out_mel, out_total_frames, out_valid_frames);
}
