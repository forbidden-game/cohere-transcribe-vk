#ifndef CT2VK_MEL_H
#define CT2VK_MEL_H

#include "ct2vk.h"

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint32_t     n_fft;          /* 512 (power of 2) */
    uint32_t     win_length;     /* 400 */
    uint32_t     hop_length;     /* 160 */
    uint32_t     n_mels;         /* 128 */
    float        preemphasis;    /* 0.97f */
    float        log_zero_guard; /* 2^-24 */
    const float* window;         /* [win_length] */
    const float* mel_fb;         /* [n_mels, n_fft/2 + 1] row-major */
} ct2vk_mel_cfg_t;

/*
 * Compute PyTorch-parity normalized log-mel spectrogram matching CohereAsrFeatureExtractor.
 * Output buffer layout: [total_frames, n_mels] where:
 *   valid_frames = n_samples / hop_length
 *   total_frames = valid_frames + 1 (last frame zero-masked, matching PyTorch STFT + attention_mask)
 * Caller frees *out_mel with free().
 */
ct2vk_status_t ct2vk_mel_compute(const float* pcm,
                                 size_t n_samples,
                                 const ct2vk_mel_cfg_t* cfg,
                                 float** out_mel,
                                 uint32_t* out_total_frames,
                                 uint32_t* out_valid_frames);

/* Extended variant allowing caller to cap worker threads (0 = auto, 1 = single-threaded). */
ct2vk_status_t ct2vk_mel_compute_ex(const float* pcm,
                                    size_t n_samples,
                                    const ct2vk_mel_cfg_t* cfg,
                                    uint32_t max_threads,
                                    float** out_mel,
                                    uint32_t* out_total_frames,
                                    uint32_t* out_valid_frames);

#endif /* CT2VK_MEL_H */
