#ifndef CT2VK_CHUNKER_H
#define CT2VK_CHUNKER_H

#include "ct2vk.h"

#include <stddef.h>
#include <stdint.h>

typedef struct {
    size_t start; /* Inclusive sample index */
    size_t end;   /* Exclusive sample index */
} ct2vk_chunk_span_t;

typedef struct {
    uint32_t sample_rate;
    float    max_chunk_sec;
    float    overlap_chunk_sec;
    uint32_t min_energy_win_samples;
} ct2vk_chunker_cfg_t;

/* Split waveform at minimum-RMS energy valleys matching CohereAsrFeatureExtractor._split_audio_chunks_energy. */
ct2vk_status_t ct2vk_split_audio_energy(const float* pcm,
                                        size_t n_samples,
                                        const ct2vk_chunker_cfg_t* cfg,
                                        ct2vk_chunk_span_t** out_spans,
                                        size_t* out_count);

#endif /* CT2VK_CHUNKER_H */
