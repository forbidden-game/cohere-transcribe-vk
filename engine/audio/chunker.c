#include "chunker.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>

static size_t find_split_point_energy(const float* pcm,
                                      size_t start_idx,
                                      size_t end_idx,
                                      size_t win_samples) {
    size_t seg_len = end_idx - start_idx;
    if (seg_len <= win_samples) {
        return (start_idx + end_idx) / 2u;
    }

    double min_energy = DBL_MAX;
    size_t quietest_idx = start_idx;
    size_t upper = seg_len - win_samples;

    for (size_t i = 0; i < upper; i += win_samples) {
        const float* w = pcm + start_idx + i;
        double sum_sq = 0.0;
        for (size_t j = 0; j < win_samples; ++j) {
            double v = (double)w[j];
            sum_sq += v * v;
        }
        double energy = sqrt(sum_sq / (double)win_samples);
        if (energy < min_energy) {
            min_energy = energy;
            quietest_idx = start_idx + i;
        }
    }
    return quietest_idx;
}

ct2vk_status_t ct2vk_split_audio_energy(const float* pcm,
                                        size_t n_samples,
                                        const ct2vk_chunker_cfg_t* cfg,
                                        ct2vk_chunk_span_t** out_spans,
                                        size_t* out_count) {
    if (!pcm || !cfg || !out_spans || !out_count || cfg->sample_rate == 0u) {
        return CT2VK_ERR_INVALID_ARG;
    }
    *out_spans = NULL;
    *out_count = 0;

    if (n_samples == 0u) return CT2VK_OK;

    long long cs_ll = llround((double)cfg->max_chunk_sec * (double)cfg->sample_rate);
    long long bc_ll = llround((double)cfg->overlap_chunk_sec * (double)cfg->sample_rate);
    size_t chunk_size = (cs_ll > 1) ? (size_t)cs_ll : 1u;
    size_t boundary_ctx = (bc_ll > 1) ? (size_t)bc_ll : 1u;
    size_t win_samples = (cfg->min_energy_win_samples > 0u) ? (size_t)cfg->min_energy_win_samples : 1600u;

    if (n_samples <= chunk_size) {
        ct2vk_chunk_span_t* spans = (ct2vk_chunk_span_t*)malloc(sizeof(ct2vk_chunk_span_t));
        if (!spans) return CT2VK_ERR_OOM;
        spans[0].start = 0u;
        spans[0].end = n_samples;
        *out_spans = spans;
        *out_count = 1u;
        return CT2VK_OK;
    }

    size_t cap = 8u;
    size_t cnt = 0u;
    ct2vk_chunk_span_t* spans = (ct2vk_chunk_span_t*)malloc(cap * sizeof(ct2vk_chunk_span_t));
    if (!spans) return CT2VK_ERR_OOM;

    size_t idx = 0u;
    while (idx < n_samples) {
        if (cnt == cap) {
            cap *= 2u;
            ct2vk_chunk_span_t* tmp = (ct2vk_chunk_span_t*)realloc(spans, cap * sizeof(ct2vk_chunk_span_t));
            if (!tmp) {
                free(spans);
                return CT2VK_ERR_OOM;
            }
            spans = tmp;
        }

        if (idx + chunk_size >= n_samples) {
            spans[cnt].start = idx;
            spans[cnt].end = n_samples;
            cnt++;
            break;
        }

        size_t chunk_end = idx + chunk_size;
        size_t search_start = (chunk_end > boundary_ctx && (chunk_end - boundary_ctx) > idx)
                                  ? (chunk_end - boundary_ctx)
                                  : idx;
        size_t search_end = (chunk_end < n_samples) ? chunk_end : n_samples;

        size_t split_point = (search_end <= search_start)
                                 ? chunk_end
                                 : find_split_point_energy(pcm, search_start, search_end, win_samples);

        if (split_point <= idx) split_point = idx + 1u;
        if (split_point > n_samples) split_point = n_samples;

        spans[cnt].start = idx;
        spans[cnt].end = split_point;
        cnt++;
        idx = split_point;
    }

    *out_spans = spans;
    *out_count = cnt;
    return CT2VK_OK;
}
