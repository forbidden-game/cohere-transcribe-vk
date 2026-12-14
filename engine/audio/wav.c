#include "wav.h"

#include <stdlib.h>
#include <string.h>

static uint16_t rd_u16(const uint8_t* p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t rd_u32(const uint8_t* p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

ct2vk_status_t ct2vk_wav_decode_16k_mono(const uint8_t* wav_bytes,
                                         size_t wav_len,
                                         float** out_pcm,
                                         size_t* out_samples) {
    if (!wav_bytes || !out_pcm || !out_samples) return CT2VK_ERR_INVALID_ARG;
    *out_pcm = NULL;
    *out_samples = 0;

    if (wav_len < 12u ||
        memcmp(wav_bytes, "RIFF", 4) != 0 ||
        memcmp(wav_bytes + 8, "WAVE", 4) != 0) {
        return CT2VK_ERR_UNSUPPORTED_AUDIO;
    }

    int has_fmt = 0;
    uint16_t fmt_tag = 0;
    uint16_t channels = 0;
    uint32_t sample_rate = 0;
    uint16_t bits_per_sample = 0;

    const uint8_t* data_ptr = NULL;
    size_t data_bytes = 0;

    size_t pos = 12u;
    while (pos + 8u <= wav_len) {
        const uint8_t* cid = wav_bytes + pos;
        uint32_t csz = rd_u32(wav_bytes + pos + 4u);
        pos += 8u;
        if (csz > wav_len - pos) return CT2VK_ERR_UNSUPPORTED_AUDIO;

        if (memcmp(cid, "fmt ", 4) == 0) {
            if (csz < 16u) return CT2VK_ERR_UNSUPPORTED_AUDIO;
            fmt_tag = rd_u16(wav_bytes + pos + 0u);
            channels = rd_u16(wav_bytes + pos + 2u);
            sample_rate = rd_u32(wav_bytes + pos + 4u);
            bits_per_sample = rd_u16(wav_bytes + pos + 14u);
            if (fmt_tag == 0xFFFEu && csz >= 40u) {
                /* WAVE_FORMAT_EXTENSIBLE: inspect first 2 bytes of SubFormat GUID */
                fmt_tag = rd_u16(wav_bytes + pos + 24u);
            }
            has_fmt = 1;
        } else if (memcmp(cid, "data", 4) == 0) {
            data_ptr = wav_bytes + pos;
            data_bytes = (size_t)csz;
        }

        pos += (size_t)csz + ((size_t)csz & 1u); /* RIFF chunks are 2-byte aligned */
    }

    if (!has_fmt || !data_ptr || channels != 1u || sample_rate != 16000u) {
        return CT2VK_ERR_UNSUPPORTED_AUDIO;
    }

    if (fmt_tag == 1u && bits_per_sample == 16u) {
        size_t n = data_bytes / 2u;
        float* pcm = (float*)malloc((n > 0 ? n : 1u) * sizeof(float));
        if (!pcm) return CT2VK_ERR_OOM;
        for (size_t i = 0; i < n; ++i) {
            int16_t s = (int16_t)rd_u16(data_ptr + i * 2u);
            pcm[i] = (float)s * (1.0f / 32768.0f);
        }
        *out_pcm = pcm;
        *out_samples = n;
        return CT2VK_OK;
    }

    if (fmt_tag == 3u && bits_per_sample == 32u) {
        size_t n = data_bytes / 4u;
        float* pcm = (float*)malloc((n > 0 ? n : 1u) * sizeof(float));
        if (!pcm) return CT2VK_ERR_OOM;
        memcpy(pcm, data_ptr, n * sizeof(float));
        *out_pcm = pcm;
        *out_samples = n;
        return CT2VK_OK;
    }

    return CT2VK_ERR_UNSUPPORTED_AUDIO;
}
