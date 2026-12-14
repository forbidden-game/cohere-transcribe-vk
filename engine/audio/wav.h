#ifndef CT2VK_WAV_H
#define CT2VK_WAV_H

#include "ct2vk.h"

#include <stddef.h>
#include <stdint.h>

/* Decode a 16 kHz mono WAV buffer (PCM16LE or IEEE FP32) into newly allocated float32 PCM [-1, 1]. */
ct2vk_status_t ct2vk_wav_decode_16k_mono(const uint8_t* wav_bytes,
                                         size_t wav_len,
                                         float** out_pcm,
                                         size_t* out_samples);

#endif /* CT2VK_WAV_H */
