#ifndef EIPI10_ASR_AUDIO_H
#define EIPI10_ASR_AUDIO_H

#include <stddef.h>

/* Compresses a seekable PCM16LE 16 kHz mono file descriptor into Ogg/Opus 24 kbps.
   Caller owns *out_buf. Returns 0 on success, -1 on error. */
int asr_encode_ogg_opus(int pcm_fd, unsigned char **out_buf, size_t *out_len,
                        char *error, size_t error_cap);

/* Encodes arbitrary binary data as standard Base64. Caller owns returned string. */
char *asr_base64_encode(const unsigned char *data, size_t len);

int asr_audio_self_test(void);

#endif
