#ifndef EIPI10_ASR_PROVIDER_H
#define EIPI10_ASR_PROVIDER_H

#include "postprocess.h"
#include <json-c/json.h>
#include <limits.h>
#include <stddef.h>

enum asr_provider_kind {
    ASR_PROVIDER_DASHSCOPE = 1,
    ASR_PROVIDER_VOLC_FLASH = 2,
    ASR_PROVIDER_CT2VK = 3,
};

struct asr_config {
    enum asr_provider_kind kind;
    int requires_key;
    int overlap;
    char provider[32];
    char host[256];
    char model[128];
    char resource_id[128];
    char key_file[PATH_MAX];
    char socket_path[PATH_MAX];
    char language[16];
    char style[16];
    struct asr_postprocess_config postprocess;
};

/* Loads and strictly validates official batch HTTP ASR configuration.
   Returns 1 on valid config, -1 on missing/invalid config. */
int asr_load_config(const char *path, struct asr_config *config);

/* Compresses PCM16LE audio on audio_fd, sends one official HTTPS POST, and returns
   a normalized result JSON object {"type":"final","text":...,"metrics":...}.
   On failure returns NULL, writes log detail to error, and sets *failure to
   one of: encode, network, timeout, credential, provider. */
struct json_object *asr_transcribe(const struct asr_config *config, int audio_fd, const char *key,
                                   const char **failure, char *error, size_t error_cap);

/* Direct in-memory PCM16LE transcription for local ct2vk UDS provider
   (used by both batch mode and in-speech overlap pipeline). */
struct json_object *asr_ct2vk_transcribe_buf(const struct asr_config *config,
                                             const unsigned char *pcm, size_t pcm_bytes,
                                             const char **failure, char *error, size_t error_cap);

int asr_provider_self_test(void);

#endif
