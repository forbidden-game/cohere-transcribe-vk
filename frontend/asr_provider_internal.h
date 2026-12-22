#ifndef EIPI10_ASR_PROVIDER_INTERNAL_H
#define EIPI10_ASR_PROVIDER_INTERNAL_H

#include "asr_provider.h"
#include "http_post.h"
#include <json-c/json.h>

#define ASR_MAX_HEADERS 8

struct asr_http_headers {
    char *items[ASR_MAX_HEADERS];
    size_t count;
};

struct asr_provider_ops {
    enum asr_provider_kind kind;
    const char *name;
    int requires_key;
    int (*parse_config)(struct json_object *obj, struct asr_config *config);
    /* Optional direct PCM16LE transport (bypasses Opus/Base64/HTTPS when set). */
    struct json_object *(*transcribe_pcm)(const struct asr_config *config, int audio_fd,
                                          const char *key, const char **failure,
                                          char *error, size_t error_cap);
    struct json_object *(*build_request)(const struct asr_config *config, const char *key,
                                         const char *base64_ogg, char *url, size_t url_cap,
                                         struct asr_http_headers *headers,
                                         char *error, size_t error_cap);
    int (*parse_response)(const struct http_response *resp, struct json_object **text_out,
                          struct json_object **usage_out, const char **failure,
                          char *error, size_t error_cap);
    int (*self_test)(void);
};

extern const struct asr_provider_ops asr_dashscope_ops;
extern const struct asr_provider_ops asr_volc_flash_ops;
extern const struct asr_provider_ops asr_ct2vk_ops;

/* Shared JSON and header helpers for provider modules. */
struct json_object *asr_json_field(struct json_object *obj, const char *key);
const char *asr_json_string(struct json_object *obj, const char *key);
int asr_is_safe_host(const char *host);
int asr_is_safe_identifier(const char *value);
int asr_headers_addf(struct asr_http_headers *headers, const char *format, ...)
    __attribute__((format(printf, 2, 3)));
void asr_headers_clear(struct asr_http_headers *headers);

#endif
