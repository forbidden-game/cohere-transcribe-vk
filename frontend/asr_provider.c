#define _GNU_SOURCE
/* Unified official HTTP ASR provider registry, orchestration, and metrics. */
#include "asr_provider_internal.h"
#include "audio.h"
#include <ctype.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

static const struct asr_provider_ops *const PROVIDERS[] = {
    &asr_dashscope_ops,
    &asr_volc_flash_ops,
    &asr_ct2vk_ops,
};

static double monotonic_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

static const struct asr_provider_ops *find_provider_by_name(const char *name) {
    if (!name || !name[0]) return NULL;
    for (size_t i = 0; i < sizeof(PROVIDERS) / sizeof(PROVIDERS[0]); i++) {
        if (!strcmp(PROVIDERS[i]->name, name)) return PROVIDERS[i];
    }
    return NULL;
}

static const struct asr_provider_ops *find_provider_by_kind(enum asr_provider_kind kind) {
    for (size_t i = 0; i < sizeof(PROVIDERS) / sizeof(PROVIDERS[0]); i++) {
        if (PROVIDERS[i]->kind == kind) return PROVIDERS[i];
    }
    return NULL;
}

struct json_object *asr_json_field(struct json_object *obj, const char *key) {
    struct json_object *val = NULL;
    if (obj && json_object_is_type(obj, json_type_object)) {
        json_object_object_get_ex(obj, key, &val);
    }
    return val;
}

const char *asr_json_string(struct json_object *obj, const char *key) {
    struct json_object *val = asr_json_field(obj, key);
    return (val && json_object_is_type(val, json_type_string)) ? json_object_get_string(val) : "";
}

int asr_is_safe_host(const char *host) {
    if (!host || !host[0]) return 0;
    for (const char *p = host; *p; p++) {
        if (!isalnum((unsigned char)*p) && *p != '-' && *p != '.') return 0;
    }
    return 1;
}

int asr_is_safe_identifier(const char *value) {
    if (!value || !value[0]) return 0;
    for (const char *p = value; *p; p++) {
        if (!isalnum((unsigned char)*p) && *p != '-' && *p != '.' && *p != '_') return 0;
    }
    return 1;
}

int asr_headers_addf(struct asr_http_headers *headers, const char *format, ...) {
    if (headers->count >= ASR_MAX_HEADERS) return -1;
    va_list ap, copy;
    va_start(ap, format);
    va_copy(copy, ap);
    int len = vsnprintf(NULL, 0, format, ap);
    va_end(ap);
    if (len < 0) {
        va_end(copy);
        return -1;
    }
    char *buf = malloc((size_t)len + 1);
    if (!buf) {
        va_end(copy);
        return -1;
    }
    vsnprintf(buf, (size_t)len + 1, format, copy);
    va_end(copy);
    headers->items[headers->count++] = buf;
    return 0;
}

void asr_headers_clear(struct asr_http_headers *headers) {
    for (size_t i = 0; i < headers->count; i++) {
        if (headers->items[i]) {
            explicit_bzero(headers->items[i], strlen(headers->items[i]));
            free(headers->items[i]);
            headers->items[i] = NULL;
        }
    }
    headers->count = 0;
}

static int parse_config_object(struct json_object *obj, struct asr_config *config) {
    memset(config, 0, sizeof(*config));
    const char *mode = asr_json_string(obj, "mode");
    const char *provider = asr_json_string(obj, "provider");
    const char *key_file = asr_json_string(obj, "key_file");
    if (strcmp(mode, "batch") != 0) return -1;

    const struct asr_provider_ops *ops = find_provider_by_name(provider);
    if (!ops) return -1;

    if (ops->requires_key) {
        if (key_file[0] != '/' || strlen(key_file) >= sizeof(config->key_file)) return -1;
        snprintf(config->key_file, sizeof(config->key_file), "%s", key_file);
    }

    config->kind = ops->kind;
    config->requires_key = ops->requires_key;
    snprintf(config->provider, sizeof(config->provider), "%s", ops->name);
    if (ops->parse_config(obj, config) != 1) return -1;
    return asr_postprocess_parse_config(obj, &config->postprocess);
}

int asr_load_config(const char *path, struct asr_config *config) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    char data[8192];
    size_t n = fread(data, 1, sizeof(data) - 1, f);
    int extra = fgetc(f);
    fclose(f);
    data[n] = 0;
    if (extra != EOF) return -1;

    struct json_object *obj = json_tokener_parse(data);
    if (!obj) return -1;
    int result = parse_config_object(obj, config);
    json_object_put(obj);
    return result;
}

struct json_object *asr_transcribe(const struct asr_config *config, int audio_fd, const char *key,
                                   const char **failure, char *error, size_t error_cap) {
    const struct asr_provider_ops *ops = find_provider_by_kind(config->kind);
    if (!ops) {
        *failure = "provider";
        snprintf(error, error_cap, "Unknown ASR provider");
        return NULL;
    }

    if (ops->transcribe_pcm) {
        struct json_object *res = ops->transcribe_pcm(config, audio_fd, key, failure, error, error_cap);
        if (res && config->postprocess.enabled) {
            asr_postprocess_result(&config->postprocess, res);
        }
        return res;
    }

    double started = monotonic_seconds();
    struct stat original;
    memset(&original, 0, sizeof(original));
    fstat(audio_fd, &original);

    *failure = "encode";
    unsigned char *compressed = NULL;
    size_t compressed_size = 0;
    if (asr_encode_ogg_opus(audio_fd, &compressed, &compressed_size, error, error_cap)) {
        return NULL;
    }
    char *base64 = asr_base64_encode(compressed, compressed_size);
    free(compressed);
    if (!base64) {
        snprintf(error, error_cap, "Cannot encode recording");
        return NULL;
    }

    char url[512] = "";
    struct asr_http_headers headers = {0};
    struct json_object *request = ops->build_request(config, key, base64, url, sizeof(url),
                                                     &headers, error, error_cap);
    free(base64);
    if (!request) {
        asr_headers_clear(&headers);
        return NULL;
    }

    const char *json = json_object_to_json_string_ext(request, JSON_C_TO_STRING_PLAIN);
    size_t json_bytes = strlen(json);
    double prepared = monotonic_seconds();

    *failure = "provider";
    struct http_response resp = {0};
    int post_rc = http_post_json(url, (const char *const *)headers.items, headers.count,
                                 json, &resp, failure, error, error_cap);
    asr_headers_clear(&headers);
    json_object_put(request);
    if (post_rc) {
        http_response_free(&resp);
        return NULL;
    }

    struct json_object *text = NULL, *usage = NULL;
    int parse_rc = ops->parse_response(&resp, &text, &usage, failure, error, error_cap);
    http_response_free(&resp);
    if (parse_rc) {
        if (text) json_object_put(text);
        if (usage) json_object_put(usage);
        return NULL;
    }

    struct json_object *result = json_object_new_object();
    json_object_object_add(result, "type", json_object_new_string("final"));
    json_object_object_add(result, "text", text);
    if (usage) json_object_object_add(result, "usage", usage);

    struct json_object *metrics = json_object_new_object();
    json_object_object_add(metrics, "codec", json_object_new_string("opus-24k-vbr-ogg"));
    json_object_object_add(metrics, "pcm_bytes", json_object_new_int64(original.st_size));
    json_object_object_add(metrics, "compressed_bytes", json_object_new_int64((int64_t)compressed_size));
    json_object_object_add(metrics, "json_request_bytes", json_object_new_int64((int64_t)json_bytes));
    json_object_object_add(metrics, "compression_and_prepare_seconds",
                           json_object_new_double(prepared - started));
    json_object_object_add(metrics, "request_seconds",
                           json_object_new_double(monotonic_seconds() - prepared));
    json_object_object_add(metrics, "total_after_release_seconds",
                           json_object_new_double(monotonic_seconds() - started));
    json_object_object_add(result, "metrics", metrics);
    if (config->postprocess.enabled) {
        asr_postprocess_result(&config->postprocess, result);
    }
    return result;
}

static int test_config_validation(void) {
    struct asr_config config;

    /* DashScope valid + negative checks */
    struct json_object *ds = json_tokener_parse(
        "{\"provider\":\"dashscope\",\"mode\":\"batch\",\"model\":\"qwen-audio-3.1-asr-flash\","
        "\"host\":\"test.cn-beijing.maas.aliyuncs.com\",\"key_file\":\"/private/key\"}");
    int failed = parse_config_object(ds, &config) != 1 || config.kind != ASR_PROVIDER_DASHSCOPE;
    json_object_object_add(ds, "mode", json_object_new_string("streaming"));
    failed |= parse_config_object(ds, &config) != -1;
    json_object_object_add(ds, "mode", json_object_new_string("batch"));
    json_object_object_add(ds, "host", json_object_new_string("test.cn-beijing.maas.aliyuncs.com.attacker.invalid"));
    failed |= parse_config_object(ds, &config) != -1;
    json_object_put(ds);

    /* Volcengine Flash valid + negative checks */
    struct json_object *volc = json_tokener_parse(
        "{\"provider\":\"volc_flash\",\"mode\":\"batch\",\"key_file\":\"/private/volc-key\"}");
    failed |= parse_config_object(volc, &config) != 1 ||
              config.kind != ASR_PROVIDER_VOLC_FLASH ||
              strcmp(config.host, "openspeech.bytedance.com") != 0 ||
              strcmp(config.model, "bigmodel") != 0 ||
              strcmp(config.resource_id, "volc.bigasr.auc_turbo") != 0;
    json_object_object_add(volc, "host", json_object_new_string("evil.example.invalid"));
    failed |= parse_config_object(volc, &config) != -1;
    json_object_object_add(volc, "host", json_object_new_string("openspeech.bytedance.com"));
    json_object_object_add(volc, "mode", json_object_new_string("streaming"));
    failed |= parse_config_object(volc, &config) != -1;
    json_object_put(volc);

    /* Local ct2vk UDS valid + negative checks */
    struct json_object *vk = json_tokener_parse(
        "{\"provider\":\"ct2vk\",\"mode\":\"batch\",\"socket\":\"/run/user/1000/ct2vk.sock\"}");
    failed |= parse_config_object(vk, &config) != 1 ||
              config.kind != ASR_PROVIDER_CT2VK ||
              config.requires_key != 0 ||
              strcmp(config.socket_path, "/run/user/1000/ct2vk.sock") != 0 ||
              strcmp(config.language, "auto") != 0 ||
              strcmp(config.style, "verbatim") != 0;
    json_object_object_add(vk, "socket", json_object_new_string("relative/ct2vk.sock"));
    failed |= parse_config_object(vk, &config) != -1;
    json_object_object_add(vk, "socket", json_object_new_string("/run/user/1000/ct2vk.sock"));
    json_object_object_add(vk, "style", json_object_new_string("invalid"));
    failed |= parse_config_object(vk, &config) != -1;
    json_object_put(vk);

    if (!failed) puts("Provider config self-tests passed: DashScope, Volcengine Flash, and local ct2vk validated");
    return failed;
}

int asr_provider_self_test(void) {
    int failed = test_config_validation() | asr_postprocess_self_test();
    for (size_t i = 0; i < sizeof(PROVIDERS) / sizeof(PROVIDERS[0]); i++) {
        if (PROVIDERS[i]->self_test) failed |= PROVIDERS[i]->self_test();
    }
    return failed;
}
