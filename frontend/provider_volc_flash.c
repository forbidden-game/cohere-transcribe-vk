#define _GNU_SOURCE
/* Official Volcengine Doubao Seed-ASR Flash HTTP provider. */
#include "asr_provider_internal.h"
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#define VOLC_DEFAULT_HOST "openspeech.bytedance.com"
#define VOLC_DEFAULT_MODEL "bigmodel"
#define VOLC_DEFAULT_RESOURCE "volc.bigasr.auc_turbo"

static void generate_uuid_v4(char out[37]) {
    unsigned char bytes[16] = {0};
    int fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        size_t pos = 0;
        while (pos < sizeof(bytes)) {
            ssize_t n = read(fd, bytes + pos, sizeof(bytes) - pos);
            if (n <= 0) break;
            pos += (size_t)n;
        }
        close(fd);
    }
    bytes[6] = (unsigned char)((bytes[6] & 0x0f) | 0x40);
    bytes[8] = (unsigned char)((bytes[8] & 0x3f) | 0x80);
    snprintf(out, 37,
             "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
             bytes[0], bytes[1], bytes[2], bytes[3],
             bytes[4], bytes[5], bytes[6], bytes[7],
             bytes[8], bytes[9], bytes[10], bytes[11],
             bytes[12], bytes[13], bytes[14], bytes[15]);
}

static int volc_parse_config(struct json_object *obj, struct asr_config *config) {
    const char *host = asr_json_string(obj, "host");
    const char *model = asr_json_string(obj, "model");
    const char *resource = asr_json_string(obj, "resource_id");

    if (!host[0]) host = VOLC_DEFAULT_HOST;
    if (!model[0]) model = VOLC_DEFAULT_MODEL;
    if (!resource[0]) resource = VOLC_DEFAULT_RESOURCE;

    if (strcmp(host, VOLC_DEFAULT_HOST) != 0) return -1;
    if (strlen(model) >= sizeof(config->model) || !asr_is_safe_identifier(model)) return -1;
    if (strlen(resource) >= sizeof(config->resource_id) || !asr_is_safe_identifier(resource)) {
        return -1;
    }

    snprintf(config->host, sizeof(config->host), "%s", host);
    snprintf(config->model, sizeof(config->model), "%s", model);
    snprintf(config->resource_id, sizeof(config->resource_id), "%s", resource);
    return 1;
}

static struct json_object *volc_build_request(const struct asr_config *config, const char *key,
                                              const char *base64_ogg, char *url, size_t url_cap,
                                              struct asr_http_headers *headers,
                                              char *error, size_t error_cap) {
    char request_id[37];
    generate_uuid_v4(request_id);
    snprintf(url, url_cap, "https://%s/api/v3/auc/bigmodel/recognize/flash", config->host);

    if (asr_headers_addf(headers, "Content-Type: application/json") ||
        asr_headers_addf(headers, "X-Api-Key: %s", key) ||
        asr_headers_addf(headers, "X-Api-Resource-Id: %s", config->resource_id) ||
        asr_headers_addf(headers, "X-Api-Request-Id: %s", request_id) ||
        asr_headers_addf(headers, "X-Api-Sequence: -1")) {
        snprintf(error, error_cap, "Cannot build HTTP headers");
        return NULL;
    }

    struct json_object *root = json_object_new_object();
    struct json_object *user = json_object_new_object();
    struct json_object *audio = json_object_new_object();
    struct json_object *request = json_object_new_object();

    json_object_object_add(user, "uid", json_object_new_string("ct2vk-dictate"));
    json_object_object_add(root, "user", user);

    json_object_object_add(audio, "data", json_object_new_string(base64_ogg));
    json_object_object_add(audio, "format", json_object_new_string("ogg"));
    json_object_object_add(audio, "codec", json_object_new_string("opus"));
    json_object_object_add(root, "audio", audio);

    json_object_object_add(request, "model_name", json_object_new_string(config->model));
    json_object_object_add(request, "enable_itn", json_object_new_boolean(1));
    json_object_object_add(request, "enable_punc", json_object_new_boolean(1));
    json_object_object_add(root, "request", request);
    return root;
}

static int volc_parse_response(const struct http_response *resp, struct json_object **text_out,
                               struct json_object **usage_out, const char **failure,
                               char *error, size_t error_cap) {
    *text_out = NULL;
    *usage_out = NULL;

    if (resp->status == 401 || resp->status == 403) {
        *failure = "credential";
        snprintf(error, error_cap, "Volcengine ASR auth HTTP %ld: %.32s %.160s",
                 resp->status, resp->api_status, resp->api_message);
        return -1;
    }
    if (resp->status != 200) {
        *failure = "provider";
        snprintf(error, error_cap, "Volcengine ASR HTTP %ld: %.32s %.160s",
                 resp->status, resp->api_status, resp->api_message);
        return -1;
    }

    /* 20000003 means silent audio (no speech detected), not a provider failure. */
    if (!strcmp(resp->api_status, "20000003")) {
        *text_out = json_object_new_string("");
        return 0;
    }
    if (resp->api_status[0] && strcmp(resp->api_status, "20000000") != 0) {
        *failure = "provider";
        snprintf(error, error_cap, "Volcengine ASR status %.32s: %.160s (logid %.64s)",
                 resp->api_status, resp->api_message, resp->log_id);
        return -1;
    }

    struct json_object *body = resp->body ? json_tokener_parse(resp->body) : NULL;
    if (!body) {
        snprintf(error, error_cap, "Volcengine ASR returned invalid JSON");
        return -1;
    }

    struct json_object *result_obj = asr_json_field(body, "result");
    struct json_object *transcript = asr_json_field(result_obj, "text");
    if (!transcript || !json_object_is_type(transcript, json_type_string)) {
        snprintf(error, error_cap, "Volcengine ASR response did not contain result.text");
        json_object_put(body);
        return -1;
    }

    *text_out = json_object_get(transcript);
    struct json_object *audio_info = asr_json_field(body, "audio_info");
    struct json_object *duration = asr_json_field(audio_info, "duration");
    if (duration) {
        struct json_object *usage = json_object_new_object();
        json_object_object_add(usage, "audio_duration_ms", json_object_get(duration));
        *usage_out = usage;
    }
    json_object_put(body);
    return 0;
}

static int volc_provider_self_test(void) {
    struct json_object *text = NULL, *usage = NULL;
    const char *failure = "provider";
    char error[1024] = "";

    struct http_response ok = {
        .status = 200,
        .api_status = "20000000",
        .api_message = "OK",
        .body = "{\"audio_info\":{\"duration\":1450},\"result\":{\"text\":\"豆包语音测试。\"}}"
    };
    int failed = volc_parse_response(&ok, &text, &usage, &failure, error, sizeof(error)) != 0 ||
                 !text || strcmp(json_object_get_string(text), "豆包语音测试。") != 0 ||
                 !usage || !asr_json_field(usage, "audio_duration_ms");
    if (text) json_object_put(text);
    if (usage) json_object_put(usage);

    struct http_response silent = {
        .status = 200,
        .api_status = "20000003",
        .api_message = "Silence audio",
        .body = "{}"
    };
    text = NULL; usage = NULL;
    failed |= volc_parse_response(&silent, &text, &usage, &failure, error, sizeof(error)) != 0 ||
              !text || strcmp(json_object_get_string(text), "") != 0;
    if (text) json_object_put(text);

    struct http_response auth_err = {
        .status = 401,
        .api_status = "45000010",
        .api_message = "Invalid API key"
    };
    text = NULL; usage = NULL; failure = "provider";
    failed |= volc_parse_response(&auth_err, &text, &usage, &failure, error, sizeof(error)) != -1 ||
              strcmp(failure, "credential") != 0;

    if (!failed) puts("Volcengine Flash provider self-tests passed");
    return failed;
}

const struct asr_provider_ops asr_volc_flash_ops = {
    .kind = ASR_PROVIDER_VOLC_FLASH,
    .name = "volc_flash",
    .requires_key = 1,
    .parse_config = volc_parse_config,
    .build_request = volc_build_request,
    .parse_response = volc_parse_response,
    .self_test = volc_provider_self_test,
};
