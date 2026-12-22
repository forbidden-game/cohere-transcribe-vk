#define _GNU_SOURCE
/* Official Alibaba Cloud DashScope Qwen-Audio batch HTTP provider. */
#include "asr_provider_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int ds_parse_config(struct json_object *obj, struct asr_config *config) {
    const char *host = asr_json_string(obj, "host");
    const char *model = asr_json_string(obj, "model");
    const char *suffix = ".cn-beijing.maas.aliyuncs.com";
    size_t len = strlen(host), slen = strlen(suffix);

    if (len <= slen || len >= sizeof(config->host) || strcmp(host + len - slen, suffix) != 0) {
        return -1;
    }
    if (!asr_is_safe_host(host) || strcmp(model, "qwen-audio-3.1-asr-flash") != 0) {
        return -1;
    }
    snprintf(config->host, sizeof(config->host), "%s", host);
    snprintf(config->model, sizeof(config->model), "%s", model);
    return 1;
}

static struct json_object *ds_build_request(const struct asr_config *config, const char *key,
                                            const char *base64_ogg, char *url, size_t url_cap,
                                            struct asr_http_headers *headers,
                                            char *error, size_t error_cap) {
    const char prefix[] = "data:audio/ogg;base64,";
    size_t uri_len = sizeof(prefix) + strlen(base64_ogg);
    char *uri = malloc(uri_len);
    if (!uri) {
        snprintf(error, error_cap, "Cannot allocate audio payload");
        return NULL;
    }
    memcpy(uri, prefix, sizeof(prefix) - 1);
    strcpy(uri + sizeof(prefix) - 1, base64_ogg);

    snprintf(url, url_cap, "https://%s/api/v1/services/aigc/multimodal-generation/generation",
             config->host);
    if (asr_headers_addf(headers, "Authorization: Bearer %s", key) ||
        asr_headers_addf(headers, "Content-Type: application/json") ||
        asr_headers_addf(headers, "X-DashScope-SSE: disable")) {
        free(uri);
        snprintf(error, error_cap, "Cannot build HTTP headers");
        return NULL;
    }

    struct json_object *root = json_object_new_object();
    struct json_object *input = json_object_new_object();
    struct json_object *messages = json_object_new_array();
    struct json_object *message = json_object_new_object();
    struct json_object *content = json_object_new_array();
    struct json_object *item = json_object_new_object();
    struct json_object *audio = json_object_new_object();
    struct json_object *parameters = json_object_new_object();

    json_object_object_add(root, "model", json_object_new_string(config->model));
    json_object_object_add(root, "input", input);
    json_object_object_add(input, "messages", messages);
    json_object_array_add(messages, message);
    json_object_object_add(message, "role", json_object_new_string("user"));
    json_object_object_add(message, "content", content);
    json_object_array_add(content, item);
    json_object_object_add(item, "type", json_object_new_string("input_audio"));
    json_object_object_add(item, "input_audio", audio);
    json_object_object_add(audio, "data", json_object_new_string(uri));
    free(uri);

    json_object_object_add(root, "parameters", parameters);
    json_object_object_add(parameters, "format", json_object_new_string("opus"));
    json_object_object_add(parameters, "sample_rate", json_object_new_string("16000"));
    return root;
}

static int ds_parse_response(const struct http_response *resp, struct json_object **text_out,
                             struct json_object **usage_out, const char **failure,
                             char *error, size_t error_cap) {
    *text_out = NULL;
    *usage_out = NULL;

    struct json_object *body = resp->body ? json_tokener_parse(resp->body) : NULL;
    if (resp->status != 200) {
        /* This exact provider response means valid audio with no recognized speech. */
        if (resp->status == 400 &&
            !strcmp(asr_json_string(body, "message"), "ASR_RESPONSE_HAVE_NO_WORDS")) {
            *text_out = json_object_new_string("");
            json_object_put(body);
            return 0;
        }
        if (resp->status == 401 || resp->status == 403) *failure = "credential";
        snprintf(error, error_cap, "ASR HTTP %ld: %.120s %.500s", resp->status,
                 asr_json_string(body, "code"), asr_json_string(body, "message"));
        if (body) json_object_put(body);
        return -1;
    }
    if (!body) {
        snprintf(error, error_cap, "ASR returned invalid JSON");
        return -1;
    }

    struct json_object *output = asr_json_field(body, "output");
    struct json_object *transcript = asr_json_field(output, "text");
    if (!transcript) transcript = asr_json_field(body, "text");
    if (!transcript || !json_object_is_type(transcript, json_type_string)) {
        snprintf(error, error_cap, "ASR final response did not contain text");
        json_object_put(body);
        return -1;
    }

    *text_out = json_object_get(transcript);
    struct json_object *usage = asr_json_field(body, "usage");
    if (usage) *usage_out = json_object_get(usage);
    json_object_put(body);
    return 0;
}

static int ds_provider_self_test(void) {
    struct http_response ok = {.status = 200, .body = "{\"output\":{\"text\":\"你好\"}}"};
    struct json_object *text = NULL, *usage = NULL;
    const char *failure = "provider";
    char error[256] = "";
    int failed = ds_parse_response(&ok, &text, &usage, &failure, error, sizeof(error)) != 0 ||
                 !text || strcmp(json_object_get_string(text), "你好") != 0;
    if (text) json_object_put(text);
    if (usage) json_object_put(usage);

    struct http_response empty = {.status = 400, .body = "{\"message\":\"ASR_RESPONSE_HAVE_NO_WORDS\"}"};
    text = NULL; usage = NULL;
    failed |= ds_parse_response(&empty, &text, &usage, &failure, error, sizeof(error)) != 0 ||
              !text || strcmp(json_object_get_string(text), "") != 0;
    if (text) json_object_put(text);

    if (!failed) puts("DashScope provider self-tests passed");
    return failed;
}

const struct asr_provider_ops asr_dashscope_ops = {
    .kind = ASR_PROVIDER_DASHSCOPE,
    .name = "dashscope",
    .requires_key = 1,
    .parse_config = ds_parse_config,
    .build_request = ds_build_request,
    .parse_response = ds_parse_response,
    .self_test = ds_provider_self_test,
};
