#define _GNU_SOURCE
/* Local cohere-transcribe-vk (ct2vk) Unix Domain Socket binary PCM16LE provider. */
#include "asr_provider_internal.h"
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#define CT2VK_DEFAULT_MODEL "cohere-transcribe-2.0-q4g32"
#define CT2VK_DEFAULT_LANG  "auto"
#define CT2VK_DEFAULT_STYLE "verbatim"
#define CT2VK_MAX_PCM_BYTES (32000L * 181L)
#define CT2VK_MAX_RESP_BYTES (1024u * 1024u)

typedef struct {
    char     magic[4];   /* "CTVK" */
    uint32_t version;    /* 1 */
    uint32_t pcm_bytes;  /* raw 16 kHz mono PCM16LE byte count (even) */
    uint32_t flags;      /* bit 0: 1=clean, 0=verbatim */
    char     lang[8];    /* NUL-padded language code or "auto" */
} ct2vk_uds_hdr_t;

_Static_assert(sizeof(ct2vk_uds_hdr_t) == 24, "ct2vk_uds_hdr_t must be 24 bytes");

static double ct2vk_monotonic_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

static int send_all_fd(int fd, const void *buf, size_t len) {
    const unsigned char *p = (const unsigned char *)buf;
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

static int recv_all_fd(int fd, void *buf, size_t len) {
    unsigned char *p = (unsigned char *)buf;
    size_t got = 0;
    while (got < len) {
        ssize_t n = recv(fd, p + got, len - got, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return -1;
        got += (size_t)n;
    }
    return 0;
}

static int ct2vk_parse_config(struct json_object *obj, struct asr_config *config) {
    const char *sock = asr_json_string(obj, "socket");
    const char *model = asr_json_string(obj, "model");
    const char *lang = asr_json_string(obj, "language");
    const char *style = asr_json_string(obj, "style");

    struct sockaddr_un probe;
    if (sock[0] != '/' || strlen(sock) >= sizeof(probe.sun_path) ||
        strlen(sock) >= sizeof(config->socket_path)) {
        return -1;
    }
    if (!model[0]) model = CT2VK_DEFAULT_MODEL;
    if (!lang[0]) lang = CT2VK_DEFAULT_LANG;
    if (!style[0]) style = CT2VK_DEFAULT_STYLE;

    if (strlen(model) >= sizeof(config->model) || !asr_is_safe_identifier(model)) return -1;
    if (strlen(lang) > 7 || !asr_is_safe_identifier(lang)) return -1;
    if (strcmp(style, "verbatim") != 0 && strcmp(style, "clean") != 0) return -1;

    snprintf(config->host, sizeof(config->host), "local-uds");
    snprintf(config->model, sizeof(config->model), "%s", model);
    snprintf(config->socket_path, sizeof(config->socket_path), "%s", sock);
    snprintf(config->language, sizeof(config->language), "%s", lang);
    snprintf(config->style, sizeof(config->style), "%s", style);
    config->overlap = 1;
    struct json_object *ov = asr_json_field(obj, "overlap");
    if (ov) {
        if (!json_object_is_type(ov, json_type_boolean)) return -1;
        config->overlap = json_object_get_boolean(ov) ? 1 : 0;
    }
    return 1;
}

static int ct2vk_parse_json_response(const char *json_str,
                                     struct json_object **text_out,
                                     struct json_object **raw_out,
                                     const char **failure,
                                     char *error, size_t error_cap) {
    *text_out = NULL;
    if (raw_out) *raw_out = NULL;

    struct json_object *body = json_str ? json_tokener_parse(json_str) : NULL;
    if (!body || !json_object_is_type(body, json_type_object)) {
        if (body) json_object_put(body);
        *failure = "provider";
        snprintf(error, error_cap, "Invalid JSON response from local ct2vk service");
        return -1;
    }

    struct json_object *ok_val = asr_json_field(body, "ok");
    if (!ok_val || !json_object_is_type(ok_val, json_type_boolean) || !json_object_get_boolean(ok_val)) {
        const char *msg = asr_json_string(body, "error");
        *failure = "provider";
        snprintf(error, error_cap, "Local ct2vk error: %s", msg[0] ? msg : "unknown error");
        json_object_put(body);
        return -1;
    }

    struct json_object *text_val = asr_json_field(body, "text");
    if (!text_val || !json_object_is_type(text_val, json_type_string)) {
        *failure = "provider";
        snprintf(error, error_cap, "Local ct2vk response missing text field");
        json_object_put(body);
        return -1;
    }

    *text_out = json_object_get(text_val);
    if (raw_out) {
        *raw_out = body;
    } else {
        json_object_put(body);
    }
    return 0;
}

struct json_object *asr_ct2vk_transcribe_buf(const struct asr_config *config,
                                             const unsigned char *pcm, size_t pcm_bytes,
                                             const char **failure, char *error, size_t error_cap) {
    double started = ct2vk_monotonic_seconds();
    if (!config || !pcm || pcm_bytes == 0 || pcm_bytes > (size_t)CT2VK_MAX_PCM_BYTES ||
        (pcm_bytes & 1u) != 0) {
        *failure = "encode";
        snprintf(error, error_cap, "Invalid or oversized PCM16 buffer");
        return NULL;
    }

    double prepared = ct2vk_monotonic_seconds();
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) {
        *failure = "network";
        snprintf(error, error_cap, "Cannot create Unix socket for ct2vk");
        return NULL;
    }

    struct timeval snd_tv = {.tv_sec = 15, .tv_usec = 0};
    struct timeval rcv_tv = {.tv_sec = 60, .tv_usec = 0};
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &snd_tv, sizeof(snd_tv));
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rcv_tv, sizeof(rcv_tv));

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    size_t sock_len = strlen(config->socket_path);
    if (sock_len == 0 || sock_len >= sizeof(addr.sun_path)) {
        close(fd);
        *failure = "provider";
        snprintf(error, error_cap, "Invalid ct2vk socket path length");
        return NULL;
    }
    memcpy(addr.sun_path, config->socket_path, sock_len + 1);

    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        int err = errno;
        close(fd);
        *failure = "network";
        snprintf(error, error_cap, "Cannot connect to local ct2vk socket %s (%s)",
                 config->socket_path, strerror(err));
        return NULL;
    }

    ct2vk_uds_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "CTVK", 4);
    hdr.version = 1u;
    hdr.pcm_bytes = (uint32_t)pcm_bytes;
    hdr.flags = (strcmp(config->style, "clean") == 0) ? 1u : 0u;
    memcpy(hdr.lang, config->language, strlen(config->language));

    if (send_all_fd(fd, &hdr, sizeof(hdr)) != 0 || send_all_fd(fd, pcm, pcm_bytes) != 0) {
        int err = errno;
        close(fd);
        *failure = (err == EAGAIN || err == EWOULDBLOCK) ? "timeout" : "network";
        snprintf(error, error_cap, "Failed sending PCM16 audio to local ct2vk (%s)", strerror(err));
        return NULL;
    }

    uint32_t resp_len = 0;
    if (recv_all_fd(fd, &resp_len, sizeof(resp_len)) != 0) {
        int err = errno;
        close(fd);
        *failure = (err == EAGAIN || err == EWOULDBLOCK) ? "timeout" : "network";
        snprintf(error, error_cap, "Failed reading response length from local ct2vk (%s)", strerror(err));
        return NULL;
    }
    if (resp_len == 0 || resp_len > CT2VK_MAX_RESP_BYTES) {
        close(fd);
        *failure = "provider";
        snprintf(error, error_cap, "Invalid response size from local ct2vk (%u bytes)", resp_len);
        return NULL;
    }

    char *resp_buf = (char *)malloc((size_t)resp_len + 1u);
    if (!resp_buf) {
        close(fd);
        *failure = "provider";
        snprintf(error, error_cap, "Out of memory reading local ct2vk response");
        return NULL;
    }
    if (recv_all_fd(fd, resp_buf, resp_len) != 0) {
        int err = errno;
        free(resp_buf);
        close(fd);
        *failure = (err == EAGAIN || err == EWOULDBLOCK) ? "timeout" : "network";
        snprintf(error, error_cap, "Failed reading JSON payload from local ct2vk (%s)", strerror(err));
        return NULL;
    }
    resp_buf[resp_len] = '\0';
    close(fd);

    struct json_object *text = NULL;
    struct json_object *raw = NULL;
    int parse_rc = ct2vk_parse_json_response(resp_buf, &text, &raw, failure, error, error_cap);
    free(resp_buf);
    if (parse_rc != 0) {
        if (text) json_object_put(text);
        if (raw) json_object_put(raw);
        return NULL;
    }

    double finished = ct2vk_monotonic_seconds();
    struct json_object *result = json_object_new_object();
    json_object_object_add(result, "type", json_object_new_string("final"));
    json_object_object_add(result, "text", text);

    struct json_object *metrics = json_object_new_object();
    json_object_object_add(metrics, "codec", json_object_new_string("pcm16le-16k-uds"));
    json_object_object_add(metrics, "pcm_bytes", json_object_new_int64((int64_t)pcm_bytes));
    json_object_object_add(metrics, "compression_and_prepare_seconds",
                           json_object_new_double(prepared - started));
    json_object_object_add(metrics, "request_seconds",
                           json_object_new_double(finished - prepared));
    json_object_object_add(metrics, "total_after_release_seconds",
                           json_object_new_double(finished - started));

    struct json_object *v = NULL;
    if ((v = asr_json_field(raw, "encode_ms")) != NULL)
        json_object_object_add(metrics, "engine_encode_ms", json_object_get(v));
    if ((v = asr_json_field(raw, "decode_ms")) != NULL)
        json_object_object_add(metrics, "engine_decode_ms", json_object_get(v));
    if ((v = asr_json_field(raw, "total_ms")) != NULL)
        json_object_object_add(metrics, "engine_total_ms", json_object_get(v));
    if ((v = asr_json_field(raw, "tokens")) != NULL)
        json_object_object_add(metrics, "tokens", json_object_get(v));
    if ((v = asr_json_field(raw, "chunks")) != NULL)
        json_object_object_add(metrics, "chunks", json_object_get(v));
    json_object_put(raw);

    json_object_object_add(result, "metrics", metrics);
    return result;
}

static struct json_object *ct2vk_transcribe_pcm(const struct asr_config *config, int audio_fd,
                                                const char *key, const char **failure,
                                                char *error, size_t error_cap) {
    (void)key;
    struct stat st;
    if (fstat(audio_fd, &st) != 0 || st.st_size <= 0 ||
        st.st_size > CT2VK_MAX_PCM_BYTES || (st.st_size & 1) != 0) {
        *failure = "encode";
        snprintf(error, error_cap, "Invalid or oversized PCM16 recording");
        return NULL;
    }

    size_t pcm_bytes = (size_t)st.st_size;
    if (lseek(audio_fd, 0, SEEK_SET) < 0) {
        *failure = "encode";
        snprintf(error, error_cap, "Cannot rewind PCM16 recording");
        return NULL;
    }

    unsigned char *pcm = (unsigned char *)malloc(pcm_bytes);
    if (!pcm) {
        *failure = "encode";
        snprintf(error, error_cap, "Cannot allocate PCM16 buffer");
        return NULL;
    }

    size_t pos = 0;
    while (pos < pcm_bytes) {
        ssize_t n = read(audio_fd, pcm + pos, pcm_bytes - pos);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            free(pcm);
            *failure = "encode";
            snprintf(error, error_cap, "Cannot read PCM16 recording");
            return NULL;
        }
        pos += (size_t)n;
    }

    struct json_object *result = asr_ct2vk_transcribe_buf(config, pcm, pcm_bytes,
                                                          failure, error, error_cap);
    free(pcm);
    return result;
}

static int ct2vk_provider_self_test(void) {
    struct json_object *text = NULL;
    const char *failure = "";
    char error[256] = "";
    int failed = 0;

    failed |= ct2vk_parse_json_response(
                  "{\"ok\":true,\"text\":\"你好世界\",\"tokens\":4,\"chunks\":1,\"total_ms\":180.5}",
                  &text, NULL, &failure, error, sizeof(error)) != 0 ||
              !text || strcmp(json_object_get_string(text), "你好世界") != 0;
    if (text) { json_object_put(text); text = NULL; }

    failed |= ct2vk_parse_json_response(
                  "{\"ok\":true,\"text\":\"\",\"tokens\":0,\"chunks\":1,\"total_ms\":12.0}",
                  &text, NULL, &failure, error, sizeof(error)) != 0 ||
              !text || strcmp(json_object_get_string(text), "") != 0;
    if (text) { json_object_put(text); text = NULL; }

    failed |= ct2vk_parse_json_response(
                  "{\"ok\":false,\"error\":\"device lost\"}",
                  &text, NULL, &failure, error, sizeof(error)) != -1 ||
              strcmp(failure, "provider") != 0;

    failed |= ct2vk_parse_json_response(
                  "not-json",
                  &text, NULL, &failure, error, sizeof(error)) != -1 ||
              strcmp(failure, "provider") != 0;

    if (!failed) puts("Local ct2vk UDS provider self-tests passed");
    return failed;
}

const struct asr_provider_ops asr_ct2vk_ops = {
    .kind = ASR_PROVIDER_CT2VK,
    .name = "ct2vk",
    .requires_key = 0,
    .parse_config = ct2vk_parse_config,
    .transcribe_pcm = ct2vk_transcribe_pcm,
    .self_test = ct2vk_provider_self_test,
};
