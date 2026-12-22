#define _GNU_SOURCE
/* Shared HTTPS JSON POST transport using libcurl. */
#include "http_post.h"
#include <ctype.h>
#include <curl/curl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#define MAX_RESPONSE_BODY (2 * 1024 * 1024)

static pthread_mutex_t http_curl_lock = PTHREAD_MUTEX_INITIALIZER;
static CURL *shared_curl = NULL;

static size_t receive_body(char *data, size_t unit, size_t count, void *opaque) {
    struct http_response *resp = opaque;
    if (unit && count > SIZE_MAX / unit) return 0;
    size_t n = unit * count;
    if (n > MAX_RESPONSE_BODY || resp->body_len > MAX_RESPONSE_BODY - n) return 0;
    char *next = realloc(resp->body, resp->body_len + n + 1);
    if (!next) return 0;
    resp->body = next;
    memcpy(next + resp->body_len, data, n);
    resp->body_len += n;
    next[resp->body_len] = 0;
    return n;
}

static void copy_trimmed_header(const char *src, size_t len, char *dst, size_t cap) {
    while (len && (*src == ' ' || *src == '\t')) { src++; len--; }
    while (len && (src[len - 1] == '\r' || src[len - 1] == '\n' ||
                   src[len - 1] == ' ' || src[len - 1] == '\t')) {
        len--;
    }
    size_t copy = len < cap - 1 ? len : cap - 1;
    memcpy(dst, src, copy);
    dst[copy] = 0;
}

static void parse_header_line(const char *line, size_t len, struct http_response *resp) {
    struct {
        const char *prefix;
        char *dst;
        size_t cap;
    } targets[] = {
        {"x-api-status-code:", resp->api_status, sizeof(resp->api_status)},
        {"x-api-message:", resp->api_message, sizeof(resp->api_message)},
        {"x-tt-logid:", resp->log_id, sizeof(resp->log_id)},
    };
    for (size_t i = 0; i < sizeof(targets) / sizeof(targets[0]); i++) {
        size_t plen = strlen(targets[i].prefix);
        if (len >= plen && strncasecmp(line, targets[i].prefix, plen) == 0) {
            copy_trimmed_header(line + plen, len - plen, targets[i].dst, targets[i].cap);
            return;
        }
    }
}

static size_t receive_header(char *data, size_t unit, size_t count, void *opaque) {
    if (unit && count > SIZE_MAX / unit) return 0;
    size_t n = unit * count;
    parse_header_line(data, n, opaque);
    return n;
}

static int check_cancel_progress(void *clientp, curl_off_t dltotal, curl_off_t dlnow,
                                 curl_off_t ultotal, curl_off_t ulnow) {
    (void)dltotal;
    (void)dlnow;
    (void)ultotal;
    (void)ulnow;
    const atomic_int *cancel = (const atomic_int *)clientp;
    return (cancel && atomic_load(cancel)) ? 1 : 0;
}

int http_post_json_cancellable(const char *url, const char *const *headers, size_t header_count,
                               const char *json_body, long timeout_ms, const atomic_int *cancel,
                               struct http_response *resp, const char **failure,
                               char *error, size_t error_cap) {
    memset(resp, 0, sizeof(*resp));
    if (cancel && atomic_load(cancel)) {
        *failure = "cancelled";
        snprintf(error, error_cap, "HTTP JSON request cancelled");
        return -1;
    }

    struct curl_slist *slist = NULL;
    for (size_t i = 0; i < header_count; i++) {
        struct curl_slist *next = curl_slist_append(slist, headers[i]);
        if (!next) {
            curl_slist_free_all(slist);
            *failure = "network";
            snprintf(error, error_cap, "Cannot allocate HTTP headers");
            return -1;
        }
        slist = next;
    }

    long connect_ms = timeout_ms > 0 && timeout_ms < 10000L ? timeout_ms : 10000L;
    long total_ms = timeout_ms > 0 ? timeout_ms : 90000L;

    pthread_mutex_lock(&http_curl_lock);
    if (!shared_curl) {
        shared_curl = curl_easy_init();
        if (!shared_curl) {
            pthread_mutex_unlock(&http_curl_lock);
            curl_slist_free_all(slist);
            *failure = "network";
            snprintf(error, error_cap, "Cannot initialize HTTP client");
            return -1;
        }
    } else {
        /* Reset per-request options while preserving live connections, TLS sessions, and DNS cache. */
        curl_easy_reset(shared_curl);
    }

    CURL *curl = shared_curl;
    curl_easy_setopt(curl, CURLOPT_URL, url);
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, slist);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, json_body);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE_LARGE, (curl_off_t)strlen(json_body));
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, receive_body);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, resp);
    curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, receive_header);
    curl_easy_setopt(curl, CURLOPT_HEADERDATA, resp);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT_MS, connect_ms);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT_MS, total_ms);
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 0L);
    curl_easy_setopt(curl, CURLOPT_IPRESOLVE, CURL_IPRESOLVE_V4);
    curl_easy_setopt(curl, CURLOPT_HTTP_VERSION, CURL_HTTP_VERSION_2TLS);
    curl_easy_setopt(curl, CURLOPT_DNS_CACHE_TIMEOUT, 300L);
    curl_easy_setopt(curl, CURLOPT_TCP_KEEPALIVE, 1L);
    curl_easy_setopt(curl, CURLOPT_TCP_KEEPIDLE, 30L);
    curl_easy_setopt(curl, CURLOPT_TCP_KEEPINTVL, 15L);
    if (cancel) {
        curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
        curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, check_cancel_progress);
        curl_easy_setopt(curl, CURLOPT_XFERINFODATA, (void *)cancel);
    } else {
        curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 1L);
    }

    CURLcode code = curl_easy_perform(curl);
    curl_slist_free_all(slist);
    if (code != CURLE_OK) {
        if (code == CURLE_ABORTED_BY_CALLBACK || (cancel && atomic_load(cancel))) {
            *failure = "cancelled";
            snprintf(error, error_cap, "HTTP JSON request cancelled");
        } else {
            *failure = (code == CURLE_OPERATION_TIMEDOUT) ? "timeout" : "network";
            snprintf(error, error_cap, "HTTP JSON request failed: %s", curl_easy_strerror(code));
        }
        /* Drop potentially stale or broken connection state so the next call starts clean. */
        curl_easy_cleanup(shared_curl);
        shared_curl = NULL;
        pthread_mutex_unlock(&http_curl_lock);
        http_response_free(resp);
        return -1;
    }

    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &resp->status);
    pthread_mutex_unlock(&http_curl_lock);
    return 0;
}

int http_post_json_timeout(const char *url, const char *const *headers, size_t header_count,
                           const char *json_body, long timeout_ms, struct http_response *resp,
                           const char **failure, char *error, size_t error_cap) {
    return http_post_json_cancellable(url, headers, header_count, json_body, timeout_ms,
                                      NULL, resp, failure, error, error_cap);
}

void http_post_cleanup(void) {
    pthread_mutex_lock(&http_curl_lock);
    if (shared_curl) {
        curl_easy_cleanup(shared_curl);
        shared_curl = NULL;
    }
    pthread_mutex_unlock(&http_curl_lock);
}

int http_post_json(const char *url, const char *const *headers, size_t header_count,
                   const char *json_body, struct http_response *resp,
                   const char **failure, char *error, size_t error_cap) {
    return http_post_json_timeout(url, headers, header_count, json_body, 90000L,
                                  resp, failure, error, error_cap);
}

void http_response_free(struct http_response *resp) {
    free(resp->body);
    memset(resp, 0, sizeof(*resp));
}

int http_post_self_test(void) {
    struct http_response resp = {0};
    const char *h1 = "X-Api-Status-Code: 20000000\r\n";
    const char *h2 = "x-api-message:   OK \r\n";
    const char *h3 = "X-Tt-Logid: 20261114abcd\n";
    parse_header_line(h1, strlen(h1), &resp);
    parse_header_line(h2, strlen(h2), &resp);
    parse_header_line(h3, strlen(h3), &resp);
    int failed = strcmp(resp.api_status, "20000000") != 0 ||
                 strcmp(resp.api_message, "OK") != 0 ||
                 strcmp(resp.log_id, "20261114abcd") != 0;
    http_response_free(&resp);
    if (!failed) puts("HTTP transport self-tests passed: header parsing and cleanup");
    return failed;
}
