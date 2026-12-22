#ifndef EIPI10_ASR_HTTP_POST_H
#define EIPI10_ASR_HTTP_POST_H

#include <stdatomic.h>
#include <stddef.h>

struct http_response {
    long status;
    char *body;
    size_t body_len;
    char api_status[64];
    char api_message[256];
    char log_id[128];
};

/* Sends one HTTPS JSON POST without redirects or automatic retries.
   On transport failure returns -1 and populates *failure ("network", "timeout",
   or "cancelled") plus error. On HTTP receipt returns 0 and populates resp. */
int http_post_json(const char *url, const char *const *headers, size_t header_count,
                   const char *json_body, struct http_response *resp,
                   const char **failure, char *error, size_t error_cap);

int http_post_json_timeout(const char *url, const char *const *headers, size_t header_count,
                           const char *json_body, long timeout_ms, struct http_response *resp,
                           const char **failure, char *error, size_t error_cap);

/* Same as http_post_json_timeout(), but aborts promptly if cancel != NULL and
   atomic_load(cancel) becomes non-zero (sets *failure = "cancelled"). */
int http_post_json_cancellable(const char *url, const char *const *headers, size_t header_count,
                               const char *json_body, long timeout_ms, const atomic_int *cancel,
                               struct http_response *resp, const char **failure,
                               char *error, size_t error_cap);

void http_response_free(struct http_response *resp);
void http_post_cleanup(void);
int http_post_self_test(void);

#endif
