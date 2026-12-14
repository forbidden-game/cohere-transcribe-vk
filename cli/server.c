#include "server.h"
#include "pal/pal.h"

#include <ctype.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_HTTP_HDR_BYTES  16384u
#define MAX_HTTP_BODY_BYTES (64u * 1024u * 1024u)
#define MAX_UDS_PCM_BYTES   (64u * 1024u * 1024u)

/* 24-byte framed UDS binary request header (little-endian). */
typedef struct {
    char     magic[4];   /* "CTVK" */
    uint32_t version;    /* 1 */
    uint32_t pcm_bytes;  /* raw 16 kHz mono PCM16LE byte count (must be even) */
    uint32_t flags;      /* bit 0: 1=clean, 0=verbatim */
    char     lang[8];    /* NUL-padded ISO code or "auto" */
} uds_req_hdr_t;

_Static_assert(sizeof(uds_req_hdr_t) == 24, "uds_req_hdr_t must be 24 bytes");

typedef struct {
    ct2vk_server_opts_t opts;
    ct2vk_model_t*      model;
    ct2vk_session_t*    session;
    char                device_name[256];
    double              last_active_ms;
} server_state_t;

static volatile sig_atomic_t g_should_stop = 0;

static const uint8_t* find_bytes(const uint8_t* hay, size_t hlen,
                                 const uint8_t* ndl, size_t nlen) {
    if (nlen == 0u || hlen < nlen) return NULL;
    for (size_t i = 0u; i + nlen <= hlen; ++i) {
        if (hay[i] == ndl[0] && memcmp(hay + i, ndl, nlen) == 0) return hay + i;
    }
    return NULL;
}

static int strncasecmp_c11(const char* a, const char* b, size_t n) {
    for (size_t i = 0u; i < n; ++i) {
        unsigned char ca = (unsigned char)tolower((unsigned char)a[i]);
        unsigned char cb = (unsigned char)tolower((unsigned char)b[i]);
        if (ca != cb || ca == 0u) return (int)ca - (int)cb;
    }
    return 0;
}

static const char* find_header_ci(const char* hdrs, const char* name) {
    size_t nlen = strlen(name);
    const char* p = hdrs;
    while (*p) {
        if (strncasecmp_c11(p, name, nlen) == 0 && p[nlen] == ':') {
            p += nlen + 1u;
            while (*p == ' ' || *p == '\t') p++;
            return p;
        }
        const char* nl = strstr(p, "\r\n");
        if (!nl) break;
        p = nl + 2u;
    }
    return NULL;
}

/* Dynamic growable string buffer for safe JSON construction. */
typedef struct {
    char*  data;
    size_t len;
    size_t cap;
} strbuf_t;

static int sb_reserve(strbuf_t* sb, size_t add) {
    if (sb->len + add + 1u <= sb->cap) return 0;
    size_t ncap = (sb->cap == 0u) ? 256u : sb->cap;
    while (ncap < sb->len + add + 1u) ncap *= 2u;
    char* p = (char*)realloc(sb->data, ncap);
    if (!p) return -1;
    sb->data = p;
    sb->cap = ncap;
    return 0;
}

static int sb_append_n(strbuf_t* sb, const char* s, size_t n) {
    if (sb_reserve(sb, n) != 0) return -1;
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
    return 0;
}

static int sb_append(strbuf_t* sb, const char* s) {
    return sb_append_n(sb, s, strlen(s));
}

static int sb_append_json_str(strbuf_t* sb, const char* s) {
    if (sb_append_n(sb, "\"", 1) != 0) return -1;
    for (; *s; ++s) {
        unsigned char c = (unsigned char)*s;
        if (c == '"') { if (sb_append(sb, "\\\"") != 0) return -1; }
        else if (c == '\\') { if (sb_append(sb, "\\\\") != 0) return -1; }
        else if (c == '\n') { if (sb_append(sb, "\\n") != 0) return -1; }
        else if (c == '\r') { if (sb_append(sb, "\\r") != 0) return -1; }
        else if (c == '\t') { if (sb_append(sb, "\\t") != 0) return -1; }
        else if (c < 0x20u) {
            char esc[8];
            snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)c);
            if (sb_append(sb, esc) != 0) return -1;
        } else {
            char ch = (char)c;
            if (sb_append_n(sb, &ch, 1) != 0) return -1;
        }
    }
    return sb_append_n(sb, "\"", 1);
}

static void sb_free(strbuf_t* sb) {
    free(sb->data);
    sb->data = NULL;
    sb->len = sb->cap = 0u;
}

static void unload_engine(server_state_t* st) {
    if (st->session) {
        ct2vk_session_free(st->session);
        st->session = NULL;
    }
    if (st->model) {
        ct2vk_model_free(st->model);
        st->model = NULL;
        fprintf(stderr, "[ct2vk] Unloaded GPU model after idle timeout.\n");
        fflush(stderr);
    }
}

static ct2vk_status_t ensure_engine_loaded(server_state_t* st) {
    if (st->model && st->session) return CT2VK_OK;
    unload_engine(st);

    double t0 = pal_time_now_ms();
    ct2vk_model_opts_t mopts = {
        .device_index = st->opts.device_index,
        .max_audio_sec = 0u,
        .flags = st->opts.verify_sha256 ? CT2VK_INIT_VERIFY_SHA256 : 0u
    };
    ct2vk_status_t rc = ct2vk_model_load(st->opts.model_path, &mopts, &st->model);
    if (rc != CT2VK_OK) return rc;

    rc = ct2vk_session_create(st->model, &st->session);
    if (rc != CT2VK_OK) {
        unload_engine(st);
        return rc;
    }

    st->last_active_ms = pal_time_now_ms();
    fprintf(stderr, "[ct2vk] Model ready on %s (loaded in %.1f ms)\n",
            st->device_name[0] ? st->device_name : "Vulkan GPU",
            st->last_active_ms - t0);
    fflush(stderr);
    return CT2VK_OK;
}

static ct2vk_status_t transcribe_with_recovery(server_state_t* st,
                                               int is_wav,
                                               const uint8_t* audio_bytes,
                                               size_t audio_len,
                                               const ct2vk_transcribe_opts_t* topts,
                                               ct2vk_result_t* out_res) {
    ct2vk_status_t rc = ensure_engine_loaded(st);
    if (rc != CT2VK_OK) return rc;

    for (int attempt = 0; attempt < 2; ++attempt) {
        if (is_wav) {
            rc = ct2vk_transcribe_wav(st->session, audio_bytes, audio_len, topts, out_res);
        } else {
            rc = ct2vk_transcribe_pcm16(st->session, (const int16_t*)audio_bytes,
                                        audio_len / 2u, topts, out_res);
        }
        st->last_active_ms = pal_time_now_ms();

        if (rc != CT2VK_ERR_DEVICE_LOST) return rc;

        fprintf(stderr, "[ct2vk] VK_ERROR_DEVICE_LOST detected — rebuilding Vulkan context (attempt %d)...\n",
                attempt + 1);
        fflush(stderr);
        unload_engine(st);
        rc = ensure_engine_loaded(st);
        if (rc != CT2VK_OK) return rc;
    }
    return rc;
}

static void send_http_response(pal_socket_t c, int code, const char* status_txt,
                               const char* content_type, const char* body, size_t body_len) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
                     "HTTP/1.1 %d %s\r\n"
                     "Content-Type: %s\r\n"
                     "Content-Length: %zu\r\n"
                     "Connection: close\r\n"
                     "\r\n",
                     code, status_txt, content_type, body_len);
    if (n > 0) {
        pal_socket_send_all(c, hdr, (size_t)n);
        if (body && body_len > 0u) pal_socket_send_all(c, body, body_len);
    }
}

static void send_http_error(pal_socket_t c, int code, const char* status_txt, const char* msg) {
    strbuf_t sb = {0};
    sb_append(&sb, "{\"error\":{\"message\":");
    sb_append_json_str(&sb, msg);
    sb_append(&sb, "}}");
    if (sb.data) {
        send_http_response(c, code, status_txt, "application/json", sb.data, sb.len);
        sb_free(&sb);
    }
}

static void extract_query_param(const char* target, const char* key, char* out, size_t out_sz) {
    const char* q = strchr(target, '?');
    if (!q) return;
    q++;
    size_t klen = strlen(key);
    while (*q) {
        const char* amp = strchr(q, '&');
        size_t seg = amp ? (size_t)(amp - q) : strlen(q);
        if (seg > klen + 1u && strncmp(q, key, klen) == 0 && q[klen] == '=') {
            size_t vlen = seg - (klen + 1u);
            if (vlen >= out_sz) vlen = out_sz - 1u;
            memcpy(out, q + klen + 1u, vlen);
            out[vlen] = '\0';
            return;
        }
        if (!amp) break;
        q = amp + 1u;
    }
}

static void extract_quoted_attr(const char* line, size_t line_len, const char* attr,
                                char* out, size_t out_sz) {
    out[0] = '\0';
    size_t alen = strlen(attr);
    for (size_t i = 0u; i + alen + 1u < line_len; ++i) {
        if (strncasecmp_c11(line + i, attr, alen) == 0 && line[i + alen] == '=') {
            const char* v = line + i + alen + 1u;
            size_t rem = line_len - (i + alen + 1u);
            size_t len = 0u;
            if (rem > 0u && v[0] == '"') {
                v++; rem--;
                while (len < rem && v[len] != '"') len++;
            } else {
                while (len < rem && v[len] != ';' && v[len] != '\r' && v[len] != '\n' && v[len] != ' ') len++;
            }
            if (len >= out_sz) len = out_sz - 1u;
            memcpy(out, v, len);
            out[len] = '\0';
            return;
        }
    }
}

static void handle_http_client(server_state_t* st, pal_socket_t c) {
    pal_socket_set_timeout(c, 30000);

    /* 1. Read HTTP header block up to \r\n\r\n */
    uint8_t* hbuf = (uint8_t*)malloc(MAX_HTTP_HDR_BYTES + 1u);
    if (!hbuf) return;
    size_t hlen = 0u;
    const uint8_t* hdr_end = NULL;
    while (hlen < MAX_HTTP_HDR_BYTES) {
        ptrdiff_t n = pal_socket_recv(c, hbuf + hlen, MAX_HTTP_HDR_BYTES - hlen);
        if (n <= 0) break;
        hlen += (size_t)n;
        hdr_end = find_bytes(hbuf, hlen, (const uint8_t*)"\r\n\r\n", 4u);
        if (hdr_end) break;
    }
    if (!hdr_end) {
        free(hbuf);
        return;
    }

    size_t header_bytes = (size_t)(hdr_end - hbuf) + 4u;
    size_t pre_body_len = hlen - header_bytes;
    char* hdr_str = (char*)malloc(header_bytes + 1u);
    if (!hdr_str) { free(hbuf); return; }
    memcpy(hdr_str, hbuf, header_bytes);
    hdr_str[header_bytes] = '\0';

    /* Parse request line: METHOD TARGET HTTP/1.x */
    char method[16] = {0};
    char target[256] = {0};
    if (sscanf(hdr_str, "%15s %255s", method, target) != 2) {
        send_http_error(c, 400, "Bad Request", "malformed HTTP request line");
        free(hdr_str); free(hbuf);
        return;
    }

    /* Strip query string for path routing */
    char path[256];
    snprintf(path, sizeof(path), "%s", target);
    char* qmark = strchr(path, '?');
    if (qmark) *qmark = '\0';

    /* Route GET /health and GET /v1/models immediately */
    if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
        strbuf_t sb = {0};
        sb_append(&sb, "{\"status\":\"ok\",\"model_loaded\":");
        sb_append(&sb, (st->model && st->session) ? "true" : "false");
        sb_append(&sb, ",\"device\":");
        sb_append_json_str(&sb, st->device_name[0] ? st->device_name : "unknown");
        sb_append(&sb, ",\"quant_profile\":\"q4_g32_lmw8\"}");
        if (sb.data) {
            send_http_response(c, 200, "OK", "application/json", sb.data, sb.len);
            sb_free(&sb);
        }
        free(hdr_str); free(hbuf);
        return;
    }

    if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/models") == 0) {
        const char* body =
            "{\"object\":\"list\",\"data\":[{\"id\":\"cohere-transcribe-2.0\","
            "\"object\":\"model\",\"owned_by\":\"cohere-transcribe-vk\"}]}";
        send_http_response(c, 200, "OK", "application/json", body, strlen(body));
        free(hdr_str); free(hbuf);
        return;
    }

    if (strcmp(method, "POST") != 0 || strcmp(path, "/v1/audio/transcriptions") != 0) {
        send_http_error(c, 404, "Not Found", "supported endpoints: GET /health, GET /v1/models, POST /v1/audio/transcriptions");
        free(hdr_str); free(hbuf);
        return;
    }

    /* Parse Content-Length and handle Expect: 100-continue immediately for curl */
    const char* cl_hdr = find_header_ci(hdr_str, "Content-Length");
    if (!cl_hdr) {
        send_http_error(c, 411, "Length Required", "Content-Length header is required");
        free(hdr_str); free(hbuf);
        return;
    }
    size_t content_len = (size_t)strtoull(cl_hdr, NULL, 10);
    if (content_len == 0u || content_len > MAX_HTTP_BODY_BYTES) {
        send_http_error(c, 413, "Payload Too Large", "request body empty or exceeds 64 MiB limit");
        free(hdr_str); free(hbuf);
        return;
    }

    const char* exp_hdr = find_header_ci(hdr_str, "Expect");
    if (exp_hdr && strncasecmp_c11(exp_hdr, "100-continue", 12) == 0) {
        const char* cont = "HTTP/1.1 100 Continue\r\n\r\n";
        pal_socket_send_all(c, cont, strlen(cont));
    }

    uint8_t* body = (uint8_t*)malloc(content_len + 1u);
    if (!body) {
        send_http_error(c, 500, "Internal Server Error", "out of memory");
        free(hdr_str); free(hbuf);
        return;
    }
    size_t copy_pre = (pre_body_len > content_len) ? content_len : pre_body_len;
    if (copy_pre > 0u) memcpy(body, hbuf + header_bytes, copy_pre);
    free(hbuf);

    if (copy_pre < content_len) {
        if (pal_socket_recv_all(c, body + copy_pre, content_len - copy_pre) != 0) {
            send_http_error(c, 400, "Bad Request", "incomplete request body");
            free(body); free(hdr_str);
            return;
        }
    }
    body[content_len] = 0;

    /* Extract audio payload + parameters (supports multipart/form-data OR raw audio/wav / audio/pcm) */
    char lang[16] = "auto";
    char style_str[16] = "verbatim";
    char resp_fmt[24] = "json";
    extract_query_param(target, "language", lang, sizeof(lang));
    extract_query_param(target, "style", style_str, sizeof(style_str));
    extract_query_param(target, "response_format", resp_fmt, sizeof(resp_fmt));

    const uint8_t* audio_ptr = NULL;
    size_t audio_len = 0u;
    int is_wav = 1;

    const char* ct_hdr = find_header_ci(hdr_str, "Content-Type");
    if (ct_hdr && strncasecmp_c11(ct_hdr, "multipart/form-data", 19) == 0) {
        const char* line_end = strstr(ct_hdr, "\r\n");
        size_t ct_len = line_end ? (size_t)(line_end - ct_hdr) : strlen(ct_hdr);
        char boundary[128] = {0};
        extract_quoted_attr(ct_hdr, ct_len, "boundary", boundary, sizeof(boundary));
        if (boundary[0] == '\0') {
            send_http_error(c, 400, "Bad Request", "missing multipart boundary");
            free(body); free(hdr_str);
            return;
        }

        char delim[136];
        snprintf(delim, sizeof(delim), "--%s", boundary);
        size_t dlen = strlen(delim);

        const uint8_t* cur = find_bytes(body, content_len, (const uint8_t*)delim, dlen);
        while (cur) {
            cur += dlen;
            if ((size_t)(cur - body) + 2u > content_len) break;
            if (cur[0] == '-' && cur[1] == '-') break; /* closing boundary */
            if (cur[0] == '\r' && cur[1] == '\n') cur += 2u;

            const uint8_t* part_hdr_end = find_bytes(cur, content_len - (size_t)(cur - body),
                                                     (const uint8_t*)"\r\n\r\n", 4u);
            if (!part_hdr_end) break;
            const uint8_t* part_data = part_hdr_end + 4u;
            const uint8_t* next_delim = find_bytes(part_data, content_len - (size_t)(part_data - body),
                                                   (const uint8_t*)delim, dlen);
            if (!next_delim) break;

            size_t part_len = (size_t)(next_delim - part_data);
            if (part_len >= 2u && part_data[part_len - 2u] == '\r' && part_data[part_len - 1u] == '\n') {
                part_len -= 2u;
            }

            char field_name[64] = {0};
            extract_quoted_attr((const char*)cur, (size_t)(part_hdr_end - cur), "name", field_name, sizeof(field_name));

            if (strcmp(field_name, "file") == 0) {
                audio_ptr = part_data;
                audio_len = part_len;
                is_wav = (audio_len >= 12u && memcmp(audio_ptr, "RIFF", 4) == 0) ? 1 : 0;
            } else if (strcmp(field_name, "language") == 0 && part_len > 0u) {
                size_t n = (part_len < sizeof(lang) - 1u) ? part_len : (sizeof(lang) - 1u);
                memcpy(lang, part_data, n);
                lang[n] = '\0';
            } else if (strcmp(field_name, "style") == 0 && part_len > 0u) {
                size_t n = (part_len < sizeof(style_str) - 1u) ? part_len : (sizeof(style_str) - 1u);
                memcpy(style_str, part_data, n);
                style_str[n] = '\0';
            } else if (strcmp(field_name, "response_format") == 0 && part_len > 0u) {
                size_t n = (part_len < sizeof(resp_fmt) - 1u) ? part_len : (sizeof(resp_fmt) - 1u);
                memcpy(resp_fmt, part_data, n);
                resp_fmt[n] = '\0';
            }

            cur = next_delim;
        }
    } else {
        /* Raw WAV or raw 16kHz mono PCM16LE body */
        audio_ptr = body;
        audio_len = content_len;
        is_wav = (audio_len >= 12u && memcmp(audio_ptr, "RIFF", 4) == 0) ? 1 : 0;
    }

    if (!audio_ptr || audio_len == 0u) {
        send_http_error(c, 400, "Bad Request", "missing 'file' audio payload");
        free(body); free(hdr_str);
        return;
    }

    ct2vk_transcribe_opts_t topts = {
        .language = lang,
        .style = (strcmp(style_str, "clean") == 0) ? CT2VK_STYLE_CLEAN : CT2VK_STYLE_VERBATIM,
        .max_tokens = 512u
    };

    ct2vk_result_t res;
    ct2vk_status_t rc = transcribe_with_recovery(st, is_wav, audio_ptr, audio_len, &topts, &res);
    free(body);
    free(hdr_str);

    if (rc != CT2VK_OK) {
        int hcode = (rc == CT2VK_ERR_UNSUPPORTED_AUDIO || rc == CT2VK_ERR_UNSUPPORTED_LANG ||
                     rc == CT2VK_ERR_INVALID_ARG) ? 400 : 500;
        send_http_error(c, hcode, (hcode == 400) ? "Bad Request" : "Internal Server Error",
                        ct2vk_status_str(rc));
        return;
    }

    if (strcmp(resp_fmt, "text") == 0) {
        const char* txt = res.text ? res.text : "";
        send_http_response(c, 200, "OK", "text/plain; charset=utf-8", txt, strlen(txt));
    } else if (strcmp(resp_fmt, "verbose_json") == 0) {
        strbuf_t sb = {0};
        char metrics[256];
        sb_append(&sb, "{\"text\":");
        sb_append_json_str(&sb, res.text ? res.text : "");
        snprintf(metrics, sizeof(metrics),
                 ",\"language\":\"%s\",\"duration\":%.3f,\"tokens\":%u,\"chunks\":%u,"
                 "\"encode_ms\":%.2f,\"decode_ms\":%.2f,\"total_ms\":%.2f}",
                 lang, res.audio_sec, res.token_count, res.chunk_count,
                 res.encode_ms, res.decode_ms, res.total_ms);
        sb_append(&sb, metrics);
        if (sb.data) {
            send_http_response(c, 200, "OK", "application/json", sb.data, sb.len);
            sb_free(&sb);
        }
    } else {
        strbuf_t sb = {0};
        sb_append(&sb, "{\"text\":");
        sb_append_json_str(&sb, res.text ? res.text : "");
        sb_append(&sb, "}");
        if (sb.data) {
            send_http_response(c, 200, "OK", "application/json", sb.data, sb.len);
            sb_free(&sb);
        }
    }

    ct2vk_result_free(&res);
}

static void send_uds_json(pal_socket_t c, const char* json, size_t len) {
    uint32_t n = (uint32_t)len;
    if (pal_socket_send_all(c, &n, sizeof(n)) == 0 && len > 0u) {
        pal_socket_send_all(c, json, len);
    }
}

static void handle_uds_client(server_state_t* st, pal_socket_t c) {
    pal_socket_set_timeout(c, 30000);

    uds_req_hdr_t hdr;
    if (pal_socket_recv_all(c, &hdr, sizeof(hdr)) != 0) return;

    if (memcmp(hdr.magic, "CTVK", 4) != 0 || hdr.version != 1u ||
        hdr.pcm_bytes == 0u || (hdr.pcm_bytes & 1u) != 0u || hdr.pcm_bytes > MAX_UDS_PCM_BYTES) {
        const char* err = "{\"ok\":false,\"error\":\"invalid UDS request header or pcm_bytes\"}";
        send_uds_json(c, err, strlen(err));
        return;
    }

    uint8_t* pcm = (uint8_t*)malloc(hdr.pcm_bytes);
    if (!pcm) {
        const char* err = "{\"ok\":false,\"error\":\"out of memory\"}";
        send_uds_json(c, err, strlen(err));
        return;
    }
    if (pal_socket_recv_all(c, pcm, hdr.pcm_bytes) != 0) {
        free(pcm);
        return;
    }

    char lang[9];
    memcpy(lang, hdr.lang, 8);
    lang[8] = '\0';
    if (lang[0] == '\0') snprintf(lang, sizeof(lang), "auto");

    ct2vk_transcribe_opts_t topts = {
        .language = lang,
        .style = (hdr.flags & 1u) ? CT2VK_STYLE_CLEAN : CT2VK_STYLE_VERBATIM,
        .max_tokens = 512u
    };

    ct2vk_result_t res;
    ct2vk_status_t rc = transcribe_with_recovery(st, 0 /* raw PCM16LE */, pcm, hdr.pcm_bytes, &topts, &res);
    free(pcm);

    strbuf_t sb = {0};
    if (rc != CT2VK_OK) {
        sb_append(&sb, "{\"ok\":false,\"error\":");
        sb_append_json_str(&sb, ct2vk_status_str(rc));
        sb_append(&sb, "}");
    } else {
        char metrics[256];
        sb_append(&sb, "{\"ok\":true,\"text\":");
        sb_append_json_str(&sb, res.text ? res.text : "");
        snprintf(metrics, sizeof(metrics),
                 ",\"tokens\":%u,\"chunks\":%u,\"audio_sec\":%.3f,"
                 "\"encode_ms\":%.2f,\"decode_ms\":%.2f,\"total_ms\":%.2f}",
                 res.token_count, res.chunk_count, res.audio_sec,
                 res.encode_ms, res.decode_ms, res.total_ms);
        sb_append(&sb, metrics);
        ct2vk_result_free(&res);
    }

    if (sb.data) {
        send_uds_json(c, sb.data, sb.len);
        sb_free(&sb);
    }
}

int ct2vk_run_server(const ct2vk_server_opts_t* opts) {
    if (!opts || !opts->model_path) return 2;
    if (pal_net_init() != 0) {
        fprintf(stderr, "[ct2vk] Network subsystem init failed.\n");
        return 1;
    }

    g_should_stop = 0;
    pal_install_stop_handler(&g_should_stop);

    server_state_t st;
    memset(&st, 0, sizeof(st));
    st.opts = *opts;

    /* Capture selected device name for /health reporting */
    ct2vk_device_info_t devs[16];
    uint32_t dcnt = 0u;
    if (ct2vk_list_devices(devs, 16, &dcnt) == CT2VK_OK && dcnt > 0u) {
        uint32_t idx = (opts->device_index >= 0 && (uint32_t)opts->device_index < dcnt)
                           ? (uint32_t)opts->device_index : 0u;
        snprintf(st.device_name, sizeof(st.device_name), "%s", devs[idx].device_name);
    }

    /* Warm-load model at startup so first request is instant (fails fast on bad model path) */
    ct2vk_status_t rc = ensure_engine_loaded(&st);
    if (rc != CT2VK_OK) {
        fprintf(stderr, "[ct2vk] Failed to load model %s: %s (%d)\n",
                opts->model_path, ct2vk_status_str(rc), (int)rc);
        pal_net_cleanup();
        return 1;
    }

    pal_socket_t tcp_sock = PAL_INVALID_SOCKET;
    pal_socket_t uds_sock = PAL_INVALID_SOCKET;

    const char* host = (opts->host && opts->host[0] != '\0') ? opts->host : "127.0.0.1";
    if (opts->port > 0u) {
        tcp_sock = pal_tcp_listen(host, opts->port);
        if (tcp_sock == PAL_INVALID_SOCKET) {
            fprintf(stderr, "[ct2vk] Failed to bind HTTP listener on %s:%u\n", host, (unsigned)opts->port);
            unload_engine(&st);
            pal_net_cleanup();
            return 1;
        }
        fprintf(stderr, "[ct2vk] OpenAI HTTP listening on http://%s:%u/v1/audio/transcriptions\n",
                host, (unsigned)opts->port);
    }

    if (opts->uds_path && opts->uds_path[0] != '\0') {
        uds_sock = pal_uds_listen(opts->uds_path);
        if (uds_sock == PAL_INVALID_SOCKET) {
            fprintf(stderr, "[ct2vk] Failed to bind UDS listener on %s\n", opts->uds_path);
            pal_socket_close(tcp_sock);
            unload_engine(&st);
            pal_net_cleanup();
            return 1;
        }
        fprintf(stderr, "[ct2vk] Low-latency UDS listening on %s\n", opts->uds_path);
    }

    if (tcp_sock == PAL_INVALID_SOCKET && uds_sock == PAL_INVALID_SOCKET) {
        fprintf(stderr, "[ct2vk] Neither HTTP port nor UDS path configured.\n");
        unload_engine(&st);
        pal_net_cleanup();
        return 2;
    }
    fflush(stderr);

    /* Single-GPU serialized event loop: predictable latency, bounded RAM, zero VRAM contention */
    while (!g_should_stop) {
        int ready = pal_poll_two(tcp_sock, uds_sock, 500);
        if (ready < 0) break;

        if (ready & 1) {
            pal_socket_t c = pal_socket_accept(tcp_sock);
            if (c != PAL_INVALID_SOCKET) {
                handle_http_client(&st, c);
                pal_socket_close(c);
            }
        }
        if (ready & 2) {
            pal_socket_t c = pal_socket_accept(uds_sock);
            if (c != PAL_INVALID_SOCKET) {
                handle_uds_client(&st, c);
                pal_socket_close(c);
            }
        }

        if (opts->idle_unload_sec > 0u && st.model != NULL) {
            double idle_s = (pal_time_now_ms() - st.last_active_ms) * 1e-3;
            if (idle_s >= (double)opts->idle_unload_sec) {
                unload_engine(&st);
            }
        }
    }

    fprintf(stderr, "[ct2vk] Shutting down cleanly.\n");
    fflush(stderr);
    pal_socket_close(tcp_sock);
    pal_socket_close(uds_sock);
    if (opts->uds_path && opts->uds_path[0] != '\0') pal_uds_unlink(opts->uds_path);
    unload_engine(&st);
    pal_net_cleanup();
    return 0;
}
