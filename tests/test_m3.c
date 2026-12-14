/* Standalone public-ABI test: links ONLY against include/ct2vk.h + libct2vk_core.a */
#include "ct2vk.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint8_t* read_file_bytes(const char* path, size_t* out_len) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    rewind(f);
    uint8_t* buf = (uint8_t*)malloc((size_t)sz + 1u);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) { free(buf); return NULL; }
    buf[sz] = 0;
    *out_len = (size_t)sz;
    return buf;
}

static void print_json_escaped(const char* s) {
    putchar('"');
    for (; *s; ++s) {
        unsigned char c = (unsigned char)*s;
        if (c == '"') fputs("\\\"", stdout);
        else if (c == '\\') fputs("\\\\", stdout);
        else if (c == '\n') fputs("\\n", stdout);
        else if (c == '\r') fputs("\\r", stdout);
        else if (c == '\t') fputs("\\t", stdout);
        else putchar((int)c);
    }
    putchar('"');
}

/*
 * Batch mode (loads model ONCE, runs N wavs for clean zero-PyTorch E2E testing):
 *   test_m3 <model.ct2vk> <lang:style:wav_path> [...]
 * Emits one JSON line per clip to stdout.
 */
int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: test_m3 <model.ct2vk> <lang:style:wav_path> [...]\n");
        return 2;
    }

    ct2vk_model_opts_t mopts = {
        .device_index = -1,
        .max_audio_sec = 0u,
        .flags = 0u
    };

    ct2vk_model_t* model = NULL;
    ct2vk_status_t st = ct2vk_model_load(argv[1], &mopts, &model);
    if (st != CT2VK_OK) {
        fprintf(stderr, "ct2vk_model_load failed: %s (%d)\n", ct2vk_status_str(st), (int)st);
        return 1;
    }

    ct2vk_session_t* session = NULL;
    st = ct2vk_session_create(model, &session);
    if (st != CT2VK_OK) {
        fprintf(stderr, "ct2vk_session_create failed: %s (%d)\n", ct2vk_status_str(st), (int)st);
        ct2vk_model_free(model);
        return 1;
    }

    int failures = 0;
    for (int i = 2; i < argc; ++i) {
        char spec[1024];
        snprintf(spec, sizeof(spec), "%s", argv[i]);
        char* c1 = strchr(spec, ':');
        char* c2 = c1 ? strchr(c1 + 1, ':') : NULL;
        if (!c1 || !c2) {
            fprintf(stderr, "Bad clip spec: %s\n", argv[i]);
            failures++;
            continue;
        }
        *c1 = '\0';
        *c2 = '\0';
        const char* lang = spec;
        const char* style_str = c1 + 1;
        const char* wav_path = c2 + 1;

        size_t wav_len = 0;
        uint8_t* wav = read_file_bytes(wav_path, &wav_len);
        if (!wav) {
            fprintf(stderr, "Failed to read WAV: %s\n", wav_path);
            failures++;
            continue;
        }

        ct2vk_transcribe_opts_t topts = {
            .language = lang,
            .style = (strcmp(style_str, "clean") == 0) ? CT2VK_STYLE_CLEAN : CT2VK_STYLE_VERBATIM,
            .max_tokens = 512u
        };

        ct2vk_result_t res;
        st = ct2vk_transcribe_wav(session, wav, wav_len, &topts, &res);
        free(wav);
        if (st != CT2VK_OK) {
            fprintf(stderr, "ct2vk_transcribe_wav(%s) failed: %s (%d)\n", wav_path, ct2vk_status_str(st), (int)st);
            failures++;
            continue;
        }

        printf("{\"wav\":");
        print_json_escaped(wav_path);
        printf(",\"lang\":");
        print_json_escaped(lang);
        printf(",\"text\":");
        print_json_escaped(res.text ? res.text : "");
        printf(",\"tokens\":%u,\"chunks\":%u,\"audio_sec\":%.3f,\"encode_ms\":%.2f,\"decode_ms\":%.2f,\"total_ms\":%.2f}\n",
               res.token_count, res.chunk_count, res.audio_sec, res.encode_ms, res.decode_ms, res.total_ms);
        fflush(stdout);
        ct2vk_result_free(&res);
    }

    ct2vk_session_free(session);
    ct2vk_model_free(model);
    return (failures == 0) ? 0 : 1;
}
