#include "ct2vk.h"
#include "pal/pal.h"
#include "server.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint8_t* read_file_all(const char* path, size_t* out_len) {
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
        else if (c < 0x20u) printf("\\u%04x", (unsigned)c);
        else putchar((int)c);
    }
    putchar('"');
}

static void print_usage(void) {
    fprintf(stderr,
            "cohere-transcribe-vk (ct2vk %d.%d.%d) — Vulkan 1.3 Local Speech-to-Text Engine\n\n"
            "Usage:\n"
            "  ct2vk info\n"
            "  ct2vk transcribe -m <model.ct2vk> [-l auto|zh|en|...] [--clean|--verbatim] [--device N] [--verify] [--json] <input.wav>\n"
            "  ct2vk serve      -m <model.ct2vk> [--host 127.0.0.1] [--port 8178] [--uds PATH] [--device N] [--idle-unload-sec 0] [--verify]\n"
            "  ct2vk bench      -m <model.ct2vk> [--wav input.wav | -d 10.0] [-l en] [--device N]\n",
            CT2VK_VERSION_MAJOR, CT2VK_VERSION_MINOR, CT2VK_VERSION_PATCH);
}

static int cmd_info(void) {
    ct2vk_device_info_t devs[16];
    uint32_t count = 0u;
    ct2vk_status_t st = ct2vk_list_devices(devs, 16, &count);
    if (st != CT2VK_OK) {
        fprintf(stderr, "ct2vk_list_devices failed: %s (%d)\n", ct2vk_status_str(st), (int)st);
        return 1;
    }
    printf("ct2vk %d.%d.%d — Detected %u Vulkan physical device(s):\n",
           CT2VK_VERSION_MAJOR, CT2VK_VERSION_MINOR, CT2VK_VERSION_PATCH, count);
    for (uint32_t i = 0u; i < count && i < 16u; ++i) {
        const ct2vk_device_info_t* d = &devs[i];
        uint32_t maj = (d->api_version >> 22) & 0x7Fu;
        uint32_t min = (d->api_version >> 12) & 0x3FFu;
        uint32_t pat = d->api_version & 0xFFFu;
        printf("  [%u] %s\n"
               "      API %u.%u.%u | vendor=0x%04x device=0x%04x | memory=%.2f GiB (budget %.2f GiB) | %s\n"
               "      Vulkan 1.3 Core: DP4A=%s FP16=%s | Optional: CoopMat=%s BF16=%s\n",
               d->index, d->device_name,
               maj, min, pat, d->vendor_id, d->device_id,
               (double)d->device_local_bytes / (1024.0 * 1024.0 * 1024.0),
               (double)d->budget_bytes / (1024.0 * 1024.0 * 1024.0),
               d->is_uma ? "UMA (zero-copy)" : "Discrete (staging)",
               d->has_dp4a ? "YES" : "NO", d->has_fp16 ? "YES" : "NO",
               d->has_coopmat ? "YES" : "NO", d->has_bf16 ? "YES" : "NO");
    }
    return (count > 0u) ? 0 : 1;
}

static int cmd_transcribe(int argc, char** argv) {
    const char* model_path = NULL;
    const char* wav_path = NULL;
    const char* lang = "auto";
    ct2vk_style_t style = CT2VK_STYLE_VERBATIM;
    int32_t device_idx = -1;
    int verify_sha = 0;
    int as_json = 0;

    for (int i = 2; i < argc; ++i) {
        if ((strcmp(argv[i], "-m") == 0 || strcmp(argv[i], "--model") == 0) && i + 1 < argc) {
            model_path = argv[++i];
        } else if ((strcmp(argv[i], "-l") == 0 || strcmp(argv[i], "--language") == 0) && i + 1 < argc) {
            lang = argv[++i];
        } else if (strcmp(argv[i], "--clean") == 0) {
            style = CT2VK_STYLE_CLEAN;
        } else if (strcmp(argv[i], "--verbatim") == 0) {
            style = CT2VK_STYLE_VERBATIM;
        } else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            device_idx = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--verify") == 0) {
            verify_sha = 1;
        } else if (strcmp(argv[i], "--json") == 0) {
            as_json = 1;
        } else if (argv[i][0] != '-') {
            wav_path = argv[i];
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            return 2;
        }
    }

    if (!model_path || !wav_path) {
        fprintf(stderr, "Error: -m <model.ct2vk> and <input.wav> are required.\n");
        return 2;
    }

    size_t wav_len = 0u;
    uint8_t* wav_bytes = read_file_all(wav_path, &wav_len);
    if (!wav_bytes) {
        fprintf(stderr, "Error: failed to read %s\n", wav_path);
        return 1;
    }

    ct2vk_model_opts_t mopts = {
        .device_index = device_idx,
        .max_audio_sec = 0u,
        .flags = verify_sha ? CT2VK_INIT_VERIFY_SHA256 : 0u
    };
    ct2vk_model_t* model = NULL;
    ct2vk_status_t st = ct2vk_model_load(model_path, &mopts, &model);
    if (st != CT2VK_OK) {
        fprintf(stderr, "Error: ct2vk_model_load failed: %s (%d)\n", ct2vk_status_str(st), (int)st);
        free(wav_bytes);
        return 1;
    }

    ct2vk_session_t* session = NULL;
    st = ct2vk_session_create(model, &session);
    if (st != CT2VK_OK) {
        fprintf(stderr, "Error: ct2vk_session_create failed: %s (%d)\n", ct2vk_status_str(st), (int)st);
        ct2vk_model_free(model);
        free(wav_bytes);
        return 1;
    }

    ct2vk_transcribe_opts_t topts = {
        .language = lang,
        .style = style,
        .max_tokens = 512u
    };
    ct2vk_result_t res;
    st = ct2vk_transcribe_wav(session, wav_bytes, wav_len, &topts, &res);
    free(wav_bytes);

    if (st != CT2VK_OK) {
        fprintf(stderr, "Error: transcription failed: %s (%d)\n", ct2vk_status_str(st), (int)st);
        ct2vk_session_free(session);
        ct2vk_model_free(model);
        return 1;
    }

    if (as_json) {
        double rtf = (res.total_ms > 0.0) ? ((res.audio_sec * 1000.0) / res.total_ms) : 0.0;
        fputs("{\"text\":", stdout);
        print_json_escaped(res.text ? res.text : "");
        printf(",\"tokens\":%u,\"chunks\":%u,\"audio_sec\":%.3f,"
               "\"encode_ms\":%.2f,\"decode_ms\":%.2f,\"total_ms\":%.2f,\"rtf\":%.2f}\n",
               res.token_count, res.chunk_count, res.audio_sec,
               res.encode_ms, res.decode_ms, res.total_ms, rtf);
    } else {
        printf("%s\n", res.text ? res.text : "");
    }

    ct2vk_result_free(&res);
    ct2vk_session_free(session);
    ct2vk_model_free(model);
    return 0;
}

static int cmd_serve(int argc, char** argv) {
    ct2vk_server_opts_t sopts = {
        .model_path = NULL,
        .host = "127.0.0.1",
        .port = 8178u,
        .uds_path = NULL,
        .device_index = -1,
        .idle_unload_sec = 0u,
        .verify_sha256 = 0
    };

    for (int i = 2; i < argc; ++i) {
        if ((strcmp(argv[i], "-m") == 0 || strcmp(argv[i], "--model") == 0) && i + 1 < argc) {
            sopts.model_path = argv[++i];
        } else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) {
            sopts.host = argv[++i];
        } else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            sopts.port = (uint16_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--uds") == 0 && i + 1 < argc) {
            sopts.uds_path = argv[++i];
        } else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            sopts.device_index = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--idle-unload-sec") == 0 && i + 1 < argc) {
            sopts.idle_unload_sec = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--verify") == 0) {
            sopts.verify_sha256 = 1;
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            return 2;
        }
    }

    if (!sopts.model_path) {
        fprintf(stderr, "Error: -m <model.ct2vk> is required.\n");
        return 2;
    }
    return ct2vk_run_server(&sopts);
}

static int cmd_bench(int argc, char** argv) {
    const char* model_path = NULL;
    const char* wav_path = NULL;
    const char* lang = "en";
    double dur_sec = 10.0;
    int32_t device_idx = -1;

    for (int i = 2; i < argc; ++i) {
        if ((strcmp(argv[i], "-m") == 0 || strcmp(argv[i], "--model") == 0) && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--wav") == 0 && i + 1 < argc) {
            wav_path = argv[++i];
        } else if ((strcmp(argv[i], "-d") == 0 || strcmp(argv[i], "--duration") == 0) && i + 1 < argc) {
            dur_sec = atof(argv[++i]);
        } else if ((strcmp(argv[i], "-l") == 0 || strcmp(argv[i], "--language") == 0) && i + 1 < argc) {
            lang = argv[++i];
        } else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            device_idx = atoi(argv[++i]);
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            return 2;
        }
    }

    if (!model_path) {
        fprintf(stderr, "Error: -m <model.ct2vk> is required.\n");
        return 2;
    }

    double t0 = pal_time_now_ms();
    ct2vk_model_opts_t mopts = { .device_index = device_idx, .max_audio_sec = 0u, .flags = 0u };
    ct2vk_model_t* model = NULL;
    ct2vk_status_t st = ct2vk_model_load(model_path, &mopts, &model);
    if (st != CT2VK_OK) {
        fprintf(stderr, "Load failed: %s\n", ct2vk_status_str(st));
        return 1;
    }
    ct2vk_session_t* session = NULL;
    st = ct2vk_session_create(model, &session);
    if (st != CT2VK_OK) {
        ct2vk_model_free(model);
        return 1;
    }
    printf("Model + session ready in %.1f ms\n", pal_time_now_ms() - t0);

    ct2vk_transcribe_opts_t topts = { .language = lang, .style = CT2VK_STYLE_VERBATIM, .max_tokens = 256u };

    uint8_t* wav = NULL;
    size_t wav_len = 0u;
    float* synth = NULL;
    size_t synth_n = 0u;
    if (wav_path) {
        wav = read_file_all(wav_path, &wav_len);
        if (!wav) { fprintf(stderr, "Failed to read %s\n", wav_path); ct2vk_session_free(session); ct2vk_model_free(model); return 1; }
    } else {
        if (dur_sec < 0.5) dur_sec = 0.5;
        synth_n = (size_t)(dur_sec * 16000.0);
        synth = (float*)malloc(synth_n * sizeof(float));
        for (size_t i = 0u; i < synth_n; ++i) synth[i] = 0.02f * sinf((float)i * 0.05f);
    }

    for (int rep = 0; rep < 4; ++rep) {
        ct2vk_result_t res;
        st = wav ? ct2vk_transcribe_wav(session, wav, wav_len, &topts, &res)
                 : ct2vk_transcribe_f32(session, synth, synth_n, &topts, &res);
        if (st != CT2VK_OK) {
            fprintf(stderr, "Run %d failed: %s\n", rep, ct2vk_status_str(st));
            break;
        }
        double rtf = (res.total_ms > 0.0) ? ((res.audio_sec * 1000.0) / res.total_ms) : 0.0;
        double tps = (res.decode_ms > 0.0) ? ((res.token_count * 1000.0) / res.decode_ms) : 0.0;
        printf("  [%s] dur=%.2fs | enc=%6.1fms | dec=%6.1fms (%u tok, %.1f tok/s) | total=%6.1fms | RTF=%.1fx\n",
               (rep == 0) ? "warmup" : " timed", res.audio_sec, res.encode_ms, res.decode_ms,
               res.token_count, tps, res.total_ms, rtf);
        ct2vk_result_free(&res);
    }

    free(wav);
    free(synth);
    ct2vk_session_free(session);
    ct2vk_model_free(model);
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2 || strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0) {
        print_usage();
        return (argc < 2) ? 2 : 0;
    }
    if (strcmp(argv[1], "info") == 0)       return cmd_info();
    if (strcmp(argv[1], "transcribe") == 0) return cmd_transcribe(argc, argv);
    if (strcmp(argv[1], "serve") == 0)      return cmd_serve(argc, argv);
    if (strcmp(argv[1], "bench") == 0)      return cmd_bench(argc, argv);

    fprintf(stderr, "Unknown subcommand: %s\n", argv[1]);
    print_usage();
    return 2;
}
