#include "ct2vk.h"
#include "audio/mel.h"
#include "audio/wav.h"
#include "format/ct2vk_file.h"
#include "model/model_internal.h"
#include "pal/pal.h"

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

static int cmd_info(void) {
    ct2vk_device_info_t devs[16];
    uint32_t count = 0;
    ct2vk_status_t st = ct2vk_vk_list_devices(devs, 16, &count);
    if (st != CT2VK_OK) {
        fprintf(stderr, "ct2vk_vk_list_devices failed: %d\n", (int)st);
        return 1;
    }
    printf("Detected %u Vulkan physical device(s):\n", count);
    for (uint32_t i = 0; i < count && i < 16u; ++i) {
        const ct2vk_device_info_t* d = &devs[i];
        printf("  [%u] %s | API %u.%u.%u | vendor=0x%04x | UMA=%u | DP4A=%u FP16=%u CoopMat=%u BF16=%u | mem=%.2f GiB (budget %.2f GiB)\n",
               d->index, d->device_name,
               VK_API_VERSION_MAJOR(d->api_version),
               VK_API_VERSION_MINOR(d->api_version),
               VK_API_VERSION_PATCH(d->api_version),
               d->vendor_id, d->is_uma, d->has_dp4a, d->has_fp16, d->has_coopmat, d->has_bf16,
               (double)d->device_local_bytes / (1024.0 * 1024.0 * 1024.0),
               (double)d->budget_bytes / (1024.0 * 1024.0 * 1024.0));
    }
    return (count > 0) ? 0 : 1;
}

static ct2vk_status_t open_enc_model_and_session(const char* model_path,
                                                 ct2vk_model_t** out_m,
                                                 ct2vk_session_t** out_s) {
    ct2vk_model_t* m = (ct2vk_model_t*)calloc(1, sizeof(*m));
    if (!m) return CT2VK_ERR_OOM;

    ct2vk_status_t st = ct2vk_file_open(model_path, 0, &m->file);
    if (st != CT2VK_OK) { free(m); return st; }

    st = ct2vk_vk_ctx_init(-1, &m->vk);
    if (st != CT2VK_OK) { ct2vk_file_close(&m->file); free(m); return st; }

    st = ct2vk_vk_weight_pool_init(&m->vk, 256ull * 1024ull * 1024ull, &m->wpool);
    if (st != CT2VK_OK) { ct2vk_vk_ctx_destroy(&m->vk); ct2vk_file_close(&m->file); free(m); return st; }

    /* Temporary command pool for discrete-GPU staging upload */
    VkCommandPoolCreateInfo cpci = {0};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = m->vk.queue_family;
    VkCommandPool up_pool = VK_NULL_HANDLE;
    vkCreateCommandPool(m->vk.device, &cpci, NULL, &up_pool);

    double t0 = pal_time_now_ms();
    st = ct2vk_encoder_init_model(m, up_pool);
    ct2vk_vk_weight_pool_finish_load(&m->vk, &m->wpool);
    if (up_pool != VK_NULL_HANDLE) vkDestroyCommandPool(m->vk.device, up_pool, NULL);
    if (st != CT2VK_OK) {
        ct2vk_encoder_destroy_model(m);
        ct2vk_vk_weight_pool_destroy(&m->vk, &m->wpool);
        ct2vk_vk_ctx_destroy(&m->vk);
        ct2vk_file_close(&m->file);
        free(m);
        return st;
    }
    printf("Loaded Encoder weights onto %s (%u slabs, UMA=%u) in %.1f ms\n",
           m->vk.info.device_name, m->wpool.slab_count, m->vk.info.is_uma, pal_time_now_ms() - t0);

    ct2vk_session_t* s = (ct2vk_session_t*)calloc(1, sizeof(*s));
    if (!s) {
        ct2vk_encoder_destroy_model(m);
        ct2vk_vk_weight_pool_destroy(&m->vk, &m->wpool);
        ct2vk_vk_ctx_destroy(&m->vk);
        ct2vk_file_close(&m->file);
        free(m);
        return CT2VK_ERR_OOM;
    }
    s->model = m;
    st = ct2vk_encoder_init_session(s);
    if (st != CT2VK_OK) {
        free(s);
        ct2vk_encoder_destroy_model(m);
        ct2vk_vk_weight_pool_destroy(&m->vk, &m->wpool);
        ct2vk_vk_ctx_destroy(&m->vk);
        ct2vk_file_close(&m->file);
        free(m);
        return st;
    }

    *out_m = m;
    *out_s = s;
    return CT2VK_OK;
}

static void close_enc_model_and_session(ct2vk_model_t* m, ct2vk_session_t* s) {
    if (s) { ct2vk_encoder_destroy_session(s); free(s); }
    if (m) {
        ct2vk_encoder_destroy_model(m);
        ct2vk_vk_weight_pool_destroy(&m->vk, &m->wpool);
        ct2vk_vk_ctx_destroy(&m->vk);
        ct2vk_file_close(&m->file);
        free(m);
    }
}

/*
 * Run Encoder on an input Mel binary [total_frames, 128] (exact PyTorch input for pure Encoder isolation!)
 * and compare each requested stage against reference binaries:
 *   test_m2 --parity <model.ct2vk> <mel.f32> <total_frames> <valid_frames> <stage:ref_path:min_cos> ...
 */
static int cmd_parity(int argc, char** argv) {
    const char* model_path = argv[2];
    const char* mel_path = argv[3];
    uint32_t total_frames = (uint32_t)strtoul(argv[4], NULL, 10);
    uint32_t valid_frames = (uint32_t)strtoul(argv[5], NULL, 10);

    size_t mel_bytes = 0;
    uint8_t* mel_raw = read_file_all(mel_path, &mel_bytes);
    if (!mel_raw) { fprintf(stderr, "Failed to read %s\n", mel_path); return 1; }

    ct2vk_model_t* m = NULL;
    ct2vk_session_t* s = NULL;
    ct2vk_status_t st = open_enc_model_and_session(model_path, &m, &s);
    if (st != CT2VK_OK) {
        fprintf(stderr, "open_enc_model_and_session failed: %d\n", (int)st);
        free(mel_raw);
        return 1;
    }

    int failures = 0;
    for (int argi = 6; argi < argc; ++argi) {
        char spec[512];
        strncpy(spec, argv[argi], sizeof(spec) - 1u);
        spec[sizeof(spec) - 1u] = '\0';

        char* c1 = strchr(spec, ':');
        char* c2 = c1 ? strchr(c1 + 1, ':') : NULL;
        if (!c1 || !c2) { fprintf(stderr, "Bad stage spec: %s\n", argv[argi]); failures++; continue; }
        *c1 = '\0';
        *c2 = '\0';

        int stage = atoi(spec);
        const char* ref_path = c1 + 1;
        double min_cos = atof(c2 + 1);

        uint32_t enc_T = 0;
        double ms = 0.0;
        st = ct2vk_encoder_run(s, (const float*)mel_raw, total_frames, valid_frames, stage, &enc_T, &ms);
        if (st != CT2VK_OK) {
            fprintf(stderr, "ct2vk_encoder_run(stage=%d) failed: %d\n", stage, (int)st);
            failures++;
            continue;
        }

        uint32_t dim = (stage < 0) ? m->file.hdr.dec_d_model : m->file.hdr.enc_d_model;
        size_t n_elems = (size_t)enc_T * dim;
        float* got = (float*)malloc(n_elems * sizeof(float));
        if (!got) { failures++; continue; }

        st = ct2vk_encoder_read_output(s, stage, enc_T, got);
        if (st != CT2VK_OK) {
            fprintf(stderr, "read_output(stage=%d) failed: %d\n", stage, (int)st);
            free(got); failures++; continue;
        }

        size_t ref_bytes = 0;
        uint8_t* ref_raw = read_file_all(ref_path, &ref_bytes);
        if (!ref_raw || ref_bytes != n_elems * sizeof(float)) {
            fprintf(stderr, "Ref size mismatch for stage %d: got %zu bytes, ref %zu bytes (T=%u, D=%u)\n",
                    stage, n_elems * sizeof(float), ref_bytes, enc_T, dim);
            free(ref_raw); free(got); failures++; continue;
        }

        const float* ref = (const float*)ref_raw;
        double dot = 0.0, n1 = 0.0, n2 = 0.0, max_e = 0.0, sum_e = 0.0;
        for (size_t i = 0; i < n_elems; ++i) {
            double a = (double)got[i], b = (double)ref[i];
            double e = fabs(a - b);
            dot += a * b;
            n1 += a * a;
            n2 += b * b;
            sum_e += e;
            if (e > max_e) max_e = e;
        }
        double cos_sim = dot / (sqrt(n1 * n2) + 1e-18);
        double mae = sum_e / (double)n_elems;
        double rel_l2 = sqrt(n1 + n2 - 2.0 * dot > 0.0 ? (n1 + n2 - 2.0 * dot) : 0.0) / (sqrt(n2) + 1e-18);
        int ok = (cos_sim >= min_cos);
        if (!ok) failures++;

        printf("  Stage %3d [%3ux%4u] | %6.1f ms | cos=%.6f (min %.4f) | relL2=%.5f | mae=%.5f | max=%.4f %s\n",
               stage, enc_T, dim, ms, cos_sim, min_cos, rel_l2, mae, max_e, ok ? "[PASS]" : "[FAIL]");

        free(ref_raw);
        free(got);
    }

    close_enc_model_and_session(m, s);
    free(mel_raw);
    return (failures == 0) ? 0 : 1;
}

static int cmd_bench(const char* model_path) {
    ct2vk_model_t* m = NULL;
    ct2vk_session_t* s = NULL;
    ct2vk_status_t st = open_enc_model_and_session(model_path, &m, &s);
    if (st != CT2VK_OK) { fprintf(stderr, "Load failed: %d\n", (int)st); return 1; }

    uint32_t durs[5] = {2u, 5u, 10u, 20u, 35u};
    float* mel = (float*)calloc(3504u * 128u, sizeof(float));
    for (size_t i = 0; i < 3504u * 128u; ++i) mel[i] = 0.05f * sinf((float)i * 0.01f);

    printf("\n=== Full End-to-End 48-Layer Vulkan Encoder Timing (pre_encode + 48L Conformer + final_norm + bridge) ===\n");
    for (int i = 0; i < 5; ++i) {
        uint32_t valid = durs[i] * 100u;
        uint32_t total = valid + 1u;
        uint32_t enc_T = 0;
        double ms = 0.0;
        /* 1 warmup + 3 timed runs */
        st = ct2vk_encoder_run(s, mel, total, valid, -1, &enc_T, &ms);
        if (st != CT2VK_OK) { fprintf(stderr, "Run failed: %d\n", (int)st); free(mel); close_enc_model_and_session(m, s); return 1; }
        double best = 1e9, sum = 0.0;
        for (int r = 0; r < 3; ++r) {
            st = ct2vk_encoder_run(s, mel, total, valid, -1, &enc_T, &ms);
            if (st != CT2VK_OK) break;
            if (ms < best) best = ms;
            sum += ms;
        }
        printf("  Audio %2us (mel=%4u -> enc_T=%3u) | best=%6.1f ms | avg=%6.1f ms | RTF=%.1fx real-time\n",
               durs[i], valid, enc_T, best, sum / 3.0, ((double)durs[i] * 1000.0) / best);
    }

    free(mel);
    close_enc_model_and_session(m, s);
    return 0;
}

static int cmd_dump(const char* model_path, const char* mel_path,
                    uint32_t total_frames, uint32_t valid_frames,
                    int stage, const char* out_path) {
    size_t mel_bytes = 0;
    uint8_t* mel_raw = read_file_all(mel_path, &mel_bytes);
    if (!mel_raw) return 1;

    ct2vk_model_t* m = NULL;
    ct2vk_session_t* s = NULL;
    ct2vk_status_t st = open_enc_model_and_session(model_path, &m, &s);
    if (st != CT2VK_OK) { free(mel_raw); return 1; }

    uint32_t enc_T = 0;
    double ms = 0.0;
    st = ct2vk_encoder_run(s, (const float*)mel_raw, total_frames, valid_frames, stage, &enc_T, &ms);
    free(mel_raw);
    if (st != CT2VK_OK) { close_enc_model_and_session(m, s); return 1; }

    uint32_t dim = (stage < 0) ? m->file.hdr.dec_d_model : m->file.hdr.enc_d_model;
    size_t n_elems = (size_t)enc_T * dim;
    float* host = (float*)malloc(n_elems * sizeof(float));
    if (!host) { close_enc_model_and_session(m, s); return 1; }

    st = ct2vk_encoder_read_output(s, stage, enc_T, host);
    close_enc_model_and_session(m, s);
    if (st != CT2VK_OK) { free(host); return 1; }

    FILE* f = fopen(out_path, "wb");
    if (!f) { free(host); return 1; }
    size_t written = fwrite(host, sizeof(float), n_elems, f);
    fclose(f);
    free(host);
    if (written != n_elems) return 1;
    printf("  Dumped stage %d [%ux%u] to %s (%.1f ms)\n", stage, enc_T, dim, out_path, ms);
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 2 && strcmp(argv[1], "--info") == 0) {
        return cmd_info();
    }
    if (argc >= 7 && strcmp(argv[1], "--parity") == 0) {
        return cmd_parity(argc, argv);
    }
    if (argc == 8 && strcmp(argv[1], "--dump") == 0) {
        return cmd_dump(argv[2], argv[3],
                        (uint32_t)strtoul(argv[4], NULL, 10),
                        (uint32_t)strtoul(argv[5], NULL, 10),
                        atoi(argv[6]), argv[7]);
    }
    if (argc == 3 && strcmp(argv[1], "--bench") == 0) {
        return cmd_bench(argv[2]);
    }
    fprintf(stderr, "Usage: test_m2 --info | --parity ... | --dump ... | --bench <model>\n");
    return 2;
}
