#include "ct2vk.h"
#include "audio/chunker.h"
#include "audio/mel.h"
#include "audio/wav.h"
#include "format/ct2vk_file.h"
#include "pal/pal.h"
#include "tokenizer/spm.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint8_t* read_entire_file(const char* path, size_t* out_len) {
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

static size_t parse_u32_csv(const char* csv, uint32_t* out, size_t max_n) {
    size_t n = 0;
    const char* p = csv;
    while (*p && n < max_n) {
        char* end = NULL;
        unsigned long v = strtoul(p, &end, 10);
        if (end == p) break;
        out[n++] = (uint32_t)v;
        p = (*end == ',') ? (end + 1) : end;
    }
    return n;
}

static int test_swar_unpack_contract(void) {
    /* Verify 3-instruction SWAR unpack across all valid signed int4 values [-7..+7] and -8..+7 */
    for (int base = -8; base <= 0; ++base) {
        int8_t q[8];
        for (int i = 0; i < 8; ++i) q[i] = (int8_t)(base + i);
        uint32_t word = 0u;
        for (int b = 0; b < 4; ++b) {
            uint32_t ul = (uint32_t)(q[b] + 8) & 0xFu;
            uint32_t uh = (uint32_t)(q[b + 4] + 8) & 0xFu;
            word |= (ul | (uh << 4u)) << (uint32_t)(b * 8);
        }
        uint32_t lo4 = ((word & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
        uint32_t hi4 = (((word >> 4u) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
        for (int b = 0; b < 4; ++b) {
            int8_t got_l = (int8_t)((lo4 >> (uint32_t)(b * 8)) & 0xFFu);
            int8_t got_h = (int8_t)((hi4 >> (uint32_t)(b * 8)) & 0xFFu);
            if (got_l != q[b] || got_h != q[b + 4]) {
                fprintf(stderr, "SWAR mismatch at base=%d b=%d: got (%d,%d) want (%d,%d)\n",
                        base, b, (int)got_l, (int)got_h, (int)q[b], (int)q[b + 4]);
                return 1;
            }
        }
    }
    return 0;
}

static int cmd_check_model(const char* model_path) {
    if (test_swar_unpack_contract() != 0) return 1;

    double t0 = pal_time_now_ms();
    ct2vk_file_t f;
    ct2vk_status_t st = ct2vk_file_open(model_path, 1 /* verify_sha256 */, &f);
    double dt = pal_time_now_ms() - t0;
    if (st != CT2VK_OK) {
        fprintf(stderr, "ct2vk_file_open(%s, sha256=1) failed: %d\n", model_path, (int)st);
        return 1;
    }

    printf("[PASS] Opened %s (%.3f GB, %u tensors, %u vocab, %u prompts, SHA-256 verified in %.1f ms)\n",
           model_path, (double)f.hdr.file_size / 1e9, f.tensor_count, f.vocab_count, f.prompt_count, dt);

    if (f.hdr.enc_n_layers != 48u || f.hdr.enc_d_model != 1280u ||
        f.hdr.dec_n_layers != 8u || f.hdr.dec_d_model != 1024u ||
        f.hdr.vocab_size != 16384u || f.hdr.sample_rate != 16000u) {
        fprintf(stderr, "Unexpected header hyperparams!\n");
        ct2vk_file_close(&f);
        return 1;
    }

    const char* required_tensors[] = {
        "mel.fb", "mel.window",
        "enc.pre.conv0.w", "enc.pre.out.w",
        "enc.0.ff1.gate.w", "enc.0.attn.q.w", "enc.0.conv.dw.w",
        "enc.47.ff2.down.w", "enc.final_norm.w", "enc.bridge.w",
        "dec.embed.w", "dec.0.sa.q.w", "dec.0.ca.k.w", "dec.7.ffn.down.w",
        "dec.final_norm.w", "dec.lm_head.w"
    };
    for (size_t i = 0; i < sizeof(required_tensors) / sizeof(required_tensors[0]); ++i) {
        ct2vk_tensor_view_t v;
        if (!ct2vk_file_find_tensor(&f, required_tensors[i], &v)) {
            fprintf(stderr, "Missing required tensor: %s\n", required_tensors[i]);
            ct2vk_file_close(&f);
            return 1;
        }
        if (((uintptr_t)v.data % CT2VK_DATA_ALIGNMENT) != 0) {
            fprintf(stderr, "Unaligned tensor data: %s\n", required_tensors[i]);
            ct2vk_file_close(&f);
            return 1;
        }
    }

    /* Verify Q4/Q8 expected dtypes for q4_g32 profile */
    if (f.hdr.quant_profile == CT2VK_PROFILE_Q4_G32_LMW8) {
        ct2vk_tensor_view_t enc_w, dec_sa, dec_cak, lm;
        ct2vk_file_find_tensor(&f, "enc.0.ff1.gate.w", &enc_w);
        ct2vk_file_find_tensor(&f, "dec.0.sa.q.w", &dec_sa);
        ct2vk_file_find_tensor(&f, "dec.0.ca.k.w", &dec_cak);
        ct2vk_file_find_tensor(&f, "dec.lm_head.w", &lm);
        if (enc_w.entry->dtype != CT2VK_DTYPE_Q4_G32_N8 ||
            dec_sa.entry->dtype != CT2VK_DTYPE_Q4_G32_K8 ||
            dec_cak.entry->dtype != CT2VK_DTYPE_Q4_G32_N8 ||
            lm.entry->dtype != CT2VK_DTYPE_Q8_CH_K4 ||
            !enc_w.scales || !dec_sa.scales || !dec_cak.scales || !lm.scales) {
            fprintf(stderr, "Dtype mismatch in Q4_G32_LMW8 profile!\n");
            ct2vk_file_close(&f);
            return 1;
        }
    }

    printf("[PASS] Model manifest, 256B alignment, dtypes, and SWAR contract verified.\n");
    ct2vk_file_close(&f);
    return 0;
}

static int cmd_check_mel(const char* model_path, const char* wav_path,
                         const char* ref_f32_path, uint32_t expected_valid) {
    ct2vk_file_t f;
    if (ct2vk_file_open(model_path, 0, &f) != CT2VK_OK) return 1;

    ct2vk_tensor_view_t fb_v, win_v;
    if (!ct2vk_file_find_tensor(&f, "mel.fb", &fb_v) ||
        !ct2vk_file_find_tensor(&f, "mel.window", &win_v)) {
        ct2vk_file_close(&f);
        return 1;
    }

    size_t wav_len = 0;
    uint8_t* wav_buf = read_entire_file(wav_path, &wav_len);
    if (!wav_buf) { fprintf(stderr, "Failed to read %s\n", wav_path); ct2vk_file_close(&f); return 1; }

    float* pcm = NULL;
    size_t n_samples = 0;
    ct2vk_status_t st = ct2vk_wav_decode_16k_mono(wav_buf, wav_len, &pcm, &n_samples);
    free(wav_buf);
    if (st != CT2VK_OK) { fprintf(stderr, "WAV decode failed: %d\n", (int)st); ct2vk_file_close(&f); return 1; }

    ct2vk_mel_cfg_t mcfg = {
        .n_fft = f.hdr.n_fft,
        .win_length = f.hdr.win_length,
        .hop_length = f.hdr.hop_length,
        .n_mels = f.hdr.enc_n_mels,
        .preemphasis = f.hdr.preemphasis,
        .log_zero_guard = f.hdr.log_zero_guard,
        .window = (const float*)win_v.data,
        .mel_fb = (const float*)fb_v.data
    };

    double t0 = pal_time_now_ms();
    float* mel = NULL;
    uint32_t total_frames = 0, valid_frames = 0;
    st = ct2vk_mel_compute(pcm, n_samples, &mcfg, &mel, &total_frames, &valid_frames);
    double dt = pal_time_now_ms() - t0;
    free(pcm);
    if (st != CT2VK_OK) { fprintf(stderr, "Mel compute failed: %d\n", (int)st); ct2vk_file_close(&f); return 1; }

    size_t ref_bytes = 0;
    uint8_t* ref_raw = read_entire_file(ref_f32_path, &ref_bytes);
    if (!ref_raw) { fprintf(stderr, "Failed to read %s\n", ref_f32_path); free(mel); ct2vk_file_close(&f); return 1; }

    size_t expected_elems = (size_t)total_frames * f.hdr.enc_n_mels;
    if (valid_frames != expected_valid || ref_bytes != expected_elems * sizeof(float)) {
        fprintf(stderr, "Mel shape mismatch: got total=%u valid=%u (bytes=%zu) vs expected valid=%u ref_bytes=%zu\n",
                total_frames, valid_frames, expected_elems * sizeof(float), expected_valid, ref_bytes);
        free(ref_raw); free(mel); ct2vk_file_close(&f);
        return 1;
    }

    const float* ref = (const float*)ref_raw;
    double max_err = 0.0, sum_err = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (size_t i = 0; i < expected_elems; ++i) {
        double a = (double)mel[i];
        double b = (double)ref[i];
        double e = fabs(a - b);
        sum_err += e;
        dot += a * b;
        n1 += a * a;
        n2 += b * b;
        if (e > max_err) max_err = e;
    }
    double mae = sum_err / (double)expected_elems;
    double cos_sim = dot / (sqrt(n1 * n2) + 1e-18);
    int pass = (mae < 1e-4 && max_err < 1e-2 && cos_sim > 0.99999);

    printf("  Mel %-28s | frames=%4u/%4u | %.2f ms | mae=%.7f cos=%.7f max=%.6f %s\n",
           wav_path, valid_frames, total_frames, dt, mae, cos_sim, max_err,
           pass ? "[PASS]" : "[FAIL]");

    free(ref_raw);
    free(mel);
    ct2vk_file_close(&f);
    return pass ? 0 : 1;
}

static int cmd_check_chunk(const char* pcm_f32_path, const char* expected_csv) {
    size_t raw_bytes = 0;
    uint8_t* raw = read_entire_file(pcm_f32_path, &raw_bytes);
    if (!raw || (raw_bytes % sizeof(float)) != 0) { free(raw); return 1; }

    size_t n_samples = raw_bytes / sizeof(float);
    ct2vk_chunker_cfg_t cfg = {
        .sample_rate = 16000u,
        .max_chunk_sec = 35.0f,
        .overlap_chunk_sec = 5.0f,
        .min_energy_win_samples = 1600u
    };

    ct2vk_chunk_span_t* spans = NULL;
    size_t n_spans = 0;
    if (ct2vk_split_audio_energy((const float*)raw, n_samples, &cfg, &spans, &n_spans) != CT2VK_OK) {
        free(raw);
        return 1;
    }
    free(raw);

    char got[512];
    size_t pos = 0;
    got[0] = '\0';
    for (size_t i = 0; i < n_spans; ++i) {
        int w = snprintf(got + pos, sizeof(got) - pos, "%s%zu:%zu",
                         (i > 0 ? "," : ""), spans[i].start, spans[i].end);
        if (w > 0) pos += (size_t)w;
    }
    free(spans);

    int ok = (strcmp(got, expected_csv) == 0);
    printf("  Chunk %-24s | got=[%s] want=[%s] %s\n",
           pcm_f32_path, got, expected_csv, ok ? "[PASS]" : "[FAIL]");
    return ok ? 0 : 1;
}

static int cmd_check_prompt(const char* model_path, const char* lang,
                            const char* style_str, const char* expected_csv) {
    ct2vk_file_t f;
    if (ct2vk_file_open(model_path, 0, &f) != CT2VK_OK) return 1;

    ct2vk_style_t style = (strcmp(style_str, "clean") == 0) ? CT2VK_STYLE_CLEAN : CT2VK_STYLE_VERBATIM;
    uint32_t ids[8];
    uint32_t len = 0;
    int no_space = 0;
    ct2vk_status_t st = ct2vk_prompt_build(&f, lang, style, ids, &len, &no_space);
    ct2vk_file_close(&f);
    if (st != CT2VK_OK) {
        fprintf(stderr, "prompt_build(%s, %s) failed: %d\n", lang, style_str, (int)st);
        return 1;
    }

    uint32_t want[8];
    size_t want_len = parse_u32_csv(expected_csv, want, 8);
    if (len != want_len || memcmp(ids, want, want_len * sizeof(uint32_t)) != 0) {
        fprintf(stderr, "Prompt mismatch for %s/%s!\n", lang, style_str);
        return 1;
    }
    return 0;
}

static int cmd_check_decode(const char* model_path, const char* ids_csv, const char* expected_utf8) {
    ct2vk_file_t f;
    if (ct2vk_file_open(model_path, 0, &f) != CT2VK_OK) return 1;

    uint32_t ids[256];
    size_t n = parse_u32_csv(ids_csv, ids, 256);
    char* text = NULL;
    ct2vk_status_t st = ct2vk_spm_decode(&f, ids, n, &text);
    ct2vk_file_close(&f);
    if (st != CT2VK_OK) return 1;

    int ok = (strcmp(text, expected_utf8) == 0);
    if (!ok) {
        fprintf(stderr, "Decode mismatch:\n  got : [%s]\n  want: [%s]\n", text, expected_utf8);
    }
    free(text);
    return ok ? 0 : 1;
}

static int cmd_check_join(const char* lang, int no_space_hint,
                          const char* c1, const char* c2, const char* expected) {
    const char* chunks[2] = {c1, c2};
    char* joined = NULL;
    if (ct2vk_spm_join_chunks(chunks, 2, lang, no_space_hint, &joined) != CT2VK_OK) return 1;
    int ok = (strcmp(joined, expected) == 0);
    if (!ok) {
        fprintf(stderr, "Join mismatch (%s):\n  got : [%s]\n  want: [%s]\n", lang, joined, expected);
    }
    free(joined);
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc == 3 && strcmp(argv[1], "--model") == 0) {
        return cmd_check_model(argv[2]);
    }
    if (argc == 6 && strcmp(argv[1], "--mel") == 0) {
        return cmd_check_mel(argv[2], argv[3], argv[4], (uint32_t)strtoul(argv[5], NULL, 10));
    }
    if (argc == 4 && strcmp(argv[1], "--chunk") == 0) {
        return cmd_check_chunk(argv[2], argv[3]);
    }
    if (argc == 6 && strcmp(argv[1], "--prompt") == 0) {
        return cmd_check_prompt(argv[2], argv[3], argv[4], argv[5]);
    }
    if (argc == 5 && strcmp(argv[1], "--decode") == 0) {
        return cmd_check_decode(argv[2], argv[3], argv[4]);
    }
    if (argc == 7 && strcmp(argv[1], "--join") == 0) {
        return cmd_check_join(argv[2], atoi(argv[3]), argv[4], argv[5], argv[6]);
    }
    fprintf(stderr, "Usage: test_m1 --model|--mel|--chunk|--prompt|--decode|--join ...\n");
    return 2;
}
