#include "ct2vk.h"
#include "model_internal.h"
#include "../audio/chunker.h"
#include "../audio/mel.h"
#include "../audio/wav.h"
#include "../pal/pal.h"
#include "../tokenizer/spm.h"

#include <stdlib.h>
#include <string.h>

const char* ct2vk_status_str(ct2vk_status_t status) {
    switch (status) {
        case CT2VK_OK:                    return "ok";
        case CT2VK_ERR_INVALID_ARG:       return "invalid argument";
        case CT2VK_ERR_IO:                return "i/o error";
        case CT2VK_ERR_BAD_FORMAT:        return "invalid or corrupt .ct2vk model format";
        case CT2VK_ERR_VULKAN:            return "vulkan compute error";
        case CT2VK_ERR_DEVICE_LOST:       return "vulkan device lost (VK_ERROR_DEVICE_LOST)";
        case CT2VK_ERR_OOM:               return "out of memory";
        case CT2VK_ERR_UNSUPPORTED_AUDIO: return "unsupported audio (requires 16 kHz mono PCM16/F32 or WAV)";
        case CT2VK_ERR_UNSUPPORTED_LANG:  return "unsupported language code";
        case CT2VK_ERR_NOT_IMPLEMENTED:   return "not implemented";
        default:                          return "unknown error";
    }
}

ct2vk_status_t ct2vk_list_devices(ct2vk_device_info_t* out_devs,
                                  uint32_t max_devs,
                                  uint32_t* out_count) {
    return ct2vk_vk_list_devices(out_devs, max_devs, out_count);
}

ct2vk_status_t ct2vk_model_load(const char* path,
                                const ct2vk_model_opts_t* opts,
                                ct2vk_model_t** out_model) {
    if (!path || !out_model) return CT2VK_ERR_INVALID_ARG;
    *out_model = NULL;

    int32_t dev_idx = opts ? opts->device_index : -1;
    uint32_t max_sec = opts ? opts->max_audio_sec : 0u;
    int verify_sha = (opts && (opts->flags & CT2VK_INIT_VERIFY_SHA256)) ? 1 : 0;

    ct2vk_model_t* m = (ct2vk_model_t*)calloc(1, sizeof(*m));
    if (!m) return CT2VK_ERR_OOM;
    m->max_audio_sec = max_sec;

    ct2vk_status_t st = ct2vk_file_open(path, verify_sha, &m->file);
    if (st != CT2VK_OK) {
        free(m);
        return st;
    }

    st = ct2vk_vk_ctx_init(dev_idx, &m->vk);
    if (st != CT2VK_OK) {
        ct2vk_file_close(&m->file);
        free(m);
        return st;
    }

    st = ct2vk_vk_weight_pool_init(&m->vk, 256ull * 1024ull * 1024ull, &m->wpool);
    if (st != CT2VK_OK) {
        ct2vk_vk_ctx_destroy(&m->vk);
        ct2vk_file_close(&m->file);
        free(m);
        return st;
    }

    VkCommandPoolCreateInfo cpci = {0};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = m->vk.queue_family;
    VkCommandPool up_pool = VK_NULL_HANDLE;
    VkResult vr = vkCreateCommandPool(m->vk.device, &cpci, NULL, &up_pool);
    if (vr != VK_SUCCESS) {
        ct2vk_model_free(m);
        return ct2vk_vk_map_result(vr);
    }

    st = ct2vk_encoder_init_model(m, up_pool);
    if (st == CT2VK_OK) {
        st = ct2vk_decoder_init_model(m, up_pool);
    }
    ct2vk_vk_weight_pool_finish_load(&m->vk, &m->wpool);
    vkDestroyCommandPool(m->vk.device, up_pool, NULL);

    if (st != CT2VK_OK) {
        ct2vk_model_free(m);
        return st;
    }

    *out_model = m;
    return CT2VK_OK;
}

void ct2vk_model_free(ct2vk_model_t* model) {
    if (!model) return;
    ct2vk_decoder_destroy_model(model);
    ct2vk_encoder_destroy_model(model);
    ct2vk_vk_weight_pool_destroy(&model->vk, &model->wpool);
    ct2vk_vk_ctx_destroy(&model->vk);
    ct2vk_file_close(&model->file);
    free(model);
}

ct2vk_status_t ct2vk_session_create(ct2vk_model_t* model, ct2vk_session_t** out_session) {
    if (!model || !out_session) return CT2VK_ERR_INVALID_ARG;
    *out_session = NULL;

    ct2vk_session_t* s = (ct2vk_session_t*)calloc(1, sizeof(*s));
    if (!s) return CT2VK_ERR_OOM;
    s->model = model;

    ct2vk_status_t st = ct2vk_session_init_arenas(s);
    if (st != CT2VK_OK) {
        free(s);
        return st;
    }

    *out_session = s;
    return CT2VK_OK;
}

void ct2vk_session_free(ct2vk_session_t* session) {
    if (!session) return;
    ct2vk_session_destroy_arenas(session);
    free(session);
}

typedef struct {
    const float*           pcm;
    size_t                 len;
    const ct2vk_mel_cfg_t* cfg;
    float*                 mel;
    uint32_t               tot;
    uint32_t               val;
    ct2vk_status_t         st;
} mel_prefetch_job_t;

static void mel_prefetch_worker(void* arg) {
    mel_prefetch_job_t* j = (mel_prefetch_job_t*)arg;
    /* Run on 1 core so background Mel never contends with active GPU DRAM bandwidth on UMA */
    j->st = ct2vk_mel_compute_ex(j->pcm, j->len, j->cfg, 1u, &j->mel, &j->tot, &j->val);
}

ct2vk_status_t ct2vk_transcribe_f32(ct2vk_session_t* session,
                                    const float* pcm16k,
                                    size_t n_samples,
                                    const ct2vk_transcribe_opts_t* opts,
                                    ct2vk_result_t* out_res) {
    if (!session || !session->model || !pcm16k || !out_res) return CT2VK_ERR_INVALID_ARG;
    memset(out_res, 0, sizeof(*out_res));

    double t_total0 = pal_time_now_ms();
    const ct2vk_model_t* m = session->model;
    const ct2vk_header_t* h = &m->file.hdr;

    if (n_samples == 0u) {
        out_res->text = (char*)calloc(1, 1);
        return out_res->text ? CT2VK_OK : CT2VK_ERR_OOM;
    }

    const char* lang = (opts && opts->language) ? opts->language : "auto";
    ct2vk_style_t style = opts ? opts->style : CT2VK_STYLE_VERBATIM;
    uint32_t max_toks = (opts && opts->max_tokens > 0u) ? opts->max_tokens : 512u;

    uint32_t prompt_ids[8];
    uint32_t prompt_len = 0u;
    int no_space_join = 0;
    ct2vk_status_t st = ct2vk_prompt_build(&m->file, lang, style, prompt_ids, &prompt_len, &no_space_join);
    if (st != CT2VK_OK) return st;

    ct2vk_tensor_view_t fb_v, win_v;
    if (!ct2vk_file_find_tensor(&m->file, "mel.fb", &fb_v) ||
        !ct2vk_file_find_tensor(&m->file, "mel.window", &win_v)) {
        return CT2VK_ERR_BAD_FORMAT;
    }

    /* 1. Split >35s audio at minimum-RMS energy valleys */
    ct2vk_chunker_cfg_t ch_cfg = {
        .sample_rate = h->sample_rate,
        .max_chunk_sec = (m->max_audio_sec > 0u) ? (float)m->max_audio_sec : h->max_chunk_sec,
        .overlap_chunk_sec = h->overlap_chunk_sec,
        .min_energy_win_samples = h->min_energy_win_samples
    };
    ct2vk_chunk_span_t* spans = NULL;
    size_t n_chunks = 0u;
    st = ct2vk_split_audio_energy(pcm16k, n_samples, &ch_cfg, &spans, &n_chunks);
    if (st != CT2VK_OK) return st;

    char** chunk_texts = (char**)calloc(n_chunks > 0u ? n_chunks : 1u, sizeof(char*));
    uint32_t* tok_buf = (uint32_t*)malloc(max_toks * sizeof(uint32_t));
    if (!chunk_texts || !tok_buf) {
        free(spans);
        free(chunk_texts);
        free(tok_buf);
        return CT2VK_ERR_OOM;
    }

    ct2vk_mel_cfg_t mel_cfg = {
        .n_fft = h->n_fft,
        .win_length = h->win_length,
        .hop_length = h->hop_length,
        .n_mels = h->enc_n_mels,
        .preemphasis = h->preemphasis,
        .log_zero_guard = h->log_zero_guard,
        .window = (const float*)win_v.data,
        .mel_fb = (const float*)fb_v.data
    };

    double sum_enc_ms = 0.0;
    double sum_dec_ms = 0.0;
    uint32_t sum_tokens = 0u;

    /* For >35s multi-chunk audio, overlap chunk[ci+1] Mel on CPU with chunk[ci] GPU Encode+Decode */
    pal_thread_t* pf_th = NULL;
    mel_prefetch_job_t pf_job;
    memset(&pf_job, 0, sizeof(pf_job));
    int has_pf = 0;

    for (size_t ci = 0u; ci < n_chunks; ++ci) {
        const float* ch_pcm = pcm16k + spans[ci].start;
        size_t ch_len = spans[ci].end - spans[ci].start;

        float* mel = NULL;
        uint32_t mel_tot = 0u, mel_val = 0u;
        if (has_pf) {
            if (pf_th) {
                pal_thread_join(pf_th);
                pf_th = NULL;
            }
            mel     = pf_job.mel;
            mel_tot = pf_job.tot;
            mel_val = pf_job.val;
            st      = pf_job.st;
            pf_job.mel = NULL;
            has_pf  = 0;
        } else {
            st = ct2vk_mel_compute(ch_pcm, ch_len, &mel_cfg, &mel, &mel_tot, &mel_val);
        }

        if (st == CT2VK_ERR_UNSUPPORTED_AUDIO && ch_len < (size_t)h->hop_length * 2u) {
            /* Trailing ultra-short tail chunk (<20ms): skip gracefully */
            free(mel);
            chunk_texts[ci] = (char*)calloc(1, 1);
            st = CT2VK_OK;
            continue;
        }
        if (st != CT2VK_OK) {
            free(mel);
            break;
        }

        if (ci + 1u < n_chunks) {
            pf_job.pcm = pcm16k + spans[ci + 1u].start;
            pf_job.len = spans[ci + 1u].end - spans[ci + 1u].start;
            pf_job.cfg = &mel_cfg;
            pf_job.mel = NULL;
            pf_job.tot = 0u;
            pf_job.val = 0u;
            pf_job.st  = CT2VK_OK;
            pf_th = pal_thread_create(mel_prefetch_worker, &pf_job);
            if (pf_th) has_pf = 1;
        }

        uint32_t enc_T = 0u;
        double enc_ms = 0.0;
        st = ct2vk_encoder_run(session, mel, mel_tot, mel_val, -1, &enc_T, &enc_ms);
        free(mel);
        if (st != CT2VK_OK) break;
        sum_enc_ms += enc_ms;

        uint32_t gen_n = 0u;
        double dec_ms = 0.0;
        st = ct2vk_decoder_generate(session, enc_T, prompt_ids, prompt_len,
                                    max_toks, tok_buf, &gen_n, &dec_ms);
        if (st != CT2VK_OK) break;
        sum_dec_ms += dec_ms;
        sum_tokens += gen_n;

        st = ct2vk_spm_decode(&m->file, tok_buf, gen_n, &chunk_texts[ci]);
        if (st != CT2VK_OK) break;
    }

    if (has_pf) {
        if (pf_th) pal_thread_join(pf_th);
        free(pf_job.mel);
    }

    if (st == CT2VK_OK) {
        st = ct2vk_spm_join_chunks((const char* const*)chunk_texts, n_chunks, lang, no_space_join, &out_res->text);
    }

    for (size_t ci = 0u; ci < n_chunks; ++ci) free(chunk_texts[ci]);
    free(chunk_texts);
    free(tok_buf);
    free(spans);

    if (st != CT2VK_OK) {
        ct2vk_result_free(out_res);
        return st;
    }

    out_res->token_count = sum_tokens;
    out_res->chunk_count = (uint32_t)n_chunks;
    out_res->audio_sec   = (double)n_samples / (double)h->sample_rate;
    out_res->encode_ms   = sum_enc_ms;
    out_res->decode_ms   = sum_dec_ms;
    out_res->total_ms    = pal_time_now_ms() - t_total0;
    return CT2VK_OK;
}

ct2vk_status_t ct2vk_transcribe_pcm16(ct2vk_session_t* session,
                                      const int16_t* pcm16k,
                                      size_t n_samples,
                                      const ct2vk_transcribe_opts_t* opts,
                                      ct2vk_result_t* out_res) {
    if (!pcm16k && n_samples > 0u) return CT2VK_ERR_INVALID_ARG;
    float* f32 = (float*)malloc((n_samples > 0u ? n_samples : 1u) * sizeof(float));
    if (!f32) return CT2VK_ERR_OOM;
    for (size_t i = 0u; i < n_samples; ++i) {
        f32[i] = (float)pcm16k[i] * (1.0f / 32768.0f);
    }
    ct2vk_status_t st = ct2vk_transcribe_f32(session, f32, n_samples, opts, out_res);
    free(f32);
    return st;
}

ct2vk_status_t ct2vk_transcribe_wav(ct2vk_session_t* session,
                                    const uint8_t* wav_bytes,
                                    size_t wav_len,
                                    const ct2vk_transcribe_opts_t* opts,
                                    ct2vk_result_t* out_res) {
    float* pcm = NULL;
    size_t n_samples = 0u;
    ct2vk_status_t st = ct2vk_wav_decode_16k_mono(wav_bytes, wav_len, &pcm, &n_samples);
    if (st != CT2VK_OK) return st;
    st = ct2vk_transcribe_f32(session, pcm, n_samples, opts, out_res);
    free(pcm);
    return st;
}

void ct2vk_result_free(ct2vk_result_t* res) {
    if (!res) return;
    free(res->text);
    memset(res, 0, sizeof(*res));
}
