#include "model_internal.h"
#include "../pal/pal.h"

#include "spv_argmax_f32.h"
#include "spv_dec_attn.h"
#include "spv_dec_kv_write.h"
#include "spv_embed_f16.h"
#include "spv_gemv_w4a8_g32_dp4a.h"
#include "spv_gemv_w8a8_dp4a.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t div_up(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

static ct2vk_vk_slice_t layer_slice(ct2vk_vk_slice_t base, uint32_t layer_idx, VkDeviceSize layer_bytes) {
    ct2vk_vk_slice_t s;
    s.buffer = base.buffer;
    s.offset = base.offset + (VkDeviceSize)layer_idx * layer_bytes;
    s.size   = layer_bytes;
    return s;
}

ct2vk_status_t ct2vk_decoder_init_model(ct2vk_model_t* m, VkCommandPool cmd_pool) {
    ct2vk_status_t st;
    const ct2vk_vk_ctx_t* vk = &m->vk;
    ct2vk_dec_pipelines_t* p = &m->dec_pipes;

    /* Pick optimal GEMV subgroup size portably across Intel (16), NVIDIA (32), AMD (32/64) */
    uint32_t req_sg = 0u;
    uint32_t eff_sg = vk->max_subgroup_size;
    if (vk->has_subgroup_size_control && vk->min_subgroup_size <= 16u && vk->max_subgroup_size >= 16u) {
        req_sg = 16u;
        eff_sg = 16u;
    } else if (vk->has_subgroup_size_control && vk->min_subgroup_size <= 32u && vk->max_subgroup_size >= 32u) {
        req_sg = 32u;
        eff_sg = 32u;
    }
    if (eff_sg == 0u || eff_sg > 128u) eff_sg = 32u;
    p->gemv_rows_per_wg = 128u / eff_sg;

    if ((st = ct2vk_vk_create_pipeline(vk, spv_embed_f16_words, spv_embed_f16_bytes, 2, 8, 0, &p->embed_f16)) != CT2VK_OK) return st;
    if ((st = ct2vk_vk_create_pipeline(vk, spv_gemv_w4a8_g32_dp4a_words, spv_gemv_w4a8_g32_dp4a_bytes, 5, 12, req_sg, &p->gemv_w4a8_g32)) != CT2VK_OK) return st;
    if ((st = ct2vk_vk_create_pipeline(vk, spv_gemv_w8a8_dp4a_words, spv_gemv_w8a8_dp4a_bytes, 5, 8, req_sg, &p->gemv_w8a8)) != CT2VK_OK) return st;
    if ((st = ct2vk_vk_create_pipeline(vk, spv_dec_kv_write_words, spv_dec_kv_write_bytes, 3, 32, 0, &p->dec_kv_write)) != CT2VK_OK) return st;
    if ((st = ct2vk_vk_create_pipeline(vk, spv_dec_attn_words, spv_dec_attn_bytes, 4, 24, 0, &p->dec_attn)) != CT2VK_OK) return st;
    if ((st = ct2vk_vk_create_pipeline(vk, spv_argmax_f32_words, spv_argmax_f32_bytes, 2, 4, 0, &p->argmax_f32)) != CT2VK_OK) return st;

    if ((st = ct2vk_upload_named_tensor(m, cmd_pool, "dec.embed.w", &m->dec_embed_w)) != CT2VK_OK) return st;

    uint32_t nl = m->file.hdr.dec_n_layers;
    m->dec_layers = (ct2vk_dec_layer_weights_t*)calloc(nl, sizeof(ct2vk_dec_layer_weights_t));
    if (!m->dec_layers) return CT2VK_ERR_OOM;

    char key[64];
    for (uint32_t i = 0; i < nl; ++i) {
        ct2vk_dec_layer_weights_t* l = &m->dec_layers[i];
#define LOAD_D(field, suffix) do { \
    snprintf(key, sizeof(key), "dec.%u.%s", i, suffix); \
    if ((st = ct2vk_upload_named_tensor(m, cmd_pool, key, &l->field)) != CT2VK_OK) return st; \
} while (0)
        LOAD_D(sa_norm,    "sa.norm.w");
        LOAD_D(sa_q_norm,  "sa.q_norm.w");
        LOAD_D(sa_k_norm,  "sa.k_norm.w");
        LOAD_D(sa_q_w,     "sa.q.w");
        LOAD_D(sa_k_w,     "sa.k.w");
        LOAD_D(sa_v_w,     "sa.v.w");
        LOAD_D(sa_o_w,     "sa.o.w");

        LOAD_D(ca_norm,    "ca.norm.w");
        LOAD_D(ca_q_norm,  "ca.q_norm.w");
        LOAD_D(ca_k_norm,  "ca.k_norm.w");
        LOAD_D(ca_q_w,     "ca.q.w");
        LOAD_D(ca_k_w,     "ca.k.w");
        LOAD_D(ca_v_w,     "ca.v.w");
        LOAD_D(ca_o_w,     "ca.o.w");

        LOAD_D(ffn_norm,   "ffn.norm.w");
        LOAD_D(ffn_gate_w, "ffn.gate.w");
        LOAD_D(ffn_up_w,   "ffn.up.w");
        LOAD_D(ffn_down_w, "ffn.down.w");
#undef LOAD_D
    }

    if ((st = ct2vk_upload_named_tensor(m, cmd_pool, "dec.final_norm.w", &m->dec_final_norm)) != CT2VK_OK) return st;
    if ((st = ct2vk_upload_named_tensor(m, cmd_pool, "dec.lm_head.w",    &m->dec_lm_head_w))  != CT2VK_OK) return st;
    return CT2VK_OK;
}

void ct2vk_decoder_destroy_model(ct2vk_model_t* m) {
    if (!m) return;
    free(m->dec_layers);
    m->dec_layers = NULL;

    const ct2vk_vk_ctx_t* vk = &m->vk;
    ct2vk_dec_pipelines_t* p = &m->dec_pipes;
    ct2vk_vk_destroy_pipeline(vk, &p->embed_f16);
    ct2vk_vk_destroy_pipeline(vk, &p->gemv_w4a8_g32);
    ct2vk_vk_destroy_pipeline(vk, &p->gemv_w8a8);
    ct2vk_vk_destroy_pipeline(vk, &p->dec_kv_write);
    ct2vk_vk_destroy_pipeline(vk, &p->dec_attn);
    ct2vk_vk_destroy_pipeline(vk, &p->argmax_f32);
}

/* Dispatch M=1 Decoder linear projection (Q4_G32_K8 SWAR, Q8_CH_K4 DP4A, or F16_REF). */
static ct2vk_status_t dispatch_dec_linear(ct2vk_session_t* s,
                                          const ct2vk_vk_slice_t* f32_in,
                                          const ct2vk_gpu_tensor_t* w,
                                          const ct2vk_vk_slice_t* out,
                                          float res_scale) {
    const ct2vk_model_t* m = s->model;
    const ct2vk_dec_arena_t* d = &s->dec_arena;
    uint32_t N = w->shape[0];
    uint32_t K = w->shape[1];
    uint32_t rpw = m->dec_pipes.gemv_rows_per_wg;

    if (w->dtype == CT2VK_DTYPE_Q4_G32_K8) {
        struct { uint32_t N, K; float res_scale; } pc = {N, K, res_scale};
        ct2vk_vk_slice_t sl[5] = {d->a_i8, d->s_a, w->data, w->scales, *out};
        return ct2vk_vk_dispatch(&m->vk, &s->disp, &m->dec_pipes.gemv_w4a8_g32,
                                 sl, 5, &pc, sizeof(pc), div_up(N, rpw), 1u, 1u);
    }

    if (w->dtype == CT2VK_DTYPE_Q8_CH_K4) {
        struct { uint32_t N, K; } pc = {N, K};
        ct2vk_vk_slice_t sl[5] = {d->a_i8, d->s_a, w->data, w->scales, *out};
        return ct2vk_vk_dispatch(&m->vk, &s->disp, &m->dec_pipes.gemv_w8a8,
                                 sl, 5, &pc, sizeof(pc), div_up(N, rpw), 1u, 1u);
    }

    if (w->dtype == CT2VK_DTYPE_F16) {
        struct { uint32_t M, N, K, has_bias; float res_scale; } pc = {1u, N, K, 0u, res_scale};
        ct2vk_vk_slice_t sl[4] = {*f32_in, w->data, m->dummy_slice, *out};
        return ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.gemm_f16_f32,
                                 sl, 4, &pc, sizeof(pc), div_up(N, 32u), 1u, 1u);
    }

    return CT2VK_ERR_BAD_FORMAT;
}

static ct2vk_status_t dec_norm_for_linear(ct2vk_session_t* s,
                                          const ct2vk_gpu_tensor_t* norm_w,
                                          const ct2vk_gpu_tensor_t* next_w) {
    const ct2vk_model_t* m = s->model;
    const ct2vk_header_t* h = &m->file.hdr;
    const ct2vk_dec_arena_t* d = &s->dec_arena;
    struct { uint32_t M, D; float eps; } pc = {1u, h->dec_d_model, h->dec_rms_eps};

    if (next_w->dtype == CT2VK_DTYPE_Q4_G32_K8 || next_w->dtype == CT2VK_DTYPE_Q8_CH_K4) {
        ct2vk_vk_slice_t sl[4] = {d->x, norm_w->data, d->a_i8, d->s_a};
        return ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.rmsnorm_quant_i8,
                                 sl, 4, &pc, sizeof(pc), 1u, 1u, 1u);
    } else {
        ct2vk_vk_slice_t sl[3] = {d->x, norm_w->data, d->tmp_c};
        return ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.rmsnorm_f32,
                                 sl, 3, &pc, sizeof(pc), 1u, 1u, 1u);
    }
}

static ct2vk_status_t dec_quant_if_needed(ct2vk_session_t* s,
                                          const ct2vk_vk_slice_t* f32_in,
                                          const ct2vk_gpu_tensor_t* next_w,
                                          uint32_t D) {
    if (next_w->dtype != CT2VK_DTYPE_Q4_G32_K8 && next_w->dtype != CT2VK_DTYPE_Q8_CH_K4) return CT2VK_OK;
    const ct2vk_model_t* m = s->model;
    const ct2vk_dec_arena_t* d = &s->dec_arena;
    struct { uint32_t M, D; } pc = {1u, D};
    ct2vk_vk_slice_t sl[3] = {*f32_in, d->a_i8, d->s_a};
    ct2vk_status_t st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.quant_f32_i8,
                                          sl, 3, &pc, sizeof(pc), 1u, 1u, 1u);
    if (st == CT2VK_OK) ct2vk_vk_barrier(&s->disp);
    return st;
}

/* Precompute Cross-Attention K (with k_norm, no RoPE) and V across all 8 layers once per chunk. */
static ct2vk_status_t precompute_cross_kv(ct2vk_session_t* s, uint32_t enc_T) {
    const ct2vk_model_t* m = s->model;
    const ct2vk_header_t* h = &m->file.hdr;
    const ct2vk_enc_arena_t* ea = &s->enc_arena;
    const ct2vk_dec_arena_t* da = &s->dec_arena;
    ct2vk_status_t st;

    if ((st = ct2vk_vk_begin(&m->vk, &s->disp)) != CT2VK_OK) return st;

    int is_q4 = (m->dec_layers[0].ca_k_w.dtype == CT2VK_DTYPE_Q4_G32_N8);
    if (is_q4) {
        struct { uint32_t M, D; } pcq = {enc_T, h->dec_d_model};
        ct2vk_vk_slice_t slq[3] = {ea->enc_out, da->enc_i8, da->enc_sa};
        if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.quant_f32_i8,
                                    slq, 3, &pcq, sizeof(pcq), enc_T, 1u, 1u)) != CT2VK_OK) return st;
        ct2vk_vk_barrier(&s->disp);
    }

    for (uint32_t li = 0u; li < h->dec_n_layers; ++li) {
        const ct2vk_dec_layer_weights_t* l = &m->dec_layers[li];
        ct2vk_vk_slice_t ck_dst = layer_slice(da->cross_k, li, da->cross_layer_bytes);
        ct2vk_vk_slice_t cv_dst = layer_slice(da->cross_v, li, da->cross_layer_bytes);

        /* K projection: enc_out [enc_T, 1024] -> kv_tmp [enc_T, 1024] -> head_norm_rope(norm=1, rope=0) -> cross_k[li] */
        struct { uint32_t M, N, K, has_bias; float res_scale; } pc_gemm = {
            enc_T, h->dec_d_model, h->dec_d_model, 0u, 0.0f
        };
        if (is_q4) {
            ct2vk_vk_slice_t slk[6] = {da->enc_i8, da->enc_sa, l->ca_k_w.data, l->ca_k_w.scales, m->dummy_slice, da->kv_tmp};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.gemm_w4a8_g32, slk, 6,
                                        &pc_gemm, sizeof(pc_gemm), div_up(h->dec_d_model, 64u), div_up(enc_T, 32u), 1u)) != CT2VK_OK) return st;
        } else {
            ct2vk_vk_slice_t slk[4] = {ea->enc_out, l->ca_k_w.data, m->dummy_slice, da->kv_tmp};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.gemm_f16_f32, slk, 4,
                                        &pc_gemm, sizeof(pc_gemm), div_up(h->dec_d_model, 32u), div_up(enc_T, 32u), 1u)) != CT2VK_OK) return st;
        }
        ct2vk_vk_barrier(&s->disp);

        {
            struct { uint32_t T, H, D, pos_off, norm, rope; float eps, theta; } pcn = {
                enc_T, h->dec_n_heads, h->dec_head_dim, 0u, 1u, 0u, h->dec_rms_eps, h->dec_rope_theta
            };
            ct2vk_vk_slice_t sln[3] = {da->kv_tmp, l->ca_k_norm.data, ck_dst};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.head_norm_rope, sln, 3,
                                        &pcn, sizeof(pcn), enc_T, h->dec_n_heads, 1u)) != CT2VK_OK) return st;
            ct2vk_vk_barrier(&s->disp);
        }

        /* V projection: enc_out [enc_T, 1024] -> kv_tmp [enc_T, 1024] -> head_norm_rope(norm=0, rope=0) -> cross_v[li] */
        if (is_q4) {
            ct2vk_vk_slice_t slv[6] = {da->enc_i8, da->enc_sa, l->ca_v_w.data, l->ca_v_w.scales, m->dummy_slice, da->kv_tmp};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.gemm_w4a8_g32, slv, 6,
                                        &pc_gemm, sizeof(pc_gemm), div_up(h->dec_d_model, 64u), div_up(enc_T, 32u), 1u)) != CT2VK_OK) return st;
        } else {
            ct2vk_vk_slice_t slv[4] = {ea->enc_out, l->ca_v_w.data, m->dummy_slice, da->kv_tmp};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.gemm_f16_f32, slv, 4,
                                        &pc_gemm, sizeof(pc_gemm), div_up(h->dec_d_model, 32u), div_up(enc_T, 32u), 1u)) != CT2VK_OK) return st;
        }
        ct2vk_vk_barrier(&s->disp);

        {
            struct { uint32_t T, H, D, pos_off, norm, rope; float eps, theta; } pcn = {
                enc_T, h->dec_n_heads, h->dec_head_dim, 0u, 0u, 0u, h->dec_rms_eps, h->dec_rope_theta
            };
            ct2vk_vk_slice_t sln[3] = {da->kv_tmp, m->dummy_slice, cv_dst};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.head_norm_rope, sln, 3,
                                        &pcn, sizeof(pcn), enc_T, h->dec_n_heads, 1u)) != CT2VK_OK) return st;
            ct2vk_vk_barrier(&s->disp);
        }
    }

    return ct2vk_vk_flush(&m->vk, &s->disp);
}

/* Record one M=1 Decoder forward step at sequence position `pos` (optionally with LM head + argmax). */
static ct2vk_status_t record_decode_step(ct2vk_session_t* s,
                                         uint32_t token_id,
                                         uint32_t pos,
                                         uint32_t enc_T,
                                         int compute_logits) {
    const ct2vk_model_t* m = s->model;
    const ct2vk_header_t* h = &m->file.hdr;
    const ct2vk_dec_arena_t* da = &s->dec_arena;
    ct2vk_status_t st;

    uint32_t H_q  = h->dec_n_heads;
    uint32_t H_kv = h->dec_n_kv_heads;
    uint32_t HD   = h->dec_head_dim;
    float attn_scale = 1.0f / sqrtf((float)HD);

    /* 1. Embedding lookup: token_id -> da->x [1024] */
    {
        struct { uint32_t tid, D; } pce = {token_id, h->dec_d_model};
        ct2vk_vk_slice_t sl[2] = {m->dec_embed_w.data, da->x};
        if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->dec_pipes.embed_f16, sl, 2,
                                    &pce, sizeof(pce), div_up(h->dec_d_model, 256u), 1u, 1u)) != CT2VK_OK) return st;
        ct2vk_vk_barrier(&s->disp);
    }

    /* 2. 8 x Decoder Layers */
    for (uint32_t li = 0u; li < h->dec_n_layers; ++li) {
        const ct2vk_dec_layer_weights_t* l = &m->dec_layers[li];
        ct2vk_vk_slice_t sk_layer = layer_slice(da->self_k,  li, da->self_layer_bytes);
        ct2vk_vk_slice_t sv_layer = layer_slice(da->self_v,  li, da->self_layer_bytes);
        ct2vk_vk_slice_t ck_layer = layer_slice(da->cross_k, li, da->cross_layer_bytes);
        ct2vk_vk_slice_t cv_layer = layer_slice(da->cross_v, li, da->cross_layer_bytes);

        /* --- 2a. Causal GQA Self-Attention (8Q / 4KV, QK-Norm + RoPE) --- */
        if ((st = dec_norm_for_linear(s, &l->sa_norm, &l->sa_q_w)) != CT2VK_OK) return st;
        ct2vk_vk_barrier(&s->disp);

        /* Q -> tmp_a, K -> tmp_b, V -> tmp_d (note tmp_c holds F32 norm in F16_REF mode) */
        if ((st = dispatch_dec_linear(s, &da->tmp_c, &l->sa_q_w, &da->tmp_a, 0.0f)) != CT2VK_OK) return st;
        if ((st = dispatch_dec_linear(s, &da->tmp_c, &l->sa_k_w, &da->tmp_b, 0.0f)) != CT2VK_OK) return st;
        if ((st = dispatch_dec_linear(s, &da->tmp_c, &l->sa_v_w, &da->tmp_d, 0.0f)) != CT2VK_OK) return st;
        ct2vk_vk_barrier(&s->disp);

        /* Q: QK-Norm + RoPE(pos) -> tmp_c [8, 128]; K -> self_k[li][pos]; V -> self_v[li][pos] */
        {
            struct { uint32_t T, H, D, pos_off, norm, rope; float eps, theta; } pcq = {
                1u, H_q, HD, pos, 1u, 1u, h->dec_rms_eps, h->dec_rope_theta
            };
            ct2vk_vk_slice_t sq[3] = {da->tmp_a, l->sa_q_norm.data, da->tmp_c};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.head_norm_rope, sq, 3,
                                        &pcq, sizeof(pcq), 1u, H_q, 1u)) != CT2VK_OK) return st;

            struct { uint32_t H, D, pos, max_pos, norm, rope; float eps, theta; } pck = {
                H_kv, HD, pos, da->max_dec_pos, 1u, 1u, h->dec_rms_eps, h->dec_rope_theta
            };
            ct2vk_vk_slice_t sk[3] = {da->tmp_b, l->sa_k_norm.data, sk_layer};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->dec_pipes.dec_kv_write, sk, 3,
                                        &pck, sizeof(pck), H_kv, 1u, 1u)) != CT2VK_OK) return st;

            pck.norm = 0u;
            pck.rope = 0u;
            ct2vk_vk_slice_t sv[3] = {da->tmp_d, m->dummy_slice, sv_layer};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->dec_pipes.dec_kv_write, sv, 3,
                                        &pck, sizeof(pck), H_kv, 1u, 1u)) != CT2VK_OK) return st;
            ct2vk_vk_barrier(&s->disp);
        }

        /* GQA Attention: Q(tmp_c), SelfK, SelfV -> tmp_a [1024] */
        {
            struct { uint32_t Hq, Hkv, D, seq_len, kv_stride; float scale; } pca = {
                H_q, H_kv, HD, pos + 1u, da->max_dec_pos, attn_scale
            };
            ct2vk_vk_slice_t sa[4] = {da->tmp_c, sk_layer, sv_layer, da->tmp_a};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->dec_pipes.dec_attn, sa, 4,
                                        &pca, sizeof(pca), H_q, 1u, 1u)) != CT2VK_OK) return st;
            ct2vk_vk_barrier(&s->disp);
        }

        if ((st = dec_quant_if_needed(s, &da->tmp_a, &l->sa_o_w, h->dec_d_model)) != CT2VK_OK) return st;
        if ((st = dispatch_dec_linear(s, &da->tmp_a, &l->sa_o_w, &da->x, 1.0f)) != CT2VK_OK) return st;
        ct2vk_vk_barrier(&s->disp);

        /* --- 2b. Cross-Attention over Cached Encoder K/V (8Q / 8KV, Q-Norm, NO RoPE) --- */
        if ((st = dec_norm_for_linear(s, &l->ca_norm, &l->ca_q_w)) != CT2VK_OK) return st;
        ct2vk_vk_barrier(&s->disp);

        if ((st = dispatch_dec_linear(s, &da->tmp_c, &l->ca_q_w, &da->tmp_a, 0.0f)) != CT2VK_OK) return st;
        ct2vk_vk_barrier(&s->disp);

        {
            struct { uint32_t T, H, D, pos_off, norm, rope; float eps, theta; } pcq = {
                1u, H_q, HD, 0u, 1u, 0u, h->dec_rms_eps, h->dec_rope_theta
            };
            ct2vk_vk_slice_t sq[3] = {da->tmp_a, l->ca_q_norm.data, da->tmp_c};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.head_norm_rope, sq, 3,
                                        &pcq, sizeof(pcq), 1u, H_q, 1u)) != CT2VK_OK) return st;
            ct2vk_vk_barrier(&s->disp);
        }

        {
            struct { uint32_t Hq, Hkv, D, seq_len, kv_stride; float scale; } pca = {
                H_q, H_q, HD, enc_T, enc_T, attn_scale
            };
            ct2vk_vk_slice_t sc[4] = {da->tmp_c, ck_layer, cv_layer, da->tmp_a};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->dec_pipes.dec_attn, sc, 4,
                                        &pca, sizeof(pca), H_q, 1u, 1u)) != CT2VK_OK) return st;
            ct2vk_vk_barrier(&s->disp);
        }

        if ((st = dec_quant_if_needed(s, &da->tmp_a, &l->ca_o_w, h->dec_d_model)) != CT2VK_OK) return st;
        if ((st = dispatch_dec_linear(s, &da->tmp_a, &l->ca_o_w, &da->x, 1.0f)) != CT2VK_OK) return st;
        ct2vk_vk_barrier(&s->disp);

        /* --- 2c. SwiGLU FFN --- */
        if ((st = dec_norm_for_linear(s, &l->ffn_norm, &l->ffn_gate_w)) != CT2VK_OK) return st;
        ct2vk_vk_barrier(&s->disp);

        if ((st = dispatch_dec_linear(s, &da->tmp_c, &l->ffn_gate_w, &da->tmp_a, 0.0f)) != CT2VK_OK) return st;
        if ((st = dispatch_dec_linear(s, &da->tmp_c, &l->ffn_up_w,   &da->tmp_b, 0.0f)) != CT2VK_OK) return st;
        ct2vk_vk_barrier(&s->disp);

        if (l->ffn_down_w.dtype == CT2VK_DTYPE_Q4_G32_K8) {
            struct { uint32_t M, D; } pcs = {1u, h->dec_d_ff};
            ct2vk_vk_slice_t ss[4] = {da->tmp_a, da->tmp_b, da->a_i8, da->s_a};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.swiglu_quant_i8, ss, 4,
                                        &pcs, sizeof(pcs), 1u, 1u, 1u)) != CT2VK_OK) return st;
        } else {
            uint32_t tot = h->dec_d_ff;
            ct2vk_vk_slice_t ss[2] = {da->tmp_a, da->tmp_b};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.swiglu_f32, ss, 2,
                                        &tot, sizeof(tot), div_up(tot, 256u), 1u, 1u)) != CT2VK_OK) return st;
        }
        ct2vk_vk_barrier(&s->disp);

        if ((st = dispatch_dec_linear(s, &da->tmp_a, &l->ffn_down_w, &da->x, 1.0f)) != CT2VK_OK) return st;
        ct2vk_vk_barrier(&s->disp);
    }

    if (!compute_logits) return CT2VK_OK;

    /* 3. Final RMSNorm -> W8A8 DP4A LM Head -> GPU Argmax */
    if ((st = dec_norm_for_linear(s, &m->dec_final_norm, &m->dec_lm_head_w)) != CT2VK_OK) return st;
    ct2vk_vk_barrier(&s->disp);

    if ((st = dispatch_dec_linear(s, &da->tmp_c, &m->dec_lm_head_w, &da->logits, 0.0f)) != CT2VK_OK) return st;
    ct2vk_vk_barrier(&s->disp);

    {
        uint32_t vocab = h->vocab_size;
        ct2vk_vk_slice_t sl[2] = {da->logits, da->argmax_id};
        if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->dec_pipes.argmax_f32, sl, 2,
                                    &vocab, sizeof(vocab), 1u, 1u, 1u)) != CT2VK_OK) return st;
    }

    return CT2VK_OK;
}

ct2vk_status_t ct2vk_decoder_generate(ct2vk_session_t* s,
                                      uint32_t enc_T,
                                      const uint32_t* prompt_ids,
                                      uint32_t prompt_len,
                                      uint32_t max_new_tokens,
                                      uint32_t* out_tokens,
                                      uint32_t* out_count,
                                      double* out_decode_ms) {
    if (!s || !s->model || !prompt_ids || prompt_len == 0u || !out_tokens || !out_count) {
        return CT2VK_ERR_INVALID_ARG;
    }
    const ct2vk_model_t* m = s->model;
    const ct2vk_header_t* h = &m->file.hdr;
    const ct2vk_dec_arena_t* da = &s->dec_arena;
    *out_count = 0u;

    if (prompt_len >= da->max_dec_pos) return CT2VK_ERR_INVALID_ARG;
    if (max_new_tokens == 0u || max_new_tokens > (da->max_dec_pos - prompt_len)) {
        max_new_tokens = da->max_dec_pos - prompt_len;
    }

    double t_start = pal_time_now_ms();
    ct2vk_status_t st;

    /* 1. Precompute all 8 layers of Cross-Attention K/V once */
    if ((st = precompute_cross_kv(s, enc_T)) != CT2VK_OK) return st;

    /* 2. Batched prompt prefill: feed prompt_ids[0..prompt_len-2] without logits in one cmdbuf,
     *    then prompt_ids[prompt_len-1] with logits + argmax to produce the first generated token! */
    if ((st = ct2vk_vk_begin(&m->vk, &s->disp)) != CT2VK_OK) return st;
    for (uint32_t p = 0u; p < prompt_len; ++p) {
        int want_logits = (p + 1u == prompt_len) ? 1 : 0;
        if ((st = record_decode_step(s, prompt_ids[p], p, enc_T, want_logits)) != CT2VK_OK) return st;
    }
    if ((st = ct2vk_vk_flush(&m->vk, &s->disp)) != CT2VK_OK) return st;

    uint32_t next_tok = 0u;
    if ((st = ct2vk_vk_download_slice(&m->vk, s->disp.cmd_pool, &s->io_staging,
                                      &s->arena_buf, da->argmax_id.offset, &next_tok, sizeof(uint32_t))) != CT2VK_OK) {
        return st;
    }

    /* 3. Autoregressive greedy decode loop */
    uint32_t generated = 0u;
    uint32_t pos = prompt_len;
    while (generated < max_new_tokens) {
        if (next_tok == h->eos_token_id) break;
        out_tokens[generated++] = next_tok;

        if (generated >= max_new_tokens || pos >= da->max_dec_pos) break;

        if ((st = ct2vk_vk_begin(&m->vk, &s->disp)) != CT2VK_OK) return st;
        if ((st = record_decode_step(s, next_tok, pos, enc_T, 1)) != CT2VK_OK) return st;
        if ((st = ct2vk_vk_flush(&m->vk, &s->disp)) != CT2VK_OK) return st;

        if ((st = ct2vk_vk_download_slice(&m->vk, s->disp.cmd_pool, &s->io_staging,
                                          &s->arena_buf, da->argmax_id.offset, &next_tok, sizeof(uint32_t))) != CT2VK_OK) {
            return st;
        }
        pos++;
    }

    *out_count = generated;
    if (out_decode_ms) *out_decode_ms = pal_time_now_ms() - t_start;
    return CT2VK_OK;
}
