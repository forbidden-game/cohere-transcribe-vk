#include "model_internal.h"
#include "../pal/pal.h"

#include "spv_argmax_f32.h"
#include "spv_dec_attn.h"
#include "spv_dec_attn_reduce.h"
#include "spv_dec_attn_reduce_quant.h"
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

static ct2vk_vk_slice_t subslice(ct2vk_vk_slice_t base, VkDeviceSize byte_off, VkDeviceSize byte_sz) {
    ct2vk_vk_slice_t s;
    s.buffer = base.buffer;
    s.offset = base.offset + byte_off;
    s.size   = byte_sz;
    return s;
}

/* Load-time row-concatenation of 2 or 3 Q4_G32_K8 tensors [N_i, K] into one [sum(N_i), K] tensor.
 * Zero .ct2vk format change and zero extra VRAM! Returns 1 if fused, 0 if non-Q4 (caller loads separately). */
static ct2vk_status_t try_upload_fused_q4_k8(ct2vk_model_t* m,
                                             VkCommandPool cmd_pool,
                                             const char* const* names,
                                             uint32_t count,
                                             ct2vk_gpu_tensor_t* out_t,
                                             int* out_fused) {
    *out_fused = 0;
    ct2vk_tensor_view_t views[3];
    uint64_t tot_data = 0u, tot_scales = 0u;
    uint32_t tot_n = 0u, k_dim = 0u;

    for (uint32_t i = 0u; i < count; ++i) {
        if (!ct2vk_file_find_tensor(&m->file, names[i], &views[i])) return CT2VK_ERR_BAD_FORMAT;
        if (views[i].entry->dtype != CT2VK_DTYPE_Q4_G32_K8) return CT2VK_OK;
        if (i == 0u) k_dim = views[i].entry->shape[1];
        else if (views[i].entry->shape[1] != k_dim) return CT2VK_OK;
        if (!views[i].data || !views[i].scales ||
            views[i].entry->data_bytes == 0u || views[i].entry->scale_bytes == 0u) {
            return CT2VK_ERR_BAD_FORMAT;
        }
        tot_n      += views[i].entry->shape[0];
        tot_data   += views[i].entry->data_bytes;
        tot_scales += views[i].entry->scale_bytes;
    }

    memset(out_t, 0, sizeof(*out_t));
    out_t->dtype    = CT2VK_DTYPE_Q4_G32_K8;
    out_t->shape[0] = tot_n;
    out_t->shape[1] = k_dim;

    /* Fast UMA path: reserve slabs directly and enqueue parallel zero-temp-buffer copies */
    if (m->vk.info.is_uma) {
        void* dst_d = NULL;
        void* dst_s = NULL;
        ct2vk_status_t st = ct2vk_vk_weight_pool_reserve(
            &m->vk, &m->wpool, (VkDeviceSize)tot_data, &out_t->data, &dst_d);
        if (st != CT2VK_OK) return st;
        st = ct2vk_vk_weight_pool_reserve(
            &m->vk, &m->wpool, (VkDeviceSize)tot_scales, &out_t->scales, &dst_s);
        if (st != CT2VK_OK) return st;
        if (dst_d && dst_s) {
            const void* d_srcs[3];
            const void* s_srcs[3];
            size_t d_rb[3], s_rb[3];
            for (uint32_t i = 0u; i < count; ++i) {
                d_srcs[i] = views[i].data;
                s_srcs[i] = views[i].scales;
                d_rb[i]   = (size_t)views[i].entry->data_bytes;
                s_rb[i]   = (size_t)views[i].entry->scale_bytes;
            }
            st = ct2vk_vk_weight_pool_enqueue_rows(&m->wpool, dst_d, d_srcs, d_rb, count, 1u);
            if (st != CT2VK_OK) return st;
            st = ct2vk_vk_weight_pool_enqueue_rows(&m->wpool, dst_s, s_srcs, s_rb, count, 1u);
            if (st != CT2VK_OK) return st;
            *out_fused = 1;
            return CT2VK_OK;
        }
    }

    uint8_t* tmp_d = (uint8_t*)malloc((size_t)tot_data);
    uint8_t* tmp_s = (uint8_t*)malloc((size_t)tot_scales);
    if (!tmp_d || !tmp_s) {
        free(tmp_d);
        free(tmp_s);
        return CT2VK_ERR_OOM;
    }

    uint64_t off_d = 0u, off_s = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        memcpy(tmp_d + off_d, views[i].data,   (size_t)views[i].entry->data_bytes);
        memcpy(tmp_s + off_s, views[i].scales, (size_t)views[i].entry->scale_bytes);
        off_d += views[i].entry->data_bytes;
        off_s += views[i].entry->scale_bytes;
    }

    ct2vk_status_t st = ct2vk_vk_weight_pool_upload(&m->vk, &m->wpool, cmd_pool, tmp_d, (VkDeviceSize)tot_data, &out_t->data);
    if (st == CT2VK_OK) {
        st = ct2vk_vk_weight_pool_upload(&m->vk, &m->wpool, cmd_pool, tmp_s, (VkDeviceSize)tot_scales, &out_t->scales);
    }
    free(tmp_d);
    free(tmp_s);
    if (st == CT2VK_OK) *out_fused = 1;
    return st;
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
    /* Each subgroup computes 2 output rows for 2x X reuse & 4x weight MLP without SLM/barriers */
    p->gemv_rows_per_wg = (128u / eff_sg) * 2u;

    if ((st = ct2vk_vk_create_pipeline(vk, spv_embed_f16_words, spv_embed_f16_bytes, 3, 8, 0, &p->embed_f16)) != CT2VK_OK) return st;
    if ((st = ct2vk_vk_create_pipeline(vk, spv_gemv_w4a8_g32_dp4a_words, spv_gemv_w4a8_g32_dp4a_bytes, 6, 12, req_sg, &p->gemv_w4a8_g32)) != CT2VK_OK) return st;
    if ((st = ct2vk_vk_create_pipeline(vk, spv_gemv_w8a8_dp4a_words, spv_gemv_w8a8_dp4a_bytes, 6, 8, req_sg, &p->gemv_w8a8)) != CT2VK_OK) return st;
    if ((st = ct2vk_vk_create_pipeline(vk, spv_dec_kv_write_words, spv_dec_kv_write_bytes, 3, 32, 0, &p->dec_kv_write)) != CT2VK_OK) return st;
    if ((st = ct2vk_vk_create_pipeline(vk, spv_dec_attn_words, spv_dec_attn_bytes, 7, 28, req_sg, &p->dec_attn)) != CT2VK_OK) return st;
    if ((st = ct2vk_vk_create_pipeline(vk, spv_dec_attn_reduce_words, spv_dec_attn_reduce_bytes, 3, 12, 0, &p->dec_attn_reduce)) != CT2VK_OK) return st;
    if ((st = ct2vk_vk_create_pipeline(vk, spv_dec_attn_reduce_quant_words, spv_dec_attn_reduce_quant_bytes, 5, 12, 0, &p->dec_attn_reduce_quant)) != CT2VK_OK) return st;
    if ((st = ct2vk_vk_create_pipeline(vk, spv_argmax_f32_words, spv_argmax_f32_bytes, 2, 16, 0, &p->argmax_f32)) != CT2VK_OK) return st;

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
        {
            char kq[64], kk[64], kv[64];
            snprintf(kq, sizeof(kq), "dec.%u.sa.q.w", i);
            snprintf(kk, sizeof(kk), "dec.%u.sa.k.w", i);
            snprintf(kv, sizeof(kv), "dec.%u.sa.v.w", i);
            const char* qkv_names[3] = {kq, kk, kv};
            int fused = 0;
            if ((st = try_upload_fused_q4_k8(m, cmd_pool, qkv_names, 3u, &l->sa_qkv_w, &fused)) != CT2VK_OK) return st;
            if (!fused) {
                LOAD_D(sa_q_w, "sa.q.w");
                LOAD_D(sa_k_w, "sa.k.w");
                LOAD_D(sa_v_w, "sa.v.w");
            }
        }
        LOAD_D(sa_o_w,     "sa.o.w");

        LOAD_D(ca_norm,    "ca.norm.w");
        LOAD_D(ca_q_norm,  "ca.q_norm.w");
        LOAD_D(ca_k_norm,  "ca.k_norm.w");
        LOAD_D(ca_q_w,     "ca.q.w");
        LOAD_D(ca_k_w,     "ca.k.w");
        LOAD_D(ca_v_w,     "ca.v.w");
        LOAD_D(ca_o_w,     "ca.o.w");

        LOAD_D(ffn_norm,   "ffn.norm.w");
        {
            char kg[64], ku[64];
            snprintf(kg, sizeof(kg), "dec.%u.ffn.gate.w", i);
            snprintf(ku, sizeof(ku), "dec.%u.ffn.up.w", i);
            const char* gu_names[2] = {kg, ku};
            int fused = 0;
            if ((st = try_upload_fused_q4_k8(m, cmd_pool, gu_names, 2u, &l->ffn_gu_w, &fused)) != CT2VK_OK) return st;
            if (!fused) {
                LOAD_D(ffn_gate_w, "ffn.gate.w");
                LOAD_D(ffn_up_w,   "ffn.up.w");
            }
        }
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
    ct2vk_vk_destroy_pipeline(vk, &p->dec_attn_reduce);
    ct2vk_vk_destroy_pipeline(vk, &p->dec_attn_reduce_quant);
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
        ct2vk_vk_slice_t sl[6] = {d->a_i8, d->s_a, w->data, w->scales, *out, d->argmax_id};
        return ct2vk_vk_dispatch(&m->vk, &s->disp, &m->dec_pipes.gemv_w4a8_g32,
                                 sl, 6, &pc, sizeof(pc), div_up(N, rpw), 1u, 1u);
    }

    if (w->dtype == CT2VK_DTYPE_Q8_CH_K4) {
        struct { uint32_t N, K; } pc = {N, K};
        ct2vk_vk_slice_t sl[6] = {d->a_i8, d->s_a, w->data, w->scales, *out, d->argmax_id};
        return ct2vk_vk_dispatch(&m->vk, &s->disp, &m->dec_pipes.gemv_w8a8,
                                 sl, 6, &pc, sizeof(pc), div_up(N, rpw), 1u, 1u);
    }

    if (w->dtype == CT2VK_DTYPE_F16) {
        struct { uint32_t M, N, K, has_bias; float res_scale; } pc = {1u, N, K, 0u, res_scale};
        ct2vk_vk_slice_t sl[4] = {*f32_in, w->data, m->dummy_slice, *out};
        return ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.gemm_f16_f32,
                                 sl, 4, &pc, sizeof(pc), div_up(N, 64u), 1u, 1u);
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
                                        &pc_gemm, sizeof(pc_gemm), div_up(h->dec_d_model, 64u), div_up(enc_T, 64u), 1u)) != CT2VK_OK) return st;
        } else {
            ct2vk_vk_slice_t slk[4] = {ea->enc_out, l->ca_k_w.data, m->dummy_slice, da->kv_tmp};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.gemm_f16_f32, slk, 4,
                                        &pc_gemm, sizeof(pc_gemm), div_up(h->dec_d_model, 64u), div_up(enc_T, 64u), 1u)) != CT2VK_OK) return st;
        }
        ct2vk_vk_barrier(&s->disp);

        {
            struct { uint32_t T, H, D, pos_off, norm, rope; float eps, theta; uint32_t in_stride, in_col_off; } pcn = {
                enc_T, h->dec_n_heads, h->dec_head_dim, 0u, 1u, 0u, h->dec_rms_eps, h->dec_rope_theta,
                h->dec_n_heads * h->dec_head_dim, 0u
            };
            ct2vk_vk_slice_t sln[3] = {da->kv_tmp, l->ca_k_norm.data, ck_dst};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.head_norm_rope_f16, sln, 3,
                                        &pcn, sizeof(pcn), enc_T, h->dec_n_heads, 1u)) != CT2VK_OK) return st;
            ct2vk_vk_barrier(&s->disp);
        }

        /* V projection: enc_out [enc_T, 1024] -> kv_tmp [enc_T, 1024] -> head_norm_rope_f16(norm=0, rope=0) -> cross_v[li] */
        if (is_q4) {
            ct2vk_vk_slice_t slv[6] = {da->enc_i8, da->enc_sa, l->ca_v_w.data, l->ca_v_w.scales, m->dummy_slice, da->kv_tmp};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.gemm_w4a8_g32, slv, 6,
                                        &pc_gemm, sizeof(pc_gemm), div_up(h->dec_d_model, 64u), div_up(enc_T, 64u), 1u)) != CT2VK_OK) return st;
        } else {
            ct2vk_vk_slice_t slv[4] = {ea->enc_out, l->ca_v_w.data, m->dummy_slice, da->kv_tmp};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.gemm_f16_f32, slv, 4,
                                        &pc_gemm, sizeof(pc_gemm), div_up(h->dec_d_model, 64u), div_up(enc_T, 64u), 1u)) != CT2VK_OK) return st;
        }
        ct2vk_vk_barrier(&s->disp);

        {
            struct { uint32_t T, H, D, pos_off, norm, rope; float eps, theta; uint32_t in_stride, in_col_off; } pcn = {
                enc_T, h->dec_n_heads, h->dec_head_dim, 0u, 0u, 0u, h->dec_rms_eps, h->dec_rope_theta,
                h->dec_n_heads * h->dec_head_dim, 0u
            };
            ct2vk_vk_slice_t sln[3] = {da->kv_tmp, m->dummy_slice, cv_dst};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.head_norm_rope_f16, sln, 3,
                                        &pcn, sizeof(pcn), enc_T, h->dec_n_heads, 1u)) != CT2VK_OK) return st;
            ct2vk_vk_barrier(&s->disp);
        }
    }

    return ct2vk_vk_submit_async(&m->vk, &s->disp);
}

/* Record one M=1 Decoder forward step at sequence position `pos`.
 * token_id == 0xFFFFFFFFu reads cur_tok dynamically from GPU State[0] (argmax_id slice). */
static ct2vk_status_t record_decode_step(ct2vk_session_t* s,
                                         uint32_t token_id,
                                         uint32_t pos,
                                         uint32_t enc_T,
                                         int compute_logits,
                                         uint32_t step_idx,
                                         uint32_t reset_eos) {
    const ct2vk_model_t* m = s->model;
    const ct2vk_header_t* h = &m->file.hdr;
    const ct2vk_dec_arena_t* da = &s->dec_arena;
    ct2vk_status_t st;

    uint32_t H_q  = h->dec_n_heads;
    uint32_t H_kv = h->dec_n_kv_heads;
    uint32_t HD   = h->dec_head_dim;
    float attn_scale = 1.0f / sqrtf((float)HD);

    /* 1. Embedding lookup: token_id (or GPU State[0]) -> da->x [1024] */
    {
        struct { uint32_t tid, D; } pce = {token_id, h->dec_d_model};
        ct2vk_vk_slice_t sl[3] = {m->dec_embed_w.data, da->argmax_id, da->x};
        if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->dec_pipes.embed_f16, sl, 3,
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
        int fused_qkv = (l->sa_qkv_w.dtype == CT2VK_DTYPE_Q4_G32_K8 && l->sa_qkv_w.data.size > 0u);
        if ((st = dec_norm_for_linear(s, &l->sa_norm, fused_qkv ? &l->sa_qkv_w : &l->sa_q_w)) != CT2VK_OK) return st;
        ct2vk_vk_barrier(&s->disp);

        ct2vk_vk_slice_t q_in, k_in, v_in;
        if (fused_qkv) {
            /* Single fused [2048, 1024] GEMV into da->tmp_a: [0..1023]=Q, [1024..1535]=K, [1536..2047]=V */
            if ((st = dispatch_dec_linear(s, &da->tmp_c, &l->sa_qkv_w, &da->tmp_a, 0.0f)) != CT2VK_OK) return st;
            VkDeviceSize q_bytes  = (VkDeviceSize)H_q  * HD * sizeof(float);
            VkDeviceSize kv_bytes = (VkDeviceSize)H_kv * HD * sizeof(float);
            q_in = subslice(da->tmp_a, 0u,                  q_bytes);
            k_in = subslice(da->tmp_a, q_bytes,             kv_bytes);
            v_in = subslice(da->tmp_a, q_bytes + kv_bytes,  kv_bytes);
        } else {
            if ((st = dispatch_dec_linear(s, &da->tmp_c, &l->sa_q_w, &da->tmp_a, 0.0f)) != CT2VK_OK) return st;
            if ((st = dispatch_dec_linear(s, &da->tmp_c, &l->sa_k_w, &da->tmp_b, 0.0f)) != CT2VK_OK) return st;
            if ((st = dispatch_dec_linear(s, &da->tmp_c, &l->sa_v_w, &da->tmp_d, 0.0f)) != CT2VK_OK) return st;
            q_in = da->tmp_a;
            k_in = da->tmp_b;
            v_in = da->tmp_d;
        }
        ct2vk_vk_barrier(&s->disp);

        /* Q: QK-Norm + RoPE(pos) -> tmp_c [8, 128]; K -> self_k[li][pos]; V -> self_v[li][pos] */
        {
            struct { uint32_t T, H, D, pos_off, norm, rope; float eps, theta; } pcq = {
                1u, H_q, HD, pos, 1u, 1u, h->dec_rms_eps, h->dec_rope_theta
            };
            ct2vk_vk_slice_t sq[3] = {q_in, l->sa_q_norm.data, da->tmp_c};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.head_norm_rope, sq, 3,
                                        &pcq, sizeof(pcq), 1u, H_q, 1u)) != CT2VK_OK) return st;

            struct { uint32_t H, D, pos, max_pos, norm, rope; float eps, theta; } pck = {
                H_kv, HD, pos, da->max_dec_pos, 1u, 1u, h->dec_rms_eps, h->dec_rope_theta
            };
            ct2vk_vk_slice_t sk[3] = {k_in, l->sa_k_norm.data, sk_layer};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->dec_pipes.dec_kv_write, sk, 3,
                                        &pck, sizeof(pck), H_kv, 1u, 1u)) != CT2VK_OK) return st;

            pck.norm = 0u;
            pck.rope = 0u;
            ct2vk_vk_slice_t sv[3] = {v_in, m->dummy_slice, sv_layer};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->dec_pipes.dec_kv_write, sv, 3,
                                        &pck, sizeof(pck), H_kv, 1u, 1u)) != CT2VK_OK) return st;
            ct2vk_vk_barrier(&s->disp);
        }

        /* GQA Flash-Decoding Self-Attention: Q(tmp_c), SelfK, SelfV -> tmp_a (or directly a_i8+s_a when split!) */
        {
            uint32_t seq_len = pos + 1u;
            uint32_t num_splits = (seq_len <= 64u) ? 1u : div_up(seq_len, 48u);
            if (num_splits > 8u) num_splits = 8u;
            struct { uint32_t Hq, Hkv, D, seq_len, kv_stride, num_splits; float scale; } pca = {
                H_q, H_kv, HD, seq_len, da->max_dec_pos, num_splits, attn_scale
            };
            ct2vk_vk_slice_t sa[7] = {da->tmp_c, sk_layer, sv_layer, da->tmp_a, da->attn_part_o, da->attn_part_ml, da->argmax_id};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->dec_pipes.dec_attn, sa, 7,
                                        &pca, sizeof(pca), H_q, num_splits, 1u)) != CT2VK_OK) return st;
            ct2vk_vk_barrier(&s->disp);
            int fused_quant = (num_splits > 1u &&
                               (l->sa_o_w.dtype == CT2VK_DTYPE_Q4_G32_K8 || l->sa_o_w.dtype == CT2VK_DTYPE_Q8_CH_K4) &&
                               (H_q * HD <= 1024u));
            if (fused_quant) {
                struct { uint32_t Hq, D, num_splits; } pcr = { H_q, HD, num_splits };
                ct2vk_vk_slice_t sr[5] = {da->attn_part_o, da->attn_part_ml, da->argmax_id, da->a_i8, da->s_a};
                if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->dec_pipes.dec_attn_reduce_quant, sr, 5,
                                            &pcr, sizeof(pcr), 1u, 1u, 1u)) != CT2VK_OK) return st;
                ct2vk_vk_barrier(&s->disp);
            } else {
                if (num_splits > 1u) {
                    struct { uint32_t Hq, D, num_splits; } pcr = { H_q, HD, num_splits };
                    ct2vk_vk_slice_t sr[3] = {da->attn_part_o, da->attn_part_ml, da->tmp_a};
                    if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->dec_pipes.dec_attn_reduce, sr, 3,
                                                &pcr, sizeof(pcr), H_q, 1u, 1u)) != CT2VK_OK) return st;
                    ct2vk_vk_barrier(&s->disp);
                }
                if ((st = dec_quant_if_needed(s, &da->tmp_a, &l->sa_o_w, h->dec_d_model)) != CT2VK_OK) return st;
            }
        }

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
            uint32_t num_splits = (enc_T <= 64u) ? 1u : div_up(enc_T, 48u);
            if (num_splits > 8u) num_splits = 8u;
            struct { uint32_t Hq, Hkv, D, seq_len, kv_stride, num_splits; float scale; } pca = {
                H_q, H_q, HD, enc_T, enc_T, num_splits, attn_scale
            };
            ct2vk_vk_slice_t sc[7] = {da->tmp_c, ck_layer, cv_layer, da->tmp_a, da->attn_part_o, da->attn_part_ml, da->argmax_id};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->dec_pipes.dec_attn, sc, 7,
                                        &pca, sizeof(pca), H_q, num_splits, 1u)) != CT2VK_OK) return st;
            ct2vk_vk_barrier(&s->disp);
            int fused_quant = (num_splits > 1u &&
                               (l->ca_o_w.dtype == CT2VK_DTYPE_Q4_G32_K8 || l->ca_o_w.dtype == CT2VK_DTYPE_Q8_CH_K4) &&
                               (H_q * HD <= 1024u));
            if (fused_quant) {
                struct { uint32_t Hq, D, num_splits; } pcr = { H_q, HD, num_splits };
                ct2vk_vk_slice_t sr[5] = {da->attn_part_o, da->attn_part_ml, da->argmax_id, da->a_i8, da->s_a};
                if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->dec_pipes.dec_attn_reduce_quant, sr, 5,
                                            &pcr, sizeof(pcr), 1u, 1u, 1u)) != CT2VK_OK) return st;
                ct2vk_vk_barrier(&s->disp);
            } else {
                if (num_splits > 1u) {
                    struct { uint32_t Hq, D, num_splits; } pcr = { H_q, HD, num_splits };
                    ct2vk_vk_slice_t sr[3] = {da->attn_part_o, da->attn_part_ml, da->tmp_a};
                    if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->dec_pipes.dec_attn_reduce, sr, 3,
                                                &pcr, sizeof(pcr), H_q, 1u, 1u)) != CT2VK_OK) return st;
                    ct2vk_vk_barrier(&s->disp);
                }
                if ((st = dec_quant_if_needed(s, &da->tmp_a, &l->ca_o_w, h->dec_d_model)) != CT2VK_OK) return st;
            }
        }

        if ((st = dispatch_dec_linear(s, &da->tmp_a, &l->ca_o_w, &da->x, 1.0f)) != CT2VK_OK) return st;
        ct2vk_vk_barrier(&s->disp);

        /* --- 2c. SwiGLU FFN --- */
        int fused_gu = (l->ffn_gu_w.dtype == CT2VK_DTYPE_Q4_G32_K8 && l->ffn_gu_w.data.size > 0u);
        if ((st = dec_norm_for_linear(s, &l->ffn_norm, fused_gu ? &l->ffn_gu_w : &l->ffn_gate_w)) != CT2VK_OK) return st;
        ct2vk_vk_barrier(&s->disp);

        ct2vk_vk_slice_t g_in, u_in;
        if (fused_gu) {
            if ((st = dispatch_dec_linear(s, &da->tmp_c, &l->ffn_gu_w, &da->tmp_gu, 0.0f)) != CT2VK_OK) return st;
            VkDeviceSize ff_bytes = (VkDeviceSize)h->dec_d_ff * sizeof(float);
            g_in = subslice(da->tmp_gu, 0u,       ff_bytes);
            u_in = subslice(da->tmp_gu, ff_bytes, ff_bytes);
        } else {
            if ((st = dispatch_dec_linear(s, &da->tmp_c, &l->ffn_gate_w, &da->tmp_a, 0.0f)) != CT2VK_OK) return st;
            if ((st = dispatch_dec_linear(s, &da->tmp_c, &l->ffn_up_w,   &da->tmp_b, 0.0f)) != CT2VK_OK) return st;
            g_in = da->tmp_a;
            u_in = da->tmp_b;
        }
        ct2vk_vk_barrier(&s->disp);

        if (l->ffn_down_w.dtype == CT2VK_DTYPE_Q4_G32_K8) {
            struct { uint32_t M, D, interleaved; } pcs = {1u, h->dec_d_ff, 0u};
            ct2vk_vk_slice_t ss[4] = {g_in, u_in, da->a_i8, da->s_a};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.swiglu_quant_i8, ss, 4,
                                        &pcs, sizeof(pcs), 1u, 1u, 1u)) != CT2VK_OK) return st;
        } else {
            uint32_t tot = h->dec_d_ff;
            ct2vk_vk_slice_t ss[2] = {g_in, u_in};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.swiglu_f32, ss, 2,
                                        &tot, sizeof(tot), div_up(tot, 256u), 1u, 1u)) != CT2VK_OK) return st;
        }
        ct2vk_vk_barrier(&s->disp);

        if ((st = dispatch_dec_linear(s, &da->tmp_a, &l->ffn_down_w, &da->x, 1.0f)) != CT2VK_OK) return st;
        ct2vk_vk_barrier(&s->disp);
    }

    if (!compute_logits) return CT2VK_OK;

    /* 3. Final RMSNorm -> W8A8 DP4A LM Head -> GPU Argmax (updates GPU decode State) */
    if ((st = dec_norm_for_linear(s, &m->dec_final_norm, &m->dec_lm_head_w)) != CT2VK_OK) return st;
    ct2vk_vk_barrier(&s->disp);

    if ((st = dispatch_dec_linear(s, &da->tmp_c, &m->dec_lm_head_w, &da->logits, 0.0f)) != CT2VK_OK) return st;
    ct2vk_vk_barrier(&s->disp);

    {
        struct { uint32_t N, step_idx, eos_id, reset_eos; } pca = {
            h->vocab_size, step_idx, h->eos_token_id, reset_eos
        };
        ct2vk_vk_slice_t sl[2] = {da->logits, da->argmax_id};
        if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->dec_pipes.argmax_f32, sl, 2,
                                    &pca, sizeof(pca), 1u, 1u, 1u)) != CT2VK_OK) return st;
        ct2vk_vk_barrier(&s->disp);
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

    /* 1. Precompute all 8 layers of Cross-Attention K/V asynchronously */
    if ((st = precompute_cross_kv(s, enc_T)) != CT2VK_OK) return st;

    /* 2. Batched prompt prefill + chained first decode steps in ONE command buffer!
     *    Clear GPU State[1] (eos_flag = 0) before prompt prefill so post-EOS early-exit is armed cleanly. */
    uint32_t first_batch = 8u;
    if (first_batch > max_new_tokens) first_batch = max_new_tokens;
    if (first_batch > (da->max_dec_pos - prompt_len)) first_batch = da->max_dec_pos - prompt_len;
    if (first_batch == 0u) first_batch = 1u;

    if ((st = ct2vk_vk_begin(&m->vk, &s->disp)) != CT2VK_OK) return st;
    ct2vk_vk_fill_u32(&s->disp, da->argmax_id, 0u, 8u, 0u);
    for (uint32_t p = 0u; p < prompt_len; ++p) {
        int want_logits = (p + 1u == prompt_len) ? 1 : 0;
        if ((st = record_decode_step(s, prompt_ids[p], p, enc_T, want_logits, 0u, 1u)) != CT2VK_OK) return st;
    }
    for (uint32_t k = 1u; k < first_batch; ++k) {
        if ((st = record_decode_step(s, 0xFFFFFFFFu, prompt_len + k - 1u, enc_T, 1, k, 0u)) != CT2VK_OK) return st;
    }
    if ((st = ct2vk_vk_flush(&m->vk, &s->disp)) != CT2VK_OK) return st;

    uint32_t batch_toks[16];
    if ((st = ct2vk_vk_download_slice(&m->vk, s->disp.cmd_pool, &s->io_staging,
                                      &s->arena_buf, da->argmax_id.offset + 2u * sizeof(uint32_t),
                                      batch_toks, first_batch * sizeof(uint32_t))) != CT2VK_OK) {
        return st;
    }

    uint32_t generated = 0u;
    int hit_eos = 0;
    for (uint32_t k = 0u; k < first_batch; ++k) {
        if (batch_toks[k] == h->eos_token_id) {
            hit_eos = 1;
            break;
        }
        out_tokens[generated++] = batch_toks[k];
    }

    /* 3. GPU-batched autoregressive greedy decode loop (12 tokens/fence; post-EOS steps exit at line 1!) */
    uint32_t pos = prompt_len + first_batch - 1u;
    while (!hit_eos && generated < max_new_tokens && pos < da->max_dec_pos) {
        uint32_t batch = 12u;
        uint32_t rem_toks = max_new_tokens - generated;
        uint32_t rem_pos  = da->max_dec_pos - pos;
        if (batch > rem_toks) batch = rem_toks;
        if (batch > rem_pos)  batch = rem_pos;

        if ((st = ct2vk_vk_begin(&m->vk, &s->disp)) != CT2VK_OK) return st;
        for (uint32_t k = 0u; k < batch; ++k) {
            if ((st = record_decode_step(s, 0xFFFFFFFFu, pos + k, enc_T, 1, k, (k == 0u) ? 1u : 0u)) != CT2VK_OK) {
                return st;
            }
        }
        if ((st = ct2vk_vk_flush(&m->vk, &s->disp)) != CT2VK_OK) return st;

        if ((st = ct2vk_vk_download_slice(&m->vk, s->disp.cmd_pool, &s->io_staging,
                                          &s->arena_buf, da->argmax_id.offset + 2u * sizeof(uint32_t),
                                          batch_toks, batch * sizeof(uint32_t))) != CT2VK_OK) {
            return st;
        }

        for (uint32_t k = 0u; k < batch; ++k) {
            if (batch_toks[k] == h->eos_token_id) {
                hit_eos = 1;
                break;
            }
            out_tokens[generated++] = batch_toks[k];
        }
        pos += batch;
    }

    *out_count = generated;
    if (out_decode_ms) *out_decode_ms = pal_time_now_ms() - t_start;
    return CT2VK_OK;
}
