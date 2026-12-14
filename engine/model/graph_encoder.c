#include "model_internal.h"
#include "../pal/pal.h"

/* Embedded SPIR-V shader headers generated at build time */
#include "spv_conv2d_pw_silu.h"
#include "spv_conv2d_s2.h"
#include "spv_dw_conv1d_silu.h"
#include "spv_enc_attn.h"
#include "spv_gemm_f16_f32.h"
#include "spv_gemm_w4a8_g32_dp4a.h"
#include "spv_glu.h"
#include "spv_head_norm_rope.h"
#include "spv_quant_f32_i8.h"
#include "spv_rmsnorm_f32.h"
#include "spv_rmsnorm_quant_i8.h"
#include "spv_swiglu_f32.h"
#include "spv_swiglu_quant_i8.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t div_up(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

static VkDeviceSize align_up256(VkDeviceSize v) {
    return (v + 255u) & ~(VkDeviceSize)255u;
}

static uint32_t conv_s2_out_len(uint32_t len) {
    /* k=3, pad=1, stride=2: floor((len + 2 - 3)/2) + 1 = (len - 1)/2 + 1 */
    return (len > 0u) ? (((len - 1u) >> 1u) + 1u) : 0u;
}

ct2vk_status_t ct2vk_upload_named_tensor(ct2vk_model_t* m,
                                         VkCommandPool cmd_pool,
                                         const char* name,
                                         ct2vk_gpu_tensor_t* out_t) {
    ct2vk_tensor_view_t v;
    if (!ct2vk_file_find_tensor(&m->file, name, &v)) {
        return CT2VK_ERR_BAD_FORMAT;
    }
    memset(out_t, 0, sizeof(*out_t));
    out_t->dtype = (ct2vk_dtype_t)v.entry->dtype;
    memcpy(out_t->shape, v.entry->shape, sizeof(out_t->shape));

    ct2vk_status_t st = ct2vk_vk_weight_pool_upload(
        &m->vk, &m->wpool, cmd_pool, v.data, (VkDeviceSize)v.entry->data_bytes, &out_t->data);
    if (st != CT2VK_OK) return st;

    if (v.scales && v.entry->scale_bytes > 0u) {
        st = ct2vk_vk_weight_pool_upload(
            &m->vk, &m->wpool, cmd_pool, v.scales, (VkDeviceSize)v.entry->scale_bytes, &out_t->scales);
        if (st != CT2VK_OK) return st;
    }
    return CT2VK_OK;
}

ct2vk_status_t ct2vk_encoder_init_model(ct2vk_model_t* m, VkCommandPool cmd_pool) {
    ct2vk_status_t st;
    const ct2vk_vk_ctx_t* vk = &m->vk;
    ct2vk_enc_pipelines_t* p = &m->enc_pipes;

    /* 1. Build compute pipelines from embedded SPIR-V */
    if ((st = ct2vk_vk_create_pipeline(vk, spv_conv2d_s2_words, spv_conv2d_s2_bytes, 4, 36, 0, &p->conv2d_s2)) != CT2VK_OK) return st;
    if ((st = ct2vk_vk_create_pipeline(vk, spv_conv2d_pw_silu_words, spv_conv2d_pw_silu_bytes, 4, 20, 0, &p->conv2d_pw_silu)) != CT2VK_OK) return st;
    if ((st = ct2vk_vk_create_pipeline(vk, spv_gemm_f16_f32_words, spv_gemm_f16_f32_bytes, 4, 20, 0, &p->gemm_f16_f32)) != CT2VK_OK) return st;
    if ((st = ct2vk_vk_create_pipeline(vk, spv_gemm_w4a8_g32_dp4a_words, spv_gemm_w4a8_g32_dp4a_bytes, 6, 20, 0, &p->gemm_w4a8_g32)) != CT2VK_OK) return st;
    if ((st = ct2vk_vk_create_pipeline(vk, spv_rmsnorm_f32_words, spv_rmsnorm_f32_bytes, 3, 12, 0, &p->rmsnorm_f32)) != CT2VK_OK) return st;
    if ((st = ct2vk_vk_create_pipeline(vk, spv_rmsnorm_quant_i8_words, spv_rmsnorm_quant_i8_bytes, 4, 12, 0, &p->rmsnorm_quant_i8)) != CT2VK_OK) return st;
    if ((st = ct2vk_vk_create_pipeline(vk, spv_quant_f32_i8_words, spv_quant_f32_i8_bytes, 3, 8, 0, &p->quant_f32_i8)) != CT2VK_OK) return st;
    if ((st = ct2vk_vk_create_pipeline(vk, spv_swiglu_f32_words, spv_swiglu_f32_bytes, 2, 4, 0, &p->swiglu_f32)) != CT2VK_OK) return st;
    if ((st = ct2vk_vk_create_pipeline(vk, spv_swiglu_quant_i8_words, spv_swiglu_quant_i8_bytes, 4, 8, 0, &p->swiglu_quant_i8)) != CT2VK_OK) return st;
    if ((st = ct2vk_vk_create_pipeline(vk, spv_head_norm_rope_words, spv_head_norm_rope_bytes, 3, 32, 0, &p->head_norm_rope)) != CT2VK_OK) return st;
    if ((st = ct2vk_vk_create_pipeline(vk, spv_enc_attn_words, spv_enc_attn_bytes, 4, 16, 0, &p->enc_attn)) != CT2VK_OK) return st;
    if ((st = ct2vk_vk_create_pipeline(vk, spv_glu_words, spv_glu_bytes, 2, 8, 0, &p->glu)) != CT2VK_OK) return st;
    if ((st = ct2vk_vk_create_pipeline(vk, spv_dw_conv1d_silu_words, spv_dw_conv1d_silu_bytes, 4, 12, 0, &p->dw_conv1d_silu)) != CT2VK_OK) return st;

    /* 2. Upload 256B zero dummy slice for optional bias/norm bindings */
    uint8_t zeros[256];
    memset(zeros, 0, sizeof(zeros));
    if ((st = ct2vk_vk_weight_pool_upload(vk, &m->wpool, cmd_pool, zeros, sizeof(zeros), &m->dummy_slice)) != CT2VK_OK) {
        return st;
    }

    /* 3. Upload pre_encode weights */
    ct2vk_enc_pre_weights_t* pre = &m->enc_pre;
    if ((st = ct2vk_upload_named_tensor(m, cmd_pool, "enc.pre.conv0.w", &pre->conv0_w)) != CT2VK_OK) return st;
    if ((st = ct2vk_upload_named_tensor(m, cmd_pool, "enc.pre.conv0.b", &pre->conv0_b)) != CT2VK_OK) return st;
    if ((st = ct2vk_upload_named_tensor(m, cmd_pool, "enc.pre.conv2.w", &pre->conv2_w)) != CT2VK_OK) return st;
    if ((st = ct2vk_upload_named_tensor(m, cmd_pool, "enc.pre.conv2.b", &pre->conv2_b)) != CT2VK_OK) return st;
    if ((st = ct2vk_upload_named_tensor(m, cmd_pool, "enc.pre.conv3.w", &pre->conv3_w)) != CT2VK_OK) return st;
    if ((st = ct2vk_upload_named_tensor(m, cmd_pool, "enc.pre.conv3.b", &pre->conv3_b)) != CT2VK_OK) return st;
    if ((st = ct2vk_upload_named_tensor(m, cmd_pool, "enc.pre.conv5.w", &pre->conv5_w)) != CT2VK_OK) return st;
    if ((st = ct2vk_upload_named_tensor(m, cmd_pool, "enc.pre.conv5.b", &pre->conv5_b)) != CT2VK_OK) return st;
    if ((st = ct2vk_upload_named_tensor(m, cmd_pool, "enc.pre.conv6.w", &pre->conv6_w)) != CT2VK_OK) return st;
    if ((st = ct2vk_upload_named_tensor(m, cmd_pool, "enc.pre.conv6.b", &pre->conv6_b)) != CT2VK_OK) return st;
    if ((st = ct2vk_upload_named_tensor(m, cmd_pool, "enc.pre.out.w",   &pre->out_w))   != CT2VK_OK) return st;
    if ((st = ct2vk_upload_named_tensor(m, cmd_pool, "enc.pre.out.b",   &pre->out_b))   != CT2VK_OK) return st;

    /* 4. Upload all Conformer layers */
    uint32_t nl = m->file.hdr.enc_n_layers;
    m->enc_layers = (ct2vk_enc_layer_weights_t*)calloc(nl, sizeof(ct2vk_enc_layer_weights_t));
    if (!m->enc_layers) return CT2VK_ERR_OOM;

    char key[64];
    for (uint32_t i = 0; i < nl; ++i) {
        ct2vk_enc_layer_weights_t* l = &m->enc_layers[i];
#define LOAD_L(field, suffix) do { \
    snprintf(key, sizeof(key), "enc.%u.%s", i, suffix); \
    if ((st = ct2vk_upload_named_tensor(m, cmd_pool, key, &l->field)) != CT2VK_OK) return st; \
} while (0)
        LOAD_L(norm_ff1,    "norm_ff1.w");
        LOAD_L(ff1_gate_w,  "ff1.gate.w");
        LOAD_L(ff1_gate_b,  "ff1.gate.b");
        LOAD_L(ff1_up_w,    "ff1.up.w");
        LOAD_L(ff1_up_b,    "ff1.up.b");
        LOAD_L(ff1_down_w,  "ff1.down.w");
        LOAD_L(ff1_down_b,  "ff1.down.b");

        LOAD_L(norm_attn,   "norm_attn.w");
        LOAD_L(attn_q_norm, "attn.q_norm.w");
        LOAD_L(attn_k_norm, "attn.k_norm.w");
        LOAD_L(attn_q_w,    "attn.q.w");
        LOAD_L(attn_k_w,    "attn.k.w");
        LOAD_L(attn_v_w,    "attn.v.w");
        LOAD_L(attn_o_w,    "attn.o.w");
        LOAD_L(attn_o_b,    "attn.o.b");

        LOAD_L(norm_conv,   "norm_conv.w");
        LOAD_L(conv_pw1_w,  "conv.pw1.w");
        LOAD_L(conv_pw1_b,  "conv.pw1.b");
        LOAD_L(conv_dw_w,   "conv.dw.w");
        LOAD_L(conv_dw_b,   "conv.dw.b");
        LOAD_L(conv_pw2_w,  "conv.pw2.w");
        LOAD_L(conv_pw2_b,  "conv.pw2.b");

        LOAD_L(norm_ff2,    "norm_ff2.w");
        LOAD_L(ff2_gate_w,  "ff2.gate.w");
        LOAD_L(ff2_gate_b,  "ff2.gate.b");
        LOAD_L(ff2_up_w,    "ff2.up.w");
        LOAD_L(ff2_up_b,    "ff2.up.b");
        LOAD_L(ff2_down_w,  "ff2.down.w");
        LOAD_L(ff2_down_b,  "ff2.down.b");
#undef LOAD_L
    }

    if ((st = ct2vk_upload_named_tensor(m, cmd_pool, "enc.final_norm.w", &m->enc_final_norm)) != CT2VK_OK) return st;
    if ((st = ct2vk_upload_named_tensor(m, cmd_pool, "enc.bridge.w",     &m->enc_bridge_w))   != CT2VK_OK) return st;
    return CT2VK_OK;
}

void ct2vk_encoder_destroy_model(ct2vk_model_t* m) {
    if (!m) return;
    free(m->enc_layers);
    m->enc_layers = NULL;

    const ct2vk_vk_ctx_t* vk = &m->vk;
    ct2vk_enc_pipelines_t* p = &m->enc_pipes;
    ct2vk_vk_destroy_pipeline(vk, &p->conv2d_s2);
    ct2vk_vk_destroy_pipeline(vk, &p->conv2d_pw_silu);
    ct2vk_vk_destroy_pipeline(vk, &p->gemm_f16_f32);
    ct2vk_vk_destroy_pipeline(vk, &p->gemm_w4a8_g32);
    ct2vk_vk_destroy_pipeline(vk, &p->rmsnorm_f32);
    ct2vk_vk_destroy_pipeline(vk, &p->rmsnorm_quant_i8);
    ct2vk_vk_destroy_pipeline(vk, &p->quant_f32_i8);
    ct2vk_vk_destroy_pipeline(vk, &p->swiglu_f32);
    ct2vk_vk_destroy_pipeline(vk, &p->swiglu_quant_i8);
    ct2vk_vk_destroy_pipeline(vk, &p->head_norm_rope);
    ct2vk_vk_destroy_pipeline(vk, &p->enc_attn);
    ct2vk_vk_destroy_pipeline(vk, &p->glu);
    ct2vk_vk_destroy_pipeline(vk, &p->dw_conv1d_silu);
}

ct2vk_status_t ct2vk_session_init_arenas(ct2vk_session_t* s) {
    const ct2vk_model_t* m = s->model;
    const ct2vk_header_t* h = &m->file.hdr;
    ct2vk_enc_arena_t* a = &s->enc_arena;
    ct2vk_dec_arena_t* d = &s->dec_arena;

    uint32_t max_sec = (m->max_audio_sec > 0u) ? m->max_audio_sec : (uint32_t)ceilf(h->max_chunk_sec);
    uint32_t max_samples = max_sec * h->sample_rate;
    uint32_t max_mel_T = max_samples / h->hop_length + 4u;
    uint32_t t0_max = conv_s2_out_len(max_mel_T);
    uint32_t t1_max = conv_s2_out_len(t0_max);
    uint32_t t2_max = conv_s2_out_len(t1_max);
    uint32_t max_T = t2_max + 4u;
    uint32_t max_dec_pos = 1024u;
    if (max_dec_pos > h->dec_max_pos) max_dec_pos = h->dec_max_pos;

    a->max_mel_frames = max_mel_T;
    a->max_enc_frames = max_T;
    d->max_dec_pos = max_dec_pos;

    /* Compute static 256B-aligned offsets (persistent base + overlaid union for pre_encode / Conformer / Decoder) */
    VkDeviceSize off = 0;

    VkDeviceSize sz_x       = align_up256((VkDeviceSize)max_T * h->enc_d_model * sizeof(float));
    VkDeviceSize sz_enc_out = align_up256((VkDeviceSize)max_T * h->dec_d_model * sizeof(float));
    VkDeviceSize sz_mel_in  = align_up256((VkDeviceSize)max_mel_T * h->enc_n_mels * sizeof(float));

    VkDeviceSize off_x = off; off += sz_x;
    VkDeviceSize off_enc_out = off; off += sz_enc_out;
    VkDeviceSize off_mel_in = off; off += sz_mel_in;
    VkDeviceSize union_base = off;

    /* Union A: pre_encode ping-pong */
    uint32_t f0 = h->enc_n_mels / 2u;
    uint32_t f1 = f0 / 2u;
    VkDeviceSize sz_pre_a = align_up256((VkDeviceSize)t0_max * h->enc_sub_channels * f0 * sizeof(float));
    VkDeviceSize sz_pre_b = align_up256((VkDeviceSize)t1_max * h->enc_sub_channels * f1 * sizeof(float));
    VkDeviceSize off_pre_a = union_base;
    VkDeviceSize off_pre_b = union_base + sz_pre_a;
    VkDeviceSize union_a_end = off_pre_b + sz_pre_b;

    /* Union B: Conformer layer scratch */
    VkDeviceSize off_b = union_base;
    VkDeviceSize sz_ai8  = align_up256((VkDeviceSize)max_T * h->enc_d_ff * sizeof(int8_t));
    VkDeviceSize sz_sa   = align_up256((VkDeviceSize)max_T * sizeof(float));
    VkDeviceSize sz_tmpf = align_up256((VkDeviceSize)max_T * h->enc_d_ff * sizeof(float));
    VkDeviceSize sz_tmpd = align_up256((VkDeviceSize)max_T * h->enc_d_model * sizeof(float));

    VkDeviceSize off_ai8  = off_b; off_b += sz_ai8;
    VkDeviceSize off_sa   = off_b; off_b += sz_sa;
    VkDeviceSize off_tmpa = off_b; off_b += sz_tmpf;
    VkDeviceSize off_tmpb = off_b; off_b += sz_tmpf;
    VkDeviceSize off_tmpc = off_b; off_b += sz_tmpd;
    VkDeviceSize off_tmpd = off_b; off_b += sz_tmpd;
    VkDeviceSize off_tmpe = off_b; off_b += sz_tmpd;
    VkDeviceSize union_b_end = off_b;

    /* Union C: Decoder KV caches + single-token scratch (overlaps Union A & B, never overlaps enc_out!) */
    VkDeviceSize off_c = union_base;
    VkDeviceSize cross_layer_sz = align_up256((VkDeviceSize)h->dec_n_heads * max_T * h->dec_head_dim * sizeof(float));
    VkDeviceSize self_layer_sz  = align_up256((VkDeviceSize)h->dec_n_kv_heads * max_dec_pos * h->dec_head_dim * sizeof(float));
    VkDeviceSize sz_ck  = cross_layer_sz * h->dec_n_layers;
    VkDeviceSize sz_sk  = self_layer_sz  * h->dec_n_layers;
    VkDeviceSize sz_ei8 = align_up256((VkDeviceSize)max_T * h->dec_d_model * sizeof(int8_t));
    VkDeviceSize sz_esa = align_up256((VkDeviceSize)max_T * sizeof(float));
    VkDeviceSize sz_kvt = align_up256((VkDeviceSize)max_T * h->dec_d_model * sizeof(float));
    VkDeviceSize sz_dx  = align_up256((VkDeviceSize)h->dec_d_model * sizeof(float));
    VkDeviceSize sz_di8 = align_up256((VkDeviceSize)h->dec_d_ff * sizeof(int8_t));
    VkDeviceSize sz_dsa = align_up256(sizeof(float));
    VkDeviceSize sz_dff = align_up256((VkDeviceSize)h->dec_d_ff * sizeof(float));
    VkDeviceSize sz_log = align_up256((VkDeviceSize)h->vocab_size * sizeof(float));
    VkDeviceSize sz_arg = align_up256(sizeof(uint32_t));

    VkDeviceSize off_ck   = off_c; off_c += sz_ck;
    VkDeviceSize off_cv   = off_c; off_c += sz_ck;
    VkDeviceSize off_sk   = off_c; off_c += sz_sk;
    VkDeviceSize off_sv   = off_c; off_c += sz_sk;
    VkDeviceSize off_ei8  = off_c; off_c += sz_ei8;
    VkDeviceSize off_esa  = off_c; off_c += sz_esa;
    VkDeviceSize off_kvt  = off_c; off_c += sz_kvt;
    VkDeviceSize off_dx   = off_c; off_c += sz_dx;
    VkDeviceSize off_di8  = off_c; off_c += sz_di8;
    VkDeviceSize off_dsa  = off_c; off_c += sz_dsa;
    VkDeviceSize off_dta  = off_c; off_c += sz_dff;
    VkDeviceSize off_dtb  = off_c; off_c += sz_dff;
    VkDeviceSize off_dtc  = off_c; off_c += sz_dx;
    VkDeviceSize off_dtd  = off_c; off_c += sz_dx;
    VkDeviceSize off_log  = off_c; off_c += sz_log;
    VkDeviceSize off_arg  = off_c; off_c += sz_arg;
    VkDeviceSize union_c_end = off_c;

    VkDeviceSize total_arena = union_a_end;
    if (union_b_end > total_arena) total_arena = union_b_end;
    if (union_c_end > total_arena) total_arena = union_c_end;

    ct2vk_status_t st = ct2vk_vk_buf_create(
        &m->vk, total_arena,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        1, 0, &s->arena_buf);
    if (st != CT2VK_OK) return st;

    if (!s->arena_buf.mapped) {
        VkDeviceSize stg_sz = (sz_mel_in > sz_x) ? sz_mel_in : sz_x;
        st = ct2vk_vk_buf_create(
            &m->vk, stg_sz,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            0, 1, &s->io_staging);
        if (st != CT2VK_OK) {
            ct2vk_vk_buf_destroy(&m->vk, &s->arena_buf);
            return st;
        }
    }

    VkBuffer b = s->arena_buf.buffer;
    a->x       = (ct2vk_vk_slice_t){b, off_x,       sz_x};
    a->enc_out = (ct2vk_vk_slice_t){b, off_enc_out, sz_enc_out};
    a->mel_in  = (ct2vk_vk_slice_t){b, off_mel_in,  sz_mel_in};
    a->pre_a   = (ct2vk_vk_slice_t){b, off_pre_a,   sz_pre_a};
    a->pre_b   = (ct2vk_vk_slice_t){b, off_pre_b,   sz_pre_b};
    a->a_i8    = (ct2vk_vk_slice_t){b, off_ai8,     sz_ai8};
    a->s_a     = (ct2vk_vk_slice_t){b, off_sa,      sz_sa};
    a->tmp_a   = (ct2vk_vk_slice_t){b, off_tmpa,    sz_tmpf};
    a->tmp_b   = (ct2vk_vk_slice_t){b, off_tmpb,    sz_tmpf};
    a->tmp_c   = (ct2vk_vk_slice_t){b, off_tmpc,    sz_tmpd};
    a->tmp_d   = (ct2vk_vk_slice_t){b, off_tmpd,    sz_tmpd};
    a->tmp_e   = (ct2vk_vk_slice_t){b, off_tmpe,    sz_tmpd};

    d->cross_layer_bytes = cross_layer_sz;
    d->self_layer_bytes  = self_layer_sz;
    d->cross_k   = (ct2vk_vk_slice_t){b, off_ck,  sz_ck};
    d->cross_v   = (ct2vk_vk_slice_t){b, off_cv,  sz_ck};
    d->self_k    = (ct2vk_vk_slice_t){b, off_sk,  sz_sk};
    d->self_v    = (ct2vk_vk_slice_t){b, off_sv,  sz_sk};
    d->enc_i8    = (ct2vk_vk_slice_t){b, off_ei8, sz_ei8};
    d->enc_sa    = (ct2vk_vk_slice_t){b, off_esa, sz_esa};
    d->kv_tmp    = (ct2vk_vk_slice_t){b, off_kvt, sz_kvt};
    d->x         = (ct2vk_vk_slice_t){b, off_dx,  sz_dx};
    d->a_i8      = (ct2vk_vk_slice_t){b, off_di8, sz_di8};
    d->s_a       = (ct2vk_vk_slice_t){b, off_dsa, sz_dsa};
    d->tmp_a     = (ct2vk_vk_slice_t){b, off_dta, sz_dff};
    d->tmp_b     = (ct2vk_vk_slice_t){b, off_dtb, sz_dff};
    d->tmp_c     = (ct2vk_vk_slice_t){b, off_dtc, sz_dx};
    d->tmp_d     = (ct2vk_vk_slice_t){b, off_dtd, sz_dx};
    d->logits    = (ct2vk_vk_slice_t){b, off_log, sz_log};
    d->argmax_id = (ct2vk_vk_slice_t){b, off_arg, sz_arg};

    /* 1280 descriptor sets fits 6-token Decoder prompt prefill in a single command buffer */
    st = ct2vk_vk_dispatcher_init(&m->vk, 1280u, &s->disp);
    if (st != CT2VK_OK) {
        ct2vk_session_destroy_arenas(s);
        return st;
    }
    return CT2VK_OK;
}

void ct2vk_session_destroy_arenas(ct2vk_session_t* s) {
    if (!s || !s->model) return;
    ct2vk_vk_dispatcher_destroy(&s->model->vk, &s->disp);
    ct2vk_vk_buf_destroy(&s->model->vk, &s->io_staging);
    ct2vk_vk_buf_destroy(&s->model->vk, &s->arena_buf);
}

ct2vk_status_t ct2vk_encoder_init_session(ct2vk_session_t* s) {
    return ct2vk_session_init_arenas(s);
}

void ct2vk_encoder_destroy_session(ct2vk_session_t* s) {
    ct2vk_session_destroy_arenas(s);
}

/* Dispatch either Q4_G32_N8 DP4A GEMM (from a_i8/s_a) or F16_REF GEMM (from f32_in). */
static ct2vk_status_t dispatch_linear(ct2vk_session_t* s,
                                      const ct2vk_vk_slice_t* f32_in,
                                      const ct2vk_gpu_tensor_t* w,
                                      const ct2vk_gpu_tensor_t* bias,
                                      const ct2vk_vk_slice_t* out,
                                      uint32_t M,
                                      float res_scale) {
    const ct2vk_model_t* m = s->model;
    const ct2vk_enc_arena_t* a = &s->enc_arena;
    uint32_t N = w->shape[0];
    uint32_t K = w->shape[1];
    uint32_t has_bias = bias ? 1u : 0u;
    ct2vk_vk_slice_t b_slice = bias ? bias->data : m->dummy_slice;

    struct {
        uint32_t M, N, K, has_bias;
        float    res_scale;
    } pc = {M, N, K, has_bias, res_scale};

    if (w->dtype == CT2VK_DTYPE_Q4_G32_N8) {
        ct2vk_vk_slice_t slices[6] = {a->a_i8, a->s_a, w->data, w->scales, b_slice, *out};
        return ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.gemm_w4a8_g32,
                                 slices, 6, &pc, sizeof(pc),
                                 div_up(N, 64u), div_up(M, 32u), 1u);
    }

    if (w->dtype == CT2VK_DTYPE_F16) {
        ct2vk_vk_slice_t slices[4] = {*f32_in, w->data, b_slice, *out};
        return ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.gemm_f16_f32,
                                 slices, 4, &pc, sizeof(pc),
                                 div_up(N, 32u), div_up(M, 32u), 1u);
    }

    return CT2VK_ERR_BAD_FORMAT;
}

/* Dispatch RMSNorm (fused with INT8 quant if next linear is Q4, else FP32 into tmp_c). */
static ct2vk_status_t dispatch_norm_for_linear(ct2vk_session_t* s,
                                               const ct2vk_vk_slice_t* x_in,
                                               const ct2vk_gpu_tensor_t* norm_w,
                                               const ct2vk_gpu_tensor_t* next_w,
                                               const ct2vk_vk_slice_t* f32_out,
                                               uint32_t M,
                                               uint32_t D) {
    const ct2vk_model_t* m = s->model;
    const ct2vk_enc_arena_t* a = &s->enc_arena;
    struct { uint32_t M, D; float eps; } pc = {M, D, m->file.hdr.enc_rms_eps};

    if (next_w->dtype == CT2VK_DTYPE_Q4_G32_N8) {
        ct2vk_vk_slice_t slices[4] = {*x_in, norm_w->data, a->a_i8, a->s_a};
        return ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.rmsnorm_quant_i8,
                                 slices, 4, &pc, sizeof(pc), M, 1u, 1u);
    } else {
        ct2vk_vk_slice_t slices[3] = {*x_in, norm_w->data, *f32_out};
        return ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.rmsnorm_f32,
                                 slices, 3, &pc, sizeof(pc), M, 1u, 1u);
    }
}

static ct2vk_status_t dispatch_quant_if_needed(ct2vk_session_t* s,
                                               const ct2vk_vk_slice_t* f32_in,
                                               const ct2vk_gpu_tensor_t* next_w,
                                               uint32_t M,
                                               uint32_t D) {
    if (next_w->dtype != CT2VK_DTYPE_Q4_G32_N8) return CT2VK_OK;
    const ct2vk_model_t* m = s->model;
    const ct2vk_enc_arena_t* a = &s->enc_arena;
    struct { uint32_t M, D; } pc = {M, D};
    ct2vk_vk_slice_t slices[3] = {*f32_in, a->a_i8, a->s_a};
    ct2vk_status_t st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.quant_f32_i8,
                                          slices, 3, &pc, sizeof(pc), M, 1u, 1u);
    if (st == CT2VK_OK) ct2vk_vk_barrier(&s->disp);
    return st;
}

static ct2vk_status_t run_ffn_block(ct2vk_session_t* s,
                                    const ct2vk_gpu_tensor_t* norm_w,
                                    const ct2vk_gpu_tensor_t* gate_w, const ct2vk_gpu_tensor_t* gate_b,
                                    const ct2vk_gpu_tensor_t* up_w,   const ct2vk_gpu_tensor_t* up_b,
                                    const ct2vk_gpu_tensor_t* down_w, const ct2vk_gpu_tensor_t* down_b,
                                    uint32_t T) {
    const ct2vk_model_t* m = s->model;
    const ct2vk_header_t* h = &m->file.hdr;
    const ct2vk_enc_arena_t* a = &s->enc_arena;
    ct2vk_status_t st;

    /* 1. RMSNorm (+ fused quant_i8 for Q4) */
    if ((st = dispatch_norm_for_linear(s, &a->x, norm_w, gate_w, &a->tmp_c, T, h->enc_d_model)) != CT2VK_OK) return st;
    ct2vk_vk_barrier(&s->disp);

    /* 2. gate_proj -> tmp_a, up_proj -> tmp_b (independent dispatches, single barrier after both!) */
    if ((st = dispatch_linear(s, &a->tmp_c, gate_w, gate_b, &a->tmp_a, T, 0.0f)) != CT2VK_OK) return st;
    if ((st = dispatch_linear(s, &a->tmp_c, up_w,   up_b,   &a->tmp_b, T, 0.0f)) != CT2VK_OK) return st;
    ct2vk_vk_barrier(&s->disp);

    /* 3. SwiGLU (+ fused quant_i8 for Q4, or F32 into tmp_a for F16_REF) */
    if (down_w->dtype == CT2VK_DTYPE_Q4_G32_N8) {
        struct { uint32_t M, D; } pc = {T, h->enc_d_ff};
        ct2vk_vk_slice_t slices[4] = {a->tmp_a, a->tmp_b, a->a_i8, a->s_a};
        if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.swiglu_quant_i8,
                                    slices, 4, &pc, sizeof(pc), T, 1u, 1u)) != CT2VK_OK) return st;
    } else {
        uint32_t tot = T * h->enc_d_ff;
        ct2vk_vk_slice_t slices[2] = {a->tmp_a, a->tmp_b};
        if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.swiglu_f32,
                                    slices, 2, &tot, sizeof(tot), div_up(tot, 256u), 1u, 1u)) != CT2VK_OK) return st;
    }
    ct2vk_vk_barrier(&s->disp);

    /* 4. down_proj with fused 0.5x Macaron residual into x */
    if ((st = dispatch_linear(s, &a->tmp_a, down_w, down_b, &a->x, T, h->enc_ffn_res_scale)) != CT2VK_OK) return st;
    ct2vk_vk_barrier(&s->disp);
    return CT2VK_OK;
}

ct2vk_status_t ct2vk_encoder_run(ct2vk_session_t* s,
                                 const float* mel_f32,
                                 uint32_t total_frames,
                                 uint32_t valid_frames,
                                 int stop_stage,
                                 uint32_t* out_enc_T,
                                 double* out_encode_ms) {
    if (!s || !s->model || !mel_f32 || total_frames == 0u || valid_frames == 0u || !out_enc_T) {
        return CT2VK_ERR_INVALID_ARG;
    }

    const ct2vk_model_t* m = s->model;
    const ct2vk_header_t* h = &m->file.hdr;
    const ct2vk_enc_arena_t* a = &s->enc_arena;

    if (total_frames > a->max_mel_frames) return CT2VK_ERR_INVALID_ARG;

    double t_start = pal_time_now_ms();

    /* 1. Upload normalized Mel [total_frames, n_mels] */
    VkDeviceSize mel_bytes = (VkDeviceSize)total_frames * h->enc_n_mels * sizeof(float);
    ct2vk_status_t st = ct2vk_vk_upload_slice(
        &m->vk, s->disp.cmd_pool, &s->io_staging, &s->arena_buf, a->mel_in.offset, mel_f32, mel_bytes);
    if (st != CT2VK_OK) return st;

    if ((st = ct2vk_vk_begin(&m->vk, &s->disp)) != CT2VK_OK) return st;

    /* 2. pre_encode: 3-stage stride-2 Conv2D subsampling + exact valid_T masking + Linear(4096->1280) */
    uint32_t C = h->enc_sub_channels;
    uint32_t F_in = h->enc_n_mels;
    uint32_t T0 = conv_s2_out_len(total_frames), V0 = conv_s2_out_len(valid_frames), F0 = F_in / 2u;
    uint32_t T1 = conv_s2_out_len(T0),           V1 = conv_s2_out_len(V0),           F1 = F0 / 2u;
    uint32_t T2 = conv_s2_out_len(T1),           V2 = conv_s2_out_len(V1),           F2 = F1 / 2u;
    (void)T2; /* We truncate directly to V2 valid frames after pre_encode (mathematically exact for B=1) */

    const ct2vk_enc_pre_weights_t* pre = &m->enc_pre;

    /* conv0: [total_frames, 1, 128] -> pre_a [T0, 256, 64] + mask(V0) + SiLU */
    {
        struct { uint32_t Ti, Fi, Ci, To, Fo, Co, vTo, dw, silu; } pc = {
            total_frames, F_in, 1u, T0, F0, C, V0, 0u, 1u
        };
        ct2vk_vk_slice_t sl[4] = {a->mel_in, pre->conv0_w.data, pre->conv0_b.data, a->pre_a};
        if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.conv2d_s2, sl, 4,
                                    &pc, sizeof(pc), div_up(T0 * C * F0, 256u), 1u, 1u)) != CT2VK_OK) return st;
        ct2vk_vk_barrier(&s->disp);
    }
    /* conv2 (DW): pre_a [T0, 256, 64] -> pre_b [T1, 256, 32] + mask(V1), no SiLU */
    {
        struct { uint32_t Ti, Fi, Ci, To, Fo, Co, vTo, dw, silu; } pc = {
            T0, F0, C, T1, F1, C, V1, 1u, 0u
        };
        ct2vk_vk_slice_t sl[4] = {a->pre_a, pre->conv2_w.data, pre->conv2_b.data, a->pre_b};
        if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.conv2d_s2, sl, 4,
                                    &pc, sizeof(pc), div_up(T1 * C * F1, 256u), 1u, 1u)) != CT2VK_OK) return st;
        ct2vk_vk_barrier(&s->disp);
    }
    /* conv3 (PW): pre_b [T1, 256, 32] -> pre_a [T1, 256, 32] + mask(V1) + SiLU */
    {
        struct { uint32_t T, F, Ci, Co, vT; } pc = {T1, F1, C, C, V1};
        ct2vk_vk_slice_t sl[4] = {a->pre_b, pre->conv3_w.data, pre->conv3_b.data, a->pre_a};
        if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.conv2d_pw_silu, sl, 4,
                                    &pc, sizeof(pc), div_up(T1 * F1, 16u), div_up(C, 16u), 1u)) != CT2VK_OK) return st;
        ct2vk_vk_barrier(&s->disp);
    }
    /* conv5 (DW): pre_a [T1, 256, 32] -> pre_b [V2, 256, 16] + mask(V2), no SiLU */
    {
        struct { uint32_t Ti, Fi, Ci, To, Fo, Co, vTo, dw, silu; } pc = {
            T1, F1, C, V2, F2, C, V2, 1u, 0u
        };
        ct2vk_vk_slice_t sl[4] = {a->pre_a, pre->conv5_w.data, pre->conv5_b.data, a->pre_b};
        if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.conv2d_s2, sl, 4,
                                    &pc, sizeof(pc), div_up(V2 * C * F2, 256u), 1u, 1u)) != CT2VK_OK) return st;
        ct2vk_vk_barrier(&s->disp);
    }
    /* conv6 (PW): pre_b [V2, 256, 16] -> pre_a [V2, 256, 16] (= flat [V2, 4096]!) + SiLU */
    {
        struct { uint32_t T, F, Ci, Co, vT; } pc = {V2, F2, C, C, V2};
        ct2vk_vk_slice_t sl[4] = {a->pre_b, pre->conv6_w.data, pre->conv6_b.data, a->pre_a};
        if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.conv2d_pw_silu, sl, 4,
                                    &pc, sizeof(pc), div_up(V2 * F2, 16u), div_up(C, 16u), 1u)) != CT2VK_OK) return st;
        ct2vk_vk_barrier(&s->disp);
    }
    /* pre_encode.out: pre_a [V2, 4096] -> x [V2, 1280] */
    if ((st = dispatch_linear(s, &a->pre_a, &pre->out_w, &pre->out_b, &a->x, V2, 0.0f)) != CT2VK_OK) return st;
    ct2vk_vk_barrier(&s->disp);

    *out_enc_T = V2;
    if (stop_stage == 0) {
        st = ct2vk_vk_flush(&m->vk, &s->disp);
        if (out_encode_ms) *out_encode_ms = pal_time_now_ms() - t_start;
        return st;
    }

    /* 3. 48 x Macaron Conformer Layers (flush every 4 layers for WDDM TDR safety & desktop smoothness) */
    uint32_t T = V2;
    uint32_t n_layers = h->enc_n_layers;
    uint32_t run_layers = (stop_stage > 0 && (uint32_t)stop_stage <= n_layers) ? (uint32_t)stop_stage : n_layers;
    uint32_t H = h->enc_n_heads;
    uint32_t HD = h->enc_d_model / H;
    float attn_scale = 1.0f / sqrtf((float)HD);

    for (uint32_t li = 0u; li < run_layers; ++li) {
        const ct2vk_enc_layer_weights_t* l = &m->enc_layers[li];

        /* 3a. FFN1 (0.5x residual) */
        if ((st = run_ffn_block(s, &l->norm_ff1,
                                &l->ff1_gate_w, &l->ff1_gate_b,
                                &l->ff1_up_w,   &l->ff1_up_b,
                                &l->ff1_down_w, &l->ff1_down_b, T)) != CT2VK_OK) return st;

        /* 3b. Bidirectional Self-Attention with per-head QK-Norm + NeoX RoPE */
        if ((st = dispatch_norm_for_linear(s, &a->x, &l->norm_attn, &l->attn_q_w, &a->tmp_c, T, h->enc_d_model)) != CT2VK_OK) return st;
        ct2vk_vk_barrier(&s->disp);

        /* Q -> tmp_a, K -> tmp_b, V -> tmp_e (Wait: if F16_REF, tmp_c holds normed x so tmp_a/b/e don't alias!) */
        if ((st = dispatch_linear(s, &a->tmp_c, &l->attn_q_w, NULL, &a->tmp_a, T, 0.0f)) != CT2VK_OK) return st;
        if ((st = dispatch_linear(s, &a->tmp_c, &l->attn_k_w, NULL, &a->tmp_b, T, 0.0f)) != CT2VK_OK) return st;
        if ((st = dispatch_linear(s, &a->tmp_c, &l->attn_v_w, NULL, &a->tmp_e, T, 0.0f)) != CT2VK_OK) return st;
        ct2vk_vk_barrier(&s->disp);

        /* QK-Norm + RoPE + transpose [T, H*D] -> [H, T, D]:
         *   Q_head -> tmp_d, K_head -> tmp_c, V_head -> tmp_a (safe: tmp_a Q read finishes only if separate!)
         * Wait: keep Q_head -> tmp_d, K_head -> tmp_c (read tmp_a & tmp_b), then barrier, then V_head -> tmp_a! */
        {
            struct { uint32_t T, H, D, pos_off, norm, rope; float eps, theta; } pc = {
                T, H, HD, 0u, 1u, 1u, h->enc_rms_eps, h->enc_rope_theta
            };
            ct2vk_vk_slice_t sq[3] = {a->tmp_a, l->attn_q_norm.data, a->tmp_d};
            ct2vk_vk_slice_t sk[3] = {a->tmp_b, l->attn_k_norm.data, a->tmp_c};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.head_norm_rope, sq, 3, &pc, sizeof(pc), T, H, 1u)) != CT2VK_OK) return st;
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.head_norm_rope, sk, 3, &pc, sizeof(pc), T, H, 1u)) != CT2VK_OK) return st;
            ct2vk_vk_barrier(&s->disp);

            pc.norm = 0u;
            pc.rope = 0u;
            ct2vk_vk_slice_t sv[3] = {a->tmp_e, m->dummy_slice, a->tmp_a};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.head_norm_rope, sv, 3, &pc, sizeof(pc), T, H, 1u)) != CT2VK_OK) return st;
            ct2vk_vk_barrier(&s->disp);
        }

        /* Attention: Q(tmp_d), K(tmp_c), V(tmp_a) -> Out(tmp_b) [T, 1280] */
        {
            struct { uint32_t T, H, D; float scale; } pc = {T, H, HD, attn_scale};
            ct2vk_vk_slice_t sa_sl[4] = {a->tmp_d, a->tmp_c, a->tmp_a, a->tmp_b};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.enc_attn, sa_sl, 4, &pc, sizeof(pc), T, H, 1u)) != CT2VK_OK) return st;
            ct2vk_vk_barrier(&s->disp);
        }

        /* o_proj with fused 1.0x residual into x */
        if ((st = dispatch_quant_if_needed(s, &a->tmp_b, &l->attn_o_w, T, h->enc_d_model)) != CT2VK_OK) return st;
        if ((st = dispatch_linear(s, &a->tmp_b, &l->attn_o_w, &l->attn_o_b, &a->x, T, 1.0f)) != CT2VK_OK) return st;
        ct2vk_vk_barrier(&s->disp);

        /* 3c. Conformer Conv Module: Norm -> pw1(2C) -> GLU(C) -> folded DW+SiLU -> pw2(C) + residual */
        if ((st = dispatch_norm_for_linear(s, &a->x, &l->norm_conv, &l->conv_pw1_w, &a->tmp_c, T, h->enc_d_model)) != CT2VK_OK) return st;
        ct2vk_vk_barrier(&s->disp);

        if ((st = dispatch_linear(s, &a->tmp_c, &l->conv_pw1_w, &l->conv_pw1_b, &a->tmp_a, T, 0.0f)) != CT2VK_OK) return st;
        ct2vk_vk_barrier(&s->disp);

        {
            struct { uint32_t T, C; } pc = {T, h->enc_d_model};
            ct2vk_vk_slice_t sl[2] = {a->tmp_a, a->tmp_c};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.glu, sl, 2,
                                        &pc, sizeof(pc), div_up(T * h->enc_d_model, 256u), 1u, 1u)) != CT2VK_OK) return st;
            ct2vk_vk_barrier(&s->disp);
        }
        {
            struct { uint32_t T, C, K; } pc = {T, h->enc_d_model, h->enc_conv_kernel};
            ct2vk_vk_slice_t sl[4] = {a->tmp_c, l->conv_dw_w.data, l->conv_dw_b.data, a->tmp_b};
            if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.dw_conv1d_silu, sl, 4,
                                        &pc, sizeof(pc), div_up(T * h->enc_d_model, 256u), 1u, 1u)) != CT2VK_OK) return st;
            ct2vk_vk_barrier(&s->disp);
        }

        if ((st = dispatch_quant_if_needed(s, &a->tmp_b, &l->conv_pw2_w, T, h->enc_d_model)) != CT2VK_OK) return st;
        if ((st = dispatch_linear(s, &a->tmp_b, &l->conv_pw2_w, &l->conv_pw2_b, &a->x, T, 1.0f)) != CT2VK_OK) return st;
        ct2vk_vk_barrier(&s->disp);

        /* 3d. FFN2 (0.5x residual) */
        if ((st = run_ffn_block(s, &l->norm_ff2,
                                &l->ff2_gate_w, &l->ff2_gate_b,
                                &l->ff2_up_w,   &l->ff2_up_b,
                                &l->ff2_down_w, &l->ff2_down_b, T)) != CT2VK_OK) return st;

        /* Flush every 4 layers (<50 ms/submit) for WDDM TDR safety & desktop UI smoothness */
        if (((li + 1u) % 4u) == 0u && (li + 1u) < run_layers) {
            if ((st = ct2vk_vk_flush(&m->vk, &s->disp)) != CT2VK_OK) return st;
            if ((st = ct2vk_vk_begin(&m->vk, &s->disp)) != CT2VK_OK) return st;
        }
    }

    if (stop_stage > 0 && (uint32_t)stop_stage <= n_layers) {
        st = ct2vk_vk_flush(&m->vk, &s->disp);
        if (out_encode_ms) *out_encode_ms = pal_time_now_ms() - t_start;
        return st;
    }

    /* 4. encoder.final_norm: x -> tmp_c (zero readonly/writeonly aliasing) */
    {
        struct { uint32_t M, D; float eps; } pc = {T, h->enc_d_model, h->enc_rms_eps};
        ct2vk_vk_slice_t sl[3] = {a->x, m->enc_final_norm.data, a->tmp_c};
        if ((st = ct2vk_vk_dispatch(&m->vk, &s->disp, &m->enc_pipes.rmsnorm_f32, sl, 3,
                                    &pc, sizeof(pc), T, 1u, 1u)) != CT2VK_OK) return st;
        ct2vk_vk_barrier(&s->disp);
    }

    if (stop_stage == (int)(n_layers + 1u)) {
        st = ct2vk_vk_flush(&m->vk, &s->disp);
        if (out_encode_ms) *out_encode_ms = pal_time_now_ms() - t_start;
        return st;
    }

    /* 5. encoder_bridge (F16 GEMM, 1280 -> 1024, no bias): tmp_c -> enc_out */
    if ((st = dispatch_linear(s, &a->tmp_c, &m->enc_bridge_w, NULL, &a->enc_out, T, 0.0f)) != CT2VK_OK) return st;
    st = ct2vk_vk_flush(&m->vk, &s->disp);
    if (out_encode_ms) *out_encode_ms = pal_time_now_ms() - t_start;
    return st;
}

ct2vk_status_t ct2vk_encoder_read_output(ct2vk_session_t* s,
                                         int stop_stage,
                                         uint32_t enc_T,
                                         float* out_host) {
    if (!s || !s->model || !out_host || enc_T == 0u) return CT2VK_ERR_INVALID_ARG;
    const ct2vk_header_t* h = &s->model->file.hdr;
    const ct2vk_enc_arena_t* a = &s->enc_arena;

    VkDeviceSize off = a->x.offset;
    uint32_t dim = h->enc_d_model;
    if (stop_stage < 0) {
        off = a->enc_out.offset;
        dim = h->dec_d_model;
    } else if (stop_stage == (int)(h->enc_n_layers + 1u)) {
        off = a->tmp_c.offset;
        dim = h->enc_d_model;
    }
    VkDeviceSize bytes = (VkDeviceSize)enc_T * dim * sizeof(float);

    return ct2vk_vk_download_slice(&s->model->vk, s->disp.cmd_pool, &s->io_staging,
                                   &s->arena_buf, off, out_host, bytes);
}
