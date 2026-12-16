#ifndef CT2VK_MODEL_INTERNAL_H
#define CT2VK_MODEL_INTERNAL_H

#include "ct2vk.h"
#include "../format/ct2vk_file.h"
#include "../vk/vk_ctx.h"
#include "../vk/vk_dispatch.h"
#include "../vk/vk_mem.h"

#include <stdint.h>

typedef struct {
    ct2vk_vk_slice_t data;
    ct2vk_vk_slice_t scales;
    ct2vk_dtype_t    dtype;
    uint32_t         shape[4];
} ct2vk_gpu_tensor_t;

typedef struct {
    ct2vk_gpu_tensor_t conv0_w, conv0_b;
    ct2vk_gpu_tensor_t conv2_w, conv2_b;
    ct2vk_gpu_tensor_t conv3_w, conv3_b;
    ct2vk_gpu_tensor_t conv5_w, conv5_b;
    ct2vk_gpu_tensor_t conv6_w, conv6_b;
    ct2vk_gpu_tensor_t out_w,   out_b;
} ct2vk_enc_pre_weights_t;

typedef struct {
    ct2vk_gpu_tensor_t norm_ff1;
    ct2vk_gpu_tensor_t ff1_gate_w, ff1_gate_b;
    ct2vk_gpu_tensor_t ff1_up_w,   ff1_up_b;
    ct2vk_gpu_tensor_t ff1_gu_w,   ff1_gu_b; /* Optional load-time fused [Gate;Up] (Q4_G32_N8) */
    ct2vk_gpu_tensor_t ff1_down_w, ff1_down_b;

    ct2vk_gpu_tensor_t norm_attn;
    ct2vk_gpu_tensor_t attn_q_norm, attn_k_norm;
    ct2vk_gpu_tensor_t attn_q_w, attn_k_w, attn_v_w;
    ct2vk_gpu_tensor_t attn_qkv_w;           /* Optional load-time fused [Q;K;V] (Q4_G32_N8) */
    ct2vk_gpu_tensor_t attn_o_w, attn_o_b;

    ct2vk_gpu_tensor_t norm_conv;
    ct2vk_gpu_tensor_t conv_pw1_w, conv_pw1_b;
    ct2vk_gpu_tensor_t conv_dw_w,  conv_dw_b;
    ct2vk_gpu_tensor_t conv_pw2_w, conv_pw2_b;

    ct2vk_gpu_tensor_t norm_ff2;
    ct2vk_gpu_tensor_t ff2_gate_w, ff2_gate_b;
    ct2vk_gpu_tensor_t ff2_up_w,   ff2_up_b;
    ct2vk_gpu_tensor_t ff2_gu_w,   ff2_gu_b; /* Optional load-time fused [Gate;Up] (Q4_G32_N8) */
    ct2vk_gpu_tensor_t ff2_down_w, ff2_down_b;
} ct2vk_enc_layer_weights_t;

typedef struct {
    ct2vk_vk_pipeline_t conv2d_s2;
    ct2vk_vk_pipeline_t conv2d_pw_silu;
    ct2vk_vk_pipeline_t gemm_f16_f32;
    ct2vk_vk_pipeline_t gemm_w4a8_g32;
    ct2vk_vk_pipeline_t rmsnorm_f32;
    ct2vk_vk_pipeline_t rmsnorm_quant_i8;
    ct2vk_vk_pipeline_t quant_f32_i8;
    ct2vk_vk_pipeline_t swiglu_f32;
    ct2vk_vk_pipeline_t swiglu_quant_i8;
    ct2vk_vk_pipeline_t head_norm_rope;
    ct2vk_vk_pipeline_t head_norm_rope_f16;
    ct2vk_vk_pipeline_t enc_attn;
    ct2vk_vk_pipeline_t enc_attn_coopmat;
    ct2vk_vk_pipeline_t glu;
    ct2vk_vk_pipeline_t dw_conv1d_silu;
} ct2vk_enc_pipelines_t;

typedef struct {
    ct2vk_gpu_tensor_t sa_norm;
    ct2vk_gpu_tensor_t sa_q_norm, sa_k_norm;
    ct2vk_gpu_tensor_t sa_q_w, sa_k_w, sa_v_w, sa_o_w;
    ct2vk_gpu_tensor_t sa_qkv_w; /* Optional load-time fused [Q;K;V] (Q4_G32_K8) */

    ct2vk_gpu_tensor_t ca_norm;
    ct2vk_gpu_tensor_t ca_q_norm, ca_k_norm;
    ct2vk_gpu_tensor_t ca_q_w, ca_k_w, ca_v_w, ca_o_w;

    ct2vk_gpu_tensor_t ffn_norm;
    ct2vk_gpu_tensor_t ffn_gate_w, ffn_up_w, ffn_down_w;
    ct2vk_gpu_tensor_t ffn_gu_w; /* Optional load-time fused [Gate;Up] (Q4_G32_K8) */
} ct2vk_dec_layer_weights_t;

typedef struct {
    ct2vk_vk_pipeline_t embed_f16;
    ct2vk_vk_pipeline_t gemv_w4a8_g32;
    ct2vk_vk_pipeline_t gemv_w8a8;
    ct2vk_vk_pipeline_t dec_kv_write;
    ct2vk_vk_pipeline_t dec_attn;
    ct2vk_vk_pipeline_t dec_attn_reduce;
    ct2vk_vk_pipeline_t dec_attn_reduce_quant;
    ct2vk_vk_pipeline_t argmax_f32;
    uint32_t            gemv_rows_per_wg;
} ct2vk_dec_pipelines_t;

struct ct2vk_model {
    ct2vk_file_t               file;
    ct2vk_vk_ctx_t             vk;
    ct2vk_vk_weight_pool_t     wpool;
    ct2vk_enc_pipelines_t      enc_pipes;
    ct2vk_dec_pipelines_t      dec_pipes;

    ct2vk_enc_pre_weights_t    enc_pre;
    ct2vk_enc_layer_weights_t* enc_layers;
    ct2vk_gpu_tensor_t         enc_final_norm;
    ct2vk_gpu_tensor_t         enc_bridge_w;

    ct2vk_gpu_tensor_t         dec_embed_w;
    ct2vk_dec_layer_weights_t* dec_layers;
    ct2vk_gpu_tensor_t         dec_final_norm;
    ct2vk_gpu_tensor_t         dec_lm_head_w;

    ct2vk_vk_slice_t           dummy_slice;
    uint32_t                   max_audio_sec;
};

typedef struct {
    /* Non-overlapping persistent slices */
    ct2vk_vk_slice_t x;        /* [max_T, enc_d_model] F32 */
    ct2vk_vk_slice_t enc_out;  /* [max_T, dec_d_model] F32 */
    ct2vk_vk_slice_t mel_in;   /* [max_mel_T, n_mels]  F32 */

    /* Union region A: pre_encode Conv2D ping-pong */
    ct2vk_vk_slice_t pre_a;    /* [T0, 256, 64] F32 */
    ct2vk_vk_slice_t pre_b;    /* [T1, 256, 32] F32 */

    /* Union region B: Conformer scratch (overlaps pre_a/pre_b, never live simultaneously) */
    ct2vk_vk_slice_t a_i8;     /* [max_T, enc_d_ff] I8 */
    ct2vk_vk_slice_t s_a;      /* [max_T] F32 */
    ct2vk_vk_slice_t tmp_a;    /* [max_T, enc_d_ff] F32 */
    ct2vk_vk_slice_t tmp_b;    /* [max_T, enc_d_ff] F32 */
    ct2vk_vk_slice_t tmp_ab;   /* [max_T, 2 * enc_d_ff] F32 (contiguous union of tmp_a + tmp_b!) */
    ct2vk_vk_slice_t tmp_c;    /* [max_T, enc_d_model] F32 */
    ct2vk_vk_slice_t tmp_d;    /* [max_T, enc_d_model] F32 */
    ct2vk_vk_slice_t tmp_e;    /* [max_T, enc_d_model] F32 */

    uint32_t         max_mel_frames;
    uint32_t         max_enc_frames;
} ct2vk_enc_arena_t;

typedef struct {
    /* Union region C: Decoder KV caches & single-token scratch (overlaps pre_a/Conformer scratch, never enc_out!) */
    ct2vk_vk_slice_t cross_k;    /* [dec_n_layers, dec_n_heads, max_T, head_dim] F16 */
    ct2vk_vk_slice_t cross_v;    /* [dec_n_layers, dec_n_heads, max_T, head_dim] F16 */
    ct2vk_vk_slice_t self_k;     /* [dec_n_layers, dec_n_kv_heads, max_dec_pos, head_dim] F16 */
    ct2vk_vk_slice_t self_v;     /* [dec_n_layers, dec_n_kv_heads, max_dec_pos, head_dim] F16 */

    /* Cross-KV precompute scratch */
    ct2vk_vk_slice_t enc_i8;     /* [max_T, dec_d_model] I8 */
    ct2vk_vk_slice_t enc_sa;     /* [max_T] F32 */
    ct2vk_vk_slice_t kv_tmp;     /* [max_T, dec_d_model] F32 */

    /* Per-token M=1 scratch */
    ct2vk_vk_slice_t x;          /* [dec_d_model] F32 */
    ct2vk_vk_slice_t a_i8;       /* [dec_d_ff] I8 */
    ct2vk_vk_slice_t s_a;        /* [1] F32 */
    ct2vk_vk_slice_t tmp_a;      /* [dec_d_ff] F32 (also holds fused QKV [2048]!) */
    ct2vk_vk_slice_t tmp_b;      /* [dec_d_ff] F32 */
    ct2vk_vk_slice_t tmp_gu;     /* [2 * dec_d_ff] F32 (fused Gate+Up output) */
    ct2vk_vk_slice_t tmp_c;      /* [dec_d_model] F32 */
    ct2vk_vk_slice_t tmp_d;      /* [dec_d_model] F32 */
    ct2vk_vk_slice_t logits;     /* [vocab_size] F32 */
    ct2vk_vk_slice_t argmax_id;  /* [32] U32 GPU decode state: [cur_tok, eos_flag, out_tok[0..29]] */
    ct2vk_vk_slice_t attn_part_o;  /* [dec_n_heads, 8, head_dim] F32 (Split-K scratch) */
    ct2vk_vk_slice_t attn_part_ml; /* [dec_n_heads, 8, 2] F32 (Split-K scratch) */

    uint32_t         max_dec_pos;
    VkDeviceSize     cross_layer_bytes;
    VkDeviceSize     self_layer_bytes;
} ct2vk_dec_arena_t;

struct ct2vk_session {
    ct2vk_model_t*        model;
    ct2vk_vk_dispatcher_t disp;
    ct2vk_vk_buf_t        arena_buf;
    ct2vk_vk_buf_t        io_staging; /* Non-empty only on discrete GPUs */
    ct2vk_enc_arena_t     enc_arena;
    ct2vk_dec_arena_t     dec_arena;
};

/* Shared weight upload helper (implemented in graph_encoder.c). */
ct2vk_status_t ct2vk_upload_named_tensor(ct2vk_model_t* m,
                                         VkCommandPool cmd_pool,
                                         const char* name,
                                         ct2vk_gpu_tensor_t* out_t);

/* Encoder & Decoder internal lifecycle */
ct2vk_status_t ct2vk_encoder_init_model(ct2vk_model_t* m, VkCommandPool cmd_pool);
void           ct2vk_encoder_destroy_model(ct2vk_model_t* m);

ct2vk_status_t ct2vk_decoder_init_model(ct2vk_model_t* m, VkCommandPool cmd_pool);
void           ct2vk_decoder_destroy_model(ct2vk_model_t* m);

ct2vk_status_t ct2vk_session_init_arenas(ct2vk_session_t* s);
void           ct2vk_session_destroy_arenas(ct2vk_session_t* s);

/* Legacy M2 wrappers kept as thin aliases for tests/test_m2.c */
ct2vk_status_t ct2vk_encoder_init_session(ct2vk_session_t* s);
void           ct2vk_encoder_destroy_session(ct2vk_session_t* s);

/* Run full autoregressive greedy decode from enc_out [enc_T, dec_d_model] already in arena. */
ct2vk_status_t ct2vk_decoder_generate(ct2vk_session_t* s,
                                      uint32_t enc_T,
                                      const uint32_t* prompt_ids,
                                      uint32_t prompt_len,
                                      uint32_t max_new_tokens,
                                      uint32_t* out_tokens,
                                      uint32_t* out_count,
                                      double* out_decode_ms);

/*
 * Run Encoder on normalized log-mel spectrogram [total_frames, n_mels].
 * stop_stage:
 *   -1 = full encoder (pre_encode + all layers + final_norm + encoder_bridge -> enc_out [T, dec_d_model])
 *    0 = stop after pre_encode (output in x [T, enc_d_model])
 *   1..enc_n_layers = stop after layer (stop_stage - 1) (output in x [T, enc_d_model])
 *   enc_n_layers + 1 = stop after final_norm (output in x [T, enc_d_model])
 */
ct2vk_status_t ct2vk_encoder_run(ct2vk_session_t* s,
                                 const float* mel_f32,
                                 uint32_t total_frames,
                                 uint32_t valid_frames,
                                 int stop_stage,
                                 uint32_t* out_enc_T,
                                 double* out_encode_ms);

/* Download either enc_out (stop_stage < 0) or x (stop_stage >= 0) to host float buffer. */
ct2vk_status_t ct2vk_encoder_read_output(ct2vk_session_t* s,
                                         int stop_stage,
                                         uint32_t enc_T,
                                         float* out_host);

#endif /* CT2VK_MODEL_INTERNAL_H */
