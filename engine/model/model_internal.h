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
    ct2vk_gpu_tensor_t ff1_down_w, ff1_down_b;

    ct2vk_gpu_tensor_t norm_attn;
    ct2vk_gpu_tensor_t attn_q_norm, attn_k_norm;
    ct2vk_gpu_tensor_t attn_q_w, attn_k_w, attn_v_w;
    ct2vk_gpu_tensor_t attn_o_w, attn_o_b;

    ct2vk_gpu_tensor_t norm_conv;
    ct2vk_gpu_tensor_t conv_pw1_w, conv_pw1_b;
    ct2vk_gpu_tensor_t conv_dw_w,  conv_dw_b;
    ct2vk_gpu_tensor_t conv_pw2_w, conv_pw2_b;

    ct2vk_gpu_tensor_t norm_ff2;
    ct2vk_gpu_tensor_t ff2_gate_w, ff2_gate_b;
    ct2vk_gpu_tensor_t ff2_up_w,   ff2_up_b;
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
    ct2vk_vk_pipeline_t enc_attn;
    ct2vk_vk_pipeline_t glu;
    ct2vk_vk_pipeline_t dw_conv1d_silu;
} ct2vk_enc_pipelines_t;

struct ct2vk_model {
    ct2vk_file_t              file;
    ct2vk_vk_ctx_t            vk;
    ct2vk_vk_weight_pool_t    wpool;
    ct2vk_enc_pipelines_t     enc_pipes;

    ct2vk_enc_pre_weights_t   enc_pre;
    ct2vk_enc_layer_weights_t* enc_layers;
    ct2vk_gpu_tensor_t        enc_final_norm;
    ct2vk_gpu_tensor_t        enc_bridge_w;
    ct2vk_vk_slice_t          dummy_slice;

    uint32_t                  max_audio_sec;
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
    ct2vk_vk_slice_t tmp_c;    /* [max_T, enc_d_model] F32 */
    ct2vk_vk_slice_t tmp_d;    /* [max_T, enc_d_model] F32 */
    ct2vk_vk_slice_t tmp_e;    /* [max_T, enc_d_model] F32 */

    uint32_t         max_mel_frames;
    uint32_t         max_enc_frames;
} ct2vk_enc_arena_t;

struct ct2vk_session {
    ct2vk_model_t*        model;
    ct2vk_vk_dispatcher_t disp;
    ct2vk_vk_buf_t        arena_buf;
    ct2vk_vk_buf_t        io_staging; /* Non-empty only on discrete GPUs */
    ct2vk_enc_arena_t     enc_arena;
};

/* Encoder internal API (used by M2 parity tests and M3 full transcription API). */
ct2vk_status_t ct2vk_encoder_init_model(ct2vk_model_t* m, VkCommandPool cmd_pool);
void           ct2vk_encoder_destroy_model(ct2vk_model_t* m);

ct2vk_status_t ct2vk_encoder_init_session(ct2vk_session_t* s);
void           ct2vk_encoder_destroy_session(ct2vk_session_t* s);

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
