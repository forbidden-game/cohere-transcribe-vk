#ifndef CT2VK_FORMAT_H
#define CT2VK_FORMAT_H

#include <stddef.h>
#include <stdint.h>

#define CT2VK_FILE_MAGIC       "CT2VK001"
#define CT2VK_FORMAT_VERSION   1u
#define CT2VK_DATA_ALIGNMENT   256u

typedef enum {
    CT2VK_PROFILE_Q4_G32_LMW8 = 1u,
    CT2VK_PROFILE_F16_REF     = 2u
} ct2vk_quant_profile_t;

typedef enum {
    CT2VK_DTYPE_F32       = 0u,
    CT2VK_DTYPE_F16       = 1u,
    CT2VK_DTYPE_Q8_CH_K4  = 2u, /* int8 [N, K] + float32 [N] */
    CT2VK_DTYPE_Q4_G32_N8 = 3u, /* uint32 SWAR [K, N/8] + float16 [K/32, N] */
    CT2VK_DTYPE_Q4_G32_K8 = 4u  /* uint32 SWAR [N, K/8] + float16 [N, K/32] */
} ct2vk_dtype_t;

enum {
    CT2VK_ENC_FLAG_QK_NORM       = (1u << 0),
    CT2VK_ENC_FLAG_MLP_BIAS      = (1u << 1),
    CT2VK_ENC_FLAG_ATTN_OUT_BIAS = (1u << 2),
    CT2VK_ENC_FLAG_CONV_BIAS     = (1u << 3)
};

enum {
    CT2VK_VOCAB_FLAG_SPECIAL = (1u << 0)
};

enum {
    CT2VK_PROMPT_FLAG_NO_SPACE_JOIN = (1u << 0)
};

/* Fixed 512-byte little-endian header at offset 0. */
typedef struct {
    char     magic[8];               /* 0..8 */
    uint32_t format_version;         /* 8..12 */
    uint32_t flags;                  /* 12..16 */
    uint32_t quant_profile;          /* 16..20 */
    uint32_t reserved0;              /* 20..24 */
    uint8_t  payload_sha256[32];     /* 24..56: SHA-256 of bytes [512 .. file_size) */

    uint64_t file_size;              /* 56..64 */
    uint64_t meta_offset;            /* 64..72 */
    uint64_t meta_size;              /* 72..80 */
    uint64_t tensor_dir_offset;      /* 80..88 */
    uint64_t tensor_count;           /* 88..96 */
    uint64_t data_offset;            /* 96..104 (256-byte aligned) */

    /* Encoder hyperparameters (12 x 4B = 48B, 104..152) */
    uint32_t enc_n_layers;
    uint32_t enc_d_model;
    uint32_t enc_n_heads;
    uint32_t enc_d_ff;
    uint32_t enc_conv_kernel;
    uint32_t enc_sub_channels;
    uint32_t enc_sub_factor;
    uint32_t enc_n_mels;
    float    enc_rms_eps;
    float    enc_rope_theta;
    float    enc_ffn_res_scale;
    uint32_t enc_flags;

    /* Decoder hyperparameters (14 x 4B = 56B, 152..208) */
    uint32_t dec_n_layers;
    uint32_t dec_d_model;
    uint32_t dec_n_heads;
    uint32_t dec_n_kv_heads;
    uint32_t dec_head_dim;
    uint32_t dec_d_ff;
    uint32_t vocab_size;
    uint32_t dec_max_pos;
    uint32_t pad_token_id;
    uint32_t eos_token_id;
    uint32_t bos_token_id;
    uint32_t dec_start_token_id;
    float    dec_rms_eps;
    float    dec_rope_theta;

    /* Audio frontend & chunking hyperparameters (10 x 4B = 40B, 208..248) */
    uint32_t sample_rate;
    uint32_t n_fft;
    uint32_t win_length;
    uint32_t hop_length;
    float    preemphasis;
    float    dither;
    float    log_zero_guard;
    float    max_chunk_sec;
    float    overlap_chunk_sec;
    uint32_t min_energy_win_samples;

    uint8_t  reserved_pad[264];      /* 248..512 */
} ct2vk_header_t;

/* Fixed 128-byte tensor directory entry. */
typedef struct {
    char     name[64];               /* 0..64: NUL-terminated canonical key */
    uint32_t dtype;                  /* 64..68 */
    uint32_t ndim;                   /* 68..72 */
    uint32_t shape[4];               /* 72..88 */
    uint32_t reserved[2];            /* 88..96 */
    uint64_t data_offset;            /* 96..104 (256-byte aligned) */
    uint64_t data_bytes;             /* 104..112 */
    uint64_t scale_offset;           /* 112..120 (256-byte aligned, or 0) */
    uint64_t scale_bytes;            /* 120..128 */
} ct2vk_tensor_entry_t;

/* Fixed 88-byte language prompt table entry stored inside metadata blob. */
typedef struct {
    char     lang[8];                /* "auto", "zh", "en", ... */
    uint32_t clean_len;
    uint32_t clean_ids[8];
    uint32_t verbatim_len;
    uint32_t verbatim_ids[8];
    uint32_t flags;                  /* CT2VK_PROMPT_FLAG_* */
    uint32_t reserved;
} ct2vk_prompt_entry_t;

_Static_assert(sizeof(ct2vk_header_t) == 512, "ct2vk_header_t must be 512 bytes");
_Static_assert(sizeof(ct2vk_tensor_entry_t) == 128, "ct2vk_tensor_entry_t must be 128 bytes");
_Static_assert(sizeof(ct2vk_prompt_entry_t) == 88, "ct2vk_prompt_entry_t must be 88 bytes");

#endif /* CT2VK_FORMAT_H */
