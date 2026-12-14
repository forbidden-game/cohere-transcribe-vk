#ifndef CT2VK_H
#define CT2VK_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(CT2VK_BUILD_SHARED)
#    define CT2VK_API __declspec(dllexport)
#  elif defined(CT2VK_USE_SHARED)
#    define CT2VK_API __declspec(dllimport)
#  else
#    define CT2VK_API
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define CT2VK_API __attribute__((visibility("default")))
#else
#  define CT2VK_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define CT2VK_VERSION_MAJOR 0
#define CT2VK_VERSION_MINOR 1
#define CT2VK_VERSION_PATCH 0

typedef struct ct2vk_model   ct2vk_model_t;
typedef struct ct2vk_session ct2vk_session_t;

typedef enum {
    CT2VK_OK                    =  0,
    CT2VK_ERR_INVALID_ARG       = -1,
    CT2VK_ERR_IO                = -2,
    CT2VK_ERR_BAD_FORMAT        = -3,
    CT2VK_ERR_VULKAN            = -4,
    CT2VK_ERR_DEVICE_LOST       = -5,
    CT2VK_ERR_OOM               = -6,
    CT2VK_ERR_UNSUPPORTED_AUDIO = -7,
    CT2VK_ERR_UNSUPPORTED_LANG  = -8,
    CT2VK_ERR_NOT_IMPLEMENTED   = -9
} ct2vk_status_t;

typedef enum {
    CT2VK_STYLE_CLEAN    = 0,
    CT2VK_STYLE_VERBATIM = 1
} ct2vk_style_t;

enum {
    CT2VK_INIT_VERIFY_SHA256 = (1u << 0)
};

typedef struct {
    int32_t  device_index;   /* -1 = auto-select best Vulkan 1.3 GPU */
    uint32_t max_audio_sec;  /* 0 -> model default (35s per chunk) */
    uint32_t flags;          /* CT2VK_INIT_* bitmask */
} ct2vk_model_opts_t;

typedef struct {
    const char*   language;   /* "auto", "zh", "en", ... (NULL -> "auto") */
    ct2vk_style_t style;      /* CT2VK_STYLE_CLEAN or CT2VK_STYLE_VERBATIM */
    uint32_t      max_tokens; /* 0 -> default (512 per chunk) */
} ct2vk_transcribe_opts_t;

typedef struct {
    char*    text;        /* UTF-8 null-terminated; release with ct2vk_result_free() */
    uint32_t token_count;
    uint32_t chunk_count;
    double   audio_sec;
    double   encode_ms;
    double   decode_ms;
    double   total_ms;
} ct2vk_result_t;

typedef struct {
    uint32_t index;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t api_version;
    uint32_t driver_version;
    uint64_t device_local_bytes;
    uint64_t budget_bytes;
    uint8_t  is_uma;
    uint8_t  has_dp4a;
    uint8_t  has_fp16;
    uint8_t  has_coopmat;
    uint8_t  has_bf16;
    char     device_name[256];
} ct2vk_device_info_t;

CT2VK_API const char*    ct2vk_status_str(ct2vk_status_t status);
CT2VK_API ct2vk_status_t ct2vk_list_devices(ct2vk_device_info_t* out_devs,
                                            uint32_t max_devs,
                                            uint32_t* out_count);

CT2VK_API ct2vk_status_t ct2vk_model_load(const char* path,
                                          const ct2vk_model_opts_t* opts,
                                          ct2vk_model_t** out_model);
CT2VK_API void           ct2vk_model_free(ct2vk_model_t* model);

CT2VK_API ct2vk_status_t ct2vk_session_create(ct2vk_model_t* model,
                                              ct2vk_session_t** out_session);
CT2VK_API void           ct2vk_session_free(ct2vk_session_t* session);

CT2VK_API ct2vk_status_t ct2vk_transcribe_f32(ct2vk_session_t* session,
                                              const float* pcm16k,
                                              size_t n_samples,
                                              const ct2vk_transcribe_opts_t* opts,
                                              ct2vk_result_t* out_res);
CT2VK_API ct2vk_status_t ct2vk_transcribe_pcm16(ct2vk_session_t* session,
                                                const int16_t* pcm16k,
                                                size_t n_samples,
                                                const ct2vk_transcribe_opts_t* opts,
                                                ct2vk_result_t* out_res);
CT2VK_API ct2vk_status_t ct2vk_transcribe_wav(ct2vk_session_t* session,
                                              const uint8_t* wav_bytes,
                                              size_t wav_len,
                                              const ct2vk_transcribe_opts_t* opts,
                                              ct2vk_result_t* out_res);
CT2VK_API void           ct2vk_result_free(ct2vk_result_t* res);

#ifdef __cplusplus
}
#endif

#endif /* CT2VK_H */
