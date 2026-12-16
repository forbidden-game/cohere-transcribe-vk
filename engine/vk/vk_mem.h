#ifndef CT2VK_VK_MEM_H
#define CT2VK_VK_MEM_H

#include "vk_ctx.h"

#include <stddef.h>
#include <stdint.h>

typedef struct {
    VkBuffer       buffer;
    VkDeviceMemory memory;
    VkDeviceSize   size;
    void*          mapped;        /* Non-NULL if host-visible */
    int            is_device_local;
} ct2vk_vk_buf_t;

/* Lightweight descriptor slice referencing a 256B-aligned region inside any VkBuffer. */
typedef struct {
    VkBuffer     buffer;
    VkDeviceSize offset;
    VkDeviceSize size;
} ct2vk_vk_slice_t;

/* Multi-slab GPU weight pool (each slab <= 256 MiB for universal Vulkan 1.3 compatibility). */
#define CT2VK_MAX_WEIGHT_SLABS 32

typedef struct {
    uint8_t*       dst;
    const uint8_t* srcs[3];
    size_t         src_row_bytes[3];
    uint32_t       src_count;
    size_t         rows;
    size_t         total_bytes;
} ct2vk_vk_copy_job_t;

typedef struct {
    ct2vk_vk_buf_t       slabs[CT2VK_MAX_WEIGHT_SLABS];
    VkDeviceSize         slab_used[CT2VK_MAX_WEIGHT_SLABS];
    uint32_t             slab_count;
    VkDeviceSize         slab_capacity;
    ct2vk_vk_buf_t       staging;       /* Used only on discrete (non-UMA) GPUs during load */
    ct2vk_vk_copy_job_t* copy_jobs;     /* Deferred UMA copy queue executed in parallel at finish_load */
    uint32_t             copy_job_count;
    uint32_t             copy_job_cap;
} ct2vk_vk_weight_pool_t;

/* Create a raw GPU storage buffer (preferring UMA DEVICE_LOCAL|HOST_VISIBLE when host_visible=1). */
ct2vk_status_t ct2vk_vk_buf_create(const ct2vk_vk_ctx_t* ctx,
                                   VkDeviceSize size,
                                   VkBufferUsageFlags usage,
                                   int require_device_local,
                                   int require_host_visible,
                                   ct2vk_vk_buf_t* out_buf);
void           ct2vk_vk_buf_destroy(const ct2vk_vk_ctx_t* ctx, ct2vk_vk_buf_t* buf);

/* Weight pool lifecycle & upload (handles both UMA zero-staging memcpy and discrete staging copy). */
ct2vk_status_t ct2vk_vk_weight_pool_init(const ct2vk_vk_ctx_t* ctx,
                                         VkDeviceSize slab_bytes,
                                         ct2vk_vk_weight_pool_t* out_pool);
ct2vk_status_t ct2vk_vk_weight_pool_upload(const ct2vk_vk_ctx_t* ctx,
                                           ct2vk_vk_weight_pool_t* pool,
                                           VkCommandPool cmd_pool,
                                           const void* src_host,
                                           VkDeviceSize bytes,
                                           ct2vk_vk_slice_t* out_slice);
/* Reserve an aligned slice in the weight pool; sets *out_mapped to direct UMA pointer or NULL on discrete GPUs. */
ct2vk_status_t ct2vk_vk_weight_pool_reserve(const ct2vk_vk_ctx_t* ctx,
                                            ct2vk_vk_weight_pool_t* pool,
                                            VkDeviceSize bytes,
                                            ct2vk_vk_slice_t* out_slice,
                                            void** out_mapped);
/* Enqueue a deferred sequential UMA row-concatenation copy (1..3 sources per row; src must outlive finish_load). */
ct2vk_status_t ct2vk_vk_weight_pool_enqueue_rows(ct2vk_vk_weight_pool_t* pool,
                                                 void* dst_mapped,
                                                 const void* const* srcs,
                                                 const size_t* src_row_bytes,
                                                 uint32_t src_count,
                                                 size_t rows);
/* Upload persistent mmap-backed weights: defers to parallel UMA copy at finish_load, or stages on discrete GPU. */
ct2vk_status_t ct2vk_vk_weight_pool_upload_mmap(const ct2vk_vk_ctx_t* ctx,
                                                ct2vk_vk_weight_pool_t* pool,
                                                VkCommandPool cmd_pool,
                                                const void* src_persistent,
                                                VkDeviceSize bytes,
                                                ct2vk_vk_slice_t* out_slice);
void           ct2vk_vk_weight_pool_finish_load(const ct2vk_vk_ctx_t* ctx,
                                                ct2vk_vk_weight_pool_t* pool);
void           ct2vk_vk_weight_pool_destroy(const ct2vk_vk_ctx_t* ctx,
                                            ct2vk_vk_weight_pool_t* pool);

/* Upload/download helpers between host memory and any slice (direct memcpy on UMA, staging on discrete). */
ct2vk_status_t ct2vk_vk_upload_slice(const ct2vk_vk_ctx_t* ctx,
                                     VkCommandPool cmd_pool,
                                     ct2vk_vk_buf_t* staging,
                                     const ct2vk_vk_buf_t* dst_buf,
                                     VkDeviceSize dst_offset,
                                     const void* src_host,
                                     VkDeviceSize bytes);

ct2vk_status_t ct2vk_vk_download_slice(const ct2vk_vk_ctx_t* ctx,
                                       VkCommandPool cmd_pool,
                                       ct2vk_vk_buf_t* staging,
                                       const ct2vk_vk_buf_t* src_buf,
                                       VkDeviceSize src_offset,
                                       void* dst_host,
                                       VkDeviceSize bytes);

#endif /* CT2VK_VK_MEM_H */
