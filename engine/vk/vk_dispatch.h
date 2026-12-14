#ifndef CT2VK_VK_DISPATCH_H
#define CT2VK_VK_DISPATCH_H

#include "vk_ctx.h"
#include "vk_mem.h"

#include <stdint.h>

/*
 * Bounded command-buffer & descriptor-pool dispatcher:
 *   - Uses standard Vulkan 1.3 resettable VkDescriptorPool (zero push-descriptor extension needed).
 *   - Designed to flush every 4-6 Encoder layers (<50-100 ms/submit) to prevent Windows WDDM TDR
 *     resets and Wayland/Windows compositor frame drops.
 */
typedef struct {
    VkCommandPool    cmd_pool;
    VkCommandBuffer  cmd;
    VkDescriptorPool desc_pool;
    VkFence          fence;
    uint32_t         sets_used;
    uint32_t         sets_cap;
    int              recording;
} ct2vk_vk_dispatcher_t;

ct2vk_status_t ct2vk_vk_dispatcher_init(const ct2vk_vk_ctx_t* ctx,
                                        uint32_t max_sets_per_slice,
                                        ct2vk_vk_dispatcher_t* out_disp);
void           ct2vk_vk_dispatcher_destroy(const ct2vk_vk_ctx_t* ctx,
                                           ct2vk_vk_dispatcher_t* disp);

ct2vk_status_t ct2vk_vk_begin(const ct2vk_vk_ctx_t* ctx, ct2vk_vk_dispatcher_t* disp);
ct2vk_status_t ct2vk_vk_dispatch(const ct2vk_vk_ctx_t* ctx,
                                 ct2vk_vk_dispatcher_t* disp,
                                 const ct2vk_vk_pipeline_t* pipe,
                                 const ct2vk_vk_slice_t* slices,
                                 uint32_t n_slices,
                                 const void* push_data,
                                 uint32_t push_bytes,
                                 uint32_t gx, uint32_t gy, uint32_t gz);
void           ct2vk_vk_barrier(ct2vk_vk_dispatcher_t* disp);
ct2vk_status_t ct2vk_vk_flush(const ct2vk_vk_ctx_t* ctx, ct2vk_vk_dispatcher_t* disp);

#endif /* CT2VK_VK_DISPATCH_H */
