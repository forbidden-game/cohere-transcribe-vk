#ifndef CT2VK_VK_DISPATCH_H
#define CT2VK_VK_DISPATCH_H

#include "vk_ctx.h"
#include "vk_mem.h"

#include <stdint.h>

#define CT2VK_DESC_CACHE_CAP 4096u /* Power of 2; holds all static Enc+Dec bindings permanently */

typedef struct {
    VkDescriptorSetLayout dsl;
    uint32_t              n_slices;
    ct2vk_vk_slice_t      slices[8];
    VkDescriptorSet       set;
    uint64_t              hash;
    uint8_t               used;
} ct2vk_desc_cache_entry_t;

/*
 * High-performance Vulkan 1.3 command-buffer & persistent descriptor-set dispatcher:
 *   - Persistent open-addressed VkDescriptorSet cache: zero vkAllocateDescriptorSets /
 *     vkUpdateDescriptorSets after first warmup pass (pure Vulkan 1.3 core, zero extensions).
 *   - Double-buffered command buffers + fences: ct2vk_vk_submit_async() overlaps CPU recording
 *     of the next Encoder slice with GPU execution of the current slice while preserving
 *     <50 ms/submit WDDM TDR safety and desktop compositor smoothness.
 */
typedef struct {
    VkCommandPool             cmd_pool;
    VkCommandBuffer           cmds[2];
    VkFence                   fences[2];
    int                       in_flight[2];
    uint32_t                  cur;

    VkDescriptorPool          cache_pool;
    ct2vk_desc_cache_entry_t* cache;
    uint32_t                  cache_used;

    /* Overflow scratch pool (only touched if unique bindings ever exceed CT2VK_DESC_CACHE_CAP) */
    VkDescriptorPool          scratch_pools[2];
    uint32_t                  scratch_used[2];
    uint32_t                  sets_cap;

    /* Kept for external introspection / compatibility */
    VkCommandBuffer           cmd;
    uint32_t                  sets_used;
    int                       recording;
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
void           ct2vk_vk_fill_u32(ct2vk_vk_dispatcher_t* disp,
                                 ct2vk_vk_slice_t slice,
                                 VkDeviceSize byte_off,
                                 VkDeviceSize byte_size,
                                 uint32_t value);

/* Submit current slice asynchronously and switch to alternate command buffer (zero GPU drain bubble). */
ct2vk_status_t ct2vk_vk_submit_async(const ct2vk_vk_ctx_t* ctx, ct2vk_vk_dispatcher_t* disp);

/* Submit any active recording and wait for all in-flight command buffers to finish. */
ct2vk_status_t ct2vk_vk_flush(const ct2vk_vk_ctx_t* ctx, ct2vk_vk_dispatcher_t* disp);

#endif /* CT2VK_VK_DISPATCH_H */
