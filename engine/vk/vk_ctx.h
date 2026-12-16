#ifndef CT2VK_VK_CTX_H
#define CT2VK_VK_CTX_H

#include "ct2vk.h"

#include <vulkan/vulkan.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    VkDescriptorSetLayout dsl;
    VkPipelineLayout      layout;
    VkPipeline            pipeline;
    VkShaderModule        module;
    uint32_t              binding_count;
} ct2vk_vk_pipeline_t;

typedef struct {
    VkInstance            instance;
    VkPhysicalDevice      phys;
    VkDevice              device;
    VkQueue               queue;
    uint32_t              queue_family;

    ct2vk_device_info_t   info;
    VkPhysicalDeviceMemoryProperties mem_props;
    uint64_t              max_buffer_size;
    uint64_t              min_ssbo_align;
    uint32_t              min_subgroup_size;
    uint32_t              max_subgroup_size;
    int                   has_subgroup_size_control;
    int                   has_memory_budget;
    int                   has_coopmat_f16_8x8x16;
    int                   has_coopmat_i8_8x8x32;
} ct2vk_vk_ctx_t;

/* Enumerate all Vulkan 1.3-capable compute devices. */
ct2vk_status_t ct2vk_vk_list_devices(ct2vk_device_info_t* out_devs,
                                     uint32_t max_devs,
                                     uint32_t* out_count);

/* Initialize Vulkan 1.3 compute context (device_index < 0 -> auto-select best GPU). */
ct2vk_status_t ct2vk_vk_ctx_init(int32_t device_index, ct2vk_vk_ctx_t* out_ctx);
void           ct2vk_vk_ctx_destroy(ct2vk_vk_ctx_t* ctx);

/* Create compute pipeline from embedded SPIR-V uint32 array. */
ct2vk_status_t ct2vk_vk_create_pipeline(const ct2vk_vk_ctx_t* ctx,
                                        const uint32_t* spv_words,
                                        size_t spv_bytes,
                                        uint32_t storage_buffer_count,
                                        uint32_t push_constant_size,
                                        uint32_t required_subgroup_size,
                                        ct2vk_vk_pipeline_t* out_pipe);
void           ct2vk_vk_destroy_pipeline(const ct2vk_vk_ctx_t* ctx, ct2vk_vk_pipeline_t* pipe);

/* Map VkResult to ct2vk_status_t (preserving VK_ERROR_DEVICE_LOST). */
ct2vk_status_t ct2vk_vk_map_result(VkResult r);

#endif /* CT2VK_VK_CTX_H */
