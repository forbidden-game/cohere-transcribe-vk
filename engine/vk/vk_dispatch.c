#include "vk_dispatch.h"

#include <string.h>

ct2vk_status_t ct2vk_vk_dispatcher_init(const ct2vk_vk_ctx_t* ctx,
                                        uint32_t max_sets_per_slice,
                                        ct2vk_vk_dispatcher_t* out_disp) {
    if (!ctx || !out_disp || max_sets_per_slice == 0u) return CT2VK_ERR_INVALID_ARG;
    memset(out_disp, 0, sizeof(*out_disp));
    out_disp->sets_cap = max_sets_per_slice;

    VkCommandPoolCreateInfo cpci = {0};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = ctx->queue_family;
    VkResult r = vkCreateCommandPool(ctx->device, &cpci, NULL, &out_disp->cmd_pool);
    if (r != VK_SUCCESS) return ct2vk_vk_map_result(r);

    VkCommandBufferAllocateInfo cbai = {0};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = out_disp->cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    r = vkAllocateCommandBuffers(ctx->device, &cbai, &out_disp->cmd);
    if (r != VK_SUCCESS) {
        ct2vk_vk_dispatcher_destroy(ctx, out_disp);
        return ct2vk_vk_map_result(r);
    }

    VkDescriptorPoolSize pool_sz = {0};
    pool_sz.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_sz.descriptorCount = max_sets_per_slice * 8u;

    VkDescriptorPoolCreateInfo dpci = {0};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = max_sets_per_slice;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &pool_sz;
    r = vkCreateDescriptorPool(ctx->device, &dpci, NULL, &out_disp->desc_pool);
    if (r != VK_SUCCESS) {
        ct2vk_vk_dispatcher_destroy(ctx, out_disp);
        return ct2vk_vk_map_result(r);
    }

    VkFenceCreateInfo fci = {0};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    r = vkCreateFence(ctx->device, &fci, NULL, &out_disp->fence);
    if (r != VK_SUCCESS) {
        ct2vk_vk_dispatcher_destroy(ctx, out_disp);
        return ct2vk_vk_map_result(r);
    }

    return CT2VK_OK;
}

void ct2vk_vk_dispatcher_destroy(const ct2vk_vk_ctx_t* ctx, ct2vk_vk_dispatcher_t* disp) {
    if (!ctx || !disp || ctx->device == VK_NULL_HANDLE) return;
    if (disp->fence != VK_NULL_HANDLE)     vkDestroyFence(ctx->device, disp->fence, NULL);
    if (disp->desc_pool != VK_NULL_HANDLE) vkDestroyDescriptorPool(ctx->device, disp->desc_pool, NULL);
    if (disp->cmd_pool != VK_NULL_HANDLE)  vkDestroyCommandPool(ctx->device, disp->cmd_pool, NULL);
    memset(disp, 0, sizeof(*disp));
}

ct2vk_status_t ct2vk_vk_begin(const ct2vk_vk_ctx_t* ctx, ct2vk_vk_dispatcher_t* disp) {
    if (!ctx || !disp) return CT2VK_ERR_INVALID_ARG;
    if (disp->recording) return CT2VK_OK;

    VkResult r = vkResetCommandBuffer(disp->cmd, 0);
    if (r != VK_SUCCESS) return ct2vk_vk_map_result(r);

    r = vkResetDescriptorPool(ctx->device, disp->desc_pool, 0);
    if (r != VK_SUCCESS) return ct2vk_vk_map_result(r);
    disp->sets_used = 0;

    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    r = vkBeginCommandBuffer(disp->cmd, &bi);
    if (r != VK_SUCCESS) return ct2vk_vk_map_result(r);

    disp->recording = 1;
    return CT2VK_OK;
}

ct2vk_status_t ct2vk_vk_dispatch(const ct2vk_vk_ctx_t* ctx,
                                 ct2vk_vk_dispatcher_t* disp,
                                 const ct2vk_vk_pipeline_t* pipe,
                                 const ct2vk_vk_slice_t* slices,
                                 uint32_t n_slices,
                                 const void* push_data,
                                 uint32_t push_bytes,
                                 uint32_t gx, uint32_t gy, uint32_t gz) {
    if (!ctx || !disp || !pipe || !slices || n_slices != pipe->binding_count || n_slices > 8u) {
        return CT2VK_ERR_INVALID_ARG;
    }

    if (!disp->recording) {
        ct2vk_status_t st = ct2vk_vk_begin(ctx, disp);
        if (st != CT2VK_OK) return st;
    }

    /* Auto-flush if approaching descriptor pool capacity */
    if (disp->sets_used >= disp->sets_cap) {
        ct2vk_status_t st = ct2vk_vk_flush(ctx, disp);
        if (st != CT2VK_OK) return st;
        st = ct2vk_vk_begin(ctx, disp);
        if (st != CT2VK_OK) return st;
    }

    VkDescriptorSetAllocateInfo dsai = {0};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = disp->desc_pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &pipe->dsl;

    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkResult r = vkAllocateDescriptorSets(ctx->device, &dsai, &ds);
    if (r != VK_SUCCESS) return ct2vk_vk_map_result(r);
    disp->sets_used++;

    VkDescriptorBufferInfo dbis[8];
    VkWriteDescriptorSet writes[8];
    for (uint32_t i = 0; i < n_slices; ++i) {
        dbis[i].buffer = slices[i].buffer;
        dbis[i].offset = slices[i].offset;
        dbis[i].range  = slices[i].size;

        memset(&writes[i], 0, sizeof(writes[i]));
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &dbis[i];
    }
    vkUpdateDescriptorSets(ctx->device, n_slices, writes, 0, NULL);

    vkCmdBindPipeline(disp->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->pipeline);
    vkCmdBindDescriptorSets(disp->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout, 0, 1, &ds, 0, NULL);
    if (push_data && push_bytes > 0u) {
        vkCmdPushConstants(disp->cmd, pipe->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push_data);
    }
    vkCmdDispatch(disp->cmd, gx, gy, gz);
    return CT2VK_OK;
}

void ct2vk_vk_barrier(ct2vk_vk_dispatcher_t* disp) {
    if (!disp || !disp->recording) return;
    VkMemoryBarrier mb = {0};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(disp->cmd,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
}

ct2vk_status_t ct2vk_vk_flush(const ct2vk_vk_ctx_t* ctx, ct2vk_vk_dispatcher_t* disp) {
    if (!ctx || !disp) return CT2VK_ERR_INVALID_ARG;
    if (!disp->recording) return CT2VK_OK;

    VkResult r = vkEndCommandBuffer(disp->cmd);
    disp->recording = 0;
    if (r != VK_SUCCESS) return ct2vk_vk_map_result(r);

    r = vkResetFences(ctx->device, 1, &disp->fence);
    if (r != VK_SUCCESS) return ct2vk_vk_map_result(r);

    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &disp->cmd;

    r = vkQueueSubmit(ctx->queue, 1, &si, disp->fence);
    if (r != VK_SUCCESS) return ct2vk_vk_map_result(r);

    r = vkWaitForFences(ctx->device, 1, &disp->fence, VK_TRUE, UINT64_MAX);
    return ct2vk_vk_map_result(r);
}
