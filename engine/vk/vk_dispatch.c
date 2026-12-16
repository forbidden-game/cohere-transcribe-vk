#include "vk_dispatch.h"

#include <stdlib.h>
#include <string.h>

static uint64_t hash_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static uint64_t hash_binding_key(VkDescriptorSetLayout dsl,
                                 const ct2vk_vk_slice_t* slices,
                                 uint32_t n_slices) {
    uint64_t h = hash_mix64((uint64_t)(uintptr_t)dsl ^ ((uint64_t)n_slices << 56u));
    for (uint32_t i = 0u; i < n_slices; ++i) {
        h ^= hash_mix64((uint64_t)(uintptr_t)slices[i].buffer + (uint64_t)i * 0x9e3779b97f4a7c15ULL);
        h = (h << 13u) | (h >> 51u);
        h ^= hash_mix64((uint64_t)slices[i].offset ^ ((uint64_t)slices[i].size << 17u));
    }
    return h ? h : 1ULL;
}

static int binding_key_eq(const ct2vk_desc_cache_entry_t* e,
                          VkDescriptorSetLayout dsl,
                          const ct2vk_vk_slice_t* slices,
                          uint32_t n_slices) {
    if (e->dsl != dsl || e->n_slices != n_slices) return 0;
    for (uint32_t i = 0u; i < n_slices; ++i) {
        if (e->slices[i].buffer != slices[i].buffer ||
            e->slices[i].offset != slices[i].offset ||
            e->slices[i].size   != slices[i].size) {
            return 0;
        }
    }
    return 1;
}

static VkDescriptorSet alloc_and_write_set(const ct2vk_vk_ctx_t* ctx,
                                           VkDescriptorPool pool,
                                           VkDescriptorSetLayout dsl,
                                           const ct2vk_vk_slice_t* slices,
                                           uint32_t n_slices,
                                           VkResult* out_res) {
    VkDescriptorSetAllocateInfo dsai = {0};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;

    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkResult r = vkAllocateDescriptorSets(ctx->device, &dsai, &ds);
    if (out_res) *out_res = r;
    if (r != VK_SUCCESS) return VK_NULL_HANDLE;

    VkDescriptorBufferInfo dbis[8];
    VkWriteDescriptorSet writes[8];
    for (uint32_t i = 0u; i < n_slices; ++i) {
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
    return ds;
}

ct2vk_status_t ct2vk_vk_dispatcher_init(const ct2vk_vk_ctx_t* ctx,
                                        uint32_t max_sets_per_slice,
                                        ct2vk_vk_dispatcher_t* out_disp) {
    if (!ctx || !out_disp || max_sets_per_slice == 0u) return CT2VK_ERR_INVALID_ARG;
    memset(out_disp, 0, sizeof(*out_disp));
    out_disp->sets_cap = max_sets_per_slice;

    out_disp->cache = (ct2vk_desc_cache_entry_t*)calloc(CT2VK_DESC_CACHE_CAP, sizeof(*out_disp->cache));
    if (!out_disp->cache) return CT2VK_ERR_OOM;

    VkCommandPoolCreateInfo cpci = {0};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = ctx->queue_family;
    VkResult r = vkCreateCommandPool(ctx->device, &cpci, NULL, &out_disp->cmd_pool);
    if (r != VK_SUCCESS) {
        ct2vk_vk_dispatcher_destroy(ctx, out_disp);
        return ct2vk_vk_map_result(r);
    }

    VkCommandBufferAllocateInfo cbai = {0};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = out_disp->cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 2;
    r = vkAllocateCommandBuffers(ctx->device, &cbai, out_disp->cmds);
    if (r != VK_SUCCESS) {
        ct2vk_vk_dispatcher_destroy(ctx, out_disp);
        return ct2vk_vk_map_result(r);
    }
    out_disp->cmd = out_disp->cmds[0];

    /* Persistent descriptor pool for the cache (never reset during inference!) */
    {
        VkDescriptorPoolSize pool_sz = {0};
        pool_sz.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        pool_sz.descriptorCount = CT2VK_DESC_CACHE_CAP * 8u;

        VkDescriptorPoolCreateInfo dpci = {0};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = CT2VK_DESC_CACHE_CAP;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &pool_sz;
        r = vkCreateDescriptorPool(ctx->device, &dpci, NULL, &out_disp->cache_pool);
        if (r != VK_SUCCESS) {
            ct2vk_vk_dispatcher_destroy(ctx, out_disp);
            return ct2vk_vk_map_result(r);
        }
    }

    /* Per-slot overflow scratch pools + fences */
    for (uint32_t i = 0u; i < 2u; ++i) {
        VkDescriptorPoolSize pool_sz = {0};
        pool_sz.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        pool_sz.descriptorCount = max_sets_per_slice * 8u;

        VkDescriptorPoolCreateInfo dpci = {0};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = max_sets_per_slice;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &pool_sz;
        r = vkCreateDescriptorPool(ctx->device, &dpci, NULL, &out_disp->scratch_pools[i]);
        if (r != VK_SUCCESS) {
            ct2vk_vk_dispatcher_destroy(ctx, out_disp);
            return ct2vk_vk_map_result(r);
        }

        VkFenceCreateInfo fci = {0};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        r = vkCreateFence(ctx->device, &fci, NULL, &out_disp->fences[i]);
        if (r != VK_SUCCESS) {
            ct2vk_vk_dispatcher_destroy(ctx, out_disp);
            return ct2vk_vk_map_result(r);
        }
    }

    return CT2VK_OK;
}

void ct2vk_vk_dispatcher_destroy(const ct2vk_vk_ctx_t* ctx, ct2vk_vk_dispatcher_t* disp) {
    if (!disp) return;
    if (ctx && ctx->device != VK_NULL_HANDLE) {
        for (uint32_t i = 0u; i < 2u; ++i) {
            if (disp->fences[i] != VK_NULL_HANDLE) {
                if (disp->in_flight[i]) {
                    vkWaitForFences(ctx->device, 1, &disp->fences[i], VK_TRUE, UINT64_MAX);
                }
                vkDestroyFence(ctx->device, disp->fences[i], NULL);
            }
            if (disp->scratch_pools[i] != VK_NULL_HANDLE) {
                vkDestroyDescriptorPool(ctx->device, disp->scratch_pools[i], NULL);
            }
        }
        if (disp->cache_pool != VK_NULL_HANDLE) vkDestroyDescriptorPool(ctx->device, disp->cache_pool, NULL);
        if (disp->cmd_pool != VK_NULL_HANDLE)   vkDestroyCommandPool(ctx->device, disp->cmd_pool, NULL);
    }
    free(disp->cache);
    memset(disp, 0, sizeof(*disp));
}

static ct2vk_status_t wait_slot(const ct2vk_vk_ctx_t* ctx, ct2vk_vk_dispatcher_t* disp, uint32_t slot) {
    if (!disp->in_flight[slot]) return CT2VK_OK;
    VkResult r = vkWaitForFences(ctx->device, 1, &disp->fences[slot], VK_TRUE, UINT64_MAX);
    disp->in_flight[slot] = 0;
    return ct2vk_vk_map_result(r);
}

ct2vk_status_t ct2vk_vk_begin(const ct2vk_vk_ctx_t* ctx, ct2vk_vk_dispatcher_t* disp) {
    if (!ctx || !disp) return CT2VK_ERR_INVALID_ARG;
    if (disp->recording) return CT2VK_OK;

    uint32_t slot = disp->cur;
    ct2vk_status_t st = wait_slot(ctx, disp, slot);
    if (st != CT2VK_OK) return st;

    VkResult r = vkResetCommandBuffer(disp->cmds[slot], 0);
    if (r != VK_SUCCESS) return ct2vk_vk_map_result(r);

    if (disp->scratch_used[slot] > 0u) {
        r = vkResetDescriptorPool(ctx->device, disp->scratch_pools[slot], 0);
        if (r != VK_SUCCESS) return ct2vk_vk_map_result(r);
        disp->scratch_used[slot] = 0u;
    }

    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    r = vkBeginCommandBuffer(disp->cmds[slot], &bi);
    if (r != VK_SUCCESS) return ct2vk_vk_map_result(r);

    disp->cmd = disp->cmds[slot];
    disp->sets_used = 0u;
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

    /* 1. Fast O(1) lookup in persistent descriptor set cache */
    VkDescriptorSet ds = VK_NULL_HANDLE;
    uint64_t h = hash_binding_key(pipe->dsl, slices, n_slices);
    uint32_t mask = CT2VK_DESC_CACHE_CAP - 1u;
    uint32_t idx = (uint32_t)h & mask;
    uint32_t probe = 0u;
    int empty_slot = -1;

    for (; probe < 64u; ++probe) {
        uint32_t pos = (idx + probe) & mask;
        ct2vk_desc_cache_entry_t* e = &disp->cache[pos];
        if (!e->used) {
            empty_slot = (int)pos;
            break;
        }
        if (e->hash == h && binding_key_eq(e, pipe->dsl, slices, n_slices)) {
            ds = e->set;
            break;
        }
    }

    if (ds == VK_NULL_HANDLE) {
        VkResult r = VK_SUCCESS;
        /* Keep load factor <= 75% (<= 3072 cached unique sets; full Enc+Dec uses ~1300) */
        if (empty_slot >= 0 && disp->cache_used < (CT2VK_DESC_CACHE_CAP * 3u) / 4u) {
            ds = alloc_and_write_set(ctx, disp->cache_pool, pipe->dsl, slices, n_slices, &r);
            if (r != VK_SUCCESS) return ct2vk_vk_map_result(r);
            ct2vk_desc_cache_entry_t* e = &disp->cache[empty_slot];
            e->dsl = pipe->dsl;
            e->n_slices = n_slices;
            memcpy(e->slices, slices, n_slices * sizeof(ct2vk_vk_slice_t));
            e->set = ds;
            e->hash = h;
            e->used = 1u;
            disp->cache_used++;
        } else {
            /* Overflow fallback into resettable per-slot scratch pool */
            uint32_t slot = disp->cur;
            if (disp->scratch_used[slot] >= disp->sets_cap) {
                ct2vk_status_t st = ct2vk_vk_submit_async(ctx, disp);
                if (st != CT2VK_OK) return st;
                st = ct2vk_vk_begin(ctx, disp);
                if (st != CT2VK_OK) return st;
                slot = disp->cur;
            }
            ds = alloc_and_write_set(ctx, disp->scratch_pools[slot], pipe->dsl, slices, n_slices, &r);
            if (r != VK_SUCCESS) return ct2vk_vk_map_result(r);
            disp->scratch_used[slot]++;
            disp->sets_used++;
        }
    }

    VkCommandBuffer cmd = disp->cmds[disp->cur];
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout, 0, 1, &ds, 0, NULL);
    if (push_data && push_bytes > 0u) {
        vkCmdPushConstants(cmd, pipe->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push_data);
    }
    vkCmdDispatch(cmd, gx, gy, gz);
    return CT2VK_OK;
}

void ct2vk_vk_barrier(ct2vk_vk_dispatcher_t* disp) {
    if (!disp || !disp->recording) return;
    VkMemoryBarrier mb = {0};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(disp->cmds[disp->cur],
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
}

void ct2vk_vk_fill_u32(ct2vk_vk_dispatcher_t* disp,
                       ct2vk_vk_slice_t slice,
                       VkDeviceSize byte_off,
                       VkDeviceSize byte_size,
                       uint32_t value) {
    if (!disp || !disp->recording || byte_size == 0u) return;
    VkCommandBuffer cmd = disp->cmds[disp->cur];
    vkCmdFillBuffer(cmd, slice.buffer, slice.offset + byte_off, byte_size, value);
    VkMemoryBarrier mb = {0};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
}

ct2vk_status_t ct2vk_vk_submit_async(const ct2vk_vk_ctx_t* ctx, ct2vk_vk_dispatcher_t* disp) {
    if (!ctx || !disp) return CT2VK_ERR_INVALID_ARG;
    if (!disp->recording) return CT2VK_OK;

    uint32_t slot = disp->cur;
    VkResult r = vkEndCommandBuffer(disp->cmds[slot]);
    disp->recording = 0;
    if (r != VK_SUCCESS) return ct2vk_vk_map_result(r);

    r = vkResetFences(ctx->device, 1, &disp->fences[slot]);
    if (r != VK_SUCCESS) return ct2vk_vk_map_result(r);

    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &disp->cmds[slot];

    r = vkQueueSubmit(ctx->queue, 1, &si, disp->fences[slot]);
    if (r != VK_SUCCESS) return ct2vk_vk_map_result(r);

    disp->in_flight[slot] = 1;
    disp->cur ^= 1u;
    disp->cmd = disp->cmds[disp->cur];
    return CT2VK_OK;
}

ct2vk_status_t ct2vk_vk_flush(const ct2vk_vk_ctx_t* ctx, ct2vk_vk_dispatcher_t* disp) {
    if (!ctx || !disp) return CT2VK_ERR_INVALID_ARG;

    if (disp->recording) {
        ct2vk_status_t st = ct2vk_vk_submit_async(ctx, disp);
        if (st != CT2VK_OK) return st;
    }

    /* Wait for all in-flight command buffers (at most 2) */
    VkFence wait_list[2];
    uint32_t wait_cnt = 0u;
    for (uint32_t i = 0u; i < 2u; ++i) {
        if (disp->in_flight[i]) {
            wait_list[wait_cnt++] = disp->fences[i];
        }
    }
    if (wait_cnt == 0u) return CT2VK_OK;

    VkResult r = vkWaitForFences(ctx->device, wait_cnt, wait_list, VK_TRUE, UINT64_MAX);
    disp->in_flight[0] = 0;
    disp->in_flight[1] = 0;
    return ct2vk_vk_map_result(r);
}
