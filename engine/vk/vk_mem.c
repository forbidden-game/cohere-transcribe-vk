#include "vk_mem.h"
#include "../pal/pal.h"

#include <stdlib.h>
#include <string.h>

static VkDeviceSize align_up_dev(VkDeviceSize v, VkDeviceSize a) {
    return (v + a - 1u) & ~(a - 1u);
}

static int find_mem_type(const ct2vk_vk_ctx_t* ctx,
                         uint32_t type_bits,
                         VkMemoryPropertyFlags req_flags,
                         uint32_t* out_idx) {
    const VkPhysicalDeviceMemoryProperties* mp = &ctx->mem_props;
    for (uint32_t i = 0; i < mp->memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) &&
            ((mp->memoryTypes[i].propertyFlags & req_flags) == req_flags)) {
            *out_idx = i;
            return 1;
        }
    }
    return 0;
}

ct2vk_status_t ct2vk_vk_buf_create(const ct2vk_vk_ctx_t* ctx,
                                   VkDeviceSize size,
                                   VkBufferUsageFlags usage,
                                   int require_device_local,
                                   int require_host_visible,
                                   ct2vk_vk_buf_t* out_buf) {
    if (!ctx || size == 0 || !out_buf) return CT2VK_ERR_INVALID_ARG;
    memset(out_buf, 0, sizeof(*out_buf));

    VkBufferCreateInfo bci = {0};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkResult r = vkCreateBuffer(ctx->device, &bci, NULL, &out_buf->buffer);
    if (r != VK_SUCCESS) return ct2vk_vk_map_result(r);

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(ctx->device, out_buf->buffer, &req);

    uint32_t mem_idx = 0;
    int found = 0;
    VkMemoryPropertyFlags chosen_flags = 0;

    if (require_device_local && require_host_visible) {
        chosen_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        found = find_mem_type(ctx, req.memoryTypeBits, chosen_flags, &mem_idx);
    } else if (require_device_local) {
        /* On UMA prefer DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT for zero-copy access! */
        if (ctx->info.is_uma) {
            chosen_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            found = find_mem_type(ctx, req.memoryTypeBits, chosen_flags, &mem_idx);
        }
        if (!found) {
            chosen_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
            found = find_mem_type(ctx, req.memoryTypeBits, chosen_flags, &mem_idx);
        }
    } else {
        chosen_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        found = find_mem_type(ctx, req.memoryTypeBits, chosen_flags, &mem_idx);
    }

    if (!found) {
        vkDestroyBuffer(ctx->device, out_buf->buffer, NULL);
        memset(out_buf, 0, sizeof(*out_buf));
        return CT2VK_ERR_VULKAN;
    }

    VkMemoryAllocateInfo mai = {0};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mem_idx;

    r = vkAllocateMemory(ctx->device, &mai, NULL, &out_buf->memory);
    if (r != VK_SUCCESS) {
        vkDestroyBuffer(ctx->device, out_buf->buffer, NULL);
        memset(out_buf, 0, sizeof(*out_buf));
        return ct2vk_vk_map_result(r);
    }

    r = vkBindBufferMemory(ctx->device, out_buf->buffer, out_buf->memory, 0);
    if (r != VK_SUCCESS) {
        ct2vk_vk_buf_destroy(ctx, out_buf);
        return ct2vk_vk_map_result(r);
    }

    out_buf->size = size;
    VkMemoryPropertyFlags actual = ctx->mem_props.memoryTypes[mem_idx].propertyFlags;
    out_buf->is_device_local = (actual & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ? 1 : 0;

    if (actual & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        r = vkMapMemory(ctx->device, out_buf->memory, 0, VK_WHOLE_SIZE, 0, &out_buf->mapped);
        if (r != VK_SUCCESS) {
            ct2vk_vk_buf_destroy(ctx, out_buf);
            return ct2vk_vk_map_result(r);
        }
    }

    return CT2VK_OK;
}

void ct2vk_vk_buf_destroy(const ct2vk_vk_ctx_t* ctx, ct2vk_vk_buf_t* buf) {
    if (!ctx || !buf || ctx->device == VK_NULL_HANDLE) return;
    if (buf->mapped && buf->memory != VK_NULL_HANDLE) {
        vkUnmapMemory(ctx->device, buf->memory);
    }
    if (buf->buffer != VK_NULL_HANDLE) vkDestroyBuffer(ctx->device, buf->buffer, NULL);
    if (buf->memory != VK_NULL_HANDLE) vkFreeMemory(ctx->device, buf->memory, NULL);
    memset(buf, 0, sizeof(*buf));
}

static ct2vk_status_t copy_buffer_sync(const ct2vk_vk_ctx_t* ctx,
                                       VkCommandPool cmd_pool,
                                       VkBuffer src, VkDeviceSize src_off,
                                       VkBuffer dst, VkDeviceSize dst_off,
                                       VkDeviceSize bytes) {
    VkCommandBufferAllocateInfo cbai = {0};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkResult r = vkAllocateCommandBuffers(ctx->device, &cbai, &cmd);
    if (r != VK_SUCCESS) return ct2vk_vk_map_result(r);

    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);

    VkBufferCopy region = {0};
    region.srcOffset = src_off;
    region.dstOffset = dst_off;
    region.size = bytes;
    vkCmdCopyBuffer(cmd, src, dst, 1, &region);
    vkEndCommandBuffer(cmd);

    VkFenceCreateInfo fci = {0};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    r = vkCreateFence(ctx->device, &fci, NULL, &fence);
    if (r != VK_SUCCESS) {
        vkFreeCommandBuffers(ctx->device, cmd_pool, 1, &cmd);
        return ct2vk_vk_map_result(r);
    }

    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    r = vkQueueSubmit(ctx->queue, 1, &si, fence);
    if (r == VK_SUCCESS) {
        r = vkWaitForFences(ctx->device, 1, &fence, VK_TRUE, UINT64_MAX);
    }

    vkDestroyFence(ctx->device, fence, NULL);
    vkFreeCommandBuffers(ctx->device, cmd_pool, 1, &cmd);
    return ct2vk_vk_map_result(r);
}

ct2vk_status_t ct2vk_vk_weight_pool_init(const ct2vk_vk_ctx_t* ctx,
                                         VkDeviceSize slab_bytes,
                                         ct2vk_vk_weight_pool_t* out_pool) {
    if (!ctx || !out_pool) return CT2VK_ERR_INVALID_ARG;
    memset(out_pool, 0, sizeof(*out_pool));

    VkDeviceSize cap = slab_bytes;
    if (cap == 0 || cap > 256ull * 1024ull * 1024ull) {
        cap = 256ull * 1024ull * 1024ull;
    }
    if (ctx->max_buffer_size > 0 && cap > ctx->max_buffer_size) {
        cap = ctx->max_buffer_size & ~(VkDeviceSize)255u;
    }
    out_pool->slab_capacity = cap;

    if (!ctx->info.is_uma) {
        ct2vk_status_t st = ct2vk_vk_buf_create(
            ctx, 32ull * 1024ull * 1024ull,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            0, 1, &out_pool->staging);
        if (st != CT2VK_OK) return st;
    }
    return CT2VK_OK;
}

ct2vk_status_t ct2vk_vk_weight_pool_reserve(const ct2vk_vk_ctx_t* ctx,
                                            ct2vk_vk_weight_pool_t* pool,
                                            VkDeviceSize bytes,
                                            ct2vk_vk_slice_t* out_slice,
                                            void** out_mapped) {
    if (!ctx || !pool || bytes == 0 || !out_slice) return CT2VK_ERR_INVALID_ARG;

    VkDeviceSize align = (ctx->min_ssbo_align > 256u) ? ctx->min_ssbo_align : 256u;
    VkDeviceSize aligned_bytes = align_up_dev(bytes, align);

    /* Find or allocate a slab with enough room */
    uint32_t sidx = pool->slab_count;
    if (pool->slab_count > 0) {
        uint32_t last = pool->slab_count - 1u;
        if (pool->slab_used[last] + aligned_bytes <= pool->slabs[last].size) {
            sidx = last;
        }
    }

    if (sidx == pool->slab_count) {
        if (pool->slab_count >= CT2VK_MAX_WEIGHT_SLABS) return CT2VK_ERR_OOM;
        VkDeviceSize alloc_sz = (aligned_bytes > pool->slab_capacity) ? aligned_bytes : pool->slab_capacity;
        ct2vk_status_t st = ct2vk_vk_buf_create(
            ctx, alloc_sz,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            1, 0, &pool->slabs[sidx]);
        if (st != CT2VK_OK) return st;
        pool->slab_used[sidx] = 0;
        pool->slab_count++;
    }

    VkDeviceSize off = pool->slab_used[sidx];
    pool->slab_used[sidx] = off + aligned_bytes;

    out_slice->buffer = pool->slabs[sidx].buffer;
    out_slice->offset = off;
    out_slice->size   = bytes;
    if (out_mapped) {
        *out_mapped = pool->slabs[sidx].mapped ? ((uint8_t*)pool->slabs[sidx].mapped + off) : NULL;
    }
    return CT2VK_OK;
}

ct2vk_status_t ct2vk_vk_weight_pool_enqueue_rows(ct2vk_vk_weight_pool_t* pool,
                                                 void* dst_mapped,
                                                 const void* const* srcs,
                                                 const size_t* src_row_bytes,
                                                 uint32_t src_count,
                                                 size_t rows) {
    if (!pool || !dst_mapped || !srcs || !src_row_bytes ||
        src_count == 0u || src_count > 3u || rows == 0u) {
        return CT2VK_ERR_INVALID_ARG;
    }
    if (pool->copy_job_count >= pool->copy_job_cap) {
        uint32_t new_cap = (pool->copy_job_cap == 0u) ? 512u : (pool->copy_job_cap * 2u);
        ct2vk_vk_copy_job_t* grown = (ct2vk_vk_copy_job_t*)realloc(
            pool->copy_jobs, (size_t)new_cap * sizeof(ct2vk_vk_copy_job_t));
        if (!grown) return CT2VK_ERR_OOM;
        pool->copy_jobs = grown;
        pool->copy_job_cap = new_cap;
    }
    ct2vk_vk_copy_job_t* j = &pool->copy_jobs[pool->copy_job_count++];
    memset(j, 0, sizeof(*j));
    j->dst       = (uint8_t*)dst_mapped;
    j->src_count = src_count;
    j->rows      = rows;
    size_t row_sum = 0u;
    for (uint32_t s = 0u; s < src_count; ++s) {
        j->srcs[s]          = (const uint8_t*)srcs[s];
        j->src_row_bytes[s] = src_row_bytes[s];
        row_sum += src_row_bytes[s];
    }
    j->total_bytes = rows * row_sum;
    return CT2VK_OK;
}

ct2vk_status_t ct2vk_vk_weight_pool_upload(const ct2vk_vk_ctx_t* ctx,
                                           ct2vk_vk_weight_pool_t* pool,
                                           VkCommandPool cmd_pool,
                                           const void* src_host,
                                           VkDeviceSize bytes,
                                           ct2vk_vk_slice_t* out_slice) {
    if (!ctx || !pool || !src_host || bytes == 0 || !out_slice) return CT2VK_ERR_INVALID_ARG;

    void* mapped = NULL;
    ct2vk_status_t st = ct2vk_vk_weight_pool_reserve(ctx, pool, bytes, out_slice, &mapped);
    if (st != CT2VK_OK) return st;

    if (mapped) {
        memcpy(mapped, src_host, (size_t)bytes);
        return CT2VK_OK;
    }

    /* Find the slab that owns out_slice->buffer (always last slab when newly allocated or reused) */
    uint32_t sidx = pool->slab_count - 1u;
    return ct2vk_vk_upload_slice(
        ctx, cmd_pool, &pool->staging, &pool->slabs[sidx], out_slice->offset, src_host, bytes);
}

ct2vk_status_t ct2vk_vk_weight_pool_upload_mmap(const ct2vk_vk_ctx_t* ctx,
                                                ct2vk_vk_weight_pool_t* pool,
                                                VkCommandPool cmd_pool,
                                                const void* src_persistent,
                                                VkDeviceSize bytes,
                                                ct2vk_vk_slice_t* out_slice) {
    if (!ctx || !pool || !src_persistent || bytes == 0 || !out_slice) return CT2VK_ERR_INVALID_ARG;

    void* mapped = NULL;
    ct2vk_status_t st = ct2vk_vk_weight_pool_reserve(ctx, pool, bytes, out_slice, &mapped);
    if (st != CT2VK_OK) return st;

    if (mapped) {
        const void* srcs[1] = { src_persistent };
        size_t rbytes[1] = { (size_t)bytes };
        return ct2vk_vk_weight_pool_enqueue_rows(pool, mapped, srcs, rbytes, 1u, 1u);
    }

    uint32_t sidx = pool->slab_count - 1u;
    return ct2vk_vk_upload_slice(
        ctx, cmd_pool, &pool->staging, &pool->slabs[sidx], out_slice->offset, src_persistent, bytes);
}

typedef struct {
    const ct2vk_vk_copy_job_t* jobs;
    uint32_t                   start;
    uint32_t                   end;
} copy_worker_ctx_t;

static void weight_copy_worker(void* arg) {
    copy_worker_ctx_t* w = (copy_worker_ctx_t*)arg;
    for (uint32_t i = w->start; i < w->end; ++i) {
        const ct2vk_vk_copy_job_t* j = &w->jobs[i];
        if (j->rows == 1u && j->src_count == 1u) {
            memcpy(j->dst, j->srcs[0], j->src_row_bytes[0]);
        } else {
            /* Strictly sequential destination writes for full WC burst speed and zero page re-visits */
            uint8_t* dst = j->dst;
            const uint8_t* s0 = j->srcs[0];
            const uint8_t* s1 = (j->src_count > 1u) ? j->srcs[1] : NULL;
            const uint8_t* s2 = (j->src_count > 2u) ? j->srcs[2] : NULL;
            size_t r0 = j->src_row_bytes[0];
            size_t r1 = (j->src_count > 1u) ? j->src_row_bytes[1] : 0u;
            size_t r2 = (j->src_count > 2u) ? j->src_row_bytes[2] : 0u;
            for (size_t r = 0u; r < j->rows; ++r) {
                memcpy(dst, s0, r0); dst += r0; s0 += r0;
                if (s1) { memcpy(dst, s1, r1); dst += r1; s1 += r1; }
                if (s2) { memcpy(dst, s2, r2); dst += r2; s2 += r2; }
            }
        }
    }
}

void ct2vk_vk_weight_pool_finish_load(const ct2vk_vk_ctx_t* ctx, ct2vk_vk_weight_pool_t* pool) {
    if (!ctx || !pool) return;

    if (pool->copy_job_count > 0u) {
        uint32_t n = pool->copy_job_count;
        size_t total_bytes = 0u;
        for (uint32_t i = 0u; i < n; ++i) {
            total_bytes += pool->copy_jobs[i].total_bytes;
        }

        uint32_t n_threads = pal_cpu_count();
        if (n_threads > 10u) n_threads = 10u;
        if (total_bytes < 4u * 1024u * 1024u || n < 2u) n_threads = 1u;
        if (n_threads > n) n_threads = n;

        copy_worker_ctx_t wctx[10];
        pal_thread_t* threads[10];
        memset(threads, 0, sizeof(threads));

        size_t target = (total_bytes + n_threads - 1u) / n_threads;
        uint32_t cur = 0u;
        uint32_t active = 0u;
        for (uint32_t ti = 0u; ti < n_threads && cur < n; ++ti) {
            uint32_t start = cur;
            size_t acc = 0u;
            if (ti + 1u == n_threads) {
                cur = n;
            } else {
                while (cur < n) {
                    acc += pool->copy_jobs[cur].total_bytes;
                    cur++;
                    if (acc >= target) break;
                }
            }
            wctx[active].jobs  = pool->copy_jobs;
            wctx[active].start = start;
            wctx[active].end   = cur;
            if (active > 0u) {
                threads[active] = pal_thread_create(weight_copy_worker, &wctx[active]);
                if (!threads[active]) {
                    weight_copy_worker(&wctx[active]);
                }
            }
            active++;
        }

        if (active > 0u) {
            weight_copy_worker(&wctx[0]);
            for (uint32_t ti = 1u; ti < active; ++ti) {
                if (threads[ti]) pal_thread_join(threads[ti]);
            }
        }

        free(pool->copy_jobs);
        pool->copy_jobs = NULL;
        pool->copy_job_count = 0u;
        pool->copy_job_cap = 0u;
    }

    ct2vk_vk_buf_destroy(ctx, &pool->staging);
}

void ct2vk_vk_weight_pool_destroy(const ct2vk_vk_ctx_t* ctx, ct2vk_vk_weight_pool_t* pool) {
    if (!ctx || !pool) return;
    free(pool->copy_jobs);
    ct2vk_vk_buf_destroy(ctx, &pool->staging);
    for (uint32_t i = 0; i < pool->slab_count; ++i) {
        ct2vk_vk_buf_destroy(ctx, &pool->slabs[i]);
    }
    memset(pool, 0, sizeof(*pool));
}

ct2vk_status_t ct2vk_vk_upload_slice(const ct2vk_vk_ctx_t* ctx,
                                     VkCommandPool cmd_pool,
                                     ct2vk_vk_buf_t* staging,
                                     const ct2vk_vk_buf_t* dst_buf,
                                     VkDeviceSize dst_offset,
                                     const void* src_host,
                                     VkDeviceSize bytes) {
    if (!ctx || !dst_buf || !src_host || bytes == 0) return CT2VK_ERR_INVALID_ARG;
    if (dst_offset + bytes > dst_buf->size) return CT2VK_ERR_INVALID_ARG;

    if (dst_buf->mapped) {
        memcpy((uint8_t*)dst_buf->mapped + dst_offset, src_host, (size_t)bytes);
        return CT2VK_OK;
    }

    if (!staging || !staging->mapped || staging->size == 0) return CT2VK_ERR_VULKAN;
    const uint8_t* sp = (const uint8_t*)src_host;
    VkDeviceSize done = 0;
    while (done < bytes) {
        VkDeviceSize chunk = bytes - done;
        if (chunk > staging->size) chunk = staging->size;
        memcpy(staging->mapped, sp + done, (size_t)chunk);
        ct2vk_status_t st = copy_buffer_sync(ctx, cmd_pool, staging->buffer, 0,
                                             dst_buf->buffer, dst_offset + done, chunk);
        if (st != CT2VK_OK) return st;
        done += chunk;
    }
    return CT2VK_OK;
}

ct2vk_status_t ct2vk_vk_download_slice(const ct2vk_vk_ctx_t* ctx,
                                       VkCommandPool cmd_pool,
                                       ct2vk_vk_buf_t* staging,
                                       const ct2vk_vk_buf_t* src_buf,
                                       VkDeviceSize src_offset,
                                       void* dst_host,
                                       VkDeviceSize bytes) {
    if (!ctx || !src_buf || !dst_host || bytes == 0) return CT2VK_ERR_INVALID_ARG;
    if (src_offset + bytes > src_buf->size) return CT2VK_ERR_INVALID_ARG;

    if (src_buf->mapped) {
        memcpy(dst_host, (const uint8_t*)src_buf->mapped + src_offset, (size_t)bytes);
        return CT2VK_OK;
    }

    if (!staging || !staging->mapped || staging->size == 0) return CT2VK_ERR_VULKAN;
    uint8_t* dp = (uint8_t*)dst_host;
    VkDeviceSize done = 0;
    while (done < bytes) {
        VkDeviceSize chunk = bytes - done;
        if (chunk > staging->size) chunk = staging->size;
        ct2vk_status_t st = copy_buffer_sync(ctx, cmd_pool, src_buf->buffer, src_offset + done,
                                             staging->buffer, 0, chunk);
        if (st != CT2VK_OK) return st;
        memcpy(dp + done, staging->mapped, (size_t)chunk);
        done += chunk;
    }
    return CT2VK_OK;
}
