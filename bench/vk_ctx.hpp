#pragma once

#include <vulkan/vulkan.h>
#include <cstdint>
#include <string>
#include <vector>

namespace ctvk {

struct Buffer {
    VkBuffer handle = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
};

struct ComputePipeline {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkShaderModule module = VK_NULL_HANDLE;
    uint32_t binding_count = 0;
};

class VkContext {
public:
    VkContext();
    ~VkContext();

    VkContext(const VkContext&) = delete;
    VkContext& operator=(const VkContext&) = delete;

    void print_device_info() const;

    Buffer create_buffer(VkDeviceSize size, VkBufferUsageFlags usage, bool host_cached = false);
    void flush_buffer(const Buffer& buf);
    void invalidate_buffer(const Buffer& buf);
    void destroy_buffer(Buffer& buf);

    ComputePipeline create_pipeline(
        const std::string& spv_path,
        uint32_t storage_buffer_count,
        uint32_t push_constant_size,
        uint32_t required_subgroup_size = 0,
        uint32_t spec_local_size_x = 0,
        uint32_t spec_const1 = 0);
    void destroy_pipeline(ComputePipeline& p);

    VkDescriptorPool create_descriptor_pool(uint32_t max_sets, uint32_t max_storage_buffers);
    VkDescriptorSet allocate_and_update_set(
        VkDescriptorPool pool,
        const ComputePipeline& pipe,
        const std::vector<VkBuffer>& buffers);

    VkCommandBuffer alloc_cmd();
    void free_cmd(VkCommandBuffer cmd);

    // Executes command buffer and waits for completion. Returns elapsed GPU time in ms if timestamps used.
    void submit_and_wait(VkCommandBuffer cmd);

    VkQueryPool create_timestamp_pool(uint32_t count);
    double timestamps_ms(VkQueryPool pool, uint32_t start_idx, uint32_t end_idx) const;

    VkDevice device() const { return device_; }
    VkPhysicalDevice phys_device() const { return phys_; }
    double timestamp_period_ns() const { return timestamp_period_ns_; }
    uint32_t min_subgroup_size() const { return min_subgroup_size_; }
    uint32_t max_subgroup_size() const { return max_subgroup_size_; }
    bool has_bf16_coopmat() const { return has_bf16_coopmat_; }

private:
    uint32_t find_memory_type(uint32_t type_filter, VkMemoryPropertyFlags props) const;

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    uint32_t queue_family_ = 0;

    std::string device_name_;
    double timestamp_period_ns_ = 1.0;
    uint32_t min_subgroup_size_ = 8;
    uint32_t max_subgroup_size_ = 32;
    bool has_bf16_coopmat_ = false;
};

} // namespace ctvk
