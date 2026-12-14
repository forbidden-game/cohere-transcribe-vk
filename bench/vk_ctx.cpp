#include "vk_ctx.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace ctvk {

static void vk_check(VkResult res, const char* what) {
    if (res != VK_SUCCESS) {
        char msg[256];
        std::snprintf(msg, sizeof(msg), "Vulkan error %d at %s", static_cast<int>(res), what);
        throw std::runtime_error(msg);
    }
}

static std::vector<uint32_t> read_spv(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        throw std::runtime_error("Failed to open SPIR-V file: " + path);
    }
    size_t sz = static_cast<size_t>(f.tellg());
    if (sz == 0 || (sz % 4) != 0) {
        throw std::runtime_error("Invalid SPIR-V size: " + path);
    }
    std::vector<uint32_t> buf(sz / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
    return buf;
}

VkContext::VkContext() {
    VkApplicationInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    ai.pApplicationName = "cohere_transcribe_vk_bench";
    ai.applicationVersion = 1;
    ai.pEngineName = "ctvk";
    ai.engineVersion = 1;
    ai.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &ai;
    vk_check(vkCreateInstance(&ici, nullptr, &instance_), "vkCreateInstance");

    uint32_t dev_count = 0;
    vk_check(vkEnumeratePhysicalDevices(instance_, &dev_count, nullptr), "vkEnumeratePhysicalDevices");
    if (dev_count == 0) {
        throw std::runtime_error("No Vulkan physical devices found");
    }
    std::vector<VkPhysicalDevice> devs(dev_count);
    vk_check(vkEnumeratePhysicalDevices(instance_, &dev_count, devs.data()), "vkEnumeratePhysicalDevices");
    phys_ = devs[0];

    // Query properties + subgroup size control properties
    VkPhysicalDeviceSubgroupSizeControlProperties sg_props{};
    sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &sg_props;
    vkGetPhysicalDeviceProperties2(phys_, &props2);

    device_name_ = props2.properties.deviceName;
    timestamp_period_ns_ = props2.properties.limits.timestampPeriod;
    min_subgroup_size_ = sg_props.minSubgroupSize;
    max_subgroup_size_ = sg_props.maxSubgroupSize;

    // Pick compute queue family
    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qf_count, qfs.data());
    bool found_qf = false;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qfs[i].timestampValidBits > 0) {
            queue_family_ = i;
            found_qf = true;
            break;
        }
    }
    if (!found_qf) {
        throw std::runtime_error("No compute queue family with timestamp support found");
    }

    // Check available device extensions
    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(phys_, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> exts(ext_count);
    vkEnumerateDeviceExtensionProperties(phys_, nullptr, &ext_count, exts.data());
    auto has_ext = [&](const char* name) {
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName, name) == 0) return true;
        }
        return false;
    };

    std::vector<const char*> enabled_exts;
    if (has_ext(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) {
        enabled_exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    }
    if (has_ext(VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME)) {
        enabled_exts.push_back(VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME);
        has_bf16_coopmat_ = true;
    }

    // Feature chain
    VkPhysicalDeviceShaderBfloat16FeaturesKHR bf16_feat{};
    bf16_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR;
    bf16_feat.shaderBFloat16Type = VK_TRUE;
    bf16_feat.shaderBFloat16DotProduct = VK_TRUE;
    bf16_feat.shaderBFloat16CooperativeMatrix = VK_TRUE;

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop_feat{};
    coop_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    coop_feat.cooperativeMatrix = VK_TRUE;
    coop_feat.pNext = has_bf16_coopmat_ ? &bf16_feat : nullptr;

    VkPhysicalDeviceVulkan13Features vk13{};
    vk13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    vk13.subgroupSizeControl = VK_TRUE;
    vk13.computeFullSubgroups = VK_TRUE;
    vk13.shaderIntegerDotProduct = VK_TRUE;
    vk13.maintenance4 = VK_TRUE;
    vk13.pNext = &coop_feat;

    VkPhysicalDeviceVulkan12Features vk12{};
    vk12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    vk12.shaderFloat16 = VK_TRUE;
    vk12.shaderInt8 = VK_TRUE;
    vk12.storageBuffer8BitAccess = VK_TRUE;
    vk12.uniformAndStorageBuffer8BitAccess = VK_TRUE;
    vk12.vulkanMemoryModel = VK_TRUE;
    vk12.vulkanMemoryModelDeviceScope = VK_TRUE;
    vk12.pNext = &vk13;

    VkPhysicalDeviceVulkan11Features vk11{};
    vk11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    vk11.storageBuffer16BitAccess = VK_TRUE;
    vk11.uniformAndStorageBuffer16BitAccess = VK_TRUE;
    vk11.pNext = &vk12;

    VkPhysicalDeviceFeatures2 feat2{};
    feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    feat2.features.shaderInt16 = VK_TRUE;
    feat2.pNext = &vk11;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = queue_family_;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &feat2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(enabled_exts.size());
    dci.ppEnabledExtensionNames = enabled_exts.data();
    vk_check(vkCreateDevice(phys_, &dci, nullptr, &device_), "vkCreateDevice");

    vkGetDeviceQueue(device_, queue_family_, 0, &queue_);

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = queue_family_;
    vk_check(vkCreateCommandPool(device_, &cpci, nullptr, &cmd_pool_), "vkCreateCommandPool");
}

VkContext::~VkContext() {
    if (device_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
        if (cmd_pool_ != VK_NULL_HANDLE) vkDestroyCommandPool(device_, cmd_pool_, nullptr);
        vkDestroyDevice(device_, nullptr);
    }
    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
    }
}

void VkContext::print_device_info() const {
    std::printf("Vulkan Device: %s\n", device_name_.c_str());
    std::printf("  Timestamp period: %.4f ns | Subgroup size: [%u, %u] | BF16 CoopMat: %s\n",
                timestamp_period_ns_, min_subgroup_size_, max_subgroup_size_,
                has_bf16_coopmat_ ? "YES" : "NO");
}

uint32_t VkContext::find_memory_type(uint32_t type_filter, VkMemoryPropertyFlags props) const {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys_, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((type_filter & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & props) == props)) {
            return i;
        }
    }
    throw std::runtime_error("Failed to find matching Vulkan memory type");
}

Buffer VkContext::create_buffer(VkDeviceSize size, VkBufferUsageFlags usage, bool host_cached) {
    Buffer buf{};
    buf.size = size;

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vk_check(vkCreateBuffer(device_, &bci, nullptr, &buf.handle), "vkCreateBuffer");

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device_, buf.handle, &req);

    VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                 (host_cached ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT
                                              : VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = find_memory_type(req.memoryTypeBits, want);
    vk_check(vkAllocateMemory(device_, &mai, nullptr, &buf.memory), "vkAllocateMemory");
    vk_check(vkBindBufferMemory(device_, buf.handle, buf.memory, 0), "vkBindBufferMemory");
    vk_check(vkMapMemory(device_, buf.memory, 0, size, 0, &buf.mapped), "vkMapMemory");
    return buf;
}

void VkContext::flush_buffer(const Buffer& buf) {
    VkMappedMemoryRange r{};
    r.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    r.memory = buf.memory;
    r.offset = 0;
    r.size = VK_WHOLE_SIZE;
    vk_check(vkFlushMappedMemoryRanges(device_, 1, &r), "vkFlushMappedMemoryRanges");
}

void VkContext::invalidate_buffer(const Buffer& buf) {
    VkMappedMemoryRange r{};
    r.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    r.memory = buf.memory;
    r.offset = 0;
    r.size = VK_WHOLE_SIZE;
    vk_check(vkInvalidateMappedMemoryRanges(device_, 1, &r), "vkInvalidateMappedMemoryRanges");
}

void VkContext::destroy_buffer(Buffer& buf) {
    if (buf.mapped) {
        vkUnmapMemory(device_, buf.memory);
        buf.mapped = nullptr;
    }
    if (buf.handle != VK_NULL_HANDLE) {
        vkDestroyBuffer(device_, buf.handle, nullptr);
        buf.handle = VK_NULL_HANDLE;
    }
    if (buf.memory != VK_NULL_HANDLE) {
        vkFreeMemory(device_, buf.memory, nullptr);
        buf.memory = VK_NULL_HANDLE;
    }
}

ComputePipeline VkContext::create_pipeline(
    const std::string& spv_path,
    uint32_t storage_buffer_count,
    uint32_t push_constant_size,
    uint32_t required_subgroup_size,
    uint32_t spec_local_size_x,
    uint32_t spec_const1) {
    ComputePipeline p{};
    p.binding_count = storage_buffer_count;

    auto code = read_spv(spv_path);
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = code.size() * sizeof(uint32_t);
    smci.pCode = code.data();
    vk_check(vkCreateShaderModule(device_, &smci, nullptr, &p.module), "vkCreateShaderModule");

    std::vector<VkDescriptorSetLayoutBinding> bindings(storage_buffer_count);
    for (uint32_t i = 0; i < storage_buffer_count; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = storage_buffer_count;
    dslci.pBindings = bindings.data();
    vk_check(vkCreateDescriptorSetLayout(device_, &dslci, nullptr, &p.dsl), "vkCreateDescriptorSetLayout");

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = push_constant_size;

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &p.dsl;
    plci.pushConstantRangeCount = push_constant_size > 0 ? 1 : 0;
    plci.pPushConstantRanges = push_constant_size > 0 ? &pcr : nullptr;
    vk_check(vkCreatePipelineLayout(device_, &plci, nullptr, &p.layout), "vkCreatePipelineLayout");

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg_info{};
    sg_info.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    sg_info.requiredSubgroupSize = required_subgroup_size;

    VkSpecializationMapEntry spec_entries[2] = {
        {0, 0, sizeof(uint32_t)},
        {1, sizeof(uint32_t), sizeof(uint32_t)},
    };
    uint32_t spec_vals[2] = {spec_local_size_x, spec_const1};
    VkSpecializationInfo spec_info{};
    spec_info.mapEntryCount = (spec_const1 > 0) ? 2u : 1u;
    spec_info.pMapEntries = spec_entries;
    spec_info.dataSize = spec_info.mapEntryCount * sizeof(uint32_t);
    spec_info.pData = spec_vals;

    VkPipelineShaderStageCreateInfo stage{};
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = p.module;
    stage.pName = "main";
    if (spec_local_size_x > 0) {
        stage.pSpecializationInfo = &spec_info;
    }
    if (required_subgroup_size > 0) {
        stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        stage.pNext = &sg_info;
    } else {
        stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT;
    }

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage = stage;
    cpci.layout = p.layout;
    vk_check(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cpci, nullptr, &p.pipeline),
             ("vkCreateComputePipelines(" + spv_path + ")").c_str());
    return p;
}

void VkContext::destroy_pipeline(ComputePipeline& p) {
    if (p.pipeline) vkDestroyPipeline(device_, p.pipeline, nullptr);
    if (p.layout) vkDestroyPipelineLayout(device_, p.layout, nullptr);
    if (p.dsl) vkDestroyDescriptorSetLayout(device_, p.dsl, nullptr);
    if (p.module) vkDestroyShaderModule(device_, p.module, nullptr);
    p = {};
}

VkDescriptorPool VkContext::create_descriptor_pool(uint32_t max_sets, uint32_t max_storage_buffers) {
    VkDescriptorPoolSize sz{};
    sz.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    sz.descriptorCount = max_storage_buffers;

    VkDescriptorPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pci.maxSets = max_sets;
    pci.poolSizeCount = 1;
    pci.pPoolSizes = &sz;

    VkDescriptorPool pool = VK_NULL_HANDLE;
    vk_check(vkCreateDescriptorPool(device_, &pci, nullptr, &pool), "vkCreateDescriptorPool");
    return pool;
}

VkDescriptorSet VkContext::allocate_and_update_set(
    VkDescriptorPool pool,
    const ComputePipeline& pipe,
    const std::vector<VkBuffer>& buffers) {
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &pipe.dsl;

    VkDescriptorSet ds = VK_NULL_HANDLE;
    vk_check(vkAllocateDescriptorSets(device_, &ai, &ds), "vkAllocateDescriptorSets");

    std::vector<VkDescriptorBufferInfo> infos(buffers.size());
    std::vector<VkWriteDescriptorSet> writes(buffers.size());
    for (size_t i = 0; i < buffers.size(); ++i) {
        infos[i].buffer = buffers[i];
        infos[i].offset = 0;
        infos[i].range = VK_WHOLE_SIZE;

        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds;
        writes[i].dstBinding = static_cast<uint32_t>(i);
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(device_, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    return ds;
}

VkCommandBuffer VkContext::alloc_cmd() {
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = cmd_pool_;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vk_check(vkAllocateCommandBuffers(device_, &ai, &cmd), "vkAllocateCommandBuffers");
    return cmd;
}

void VkContext::free_cmd(VkCommandBuffer cmd) {
    vkFreeCommandBuffers(device_, cmd_pool_, 1, &cmd);
}

void VkContext::submit_and_wait(VkCommandBuffer cmd) {
    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    vk_check(vkCreateFence(device_, &fci, nullptr, &fence), "vkCreateFence");

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    vk_check(vkQueueSubmit(queue_, 1, &si, fence), "vkQueueSubmit");
    vk_check(vkWaitForFences(device_, 1, &fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
    vkDestroyFence(device_, fence, nullptr);
}

VkQueryPool VkContext::create_timestamp_pool(uint32_t count) {
    VkQueryPoolCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qci.queryCount = count;
    VkQueryPool pool = VK_NULL_HANDLE;
    vk_check(vkCreateQueryPool(device_, &qci, nullptr, &pool), "vkCreateQueryPool");
    return pool;
}

double VkContext::timestamps_ms(VkQueryPool pool, uint32_t start_idx, uint32_t end_idx) const {
    uint64_t ts[2] = {0, 0};
    vk_check(vkGetQueryPoolResults(
                 device_, pool, start_idx, 2, sizeof(ts), ts, sizeof(uint64_t),
                 VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
             "vkGetQueryPoolResults");
    uint64_t diff = ts[end_idx - start_idx] - ts[0];
    return static_cast<double>(diff) * timestamp_period_ns_ * 1e-6;
}

} // namespace ctvk
