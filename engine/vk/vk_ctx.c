#include "vk_ctx.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

ct2vk_status_t ct2vk_vk_map_result(VkResult r) {
    if (r == VK_SUCCESS) return CT2VK_OK;
    if (r == VK_ERROR_DEVICE_LOST) return CT2VK_ERR_DEVICE_LOST;
    if (r == VK_ERROR_OUT_OF_HOST_MEMORY || r == VK_ERROR_OUT_OF_DEVICE_MEMORY) return CT2VK_ERR_OOM;
    return CT2VK_ERR_VULKAN;
}

static int has_dev_ext(const VkExtensionProperties* exts, uint32_t count, const char* name) {
    for (uint32_t i = 0; i < count; ++i) {
        if (strcmp(exts[i].extensionName, name) == 0) return 1;
    }
    return 0;
}

static int find_compute_queue_family(VkPhysicalDevice phys, uint32_t* out_family) {
    uint32_t qcount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qcount, NULL);
    if (qcount == 0) return 0;

    VkQueueFamilyProperties* qprops = (VkQueueFamilyProperties*)malloc(qcount * sizeof(*qprops));
    if (!qprops) return 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qcount, qprops);

    int found = 0;
    uint32_t best = 0;
    /* Prefer a compute-capable queue; dedicated compute if available, else first compute+graphics */
    for (uint32_t i = 0; i < qcount; ++i) {
        if (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            if (!found) {
                best = i;
                found = 1;
            } else if (!(qprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
                best = i;
                break;
            }
        }
    }
    free(qprops);
    if (found) *out_family = best;
    return found;
}

static void probe_coopmat_shapes(VkInstance inst,
                                 VkPhysicalDevice phys,
                                 int* out_f16_8x8x16,
                                 int* out_i8_8x8x32) {
    *out_f16_8x8x16 = 0;
    *out_i8_8x8x32  = 0;
    if (!inst) return;
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR fn =
        (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
            vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
    if (!fn) return;
    uint32_t cnt = 0;
    if (fn(phys, &cnt, NULL) != VK_SUCCESS || cnt == 0) return;
    VkCooperativeMatrixPropertiesKHR* props =
        (VkCooperativeMatrixPropertiesKHR*)calloc(cnt, sizeof(*props));
    if (!props) return;
    for (uint32_t i = 0; i < cnt; ++i) {
        props[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
    }
    if (fn(phys, &cnt, props) == VK_SUCCESS) {
        for (uint32_t i = 0; i < cnt; ++i) {
            if (props[i].scope != VK_SCOPE_SUBGROUP_KHR) continue;
            if (props[i].MSize == 8u && props[i].NSize == 8u && props[i].KSize == 16u &&
                props[i].AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                props[i].BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                props[i].CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                props[i].ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR) {
                *out_f16_8x8x16 = 1;
            }
            if (props[i].MSize == 8u && props[i].NSize == 8u && props[i].KSize == 32u &&
                props[i].AType == VK_COMPONENT_TYPE_SINT8_KHR &&
                props[i].BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                props[i].CType == VK_COMPONENT_TYPE_SINT32_KHR &&
                props[i].ResultType == VK_COMPONENT_TYPE_SINT32_KHR) {
                *out_i8_8x8x32 = 1;
            }
        }
    }
    free(props);
}

static void probe_physical_device(VkInstance inst,
                                  VkPhysicalDevice phys,
                                  uint32_t idx,
                                  ct2vk_device_info_t* out_info,
                                  int* out_ok_v13,
                                  int* out_has_mem_budget,
                                  uint64_t* out_max_buf,
                                  uint64_t* out_min_align,
                                  uint32_t* out_min_sg,
                                  uint32_t* out_max_sg,
                                  int* out_has_sg_ctrl,
                                  int* out_cm_f16,
                                  int* out_cm_i8) {
    memset(out_info, 0, sizeof(*out_info));
    out_info->index = idx;
    *out_ok_v13 = 0;
    if (out_has_mem_budget) *out_has_mem_budget = 0;
    if (out_max_buf) *out_max_buf = 256ull * 1024ull * 1024ull;
    if (out_min_align) *out_min_align = 256u;
    if (out_min_sg) *out_min_sg = 8u;
    if (out_max_sg) *out_max_sg = 32u;
    if (out_has_sg_ctrl) *out_has_sg_ctrl = 0;
    if (out_cm_f16) *out_cm_f16 = 0;
    if (out_cm_i8)  *out_cm_i8  = 0;

    VkPhysicalDeviceProperties base_props;
    vkGetPhysicalDeviceProperties(phys, &base_props);
    out_info->vendor_id = base_props.vendorID;
    out_info->device_id = base_props.deviceID;
    out_info->api_version = base_props.apiVersion;
    out_info->driver_version = base_props.driverVersion;
    snprintf(out_info->device_name, sizeof(out_info->device_name), "%s", base_props.deviceName);

    if (base_props.apiVersion < VK_API_VERSION_1_3) {
        return;
    }

    uint32_t qf = 0;
    if (!find_compute_queue_family(phys, &qf)) {
        return;
    }

    /* Extensions */
    uint32_t ext_cnt = 0;
    vkEnumerateDeviceExtensionProperties(phys, NULL, &ext_cnt, NULL);
    VkExtensionProperties* exts = NULL;
    if (ext_cnt > 0) {
        exts = (VkExtensionProperties*)malloc(ext_cnt * sizeof(*exts));
        if (exts) vkEnumerateDeviceExtensionProperties(phys, NULL, &ext_cnt, exts);
    }
    int mem_budget = exts ? has_dev_ext(exts, ext_cnt, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) : 0;
    out_info->has_coopmat = (exts && has_dev_ext(exts, ext_cnt, "VK_KHR_cooperative_matrix")) ? 1u : 0u;
    out_info->has_bf16 = (exts && has_dev_ext(exts, ext_cnt, "VK_KHR_shader_bfloat16")) ? 1u : 0u;
    free(exts);
    if (out_has_mem_budget) *out_has_mem_budget = mem_budget;

    /* Properties2 chain (Vulkan 1.3 core) */
    VkPhysicalDeviceVulkan13Properties p13 = {0};
    p13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
    VkPhysicalDeviceSubgroupProperties sg_props = {0};
    sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    sg_props.pNext = &p13;
    VkPhysicalDeviceProperties2 p2 = {0};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &sg_props;
    vkGetPhysicalDeviceProperties2(phys, &p2);

    if (out_max_buf) {
        uint64_t mb = (p13.maxBufferSize > 0) ? (uint64_t)p13.maxBufferSize : (uint64_t)base_props.limits.maxStorageBufferRange;
        if (mb > (uint64_t)base_props.limits.maxStorageBufferRange) {
            mb = (uint64_t)base_props.limits.maxStorageBufferRange;
        }
        *out_max_buf = mb;
    }
    if (out_min_align) *out_min_align = (uint64_t)base_props.limits.minStorageBufferOffsetAlignment;
    if (out_min_sg) *out_min_sg = (p13.minSubgroupSize > 0) ? p13.minSubgroupSize : sg_props.subgroupSize;
    if (out_max_sg) *out_max_sg = (p13.maxSubgroupSize > 0) ? p13.maxSubgroupSize : sg_props.subgroupSize;

    /* Features2 chain (Vulkan 1.1 + 1.2 + 1.3 core + optional Cooperative Matrix) */
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR f_cm = {0};
    f_cm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    VkPhysicalDeviceVulkan13Features f13 = {0};
    f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    if (out_info->has_coopmat) f13.pNext = &f_cm;
    VkPhysicalDeviceVulkan12Features f12 = {0};
    f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    f12.pNext = &f13;
    VkPhysicalDeviceVulkan11Features f11 = {0};
    f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    f11.pNext = &f12;
    VkPhysicalDeviceFeatures2 f2 = {0};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &f11;
    vkGetPhysicalDeviceFeatures2(phys, &f2);

    out_info->has_fp16 = (f12.shaderFloat16 && f11.storageBuffer16BitAccess) ? 1u : 0u;
    out_info->has_dp4a = (f13.shaderIntegerDotProduct &&
                          p13.integerDotProduct4x8BitPackedSignedAccelerated) ? 1u : 0u;
    if (out_has_sg_ctrl) {
        *out_has_sg_ctrl = (f13.subgroupSizeControl &&
                            f13.computeFullSubgroups &&
                            (p13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT)) ? 1 : 0;
    }

    if (out_info->has_coopmat && f_cm.cooperativeMatrix &&
        f12.vulkanMemoryModel && f12.vulkanMemoryModelDeviceScope &&
        (out_cm_f16 || out_cm_i8)) {
        int cm_f16 = 0, cm_i8 = 0;
        probe_coopmat_shapes(inst, phys, &cm_f16, &cm_i8);
        if (out_cm_f16) *out_cm_f16 = cm_f16;
        if (out_cm_i8)  *out_cm_i8  = cm_i8;
    }

    int has_sg_arith = (sg_props.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) ? 1 : 0;
    int has_core_req = f11.storageBuffer16BitAccess &&
                       f12.storageBuffer8BitAccess &&
                       f12.shaderInt8 &&
                       f12.shaderFloat16 &&
                       f13.shaderIntegerDotProduct &&
                       has_sg_arith;

    /* Memory & UMA detection */
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {0};
    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2 mp2 = {0};
    mp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    if (mem_budget) mp2.pNext = &budget;
    vkGetPhysicalDeviceMemoryProperties2(phys, &mp2);

    const VkPhysicalDeviceMemoryProperties* mp = &mp2.memoryProperties;
    uint64_t dev_local_max = 0;
    uint64_t dev_budget_max = 0;
    int has_uma_type = 0;
    for (uint32_t i = 0; i < mp->memoryTypeCount; ++i) {
        VkMemoryPropertyFlags flags = mp->memoryTypes[i].propertyFlags;
        uint32_t heap_idx = mp->memoryTypes[i].heapIndex;
        uint64_t hsz = mp->memoryHeaps[heap_idx].size;
        if (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
            if (hsz > dev_local_max) {
                dev_local_max = hsz;
                dev_budget_max = mem_budget ? budget.heapBudget[heap_idx] : hsz;
            }
            if ((flags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
                /* Consider UMA if device-local+host-visible heap is large (>= 1 GiB) */
                if (hsz >= (1024ull * 1024ull * 1024ull)) {
                    has_uma_type = 1;
                }
            }
        }
    }

    out_info->device_local_bytes = dev_local_max;
    out_info->budget_bytes = dev_budget_max;
    out_info->is_uma = (base_props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU && has_uma_type) ? 1u : 0u;

    *out_ok_v13 = has_core_req ? 1 : 0;
}

static ct2vk_status_t create_vk_instance(VkInstance* out_inst) {
    VkApplicationInfo app = {0};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "cohere-transcribe-vk";
    app.applicationVersion = VK_MAKE_VERSION(CT2VK_VERSION_MAJOR, CT2VK_VERSION_MINOR, CT2VK_VERSION_PATCH);
    app.pEngineName = "ct2vk";
    app.engineVersion = VK_MAKE_VERSION(CT2VK_VERSION_MAJOR, CT2VK_VERSION_MINOR, CT2VK_VERSION_PATCH);
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ci = {0};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &app;

    VkResult r = vkCreateInstance(&ci, NULL, out_inst);
    return ct2vk_vk_map_result(r);
}

ct2vk_status_t ct2vk_vk_list_devices(ct2vk_device_info_t* out_devs,
                                     uint32_t max_devs,
                                     uint32_t* out_count) {
    if (!out_count) return CT2VK_ERR_INVALID_ARG;
    *out_count = 0;

    VkInstance inst = VK_NULL_HANDLE;
    ct2vk_status_t st = create_vk_instance(&inst);
    if (st != CT2VK_OK) return st;

    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, NULL);
    if (n == 0) {
        vkDestroyInstance(inst, NULL);
        return CT2VK_OK;
    }

    VkPhysicalDevice* devs = (VkPhysicalDevice*)malloc(n * sizeof(*devs));
    if (!devs) {
        vkDestroyInstance(inst, NULL);
        return CT2VK_ERR_OOM;
    }
    vkEnumeratePhysicalDevices(inst, &n, devs);

    uint32_t written = 0;
    for (uint32_t i = 0; i < n; ++i) {
        ct2vk_device_info_t info;
        int ok = 0;
        probe_physical_device(inst, devs[i], i, &info, &ok, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL);
        if (out_devs && written < max_devs) {
            out_devs[written] = info;
        }
        written++;
    }

    *out_count = written;
    free(devs);
    vkDestroyInstance(inst, NULL);
    return CT2VK_OK;
}

static int score_device(VkPhysicalDevice phys, const ct2vk_device_info_t* info, int ok_v13) {
    if (!ok_v13) return -1;
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(phys, &p);
    int score = 100;
    if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score += 500;
    else if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score += 400;
    else if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) score -= 90; /* Avoid llvmpipe if real GPU exists */
    if (info->has_dp4a) score += 200;
    if (info->vendor_id == 0x8086u) score += 50; /* Intel Arc / Core Ultra tuned priority */
    return score;
}

ct2vk_status_t ct2vk_vk_ctx_init(int32_t device_index, ct2vk_vk_ctx_t* out_ctx) {
    if (!out_ctx) return CT2VK_ERR_INVALID_ARG;
    memset(out_ctx, 0, sizeof(*out_ctx));

    ct2vk_status_t st = create_vk_instance(&out_ctx->instance);
    if (st != CT2VK_OK) return st;

    uint32_t n = 0;
    vkEnumeratePhysicalDevices(out_ctx->instance, &n, NULL);
    if (n == 0) {
        ct2vk_vk_ctx_destroy(out_ctx);
        return CT2VK_ERR_VULKAN;
    }

    VkPhysicalDevice* devs = (VkPhysicalDevice*)malloc(n * sizeof(*devs));
    if (!devs) {
        ct2vk_vk_ctx_destroy(out_ctx);
        return CT2VK_ERR_OOM;
    }
    vkEnumeratePhysicalDevices(out_ctx->instance, &n, devs);

    int chosen = -1;
    int best_score = -1;
    for (uint32_t i = 0; i < n; ++i) {
        if (device_index >= 0 && (int32_t)i != device_index) continue;
        ct2vk_device_info_t info;
        int ok = 0;
        probe_physical_device(out_ctx->instance, devs[i], i, &info, &ok, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL);
        int sc = score_device(devs[i], &info, ok);
        if (sc > best_score) {
            best_score = sc;
            chosen = (int)i;
        }
    }

    if (chosen < 0) {
        free(devs);
        ct2vk_vk_ctx_destroy(out_ctx);
        return CT2VK_ERR_VULKAN;
    }

    out_ctx->phys = devs[chosen];
    free(devs);

    int ok_v13 = 0;
    probe_physical_device(out_ctx->instance, out_ctx->phys, (uint32_t)chosen, &out_ctx->info, &ok_v13,
                          &out_ctx->has_memory_budget, &out_ctx->max_buffer_size,
                          &out_ctx->min_ssbo_align, &out_ctx->min_subgroup_size,
                          &out_ctx->max_subgroup_size, &out_ctx->has_subgroup_size_control,
                          &out_ctx->has_coopmat_f16_8x8x16, &out_ctx->has_coopmat_i8_8x8x32);
    if (!ok_v13 || !find_compute_queue_family(out_ctx->phys, &out_ctx->queue_family)) {
        ct2vk_vk_ctx_destroy(out_ctx);
        return CT2VK_ERR_VULKAN;
    }

    vkGetPhysicalDeviceMemoryProperties(out_ctx->phys, &out_ctx->mem_props);

    float q_prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {0};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = out_ctx->queue_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &q_prio;

    /* Enable Vulkan 1.3 core features + optional VK_KHR_cooperative_matrix fast path */
    int use_coopmat = (out_ctx->has_coopmat_f16_8x8x16 || out_ctx->has_coopmat_i8_8x8x32) ? 1 : 0;
    const char* dev_exts[2];
    uint32_t dev_ext_cnt = 0;
    if (use_coopmat) {
        dev_exts[dev_ext_cnt++] = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
    }

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR f_cm = {0};
    f_cm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    f_cm.cooperativeMatrix = VK_TRUE;

    VkPhysicalDeviceVulkan13Features f13 = {0};
    f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    if (use_coopmat) f13.pNext = &f_cm;
    f13.shaderIntegerDotProduct = VK_TRUE;
    f13.maintenance4 = VK_TRUE;
    if (out_ctx->has_subgroup_size_control) {
        f13.subgroupSizeControl = VK_TRUE;
        f13.computeFullSubgroups = VK_TRUE;
    }

    VkPhysicalDeviceVulkan12Features f12 = {0};
    f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    f12.pNext = &f13;
    f12.storageBuffer8BitAccess = VK_TRUE;
    f12.shaderInt8 = VK_TRUE;
    f12.shaderFloat16 = VK_TRUE;
    if (use_coopmat) {
        f12.vulkanMemoryModel = VK_TRUE;
        f12.vulkanMemoryModelDeviceScope = VK_TRUE;
    }

    VkPhysicalDeviceVulkan11Features f11 = {0};
    f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    f11.pNext = &f12;
    f11.storageBuffer16BitAccess = VK_TRUE;

    VkPhysicalDeviceFeatures2 f2 = {0};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &f11;

    VkDeviceCreateInfo dci = {0};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &f2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = dev_ext_cnt;
    dci.ppEnabledExtensionNames = (dev_ext_cnt > 0u) ? dev_exts : NULL;

    VkResult r = vkCreateDevice(out_ctx->phys, &dci, NULL, &out_ctx->device);
    if (r != VK_SUCCESS) {
        ct2vk_vk_ctx_destroy(out_ctx);
        return ct2vk_vk_map_result(r);
    }

    vkGetDeviceQueue(out_ctx->device, out_ctx->queue_family, 0, &out_ctx->queue);
    return CT2VK_OK;
}

void ct2vk_vk_ctx_destroy(ct2vk_vk_ctx_t* ctx) {
    if (!ctx) return;
    if (ctx->device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(ctx->device);
        vkDestroyDevice(ctx->device, NULL);
    }
    if (ctx->instance != VK_NULL_HANDLE) {
        vkDestroyInstance(ctx->instance, NULL);
    }
    memset(ctx, 0, sizeof(*ctx));
}

ct2vk_status_t ct2vk_vk_create_pipeline(const ct2vk_vk_ctx_t* ctx,
                                        const uint32_t* spv_words,
                                        size_t spv_bytes,
                                        uint32_t storage_buffer_count,
                                        uint32_t push_constant_size,
                                        uint32_t required_subgroup_size,
                                        ct2vk_vk_pipeline_t* out_pipe) {
    if (!ctx || !spv_words || spv_bytes == 0 || !out_pipe) return CT2VK_ERR_INVALID_ARG;
    memset(out_pipe, 0, sizeof(*out_pipe));
    out_pipe->binding_count = storage_buffer_count;

    VkShaderModuleCreateInfo smci = {0};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv_bytes;
    smci.pCode = spv_words;
    VkResult r = vkCreateShaderModule(ctx->device, &smci, NULL, &out_pipe->module);
    if (r != VK_SUCCESS) return ct2vk_vk_map_result(r);

    VkDescriptorSetLayoutBinding bindings[16];
    if (storage_buffer_count > 16u) {
        ct2vk_vk_destroy_pipeline(ctx, out_pipe);
        return CT2VK_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0; i < storage_buffer_count; ++i) {
        memset(&bindings[i], 0, sizeof(bindings[i]));
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo dslci = {0};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = storage_buffer_count;
    dslci.pBindings = bindings;
    r = vkCreateDescriptorSetLayout(ctx->device, &dslci, NULL, &out_pipe->dsl);
    if (r != VK_SUCCESS) {
        ct2vk_vk_destroy_pipeline(ctx, out_pipe);
        return ct2vk_vk_map_result(r);
    }

    VkPushConstantRange pcr = {0};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = push_constant_size;

    VkPipelineLayoutCreateInfo plci = {0};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &out_pipe->dsl;
    plci.pushConstantRangeCount = (push_constant_size > 0u) ? 1u : 0u;
    plci.pPushConstantRanges = (push_constant_size > 0u) ? &pcr : NULL;
    r = vkCreatePipelineLayout(ctx->device, &plci, NULL, &out_pipe->layout);
    if (r != VK_SUCCESS) {
        ct2vk_vk_destroy_pipeline(ctx, out_pipe);
        return ct2vk_vk_map_result(r);
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg_ci = {0};
    sg_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    sg_ci.requiredSubgroupSize = required_subgroup_size;

    VkPipelineShaderStageCreateInfo stage = {0};
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = out_pipe->module;
    stage.pName = "main";
    if (required_subgroup_size > 0u && ctx->has_subgroup_size_control &&
        required_subgroup_size >= ctx->min_subgroup_size &&
        required_subgroup_size <= ctx->max_subgroup_size) {
        stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        stage.pNext = &sg_ci;
    }

    VkComputePipelineCreateInfo cpci = {0};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage = stage;
    cpci.layout = out_pipe->layout;
    r = vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &cpci, NULL, &out_pipe->pipeline);
    if (r != VK_SUCCESS) {
        ct2vk_vk_destroy_pipeline(ctx, out_pipe);
        return ct2vk_vk_map_result(r);
    }
    return CT2VK_OK;
}

void ct2vk_vk_destroy_pipeline(const ct2vk_vk_ctx_t* ctx, ct2vk_vk_pipeline_t* pipe) {
    if (!ctx || !pipe || ctx->device == VK_NULL_HANDLE) return;
    if (pipe->pipeline != VK_NULL_HANDLE) vkDestroyPipeline(ctx->device, pipe->pipeline, NULL);
    if (pipe->layout != VK_NULL_HANDLE)   vkDestroyPipelineLayout(ctx->device, pipe->layout, NULL);
    if (pipe->dsl != VK_NULL_HANDLE)      vkDestroyDescriptorSetLayout(ctx->device, pipe->dsl, NULL);
    if (pipe->module != VK_NULL_HANDLE)   vkDestroyShaderModule(ctx->device, pipe->module, NULL);
    memset(pipe, 0, sizeof(*pipe));
}
