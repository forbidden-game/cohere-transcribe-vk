#include "vk_ctx.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace ctvk;

// IEEE-754 float <-> bf16 / fp16 helpers
static inline uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_fp16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

static inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t u = 0;
    if (exp == 0) {
        u = sign;
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static std::string spv(const char* name) {
    return std::string(SHADER_DIR) + "/" + name + ".spv";
}

static void insert_compute_barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
}

static bool bench_bandwidth(VkContext& ctx, std::ofstream& csv) {
    std::printf("\n=== 1. Streaming DRAM Bandwidth (256 MiB Buffer) ===\n");
    const uint64_t bytes = 256ull * 1024 * 1024;
    const uint32_t num_vec4 = static_cast<uint32_t>(bytes / 16);

    ComputePipeline pipe = ctx.create_pipeline(spv("bw_read.comp"), 2, 8);
    VkQueryPool qpool = ctx.create_timestamp_pool(2);
    VkCommandBuffer cmd = ctx.alloc_cmd();

    double coherent_read = 0.0, cached_read = 0.0;

    for (bool cached : {false, true}) {
        Buffer src = ctx.create_buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, cached);
        Buffer dst = ctx.create_buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, cached);
        std::memset(src.mapped, 0x5A, bytes);
        std::memset(dst.mapped, 0x00, bytes);
        if (cached) {
            ctx.flush_buffer(src);
            ctx.flush_buffer(dst);
        }

        VkDescriptorPool dpool = ctx.create_descriptor_pool(1, 2);
        VkDescriptorSet ds = ctx.allocate_and_update_set(dpool, pipe, {src.handle, dst.handle});

        auto run_mode = [&](uint32_t mode, const char* label, double bytes_per_iter) -> double {
            struct { uint32_t n; uint32_t m; } pc{num_vec4, mode};
            const uint32_t groups = 4096;
            for (int w = 0; w < 3; ++w) {
                vkResetCommandBuffer(cmd, 0);
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                vkBeginCommandBuffer(cmd, &bi);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &ds, 0, nullptr);
                vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(cmd, groups, 1, 1);
                vkEndCommandBuffer(cmd);
                ctx.submit_and_wait(cmd);
            }
            const int iters = 10;
            vkResetCommandBuffer(cmd, 0);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            vkBeginCommandBuffer(cmd, &bi);
            vkCmdResetQueryPool(cmd, qpool, 0, 2);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 0);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &ds, 0, nullptr);
            vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            for (int i = 0; i < iters; ++i) {
                vkCmdDispatch(cmd, groups, 1, 1);
                if (i + 1 < iters) insert_compute_barrier(cmd);
            }
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 1);
            vkEndCommandBuffer(cmd);
            ctx.submit_and_wait(cmd);

            double avg_ms = ctx.timestamps_ms(qpool, 0, 1) / iters;
            double gbps = (bytes_per_iter / 1e9) / (avg_ms * 1e-3);
            std::printf("  %-34s : %7.3f ms  |  %6.2f GB/s\n", label, avg_ms, gbps);
            csv << "bandwidth," << label << ",0,0,0," << avg_ms << ",0," << gbps << "\n";
            return gbps;
        };

        if (!cached) {
            coherent_read = run_mode(0, "Streaming Read (COHERENT)", static_cast<double>(bytes));
            run_mode(1, "Streaming Copy (COHERENT)", static_cast<double>(bytes) * 2.0);
        } else {
            cached_read = run_mode(0, "Streaming Read (HOST_CACHED)", static_cast<double>(bytes));
            run_mode(1, "Streaming Copy (HOST_CACHED)", static_cast<double>(bytes) * 2.0);
        }

        vkDestroyDescriptorPool(ctx.device(), dpool, nullptr);
        ctx.destroy_buffer(src);
        ctx.destroy_buffer(dst);
    }

    vkDestroyQueryPool(ctx.device(), qpool, nullptr);
    ctx.free_cmd(cmd);
    ctx.destroy_pipeline(pipe);
    bool use_cached = cached_read > coherent_read * 1.05;
    std::printf("  -> Using %s memory for GEMM/GEMV benchmarks\n", use_cached ? "HOST_CACHED" : "HOST_COHERENT");
    return use_cached;
}

// Test SIMD16 first now that register pressure is tiny (<50 GRFs -> 0 spills!), fallback to SIMD8
static uint32_t pick_coopmat_subgroup_size(VkContext& ctx) {
    for (uint32_t sg : {16u, 8u}) {
        try {
            ComputePipeline p = ctx.create_pipeline(spv("gemm_bf16.comp"), 3, 16, sg, sg * 8u);
            ctx.destroy_pipeline(p);
            std::printf("  Selected CoopMat subgroup size = %u (local_size_x = %u, 8 subgroups/WG)\n", sg, sg * 8u);
            return sg;
        } catch (const std::exception& e) {
            std::printf("  CoopMat subgroup size %u unsupported: %s\n", sg, e.what());
        }
    }
    throw std::runtime_error("Neither subgroup size 16 nor 8 worked for CoopMat");
}

struct GemmResult {
    double bf16_ms = 0;
    double w8a16_ms = 0;
    double w8a8_ms = 0;
    double w4a16_ms = 0;
    double w4a8_cm32_ms = 0;
    double w4a8_dp4a_ms = 0;
    double quant_ms = 0;
};

static inline uint32_t pack_swar8(const int8_t q[8]) {
    uint32_t word = 0;
    for (uint32_t b = 0; b < 4; ++b) {
        uint32_t ql = static_cast<uint32_t>(q[b] + 8) & 0xFu;
        uint32_t qh = static_cast<uint32_t>(q[b + 4] + 8) & 0xFu;
        word |= (ql | (qh << 4u)) << (b * 8u);
    }
    return word;
}

static void verify_and_bench_gemms(VkContext& ctx, uint32_t coop_sg, std::ofstream& csv) {
    std::printf("\n=== 2. Encoder CoopMat & DP4A GEMM Verification & Streaming Benchmarks ===\n");
    const uint32_t wg_x = coop_sg * 8u;

    ComputePipeline p_bf16      = ctx.create_pipeline(spv("gemm_bf16.comp"),            3, 16, coop_sg, wg_x);
    ComputePipeline p_w8a16     = ctx.create_pipeline(spv("gemm_w8a16.comp"),           4, 20, coop_sg, wg_x);
    ComputePipeline p_w8a8      = ctx.create_pipeline(spv("gemm_w8a8.comp"),            5, 20, coop_sg, wg_x);
    ComputePipeline p_w4a16     = ctx.create_pipeline(spv("gemm_w4a16_g64.comp"),       4, 20, coop_sg, wg_x);
    ComputePipeline p_w4a8_cm32 = ctx.create_pipeline(spv("gemm_w4a8_g32_coopmat.comp"), 5, 20, coop_sg, coop_sg * 16u);
    ComputePipeline p_w4a8_dp4a = ctx.create_pipeline(spv("gemm_w4a8_g32_dp4a.comp"),    5, 20, 0, 0);
    ComputePipeline p_quant     = ctx.create_pipeline(spv("quant_act_i8.comp"),         3,  8, 0, 0);

    // Allocate reusable buffers large enough for all shapes + ~256 MiB rotating weight rings
    const uint32_t max_M = 464; // +16 row padding for direct coopMatLoad on non-multiple-of-16 M
    const uint32_t max_N = 3840;
    const uint32_t max_K = 3840;
    const uint64_t ring_bytes = 256ull * 1024 * 1024;

    Buffer buf_A_bf16 = ctx.create_buffer(max_M * max_K * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buffer buf_A_i8   = ctx.create_buffer(max_M * max_K * 1, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buffer buf_sA     = ctx.create_buffer(max_M * 4,         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buffer buf_C      = ctx.create_buffer(max_M * max_N * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    Buffer buf_W_bf16 = ctx.create_buffer(ring_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buffer buf_W_i8   = ctx.create_buffer(ring_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buffer buf_sW_f32 = ctx.create_buffer(4ull * 1024 * 1024, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buffer buf_W_i4   = ctx.create_buffer(ring_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buffer buf_sW_f16 = ctx.create_buffer(32ull * 1024 * 1024, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    // Deterministic fill for slot 0 verification + realistic random data across rings
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    const uint32_t vM = 63, vN = 128, vK = 256; // non-multiple of 32 M to test boundary guards!
    std::vector<float> hA(vM * vK), hW(vN * vK);
    for (auto& x : hA) x = dist(rng);
    for (auto& x : hW) x = dist(rng);

    auto* pA_bf16 = static_cast<uint16_t*>(buf_A_bf16.mapped);
    auto* pW_bf16 = static_cast<uint16_t*>(buf_W_bf16.mapped);
    auto* pW_i8   = static_cast<int8_t*>(buf_W_i8.mapped);
    auto* psW_f32 = static_cast<float*>(buf_sW_f32.mapped);
    auto* pW_i4   = static_cast<uint32_t*>(buf_W_i4.mapped);
    auto* psW_f16 = static_cast<uint16_t*>(buf_sW_f16.mapped);

    // Fill slot 0 in pre-transposed RowMajor layout [K, N] (and [K, N/8] for W4, [K/64, N] for sW4)
    std::memset(pA_bf16, 0, (vM + 16) * vK * 2);
    for (uint32_t i = 0; i < vM * vK; ++i) pA_bf16[i] = f32_to_bf16(hA[i]);

    std::vector<int8_t> tmp_w8_nk(vN * vK);
    std::vector<int8_t> tmp_w4_nk(vN * vK);
    std::vector<uint16_t> tmp_s4_ng(vN * (vK / 64));
    for (uint32_t n = 0; n < vN; ++n) {
        float max_abs = 0.0f;
        for (uint32_t k = 0; k < vK; ++k) {
            float w = hW[n * vK + k];
            pW_bf16[k * vN + n] = f32_to_bf16(w); // [K, N] RowMajor!
            max_abs = std::max(max_abs, std::abs(w));
        }
        float sc8 = max_abs / 127.0f;
        psW_f32[n] = sc8;
        for (uint32_t k = 0; k < vK; ++k) {
            int q = std::clamp<int>(std::lround(hW[n * vK + k] / sc8), -127, 127);
            tmp_w8_nk[n * vK + k] = static_cast<int8_t>(q);
            pW_i8[k * vN + n] = static_cast<int8_t>(q); // [K, N] RowMajor!
        }
        for (uint32_t g = 0; g < vK / 64; ++g) {
            float gmax = 0.0f;
            for (uint32_t j = 0; j < 64; ++j) gmax = std::max(gmax, std::abs(hW[n * vK + g * 64 + j]));
            uint16_t sc4_h = f32_to_fp16(gmax / 7.0f);
            tmp_s4_ng[n * (vK / 64) + g] = sc4_h;
            psW_f16[g * vN + n] = sc4_h; // [K/64, N] RowMajor!
            float sc4_eff = fp16_to_f32(sc4_h);
            for (uint32_t j = 0; j < 64; ++j) {
                tmp_w4_nk[n * vK + g * 64 + j] = static_cast<int8_t>(
                    std::clamp<int>(std::lround(hW[n * vK + g * 64 + j] / sc4_eff), -7, 7));
            }
        }
    }
    // Pack W4 into [K, N/8] uint32 (8 adjacent N channels per uint32)
    for (uint32_t k = 0; k < vK; ++k) {
        for (uint32_t n8 = 0; n8 < vN / 8; ++n8) {
            uint32_t word = 0;
            for (uint32_t b = 0; b < 8; ++b) {
                int q = tmp_w4_nk[(n8 * 8 + b) * vK + k];
                word |= (static_cast<uint32_t>(q + 8) & 0xFu) << (b * 4u);
            }
            pW_i4[k * (vN / 8) + n8] = word;
        }
    }

    VkDescriptorPool dpool = ctx.create_descriptor_pool(7, 35);
    VkDescriptorSet ds_bf16      = ctx.allocate_and_update_set(dpool, p_bf16,      {buf_A_bf16.handle, buf_W_bf16.handle, buf_C.handle});
    VkDescriptorSet ds_w8a16     = ctx.allocate_and_update_set(dpool, p_w8a16,     {buf_A_bf16.handle, buf_W_i8.handle, buf_sW_f32.handle, buf_C.handle});
    VkDescriptorSet ds_w8a8      = ctx.allocate_and_update_set(dpool, p_w8a8,      {buf_A_i8.handle, buf_sA.handle, buf_W_i8.handle, buf_sW_f32.handle, buf_C.handle});
    VkDescriptorSet ds_w4a16     = ctx.allocate_and_update_set(dpool, p_w4a16,     {buf_A_bf16.handle, buf_W_i4.handle, buf_sW_f16.handle, buf_C.handle});
    VkDescriptorSet ds_w4a8_cm32 = ctx.allocate_and_update_set(dpool, p_w4a8_cm32, {buf_A_i8.handle, buf_sA.handle, buf_W_i4.handle, buf_sW_f16.handle, buf_C.handle});
    VkDescriptorSet ds_w4a8_dp4a = ctx.allocate_and_update_set(dpool, p_w4a8_dp4a, {buf_A_i8.handle, buf_sA.handle, buf_W_i4.handle, buf_sW_f16.handle, buf_C.handle});
    VkDescriptorSet ds_quant     = ctx.allocate_and_update_set(dpool, p_quant,     {buf_A_bf16.handle, buf_A_i8.handle, buf_sA.handle});

    VkQueryPool qpool = ctx.create_timestamp_pool(2);
    VkCommandBuffer cmd = ctx.alloc_cmd();

    // CPU exact references for slot 0
    std::vector<float> ref_bf16(vM * vN, 0.0f), ref_w8a16(vM * vN, 0.0f), ref_w4a16(vM * vN, 0.0f);
    for (uint32_t m = 0; m < vM; ++m) {
        for (uint32_t n = 0; n < vN; ++n) {
            float s_bf = 0.0f, s_8 = 0.0f, s_4 = 0.0f;
            for (uint32_t k = 0; k < vK; ++k) {
                float a = bf16_to_f32(pA_bf16[m * vK + k]);
                s_bf += a * bf16_to_f32(pW_bf16[k * vN + n]);
                s_8  += a * static_cast<float>(tmp_w8_nk[n * vK + k]);
                int q4 = tmp_w4_nk[n * vK + k];
                float sc4 = fp16_to_f32(tmp_s4_ng[n * (vK / 64) + (k / 64)]);
                float w4_bf = bf16_to_f32(f32_to_bf16(static_cast<float>(q4) * sc4));
                s_4 += a * w4_bf;
            }
            ref_bf16[m * vN + n] = s_bf;
            ref_w8a16[m * vN + n] = s_8 * psW_f32[n];
            ref_w4a16[m * vN + n] = s_4;
        }
    }

    auto check_err = [&](const char* name, const std::vector<float>& ref, float tol) {
        const auto* got = static_cast<const float*>(buf_C.mapped);
        float max_err = 0.0f;
        size_t max_idx = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            float e = std::abs(got[i] - ref[i]);
            if (e > max_err) { max_err = e; max_idx = i; }
        }
        std::printf("  Verify %-16s (63x128x256): max_abs_err = %.6f (at [%zu,%zu] got=%.5f ref=%.5f) %s\n",
                    name, max_err, max_idx / vN, max_idx % vN, got[max_idx], ref[max_idx],
                    (max_err <= tol ? "[PASS]" : "[FAIL]"));
        if (max_err > tol) throw std::runtime_error(std::string("Verification failed for ") + name);
    };

    // Run verifications
    {
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(cmd, &bi);
        uint32_t pc4[4] = {vM, vN, vK, 0};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_bf16.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_bf16.layout, 0, 1, &ds_bf16, 0, nullptr);
        vkCmdPushConstants(cmd, p_bf16.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc4);
        vkCmdDispatch(cmd, (vN + 63) / 64, (vM + 15) / 16, 1);
        vkEndCommandBuffer(cmd);
        ctx.submit_and_wait(cmd);
        check_err("BF16 CoopMat", ref_bf16, 1e-3f);
    }
    {
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(cmd, &bi);
        uint32_t pc5[5] = {vM, vN, vK, 0, 0};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_w8a16.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_w8a16.layout, 0, 1, &ds_w8a16, 0, nullptr);
        vkCmdPushConstants(cmd, p_w8a16.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 20, pc5);
        vkCmdDispatch(cmd, (vN + 63) / 64, (vM + 15) / 16, 1);
        vkEndCommandBuffer(cmd);
        ctx.submit_and_wait(cmd);
        check_err("W8A16 CoopMat", ref_w8a16, 1e-3f);
    }
    {
        // Quantize A_bf16 -> A_i8 + sA on GPU, then run W8A8 CoopMat, compare against CPU exact int8 dot!
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(cmd, &bi);
        uint32_t pcq[2] = {vM, vK};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_quant.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_quant.layout, 0, 1, &ds_quant, 0, nullptr);
        vkCmdPushConstants(cmd, p_quant.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pcq);
        vkCmdDispatch(cmd, vM, 1, 1);
        insert_compute_barrier(cmd);
        uint32_t pc5[5] = {vM, vN, vK, 0, 0};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_w8a8.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_w8a8.layout, 0, 1, &ds_w8a8, 0, nullptr);
        vkCmdPushConstants(cmd, p_w8a8.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 20, pc5);
        vkCmdDispatch(cmd, (vN + 63) / 64, (vM + 15) / 16, 1);
        vkEndCommandBuffer(cmd);
        ctx.submit_and_wait(cmd);

        const auto* got_Ai8 = static_cast<const int8_t*>(buf_A_i8.mapped);
        const auto* got_sA  = static_cast<const float*>(buf_sA.mapped);
        std::vector<float> ref_w8a8(vM * vN, 0.0f);
        for (uint32_t m = 0; m < vM; ++m) {
            for (uint32_t n = 0; n < vN; ++n) {
                int32_t s = 0;
                for (uint32_t k = 0; k < vK; ++k) s += int32_t(got_Ai8[m * vK + k]) * int32_t(tmp_w8_nk[n * vK + k]);
                ref_w8a8[m * vN + n] = static_cast<float>(s) * got_sA[m] * psW_f32[n];
            }
        }
        check_err("W8A8 CoopMat", ref_w8a8, 1e-3f);
    }
    {
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(cmd, &bi);
        uint32_t pc5[5] = {vM, vN, vK, 0, 0};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_w4a16.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_w4a16.layout, 0, 1, &ds_w4a16, 0, nullptr);
        vkCmdPushConstants(cmd, p_w4a16.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 20, pc5);
        vkCmdDispatch(cmd, (vN + 63) / 64, (vM + 15) / 16, 1);
        vkEndCommandBuffer(cmd);
        ctx.submit_and_wait(cmd);
        check_err("W4A16 G64 CoopMat", ref_w4a16, 0.15f);
    }
    {
        // Repack slot 0 of buf_W_i4 / buf_sW_f16 as Q4_G32 SWAR-interleaved [K, N/8] and verify all 3 W4A8_G32 GEMMs
        std::vector<int8_t> tmp_w4g32_nk(vN * vK);
        std::vector<uint16_t> tmp_s4g32_ng(vN * (vK / 32));
        for (uint32_t n = 0; n < vN; ++n) {
            for (uint32_t g = 0; g < vK / 32; ++g) {
                float gmax = 0.0f;
                for (uint32_t j = 0; j < 32; ++j) gmax = std::max(gmax, std::abs(hW[n * vK + g * 32 + j]));
                uint16_t sch = f32_to_fp16(gmax / 7.0f);
                tmp_s4g32_ng[n * (vK / 32) + g] = sch;
                psW_f16[g * vN + n] = sch;
                float sce = fp16_to_f32(sch);
                for (uint32_t j = 0; j < 32; ++j) {
                    tmp_w4g32_nk[n * vK + g * 32 + j] = static_cast<int8_t>(
                        std::clamp<int>(std::lround(hW[n * vK + g * 32 + j] / sce), -7, 7));
                }
            }
        }
        for (uint32_t k = 0; k < vK; ++k) {
            for (uint32_t n8 = 0; n8 < vN / 8; ++n8) {
                int8_t q8[8];
                for (uint32_t b = 0; b < 8; ++b) q8[b] = tmp_w4g32_nk[(n8 * 8 + b) * vK + k];
                pW_i4[k * (vN / 8) + n8] = pack_swar8(q8);
            }
        }
        const auto* got_Ai8 = static_cast<const int8_t*>(buf_A_i8.mapped);
        const auto* got_sA  = static_cast<const float*>(buf_sA.mapped);
        std::vector<float> ref_w4a8_g32(vM * vN, 0.0f);
        for (uint32_t m = 0; m < vM; ++m) {
            for (uint32_t n = 0; n < vN; ++n) {
                float acc = 0.0f;
                for (uint32_t g = 0; g < vK / 32; ++g) {
                    int32_t d = 0;
                    for (uint32_t j = 0; j < 32; ++j) {
                        uint32_t k = g * 32 + j;
                        d += int32_t(got_Ai8[m * vK + k]) * int32_t(tmp_w4g32_nk[n * vK + k]);
                    }
                    acc += static_cast<float>(d) * fp16_to_f32(tmp_s4g32_ng[n * (vK / 32) + g]);
                }
                ref_w4a8_g32[m * vN + n] = acc * got_sA[m];
            }
        }
        auto run_v = [&](const char* label, const ComputePipeline& pipe, VkDescriptorSet ds, uint32_t bm, uint32_t bn) {
            vkResetCommandBuffer(cmd, 0);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            vkBeginCommandBuffer(cmd, &bi);
            uint32_t pc5[5] = {vM, vN, vK, 0, 0};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &ds, 0, nullptr);
            vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 20, pc5);
            vkCmdDispatch(cmd, (vN + bn - 1) / bn, (vM + bm - 1) / bm, 1);
            vkEndCommandBuffer(cmd);
            ctx.submit_and_wait(cmd);
            check_err(label, ref_w4a8_g32, 1e-3f);
        };
        run_v("W4A8 G32 CM32x32", p_w4a8_cm32, ds_w4a8_cm32, 32u, 32u);
        run_v("W4A8 G32 DP4A32",  p_w4a8_dp4a, ds_w4a8_dp4a, 32u, 64u);
    }

    // Touch full ring buffers so pages are resident in unified RAM before timing
    std::memset(buf_A_bf16.mapped, 0x3C, max_M * max_K * 2);
    std::memset(buf_A_i8.mapped,   0x12, max_M * max_K);
    std::memset(buf_W_bf16.mapped, 0x3C, ring_bytes);
    std::memset(buf_W_i8.mapped,   0x12, ring_bytes);
    std::memset(buf_W_i4.mapped,   0x89, ring_bytes);
    for (uint32_t i = 0; i < max_M; ++i) static_cast<float*>(buf_sA.mapped)[i] = 0.01f;
    for (uint32_t i = 0; i < 1024 * 1024; ++i) psW_f32[i] = 0.01f;
    for (uint32_t i = 0; i < 16 * 1024 * 1024; ++i) psW_f16[i] = f32_to_fp16(0.01f);

    struct Shape { const char* tag; uint32_t K; uint32_t N; uint32_t layers_mult; };
    // Per Encoder layer: QKV(1280->3840)x1, Gate/Up(1280->3840)x4, Down(3840->1280)x2, O+PW2(1280->1280)x2, PW1(1280->2560)x1
    std::vector<Shape> shapes = {
        {"1280x3840(QKV/Up)", 1280, 3840, 48 * 5},
        {"3840x1280(Down)",   3840, 1280, 48 * 2},
        {"1280x1280(O/PW2)",  1280, 1280, 48 * 2},
        {"1280x2560(PW1)",    1280, 2560, 48 * 1},
    };
    std::vector<std::pair<uint32_t, const char*>> M_list = {
        {25, "2s"}, {63, "5s"}, {125, "10s"}, {188, "15s"}, {250, "20s"}, {438, "35s"}
    };

    auto bench_gemm = [&](const ComputePipeline& p, VkDescriptorSet ds, uint32_t M, uint32_t N, uint32_t K,
                          uint64_t slot_w_bytes, uint32_t slot_w_stride_elems, uint32_t slot_s_stride_elems,
                          bool has_scale_pc, uint32_t bm = 16u, uint32_t bn = 64u) -> double {
        uint32_t max_slots = static_cast<uint32_t>(std::max<uint64_t>(1, ring_bytes / slot_w_bytes));
        uint32_t iters = std::min<uint32_t>(std::max<uint32_t>(max_slots, 24u), 64u);

        auto record_and_run = [&](uint32_t n_iters, bool timed) -> double {
            vkResetCommandBuffer(cmd, 0);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            vkBeginCommandBuffer(cmd, &bi);
            if (timed) {
                vkCmdResetQueryPool(cmd, qpool, 0, 2);
                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 0);
            }
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &ds, 0, nullptr);
            uint32_t gx = (N + bn - 1u) / bn;
            uint32_t gy = (M + bm - 1u) / bm;
            for (uint32_t i = 0; i < n_iters; ++i) {
                uint32_t slot = i % max_slots;
                if (has_scale_pc) {
                    uint32_t pc[5] = {M, N, K, slot * slot_w_stride_elems, (slot % 32u) * slot_s_stride_elems};
                    vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 20, pc);
                } else {
                    uint32_t pc[4] = {M, N, K, slot * slot_w_stride_elems};
                    vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
                }
                vkCmdDispatch(cmd, gx, gy, 1);
                if (i + 1 < n_iters) insert_compute_barrier(cmd);
            }
            if (timed) {
                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 1);
            }
            vkEndCommandBuffer(cmd);
            ctx.submit_and_wait(cmd);
            return timed ? (ctx.timestamps_ms(qpool, 0, 1) / static_cast<double>(n_iters)) : 0.0;
        };

        record_and_run(4, false); // warmup
        return record_and_run(iters, true);
    };

    auto bench_quant = [&](uint32_t M, uint32_t K) -> double {
        const uint32_t iters = 40;
        auto run = [&](uint32_t n, bool timed) -> double {
            vkResetCommandBuffer(cmd, 0);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            vkBeginCommandBuffer(cmd, &bi);
            if (timed) {
                vkCmdResetQueryPool(cmd, qpool, 0, 2);
                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 0);
            }
            uint32_t pc[2] = {M, K};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_quant.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_quant.layout, 0, 1, &ds_quant, 0, nullptr);
            vkCmdPushConstants(cmd, p_quant.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc);
            for (uint32_t i = 0; i < n; ++i) {
                vkCmdDispatch(cmd, M, 1, 1);
                if (i + 1 < n) insert_compute_barrier(cmd);
            }
            if (timed) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 1);
            vkEndCommandBuffer(cmd);
            ctx.submit_and_wait(cmd);
            return timed ? (ctx.timestamps_ms(qpool, 0, 1) / static_cast<double>(n)) : 0.0;
        };
        run(5, false);
        return run(iters, true);
    };

    std::printf("\n  --- Streaming (Cold-Cache Ring) Per-Shape Effective TFLOPS/TOPS on 1280x3840 ---\n");
    std::printf("  %-8s | %-15s | %-15s | %-15s | %-15s | %-15s\n",
                "Audio(M)", "BF16(ms/TF)", "W8A8(ms/TOPS)", "W4A16(ms/TF)", "W4A8CM32(ms/T)", "W4A8DP4A(ms/T)");

    std::vector<std::pair<std::string, GemmResult>> enc_totals;

    for (auto [M, dur_str] : M_list) {
        GemmResult total{};
        double q1280 = bench_quant(M, 1280);
        double q3840 = bench_quant(M, 3840);
        // 48 layers x (QKV, O, FFN1_GU, FFN2_GU, PW1, PW2 = 6x K=1280; FFN1_D, FFN2_D = 2x K=3840)
        total.quant_ms = 48.0 * (6.0 * q1280 + 2.0 * q3840);

        for (const auto& s : shapes) {
            double flops = 2.0 * double(M) * double(s.K) * double(s.N);
            double t_bf16 = bench_gemm(p_bf16, ds_bf16, M, s.N, s.K,
                                       uint64_t(s.N) * s.K * 2, s.N * s.K, 0, false, 16u, 64u);
            double t_w8a16 = bench_gemm(p_w8a16, ds_w8a16, M, s.N, s.K,
                                        uint64_t(s.N) * s.K * 1, s.N * s.K, s.N, true, 16u, 64u);
            double t_w8a8 = bench_gemm(p_w8a8, ds_w8a8, M, s.N, s.K,
                                       uint64_t(s.N) * s.K * 1, s.N * s.K, s.N, true, 16u, 64u);
            double t_w4a16 = bench_gemm(p_w4a16, ds_w4a16, M, s.N, s.K,
                                        uint64_t(s.N) * (s.K / 2), s.N * (s.K / 8), s.N * (s.K / 64), true, 16u, 64u);
            double t_w4a8_cm32 = bench_gemm(p_w4a8_cm32, ds_w4a8_cm32, M, s.N, s.K,
                                            uint64_t(s.N) * (s.K / 2), s.N * (s.K / 8), s.N * (s.K / 32), true, 32u, 32u);
            double t_w4a8_dp4a = bench_gemm(p_w4a8_dp4a, ds_w4a8_dp4a, M, s.N, s.K,
                                            uint64_t(s.N) * (s.K / 2), s.N * (s.K / 8), s.N * (s.K / 32), true, 32u, 64u);

            total.bf16_ms      += t_bf16      * s.layers_mult;
            total.w8a16_ms     += t_w8a16     * s.layers_mult;
            total.w8a8_ms      += t_w8a8      * s.layers_mult;
            total.w4a16_ms     += t_w4a16     * s.layers_mult;
            total.w4a8_cm32_ms += t_w4a8_cm32 * s.layers_mult;
            total.w4a8_dp4a_ms += t_w4a8_dp4a * s.layers_mult;

            auto log_csv = [&](const char* kind, double ms, double w_bytes) {
                double tf = (flops / 1e12) / (ms * 1e-3);
                double gbps = (w_bytes / 1e9) / (ms * 1e-3);
                csv << "gemm_" << kind << "," << s.tag << "," << M << "," << s.N << "," << s.K
                    << "," << ms << "," << tf << "," << gbps << "\n";
            };
            log_csv("bf16",       t_bf16,      double(s.N) * s.K * 2.0);
            log_csv("w8a16",      t_w8a16,     double(s.N) * s.K * 1.0);
            log_csv("w8a8",       t_w8a8,      double(s.N) * s.K * 1.0);
            log_csv("w4a16",      t_w4a16,     double(s.N) * s.K * 0.53125);
            log_csv("w4a8_cm32",  t_w4a8_cm32, double(s.N) * s.K * 0.5625);
            log_csv("w4a8_dp4a",  t_w4a8_dp4a, double(s.N) * s.K * 0.5625);

            if (s.K == 1280 && s.N == 3840) {
                auto tf = [&](double ms) { return (flops / 1e12) / (ms * 1e-3); };
                std::printf("  %-3s(%3u) | %5.2fms/%4.2f | %5.2fms/%4.2f | %5.2fms/%4.2f | %5.2fms/%4.2f | %5.2fms/%4.2f\n",
                            dur_str, M,
                            t_bf16, tf(t_bf16), t_w8a8, tf(t_w8a8), t_w4a16, tf(t_w4a16),
                            t_w4a8_cm32, tf(t_w4a8_cm32), t_w4a8_dp4a, tf(t_w4a8_dp4a));
            }
        }
        enc_totals.push_back({std::string(dur_str) + "(" + std::to_string(M) + ")", total});
    }

    std::printf("\n  --- Projected Full 48-Layer Encoder Core GEMMs (Cold-Cache Streaming, ms) ---\n");
    std::printf("  %-10s | %7s | %7s | %12s | %8s | %12s | %12s\n",
                "Audio(M)", "BF16", "W8A16", "W8A8(+q)", "W4A16", "W4A8_CM32(+q)", "W4A8_DP4A(+q)");
    for (const auto& [label, r] : enc_totals) {
        std::printf("  %-10s | %5.1fms | %5.1fms | %6.1f(+%3.1f) | %6.1fms | %6.1f(+%3.1f)  | %6.1f(+%3.1f)\n",
                    label.c_str(), r.bf16_ms, r.w8a16_ms,
                    r.w8a8_ms, r.quant_ms, r.w4a16_ms,
                    r.w4a8_cm32_ms, r.quant_ms, r.w4a8_dp4a_ms, r.quant_ms);
    }

    vkDestroyQueryPool(ctx.device(), qpool, nullptr);
    vkDestroyDescriptorPool(ctx.device(), dpool, nullptr);
    ctx.free_cmd(cmd);
    ctx.destroy_pipeline(p_bf16);
    ctx.destroy_pipeline(p_w8a16);
    ctx.destroy_pipeline(p_w8a8);
    ctx.destroy_pipeline(p_w4a16);
    ctx.destroy_pipeline(p_w4a8_cm32);
    ctx.destroy_pipeline(p_w4a8_dp4a);
    ctx.destroy_pipeline(p_quant);
    ctx.destroy_buffer(buf_A_bf16);
    ctx.destroy_buffer(buf_A_i8);
    ctx.destroy_buffer(buf_sA);
    ctx.destroy_buffer(buf_C);
    ctx.destroy_buffer(buf_W_bf16);
    ctx.destroy_buffer(buf_W_i8);
    ctx.destroy_buffer(buf_sW_f32);
    ctx.destroy_buffer(buf_W_i4);
    ctx.destroy_buffer(buf_sW_f16);
}

static void verify_and_bench_gemvs(VkContext& ctx, std::ofstream& csv) {
    std::printf("\n=== 3. Decoder M=1 Subgroup GEMV Verification & Streaming Benchmarks ===\n");
    const uint32_t gemv_sg = 16; // 128 threads / 16 = 8 rows per WG
    ComputePipeline p_bf16     = ctx.create_pipeline(spv("gemv_bf16.comp"),          3, 12, gemv_sg);
    ComputePipeline p_w8a16    = ctx.create_pipeline(spv("gemv_w8a16.comp"),         4, 16, gemv_sg);
    ComputePipeline p_w4a16    = ctx.create_pipeline(spv("gemv_w4a16_g64.comp"),     4, 16, gemv_sg);
    ComputePipeline p_w4a8     = ctx.create_pipeline(spv("gemv_w4a8_dp4a.comp"),     5, 16, gemv_sg);
    ComputePipeline p_w4a8_g32 = ctx.create_pipeline(spv("gemv_w4a8_g32_dp4a.comp"), 5, 16, gemv_sg);

    const uint32_t max_N = 16384;
    const uint32_t max_K = 3072;
    const uint64_t ring_bytes = 256ull * 1024 * 1024;

    Buffer buf_X_bf16 = ctx.create_buffer(max_K * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buffer buf_X_i8   = ctx.create_buffer(max_K * 1, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buffer buf_sX     = ctx.create_buffer(16,        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buffer buf_Y      = ctx.create_buffer(max_N * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    Buffer buf_W_bf16 = ctx.create_buffer(ring_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buffer buf_W_i8   = ctx.create_buffer(ring_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buffer buf_sW_f32 = ctx.create_buffer(4ull * 1024 * 1024, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buffer buf_W_i4   = ctx.create_buffer(ring_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buffer buf_sW_f16 = ctx.create_buffer(32ull * 1024 * 1024, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    // Verification on N=256, K=1024
    const uint32_t vN = 256, vK = 1024;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> hX(vK), hW(vN * vK);
    for (auto& x : hX) x = dist(rng);
    for (auto& x : hW) x = dist(rng);

    auto* pX_bf16 = static_cast<uint16_t*>(buf_X_bf16.mapped);
    auto* pX_i8   = static_cast<int8_t*>(buf_X_i8.mapped);
    auto* psX     = static_cast<float*>(buf_sX.mapped);
    auto* pW_bf16 = static_cast<uint16_t*>(buf_W_bf16.mapped);
    auto* pW_i8   = static_cast<int8_t*>(buf_W_i8.mapped);
    auto* psW_f32 = static_cast<float*>(buf_sW_f32.mapped);
    auto* pW_i4   = static_cast<uint32_t*>(buf_W_i4.mapped);
    auto* psW_f16 = static_cast<uint16_t*>(buf_sW_f16.mapped);

    float x_max = 0.0f;
    for (uint32_t k = 0; k < vK; ++k) {
        pX_bf16[k] = f32_to_bf16(hX[k]);
        x_max = std::max(x_max, std::abs(hX[k]));
    }
    psX[0] = x_max / 127.0f;
    for (uint32_t k = 0; k < vK; ++k) {
        pX_i8[k] = static_cast<int8_t>(std::clamp<int>(std::lround(hX[k] / psX[0]), -127, 127));
    }
    for (uint32_t n = 0; n < vN; ++n) {
        float wmax = 0.0f;
        for (uint32_t k = 0; k < vK; ++k) {
            pW_bf16[n * vK + k] = f32_to_bf16(hW[n * vK + k]);
            wmax = std::max(wmax, std::abs(hW[n * vK + k]));
        }
        psW_f32[n] = wmax / 127.0f;
        for (uint32_t k = 0; k < vK; ++k) {
            pW_i8[n * vK + k] = static_cast<int8_t>(std::clamp<int>(std::lround(hW[n * vK + k] / psW_f32[n]), -127, 127));
        }
        for (uint32_t g = 0; g < vK / 64; ++g) {
            float gmax = 0.0f;
            for (uint32_t j = 0; j < 64; ++j) gmax = std::max(gmax, std::abs(hW[n * vK + g * 64 + j]));
            uint16_t sch = f32_to_fp16(gmax / 7.0f);
            psW_f16[n * (vK / 64) + g] = sch;
            float sce = fp16_to_f32(sch);
            for (uint32_t u = 0; u < 8; ++u) {
                uint32_t word = 0;
                for (uint32_t b = 0; b < 8; ++b) {
                    int q = std::clamp<int>(std::lround(hW[n * vK + g * 64 + u * 8 + b] / sce), -7, 7);
                    word |= (static_cast<uint32_t>(q + 8) & 0xFu) << (b * 4u);
                }
                pW_i4[n * (vK / 8) + g * 8 + u] = word;
            }
        }
    }

    std::vector<float> r_bf(vN, 0), r_w8(vN, 0), r_w4(vN, 0), r_w4a8(vN, 0);
    for (uint32_t n = 0; n < vN; ++n) {
        float sb = 0, s8 = 0, s4 = 0, s48 = 0;
        for (uint32_t k = 0; k < vK; ++k) {
            float x = bf16_to_f32(pX_bf16[k]);
            sb += x * bf16_to_f32(pW_bf16[n * vK + k]);
            s8 += x * static_cast<float>(pW_i8[n * vK + k]);
            uint32_t w = pW_i4[n * (vK / 8) + (k / 8)];
            int q4 = static_cast<int>((w >> ((k % 8) * 4u)) & 0xFu) - 8;
            float sc = fp16_to_f32(psW_f16[n * (vK / 64) + (k / 64)]);
            s4 += x * (static_cast<float>(q4) * sc);
            s48 += static_cast<float>(int32_t(pX_i8[k]) * q4) * sc;
        }
        r_bf[n] = sb;
        r_w8[n] = s8 * psW_f32[n];
        r_w4[n] = s4;
        r_w4a8[n] = s48 * psX[0];
    }

    VkDescriptorPool dpool = ctx.create_descriptor_pool(5, 25);
    VkDescriptorSet ds_bf16     = ctx.allocate_and_update_set(dpool, p_bf16,     {buf_X_bf16.handle, buf_W_bf16.handle, buf_Y.handle});
    VkDescriptorSet ds_w8a16    = ctx.allocate_and_update_set(dpool, p_w8a16,    {buf_X_bf16.handle, buf_W_i8.handle, buf_sW_f32.handle, buf_Y.handle});
    VkDescriptorSet ds_w4a16    = ctx.allocate_and_update_set(dpool, p_w4a16,    {buf_X_bf16.handle, buf_W_i4.handle, buf_sW_f16.handle, buf_Y.handle});
    VkDescriptorSet ds_w4a8     = ctx.allocate_and_update_set(dpool, p_w4a8,     {buf_X_i8.handle, buf_sX.handle, buf_W_i4.handle, buf_sW_f16.handle, buf_Y.handle});
    VkDescriptorSet ds_w4a8_g32 = ctx.allocate_and_update_set(dpool, p_w4a8_g32, {buf_X_i8.handle, buf_sX.handle, buf_W_i4.handle, buf_sW_f16.handle, buf_Y.handle});
    VkQueryPool qpool = ctx.create_timestamp_pool(2);
    VkCommandBuffer cmd = ctx.alloc_cmd();

    auto verify_one = [&](const char* name, const ComputePipeline& p, VkDescriptorSet ds, bool has_s, const std::vector<float>& ref) {
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(cmd, &bi);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &ds, 0, nullptr);
        if (has_s) {
            uint32_t pc[4] = {vN, vK, 0, 0};
            vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
        } else {
            uint32_t pc[3] = {vN, vK, 0};
            vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, pc);
        }
        vkCmdDispatch(cmd, (vN + 7) / 8, 1, 1);
        vkEndCommandBuffer(cmd);
        ctx.submit_and_wait(cmd);
        const auto* got = static_cast<const float*>(buf_Y.mapped);
        float max_err = 0.0f;
        for (uint32_t i = 0; i < vN; ++i) max_err = std::max(max_err, std::abs(got[i] - ref[i]));
        std::printf("  Verify %-16s (N=256, K=1024): max_abs_err = %.6f %s\n",
                    name, max_err, (max_err <= 2e-3f ? "[PASS]" : "[FAIL]"));
        if (max_err > 2e-3f) throw std::runtime_error(std::string("GEMV verify failed: ") + name);
    };

    verify_one("BF16 GEMV",      p_bf16,  ds_bf16,  false, r_bf);
    verify_one("W8A16 GEMV",     p_w8a16, ds_w8a16, true,  r_w8);
    verify_one("W4A16 G64 GEMV", p_w4a16, ds_w4a16, true,  r_w4);
    verify_one("W4A8 DP4A GEMV", p_w4a8,  ds_w4a8,  true,  r_w4a8);
    {
        // Repack slot 0 as Q4_G32 SWAR-interleaved [N, K/8] and verify gemv_w4a8_g32_dp4a
        std::vector<float> r_w4a8_g32(vN, 0.0f);
        for (uint32_t n = 0; n < vN; ++n) {
            float acc = 0.0f;
            for (uint32_t g = 0; g < vK / 32; ++g) {
                float gmax = 0.0f;
                for (uint32_t j = 0; j < 32; ++j) gmax = std::max(gmax, std::abs(hW[n * vK + g * 32 + j]));
                uint16_t sch = f32_to_fp16(gmax / 7.0f);
                psW_f16[n * (vK / 32) + g] = sch;
                float sce = fp16_to_f32(sch);
                int32_t d = 0;
                for (uint32_t u = 0; u < 4; ++u) {
                    int8_t q8[8];
                    for (uint32_t b = 0; b < 8; ++b) {
                        uint32_t k = g * 32 + u * 8 + b;
                        q8[b] = static_cast<int8_t>(std::clamp<int>(std::lround(hW[n * vK + k] / sce), -7, 7));
                        d += int32_t(pX_i8[k]) * int32_t(q8[b]);
                    }
                    pW_i4[n * (vK / 8) + g * 4 + u] = pack_swar8(q8);
                }
                acc += static_cast<float>(d) * sce;
            }
            r_w4a8_g32[n] = acc * psX[0];
        }
        verify_one("W4A8 G32 SWAR", p_w4a8_g32, ds_w4a8_g32, true, r_w4a8_g32);
    }

    std::memset(buf_W_bf16.mapped, 0x3C, ring_bytes);
    std::memset(buf_W_i8.mapped,   0x12, ring_bytes);
    std::memset(buf_W_i4.mapped,   0x89, ring_bytes);

    // Decoder per-token projections (8 layers + 1 LM head; Cross-Attn K/V are precomputed once!)
    struct DecShape { const char* tag; uint32_t K; uint32_t N; uint32_t mult; };
    std::vector<DecShape> dshapes = {
        {"1024x3072(FFN_GU)", 1024, 3072, 8 * 2},
        {"3072x1024(FFN_Dn)", 3072, 1024, 8 * 1},
        {"1024x1024(AttnQO)", 1024, 1024, 8 * 4},
        {"1024x512(SelfKV)",  1024,  512, 8 * 2},
        {"1024x16384(LMHd)",  1024, 16384, 1},
    };

    auto bench_gemv = [&](const ComputePipeline& p, VkDescriptorSet ds, uint32_t N, uint32_t K,
                          uint64_t slot_bytes, uint32_t w_stride, uint32_t s_stride, bool has_s) -> double {
        uint32_t max_slots = static_cast<uint32_t>(std::max<uint64_t>(1, ring_bytes / slot_bytes));
        uint32_t iters = std::min<uint32_t>(std::max<uint32_t>(max_slots, 32u), 96u);
        auto run = [&](uint32_t n_iters, bool timed) -> double {
            vkResetCommandBuffer(cmd, 0);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            vkBeginCommandBuffer(cmd, &bi);
            if (timed) {
                vkCmdResetQueryPool(cmd, qpool, 0, 2);
                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 0);
            }
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &ds, 0, nullptr);
            uint32_t gx = (N + 7u) / 8u;
            for (uint32_t i = 0; i < n_iters; ++i) {
                uint32_t slot = i % max_slots;
                if (has_s) {
                    uint32_t pc[4] = {N, K, slot * w_stride, (slot % 32u) * s_stride};
                    vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
                } else {
                    uint32_t pc[3] = {N, K, slot * w_stride};
                    vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, pc);
                }
                vkCmdDispatch(cmd, gx, 1, 1);
                if (i + 1 < n_iters) insert_compute_barrier(cmd);
            }
            if (timed) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 1);
            vkEndCommandBuffer(cmd);
            ctx.submit_and_wait(cmd);
            return timed ? (ctx.timestamps_ms(qpool, 0, 1) / static_cast<double>(n_iters)) : 0.0;
        };
        run(5, false);
        return run(iters, true);
    };

    double tok_bf16 = 0, tok_w8 = 0, tok_w4 = 0, tok_w4a8 = 0, tok_w4a8_g32 = 0;
    std::printf("\n  %-18s | %-15s | %-15s | %-15s | %-15s | %-15s\n",
                "Decoder Shape", "BF16(ms/GBs)", "W8A16(ms/GBs)", "W4A16(ms/GBs)", "W4A8G64(ms/GBs)", "W4A8G32(ms/GBs)");
    for (const auto& s : dshapes) {
        double b_bf16  = double(s.N) * s.K * 2.0;
        double b_w8    = double(s.N) * s.K * 1.0;
        double b_w4    = double(s.N) * s.K * 0.53125;
        double b_w4g32 = double(s.N) * s.K * 0.5625;

        double t_bf      = bench_gemv(p_bf16,     ds_bf16,     s.N, s.K, uint64_t(s.N) * s.K * 2, s.N * (s.K / 4), 0, false);
        double t_w8      = bench_gemv(p_w8a16,    ds_w8a16,    s.N, s.K, uint64_t(s.N) * s.K * 1, s.N * (s.K / 4), s.N, true);
        double t_w4      = bench_gemv(p_w4a16,    ds_w4a16,    s.N, s.K, uint64_t(s.N) * (s.K / 2), s.N * (s.K / 8), s.N * (s.K / 64), true);
        double t_w4a8    = bench_gemv(p_w4a8,     ds_w4a8,     s.N, s.K, uint64_t(s.N) * (s.K / 2), s.N * (s.K / 8), s.N * (s.K / 64), true);
        double t_w4a8g32 = bench_gemv(p_w4a8_g32, ds_w4a8_g32, s.N, s.K, uint64_t(s.N) * (s.K / 2), s.N * (s.K / 8), s.N * (s.K / 32), true);

        tok_bf16     += t_bf      * s.mult;
        tok_w8       += t_w8      * s.mult;
        tok_w4       += t_w4      * s.mult;
        tok_w4a8     += t_w4a8    * s.mult;
        tok_w4a8_g32 += t_w4a8g32 * s.mult;

        auto gb = [](double bytes, double ms) { return (bytes / 1e9) / (ms * 1e-3); };
        std::printf("  %-18s | %5.3fms/%4.1fGBs | %5.3fms/%4.1fGBs | %5.3fms/%4.1fGBs | %5.3fms/%4.1fGBs | %5.3fms/%4.1fGBs\n",
                    s.tag, t_bf, gb(b_bf16, t_bf), t_w8, gb(b_w8, t_w8), t_w4, gb(b_w4, t_w4),
                    t_w4a8, gb(b_w4, t_w4a8), t_w4a8g32, gb(b_w4g32, t_w4a8g32));

        csv << "gemv_bf16,"     << s.tag << ",1," << s.N << "," << s.K << "," << t_bf      << ",0," << gb(b_bf16,  t_bf)      << "\n";
        csv << "gemv_w8a16,"    << s.tag << ",1," << s.N << "," << s.K << "," << t_w8      << ",0," << gb(b_w8,    t_w8)      << "\n";
        csv << "gemv_w4a16,"    << s.tag << ",1," << s.N << "," << s.K << "," << t_w4      << ",0," << gb(b_w4,    t_w4)      << "\n";
        csv << "gemv_w4a8,"     << s.tag << ",1," << s.N << "," << s.K << "," << t_w4a8    << ",0," << gb(b_w4,    t_w4a8)    << "\n";
        csv << "gemv_w4a8_g32," << s.tag << ",1," << s.N << "," << s.K << "," << t_w4a8g32 << ",0," << gb(b_w4g32, t_w4a8g32) << "\n";
    }

    std::printf("\n  --- Projected Decoder Core GEMVs per Token (8 Layers + LM Head, Cold-Cache Streaming) ---\n");
    std::printf("  BF16         : %6.3f ms/tok (%6.1f tok/s) | 100 tok = %6.1f ms\n", tok_bf16, 1000.0 / tok_bf16, tok_bf16 * 100.0);
    std::printf("  W8A16        : %6.3f ms/tok (%6.1f tok/s) | 100 tok = %6.1f ms (%.2fx)\n", tok_w8, 1000.0 / tok_w8, tok_w8 * 100.0, tok_bf16 / tok_w8);
    std::printf("  W4A16 G64    : %6.3f ms/tok (%6.1f tok/s) | 100 tok = %6.1f ms (%.2fx)\n", tok_w4, 1000.0 / tok_w4, tok_w4 * 100.0, tok_bf16 / tok_w4);
    std::printf("  W4A8 G64 DP4A: %6.3f ms/tok (%6.1f tok/s) | 100 tok = %6.1f ms (%.2fx)\n", tok_w4a8, 1000.0 / tok_w4a8, tok_w4a8 * 100.0, tok_bf16 / tok_w4a8);
    std::printf("  W4A8 G32 SWAR: %6.3f ms/tok (%6.1f tok/s) | 100 tok = %6.1f ms (%.2fx)\n", tok_w4a8_g32, 1000.0 / tok_w4a8_g32, tok_w4a8_g32 * 100.0, tok_bf16 / tok_w4a8_g32);

    vkDestroyQueryPool(ctx.device(), qpool, nullptr);
    vkDestroyDescriptorPool(ctx.device(), dpool, nullptr);
    ctx.free_cmd(cmd);
    ctx.destroy_pipeline(p_bf16);
    ctx.destroy_pipeline(p_w8a16);
    ctx.destroy_pipeline(p_w4a16);
    ctx.destroy_pipeline(p_w4a8);
    ctx.destroy_pipeline(p_w4a8_g32);
    ctx.destroy_buffer(buf_X_bf16);
    ctx.destroy_buffer(buf_X_i8);
    ctx.destroy_buffer(buf_sX);
    ctx.destroy_buffer(buf_Y);
    ctx.destroy_buffer(buf_W_bf16);
    ctx.destroy_buffer(buf_W_i8);
    ctx.destroy_buffer(buf_sW_f32);
    ctx.destroy_buffer(buf_W_i4);
    ctx.destroy_buffer(buf_sW_f16);
}

int main() {
    try {
        VkContext ctx;
        ctx.print_device_info();

        std::ofstream csv("results/arc140t_microbench.csv");
        csv << "kernel,shape,M,N,K,gpu_ms,eff_tflops,eff_gbps\n";

        bool use_cached = bench_bandwidth(ctx, csv);
        (void)use_cached;
        uint32_t coop_sg = pick_coopmat_subgroup_size(ctx);
        verify_and_bench_gemms(ctx, coop_sg, csv);
        verify_and_bench_gemvs(ctx, csv);

        std::printf("\nSaved CSV to results/arc140t_microbench.csv\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
