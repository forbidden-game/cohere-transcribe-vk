cmake_minimum_required(VERSION 3.24)
project(cohere_transcribe_vk LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_library(VULKAN_LIB NAMES vulkan REQUIRED)
find_program(GLSLANG_VALIDATOR NAMES glslangValidator REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)

set(VULKAN_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/third_party/vulkan-headers/include")
set(GEN_SPV_DIR "${CMAKE_BINARY_DIR}/generated_spv")
file(MAKE_DIRECTORY "${GEN_SPV_DIR}")

function(embed_engine_shader SHADER_SRC OUT_HDR)
    get_filename_component(SHADER_STEM "${SHADER_SRC}" NAME_WE)
    set(SPV_PATH "${GEN_SPV_DIR}/${SHADER_STEM}.spv")
    set(HDR_PATH "${GEN_SPV_DIR}/spv_${SHADER_STEM}.h")
    add_custom_command(
        OUTPUT "${SPV_PATH}" "${HDR_PATH}"
        COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.3 --target-env spirv1.6 "${SHADER_SRC}" -o "${SPV_PATH}"
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tools/spv_to_header.py" "${SPV_PATH}" "${HDR_PATH}" "spv_${SHADER_STEM}"
        DEPENDS "${SHADER_SRC}" "${CMAKE_SOURCE_DIR}/tools/spv_to_header.py"
        COMMENT "Embedding SPIR-V shader ${SHADER_STEM}"
        VERBATIM
    )
    set(${OUT_HDR} "${HDR_PATH}" PARENT_SCOPE)
endfunction()

set(ENGINE_SHADERS
    "${CMAKE_SOURCE_DIR}/engine/shaders/conv2d_s2.comp"
    "${CMAKE_SOURCE_DIR}/engine/shaders/conv2d_pw_silu.comp"
    "${CMAKE_SOURCE_DIR}/engine/shaders/gemm_f16_f32.comp"
    "${CMAKE_SOURCE_DIR}/engine/shaders/gemm_w4a8_g32_dp4a.comp"
    "${CMAKE_SOURCE_DIR}/engine/shaders/rmsnorm_f32.comp"
    "${CMAKE_SOURCE_DIR}/engine/shaders/rmsnorm_quant_i8.comp"
    "${CMAKE_SOURCE_DIR}/engine/shaders/quant_f32_i8.comp"
    "${CMAKE_SOURCE_DIR}/engine/shaders/swiglu_f32.comp"
    "${CMAKE_SOURCE_DIR}/engine/shaders/swiglu_quant_i8.comp"
    "${CMAKE_SOURCE_DIR}/engine/shaders/head_norm_rope.comp"
    "${CMAKE_SOURCE_DIR}/engine/shaders/head_norm_rope_f16.comp"
    "${CMAKE_SOURCE_DIR}/engine/shaders/enc_attn.comp"
    "${CMAKE_SOURCE_DIR}/engine/shaders/enc_attn_coopmat.comp"
    "${CMAKE_SOURCE_DIR}/engine/shaders/glu.comp"
    "${CMAKE_SOURCE_DIR}/engine/shaders/dw_conv1d_silu.comp"
    "${CMAKE_SOURCE_DIR}/engine/shaders/embed_f16.comp"
    "${CMAKE_SOURCE_DIR}/engine/shaders/gemv_w4a8_g32_dp4a.comp"
    "${CMAKE_SOURCE_DIR}/engine/shaders/gemv_w8a8_dp4a.comp"
    "${CMAKE_SOURCE_DIR}/engine/shaders/dec_kv_write.comp"
    "${CMAKE_SOURCE_DIR}/engine/shaders/dec_attn.comp"
    "${CMAKE_SOURCE_DIR}/engine/shaders/dec_attn_reduce.comp"
    "${CMAKE_SOURCE_DIR}/engine/shaders/dec_attn_reduce_quant.comp"
    "${CMAKE_SOURCE_DIR}/engine/shaders/argmax_f32.comp"
)

set(ENGINE_SPV_HDRS "")
foreach(S ${ENGINE_SHADERS})
    embed_engine_shader("${S}" HDR)
    list(APPEND ENGINE_SPV_HDRS "${HDR}")
endforeach()
add_custom_target(engine_shaders DEPENDS ${ENGINE_SPV_HDRS})

# --- Pure C11 Engine Core (M1 + M2) ---
if(WIN32)
    set(CT2VK_PAL_SRC engine/pal/pal_win32.c)
else()
    set(CT2VK_PAL_SRC engine/pal/pal_linux.c)
endif()

add_library(ct2vk_core STATIC
    ${CT2VK_PAL_SRC}
    engine/format/sha256.c
    engine/format/ct2vk_file.c
    engine/audio/wav.c
    engine/audio/chunker.c
    engine/audio/mel.c
    engine/tokenizer/spm.c
    engine/vk/vk_ctx.c
    engine/vk/vk_mem.c
    engine/vk/vk_dispatch.c
    engine/model/graph_encoder.c
    engine/model/graph_decoder.c
    engine/model/ct2vk_api.c
)
add_dependencies(ct2vk_core engine_shaders)
set_target_properties(ct2vk_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(ct2vk_core
    PUBLIC  "${CMAKE_SOURCE_DIR}/include"
    PRIVATE "${CMAKE_SOURCE_DIR}/engine" "${VULKAN_INCLUDE_DIR}" "${GEN_SPV_DIR}"
)
if(MSVC)
    target_compile_options(ct2vk_core PRIVATE /W4 /WX)
else()
    target_compile_options(ct2vk_core PRIVATE -O3 -Wall -Wextra -Werror -Wpedantic -fvisibility=hidden)
    target_link_libraries(ct2vk_core PUBLIC "${VULKAN_LIB}" m pthread)
endif()

# Shared C ABI library (libct2vk.so / ct2vk.dll) exporting strictly CT2VK_API symbols
add_library(ct2vk_shared SHARED
    ${CT2VK_PAL_SRC}
    engine/format/sha256.c
    engine/format/ct2vk_file.c
    engine/audio/wav.c
    engine/audio/chunker.c
    engine/audio/mel.c
    engine/tokenizer/spm.c
    engine/vk/vk_ctx.c
    engine/vk/vk_mem.c
    engine/vk/vk_dispatch.c
    engine/model/graph_encoder.c
    engine/model/graph_decoder.c
    engine/model/ct2vk_api.c
)
add_dependencies(ct2vk_shared engine_shaders)
set_target_properties(ct2vk_shared PROPERTIES OUTPUT_NAME ct2vk VERSION 0.1.0 SOVERSION 0)
target_compile_definitions(ct2vk_shared PRIVATE CT2VK_BUILD_SHARED)
target_include_directories(ct2vk_shared
    PUBLIC  "${CMAKE_SOURCE_DIR}/include"
    PRIVATE "${CMAKE_SOURCE_DIR}/engine" "${VULKAN_INCLUDE_DIR}" "${GEN_SPV_DIR}"
)
if(MSVC)
    target_compile_options(ct2vk_shared PRIVATE /W4 /WX)
else()
    target_compile_options(ct2vk_shared PRIVATE -O3 -Wall -Wextra -Werror -Wpedantic -fvisibility=hidden)
    target_link_libraries(ct2vk_shared PUBLIC "${VULKAN_LIB}" m pthread)
endif()

# Standalone zero-dependency CLI & local service binary
add_executable(ct2vk
    cli/main.c
    cli/server.c
)
target_include_directories(ct2vk PRIVATE "${CMAKE_SOURCE_DIR}/include" "${CMAKE_SOURCE_DIR}/engine")
if(MSVC)
    target_compile_options(ct2vk PRIVATE /W4 /WX)
else()
    target_compile_options(ct2vk PRIVATE -O3 -Wall -Wextra -Werror -Wpedantic)
endif()
target_link_libraries(ct2vk PRIVATE ct2vk_core)

add_executable(test_m1 tests/test_m1.c)
target_include_directories(test_m1 PRIVATE "${CMAKE_SOURCE_DIR}/include" "${CMAKE_SOURCE_DIR}/engine")
if(MSVC)
    target_compile_options(test_m1 PRIVATE /W4 /WX)
else()
    target_compile_options(test_m1 PRIVATE -O3 -Wall -Wextra -Werror -Wpedantic)
endif()
target_link_libraries(test_m1 PRIVATE ct2vk_core)

add_executable(test_m2 tests/test_m2.c)
target_include_directories(test_m2 PRIVATE "${CMAKE_SOURCE_DIR}/include" "${CMAKE_SOURCE_DIR}/engine" "${VULKAN_INCLUDE_DIR}")
if(MSVC)
    target_compile_options(test_m2 PRIVATE /W4 /WX)
else()
    target_compile_options(test_m2 PRIVATE -O3 -Wall -Wextra -Werror -Wpedantic)
endif()
target_link_libraries(test_m2 PRIVATE ct2vk_core)

add_executable(test_m3 tests/test_m3.c)
if(MSVC)
    target_compile_options(test_m3 PRIVATE /W4 /WX)
else()
    target_compile_options(test_m3 PRIVATE -O3 -Wall -Wextra -Werror -Wpedantic)
endif()
target_link_libraries(test_m3 PRIVATE ct2vk_core)

# --- Hardware Microbenchmark Suite (bench/) ---

function(compile_shader SHADER_SRC OUT_SPV)
    get_filename_component(SHADER_NAME "${SHADER_SRC}" NAME)
    set(SPV_PATH "${CMAKE_BINARY_DIR}/shaders/${SHADER_NAME}.spv")
    file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/shaders")
    add_custom_command(
        OUTPUT "${SPV_PATH}"
        COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.3 --target-env spirv1.6 "${SHADER_SRC}" -o "${SPV_PATH}"
        DEPENDS "${SHADER_SRC}"
        COMMENT "Compiling GLSL shader ${SHADER_NAME}"
        VERBATIM
    )
    set(${OUT_SPV} "${SPV_PATH}" PARENT_SCOPE)
endfunction()

set(BENCH_SHADERS
    "${CMAKE_SOURCE_DIR}/bench/shaders/bw_read.comp"
    "${CMAKE_SOURCE_DIR}/bench/shaders/gemm_bf16.comp"
    "${CMAKE_SOURCE_DIR}/bench/shaders/gemm_w8a16.comp"
    "${CMAKE_SOURCE_DIR}/bench/shaders/gemm_w8a8.comp"
    "${CMAKE_SOURCE_DIR}/bench/shaders/gemm_w4a16_g64.comp"
    "${CMAKE_SOURCE_DIR}/bench/shaders/gemm_w4a8_g32_coopmat.comp"
    "${CMAKE_SOURCE_DIR}/bench/shaders/gemm_w4a8_g32_dp4a.comp"
    "${CMAKE_SOURCE_DIR}/bench/shaders/quant_act_i8.comp"
    "${CMAKE_SOURCE_DIR}/bench/shaders/gemv_bf16.comp"
    "${CMAKE_SOURCE_DIR}/bench/shaders/gemv_w8a16.comp"
    "${CMAKE_SOURCE_DIR}/bench/shaders/gemv_w4a16_g64.comp"
    "${CMAKE_SOURCE_DIR}/bench/shaders/gemv_w4a8_dp4a.comp"
    "${CMAKE_SOURCE_DIR}/bench/shaders/gemv_w4a8_g32_dp4a.comp"
)

set(COMPILED_SPVS "")
foreach(S ${BENCH_SHADERS})
    compile_shader("${S}" SPV)
    list(APPEND COMPILED_SPVS "${SPV}")
endforeach()
add_custom_target(bench_shaders DEPENDS ${COMPILED_SPVS})

add_executable(vk_bench
    bench/vk_ctx.cpp
    bench/bench_main.cpp
)
add_dependencies(vk_bench bench_shaders)
target_include_directories(vk_bench PRIVATE "${VULKAN_INCLUDE_DIR}" "${CMAKE_SOURCE_DIR}/bench")
target_compile_definitions(vk_bench PRIVATE SHADER_DIR="${CMAKE_BINARY_DIR}/shaders")
target_compile_options(vk_bench PRIVATE -O3 -Wall -Wextra -Wno-missing-field-initializers)
target_link_libraries(vk_bench PRIVATE "${VULKAN_LIB}")
