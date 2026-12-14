cmake_minimum_required(VERSION 3.24)
project(cohere_transcribe_vk LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# --- Pure C11 Engine Core (M1+) ---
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
)
target_include_directories(ct2vk_core
    PUBLIC  "${CMAKE_SOURCE_DIR}/include"
    PRIVATE "${CMAKE_SOURCE_DIR}/engine"
)
if(MSVC)
    target_compile_options(ct2vk_core PRIVATE /W4 /WX)
else()
    target_compile_options(ct2vk_core PRIVATE -O3 -Wall -Wextra -Werror -Wpedantic)
    target_link_libraries(ct2vk_core PUBLIC m pthread)
endif()

add_executable(test_m1 tests/test_m1.c)
target_include_directories(test_m1 PRIVATE "${CMAKE_SOURCE_DIR}/include" "${CMAKE_SOURCE_DIR}/engine")
if(MSVC)
    target_compile_options(test_m1 PRIVATE /W4 /WX)
else()
    target_compile_options(test_m1 PRIVATE -O3 -Wall -Wextra -Werror -Wpedantic)
endif()
target_link_libraries(test_m1 PRIVATE ct2vk_core)

# --- Hardware Microbenchmark Suite (bench/) ---

find_library(VULKAN_LIB NAMES vulkan REQUIRED)
find_program(GLSLANG_VALIDATOR NAMES glslangValidator REQUIRED)

set(VULKAN_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/third_party/vulkan-headers/include")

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
