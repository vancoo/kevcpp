cmake_minimum_required(VERSION 3.21)
project(kevcpp LANGUAGES C CXX)

if (NOT MSVC)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# Build only a replacement CPU plugin against the BitNet llama fork. The HTTP
# host and all normal targets remain in the default, separate build tree.
option(KEV_BUILD_BITNET_CPU "Build only the BitNet-fork CPU plugin" OFF)
if (KEV_BUILD_BITNET_CPU)
    set(KEV_BITNET_LLAMA_DIR "" CACHE PATH "Path to the BitNet llama.cpp fork")
    set(KEV_BITNET_DIR "" CACHE PATH "Path to the BitNet source tree")
    if (NOT EXISTS "${KEV_BITNET_LLAMA_DIR}/CMakeLists.txt" OR
        NOT EXISTS "${KEV_BITNET_DIR}/src/ggml-bitnet-lut.cpp" OR
        NOT EXISTS "${KEV_BITNET_DIR}/include/ggml-bitnet.h")
        message(FATAL_ERROR "Set KEV_BITNET_LLAMA_DIR and KEV_BITNET_DIR to the fork and BitNet source trees")
    endif()
    include(cmake/bitnet_sources.cmake)
    if (GGML_BITNET_X86_TL2 OR GGML_BITNET_ARM_TL1)
        message(FATAL_ERROR "This build supports the fork's I2_S CPU kernels only, not generated TL1/TL2 kernels")
    endif()
    foreach(_backend GGML_BLAS GGML_CUDA GGML_HIP GGML_MUSA GGML_VULKAN GGML_METAL GGML_RPC GGML_SYCL GGML_OPENCL GGML_CPU_ALL_VARIANTS GGML_CPU_HBM)
        if (${_backend})
            message(FATAL_ERROR "${_backend} is incompatible with the isolated BitNet CPU build")
        endif()
    endforeach()
    set(GGML_CPU ON CACHE BOOL "Enable the CPU backend" FORCE)
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build llama and ggml statically" FORCE)
    set(GGML_BACKEND_DL OFF CACHE BOOL "Do not load ggml backend DLLs" FORCE)
    set(GGML_NATIVE ON CACHE BOOL "Build for this CPU" FORCE)
    set(GGML_CPU_REPACK OFF CACHE BOOL "Disable generic CPU repacking" FORCE)
    set(GGML_LLAMAFILE OFF CACHE BOOL "Disable llamafile sgemm" FORCE)
    if (NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64)$")
        message(FATAL_ERROR "The isolated BitNet I2_S build is currently limited to x86-64 with AVX2")
    endif()
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    add_subdirectory("${KEV_BITNET_LLAMA_DIR}" "${CMAKE_BINARY_DIR}/bitnet-llama")
    # The fork assumes its source is nested in BitNet/3rdparty/llama.cpp.
    # Replace its relative source and repair the disabled-llamafile scope error
    # in a build-tree copy, without modifying either source tree.
    file(READ "${KEV_BITNET_LLAMA_DIR}/ggml/src/ggml-cpu/ggml-cpu.c" _bitnet_cpu_c)
    string(REPLACE
        "const size_t src1_col_stride = src1_cont || src1->type != vec_dot_type ? i2s_row_size : nb11;"
        "const size_t src1_col_stride = ggml_is_contiguous(src1) || src1->type != vec_dot_type ? i2s_row_size : nb11;"
        _bitnet_cpu_fixed "${_bitnet_cpu_c}")
    if (_bitnet_cpu_c STREQUAL _bitnet_cpu_fixed)
        message(FATAL_ERROR "Unsupported BitNet fork: expected I2_S stride expression not found")
    endif()
    # The fork's GEMV processes 16 rows unconditionally and accumulates into
    # 16-bit lanes for too long. Its AVX2 GEMM supports one column safely.
    set(_old "ggml_gemv_i2_i8_s(ne00, tmp, ne01,")
    set(_new "ggml_gemm_i2_i8_s(ne00, tmp, ne01,")
    string(FIND "${_bitnet_cpu_fixed}" "${_old}" _match)
    if (_match EQUAL -1)
        message(FATAL_ERROR "Unsupported BitNet fork: expected I2_S GEMV call not found")
    endif()
    string(REPLACE "${_old}" "${_new}" _bitnet_cpu_fixed "${_bitnet_cpu_fixed}")
    string(REPLACE "            // Use a small per-column temp buffer (only n_rows floats, not n_rows*n_cols)" "            // Write raw dot products to the destination and postprocess in place." _bitnet_cpu_fixed "${_bitnet_cpu_fixed}")
    # Destination columns are disjoint and support the kernel's output stride.
    # Write raw dot products there and postprocess in place: no row-sized stack
    # temporary is needed, even for large output/vocabulary matrices.
    set(_old "            float * tmp = (float *)alloca(n_rows * 4 * sizeof(float));")
    set(_new "            float * tmp = (float *)((char *)dst->data + src0_start * sizeof(float));")
    string(FIND "${_bitnet_cpu_fixed}" "${_old}" _match)
    if (_match EQUAL -1)
        message(FATAL_ERROR "Unsupported BitNet fork: expected I2_S GEMM temporary not found")
    endif()
    string(REPLACE "${_old}" "${_new}" _bitnet_cpu_fixed "${_bitnet_cpu_fixed}")
    string(REPLACE "ggml_gemm_i2_i8_s(ne00, tmp, n_rows," "ggml_gemm_i2_i8_s(ne00, tmp + col_start * (nb1 / sizeof(float)), nb1 / sizeof(float)," _bitnet_cpu_fixed "${_bitnet_cpu_fixed}")
    string(REPLACE "tmp[col * n_rows + row]" "dst_row[row]" _bitnet_cpu_fixed "${_bitnet_cpu_fixed}")
    set(_old "            float * tmp = (float *)alloca(n_rows * sizeof(float));")
    set(_new "            float * tmp = (float *)((char *)dst->data + src0_start * sizeof(float));")
    string(FIND "${_bitnet_cpu_fixed}" "${_old}" _match)
    if (_match EQUAL -1)
        message(FATAL_ERROR "Unsupported BitNet fork: expected I2_S GEMV temporary not found")
    endif()
    string(REPLACE "${_old}" "${_new}" _bitnet_cpu_fixed "${_bitnet_cpu_fixed}")
    string(REPLACE "ggml_gemm_i2_i8_s(ne00, tmp, ne01," "ggml_gemm_i2_i8_s(ne00, tmp + iter * (nb1 / sizeof(float)), nb1 / sizeof(float)," _bitnet_cpu_fixed "${_bitnet_cpu_fixed}")
    string(REPLACE "dst_row[row] = (tmp[row] - asum) * post_scale;" "dst_row[row] = (dst_row[row] - asum) * post_scale;" _bitnet_cpu_fixed "${_bitnet_cpu_fixed}")
    foreach(_index "col_start + col" "iter")
        set(_old "const float post_scale = ws / act_scales[${_index}];")
        set(_new "const float post_scale = act_scales[${_index}] == 0.0f ? 0.0f : ws / act_scales[${_index}];")
        string(FIND "${_bitnet_cpu_fixed}" "${_old}" _match)
        if (_match EQUAL -1)
            message(FATAL_ERROR "Unsupported BitNet fork: expected I2_S scale expression not found")
        endif()
        string(REPLACE "${_old}" "${_new}" _bitnet_cpu_fixed "${_bitnet_cpu_fixed}")
    endforeach()
    set(_old "    if (src1->type != vec_dot_type) {\n        char * wdata = params->wdata;")
    set(_new "    if (src0->type == GGML_TYPE_I2_S) {\n        GGML_ASSERT(ggml_n_dims(src0) == 2 && ne12 == 1 && ne13 == 1 && src1->type == GGML_TYPE_F32 && ne00 % 128 == 0 && ne00 <= 5592320 && ne01 % 4 == 0 && nb1 % sizeof(float) == 0);\n    }\n\n${_old}")
    string(FIND "${_bitnet_cpu_fixed}" "${_old}" _match)
    if (_match EQUAL -1)
        message(FATAL_ERROR "Unsupported BitNet fork: expected I2_S input conversion not found")
    endif()
    string(REPLACE "${_old}" "${_new}" _bitnet_cpu_fixed "${_bitnet_cpu_fixed}")
    # Keep each worker's range divisible by four so GEMM never uses the
    # fork's overflow-prone single-row dot-product fallback.
    # Round thread boundaries up to four rows, but never past the matrix end.
    set(_old "        if (src0_start >= src0_end) return;")
    set(_new "        src0_start = MIN(src0_start, ne01);\n        src0_end = MIN(src0_end, ne01);\n${_old}")
    string(FIND "${_bitnet_cpu_fixed}" "${_old}" _match)
    if (_match EQUAL -1)
        message(FATAL_ERROR "Unsupported BitNet fork: expected I2_S thread range not found")
    endif()
    string(REPLACE "${_old}" "${_new}" _bitnet_cpu_fixed "${_bitnet_cpu_fixed}")
    set(_bitnet_cpu_fixed "#if !defined(__AVX2__)\n#error BitNet I2_S requires AVX2\n#endif\n${_bitnet_cpu_fixed}")
    set(_bitnet_cpu_output "${CMAKE_BINARY_DIR}/ggml-cpu-bitnet-fixed.c")
    if (EXISTS "${_bitnet_cpu_output}")
        file(READ "${_bitnet_cpu_output}" _bitnet_cpu_existing)
    endif()
    if (NOT _bitnet_cpu_fixed STREQUAL _bitnet_cpu_existing)
        file(WRITE "${_bitnet_cpu_output}" "${_bitnet_cpu_fixed}")
    endif()
    get_target_property(_bitnet_cpu_sources ggml-cpu SOURCES)
    if (NOT "../../../../src/ggml-bitnet-lut.cpp" IN_LIST _bitnet_cpu_sources OR NOT "ggml-cpu/ggml-cpu.c" IN_LIST _bitnet_cpu_sources)
        message(FATAL_ERROR "Unsupported BitNet fork: expected CPU source list not found")
    endif()
    list(TRANSFORM _bitnet_cpu_sources REPLACE "^\.\./\.\./\.\./\.\./src/ggml-bitnet-lut\\.cpp$" "${KEV_BITNET_DIR}/src/ggml-bitnet-lut.cpp")
    list(TRANSFORM _bitnet_cpu_sources REPLACE "^ggml-cpu/ggml-cpu\\.c$" "${CMAKE_BINARY_DIR}/ggml-cpu-bitnet-fixed.c")
    set_property(TARGET ggml-cpu PROPERTY SOURCES "${_bitnet_cpu_sources}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${KEV_BITNET_LLAMA_DIR}/ggml/src/ggml-cpu/ggml-cpu.c")
    target_include_directories(ggml-cpu PRIVATE "${KEV_BITNET_DIR}/include" "${KEV_BITNET_LLAMA_DIR}/ggml/src/ggml-cpu")
    target_include_directories(ggml-base PRIVATE "${KEV_BITNET_DIR}/include")
    add_library(kev-backend-cpu SHARED src/kev_backend_cpu.cpp)
    target_link_libraries(kev-backend-cpu PRIVATE llama)
    target_compile_definitions(kev-backend-cpu PRIVATE KEV_BACKEND_BUILD KEV_BACKEND_BUILD_SHARED KEV_BITNET_CPU)
    target_include_directories(kev-backend-cpu PRIVATE "${KEV_BITNET_LLAMA_DIR}/src")
    target_compile_features(kev-backend-cpu PRIVATE cxx_std_17)
    if (MSVC)
        target_compile_options(kev-backend-cpu PRIVATE /utf-8)
    endif()
    set_target_properties(kev-backend-cpu PROPERTIES OUTPUT_NAME "kev-backend-cpu")
    enable_testing()
    add_executable(test_bitnet_plugin tests/test_bitnet_plugin.cpp)
    target_compile_features(test_bitnet_plugin PRIVATE cxx_std_17)
    if (MSVC)
        target_compile_options(test_bitnet_plugin PRIVATE /utf-8)
    endif()
    target_link_libraries(test_bitnet_plugin PRIVATE llama ${CMAKE_DL_LIBS})
    add_test(NAME bitnet_plugin COMMAND test_bitnet_plugin $<TARGET_FILE:kev-backend-cpu> "${CMAKE_BINARY_DIR}/test-bitnet-invalid.gguf")
    add_executable(test_bitnet_kv_budget tests/test_kv_budget_integration.cpp)
    target_compile_definitions(test_bitnet_kv_budget PRIVATE KEV_BITNET_CPU)
    target_include_directories(test_bitnet_kv_budget PRIVATE "${KEV_BITNET_LLAMA_DIR}/src")
    target_link_libraries(test_bitnet_kv_budget PRIVATE llama)
    target_compile_features(test_bitnet_kv_budget PRIVATE cxx_std_17)
    if (MSVC)
        target_compile_options(test_bitnet_kv_budget PRIVATE /utf-8)
    endif()
    add_executable(test_bitnet_i2s tests/test_bitnet_i2s.cpp)
    target_link_libraries(test_bitnet_i2s PRIVATE ggml)
    target_compile_features(test_bitnet_i2s PRIVATE cxx_std_17)
    add_test(NAME bitnet_i2s COMMAND test_bitnet_i2s)
    add_test(NAME bitnet_source_hash_rejects_mismatch COMMAND ${CMAKE_COMMAND}
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_bitnet_hash.cmake")
    set_tests_properties(bitnet_source_hash_rejects_mismatch PROPERTIES WILL_FAIL TRUE)
    return()
endif()

# ===========================================================================
# Single-llama rule (see docs/portable_backend_deployment.md): only ONE module
# may link llama/ggml in a process. The default state (KEV_BUILD_BACKEND_GPU=OFF)
# statically links the one `llama` copy into main_server AND the in-process CPU
# backend — the safe single-module state.
#
# Stage 2 (GPU backend): KEV_BUILD_BACKEND_GPU=ON enables the in-process HIP
# (GGML_HIP) backend. This build MUST be configured with the ROCm hipcc/clang
# toolchain + NMake generator (Ninja hangs on clang ABI-detect on this host)
# and GGML_HIP flips ON below. It still compiles ggml-hip into the SAME static
# `llama` module shared by main_server (single-llama SAFE). The default CPU/MSVC
# build is untouched when this option is OFF.
# ===========================================================================
option(KEV_BUILD_BACKEND_GPU "Enable the in-process GGML_HIP GPU backend (needs hipcc/clang + NMake build)" OFF)
if (KEV_BUILD_BACKEND_GPU)
    set(GGML_HIP        ON  CACHE BOOL "ggml: use HIP backend" FORCE)
    set(GGML_HIP_GRAPHS OFF CACHE BOOL "ggml: use HIP graph"  FORCE)  # deterministic, no graph capture
    set(GGML_HIP_NO_VMM ON  CACHE BOOL "ggml: do not use HIP VMM" FORCE)
endif()

# Vulkan backend dll (kev-backend-vulkan.dll). Uses the SAME root CMakeLists but a
# SEPARATE build directory (e.g. build\vulkan-exp\vulkan-build) so the default CPU
# MSVC build dir stays Vulkan-free and green. Enabling this option flips the
# vendored llama/ggml to build WITH GGML_VULKAN (native Windows Vulkan loader +
# AMD driver; no ROCm/HIP). The gate MUST stay OFF in the default CPU build dir.
option(KEV_BUILD_BACKEND_VULKAN "Build the standalone kev-backend-vulkan dll with a GGML_VULKAN llama" OFF)
if (KEV_BUILD_BACKEND_VULKAN)
    set(GGML_VULKAN ON CACHE BOOL "ggml: use Vulkan" FORCE)
endif()

# CUDA backend dll (kev-backend-cuda.dll). Same pattern as Vulkan: the SAME root
# CMakeLists but a SEPARATE build directory (e.g. build\cuda-exp\cuda-build) on a
# host with an NVIDIA GPU + CUDA toolkit (nvcc on PATH, MSVC host compiler).
# Enabling this option flips the vendored llama/ggml to build WITH GGML_CUDA.
# The gate MUST stay OFF in the default CPU / Vulkan build dirs.
option(KEV_BUILD_BACKEND_CUDA "Build the standalone kev-backend-cuda dll with a GGML_CUDA llama" OFF)
if (KEV_BUILD_BACKEND_CUDA)
    set(GGML_CUDA ON CACHE BOOL "ggml: use CUDA backend" FORCE)
endif()

enable_testing()
add_executable(test_server_backend_selection tests/test_server_backend_selection.cpp)
target_compile_features(test_server_backend_selection PRIVATE cxx_std_17)
target_link_libraries(test_server_backend_selection PRIVATE ${CMAKE_DL_LIBS})
add_test(NAME server_backend_selection COMMAND test_server_backend_selection)
add_executable(test_cuda_probe tests/test_cuda_probe.cpp)
target_include_directories(test_cuda_probe PRIVATE tests/cuda_stub)
target_compile_features(test_cuda_probe PRIVATE cxx_std_17)
add_test(NAME cuda_probe_enumeration COMMAND test_cuda_probe)
foreach(_case valid missing badabi smallops)
    add_library(test-probe-${_case} SHARED tests/test_probe_plugin.cpp)
    target_compile_definitions(test-probe-${_case} PRIVATE KEV_BACKEND_BUILD
        KEV_TEST_MISSING_DESTROY=$<STREQUAL:${_case},missing>
        KEV_TEST_BAD_ABI=$<STREQUAL:${_case},badabi>
        KEV_TEST_SMALL_OPS=$<STREQUAL:${_case},smallops>)
    set_target_properties(test-probe-${_case} PROPERTIES OUTPUT_NAME "kev-backend-probe-${_case}"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test-model-routing/plugins"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test-model-routing/plugins")
    add_dependencies(test_server_backend_selection test-probe-${_case})
endforeach()
add_executable(test_gpu_plugin_probe tests/test_gpu_plugin_probe.cpp)
target_compile_features(test_gpu_plugin_probe PRIVATE cxx_std_17)
target_link_libraries(test_gpu_plugin_probe PRIVATE ${CMAKE_DL_LIBS})
add_test(NAME cpu_plugin_rejects_positive_gpu_layers COMMAND test_gpu_plugin_probe
    $<TARGET_FILE:kev-backend-cpu> cpu-positive)
add_test(NAME cpu_plugin_rejects_negative_gpu_layers COMMAND test_gpu_plugin_probe
    $<TARGET_FILE:kev-backend-cpu> cpu-negative)
if (MSVC)
    target_compile_options(test_gpu_plugin_probe PRIVATE /utf-8)
endif()
if (KEV_BUILD_BACKEND_VULKAN)
    add_library(test-cpu-scheduler-plugin SHARED src/kev_backend_cpu.cpp)
    target_link_libraries(test-cpu-scheduler-plugin PRIVATE llama)
    target_compile_definitions(test-cpu-scheduler-plugin PRIVATE KEV_BACKEND_BUILD KEV_BACKEND_BUILD_SHARED KEV_CPU_SCHED_DIAGNOSTIC)
    target_include_directories(test-cpu-scheduler-plugin PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/vendor)
    target_compile_features(test-cpu-scheduler-plugin PRIVATE cxx_std_17)
    if (MSVC)
        target_compile_options(test-cpu-scheduler-plugin PRIVATE /utf-8)
    endif()
    add_executable(test_vulkan_registry tests/test_vulkan_registry.cpp)
    target_compile_features(test_vulkan_registry PRIVATE cxx_std_17)
    target_link_libraries(test_vulkan_registry PRIVATE ggml ${CMAKE_DL_LIBS})
    add_test(NAME vulkan_registry_runtime_cpu_protection COMMAND ${CMAKE_COMMAND} -E env
        --unset=GGML_DISABLE_VULKAN --unset=GGML_BACKEND_DISABLE_GPU
        $<TARGET_FILE:test_vulkan_registry>)
    add_test(NAME vulkan_plugin_rejects_zero_gpu_layers COMMAND test_gpu_plugin_probe
        $<TARGET_FILE:kev-backend-vulkan> "requires nonzero n_gpu_layers")
    add_test(NAME vulkan_plugin_rejects_disabled_gpu COMMAND ${CMAKE_COMMAND} -E env
        "GGML_DISABLE_VULKAN=1" $<TARGET_FILE:test_gpu_plugin_probe>
        $<TARGET_FILE:kev-backend-vulkan> "disabled by GGML_DISABLE_VULKAN")
    add_test(NAME vulkan_probe_rejects_registry_failure COMMAND ${CMAKE_COMMAND} -E env
        --unset=GGML_DISABLE_VULKAN --unset=GGML_BACKEND_DISABLE_GPU --unset=GGML_VK_VISIBLE_DEVICES "GGML_VK_PERF_LOGGER_FREQUENCY=invalid"
        $<TARGET_FILE:test_gpu_plugin_probe> $<TARGET_FILE:kev-backend-vulkan> "probe:2")
    add_test(NAME vulkan_probe_no_selected_device COMMAND ${CMAKE_COMMAND} -E env
        --unset=GGML_DISABLE_VULKAN --unset=GGML_BACKEND_DISABLE_GPU --unset=GGML_VK_PERF_LOGGER_FREQUENCY "GGML_VK_VISIBLE_DEVICES= "
        $<TARGET_FILE:test_gpu_plugin_probe> $<TARGET_FILE:kev-backend-vulkan> "probe:1")
endif()
if (KEV_BUILD_BACKEND_CUDA)
    add_test(NAME cuda_plugin_rejects_zero_gpu_layers COMMAND test_gpu_plugin_probe
        $<TARGET_FILE:kev-backend-cuda> "requires nonzero n_gpu_layers")
    add_test(NAME cuda_plugin_rejects_disabled_gpu COMMAND ${CMAKE_COMMAND} -E env
        "GGML_BACKEND_DISABLE_GPU=1" $<TARGET_FILE:test_gpu_plugin_probe>
        $<TARGET_FILE:kev-backend-cuda> "disabled by GGML_BACKEND_DISABLE_GPU")
endif()
add_executable(test_kv_budget tests/test_kv_budget.cpp)
target_include_directories(test_kv_budget PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/ggml/include)
target_compile_features(test_kv_budget PRIVATE cxx_std_17)
if (MSVC)
    target_compile_options(test_kv_budget PRIVATE /utf-8)
endif()
add_test(NAME kv_budget COMMAND test_kv_budget)

add_executable(test_kv_budget_integration tests/test_kv_budget_integration.cpp)
target_link_libraries(test_kv_budget_integration PRIVATE llama)
target_compile_features(test_kv_budget_integration PRIVATE cxx_std_17)
if (MSVC)
    target_compile_options(test_kv_budget_integration PRIVATE /utf-8)
endif()

add_executable(test_model_file_size tests/test_model_file_size.cpp)
target_link_libraries(test_model_file_size PRIVATE llama)
target_compile_features(test_model_file_size PRIVATE cxx_std_17)
if (MSVC)
    target_compile_options(test_model_file_size PRIVATE /utf-8)
endif()
add_test(NAME model_file_size COMMAND test_model_file_size)

add_executable(test_gguf_arch tests/test_gguf_arch.cpp)
target_compile_features(test_gguf_arch PRIVATE cxx_std_17)
add_test(NAME gguf_arch COMMAND test_gguf_arch)

#
# llama.cpp is vendored as a full copy under third_party/llama.cpp.
# Using add_subdirectory() makes LLAMA_STANDALONE=OFF inside, so the copy's
# root CMakeLists only builds the static `llama` + `ggml` targets and does NOT
# pull in common/tools/examples/tests (those are OFF by default when not
# standalone). We never modify E:\van\projects\llama.cpp upstream.
#
# Default to an explicit portable AVX2/FMA/F16C baseline instead of
# -march=native: GCC 13 on Zen 5 can emit AVX-512 code from -march=native
# that yields NaN logits on long prompts. Non-FORCE so users can override
# with -DGGML_NATIVE=ON (or any individual ISA option).
set(GGML_NATIVE OFF CACHE BOOL "ggml: build with -march=native (may emit AVX-512 on GCC/Zen; known NaN risk)")
set(GGML_AVX2 ON CACHE BOOL "ggml: enable AVX2")
set(GGML_FMA ON CACHE BOOL "ggml: enable FMA")
set(GGML_F16C ON CACHE BOOL "ggml: enable F16C")
set(LLAMA_CURL OFF CACHE BOOL "llama: use curl" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "llama: use openssl" FORCE)
# Conservative CPU baseline: disable the experimental runtime weight repack and the
# LLAMAFILE sgemm (they are optional perf kernels, disabled here for robustness and
# a simpler reproducible build).
set(GGML_CPU_REPACK OFF CACHE BOOL "ggml: runtime weight conversion Q4_0->Q4_X_X" FORCE)
set(GGML_LLAMAFILE OFF CACHE BOOL "ggml: use LLAMAFILE sgemm" FORCE)

add_subdirectory(third_party/llama.cpp)

# Standalone CPU numerical diagnostic. It does not register or select a
# backend in the server, and therefore cannot alter GPU discovery.
if (TARGET ggml-cpu AND NOT GGML_BACKEND_DL)
    add_executable(test_cpu_kat tests/test_cpu_kat.cpp)
    target_link_libraries(test_cpu_kat PRIVATE ggml)
    target_compile_features(test_cpu_kat PRIVATE cxx_std_17)
    if (MSVC)
        target_compile_options(test_cpu_kat PRIVATE /utf-8)
    endif()
    add_test(NAME cpu_kat COMMAND test_cpu_kat)
endif()

# Pinned llama.cpp common Jinja runtime. This target deliberately does not
# link llama/ggml, preserving the plugin host's single-llama rule.
add_library(kev-jinja STATIC
    third_party/llama-jinja/jinja/lexer.cpp
    third_party/llama-jinja/jinja/parser.cpp
    third_party/llama-jinja/jinja/runtime.cpp
    third_party/llama-jinja/jinja/string.cpp
    third_party/llama-jinja/jinja/value.cpp
    third_party/llama-jinja/json.cpp
    third_party/llama-jinja/unicode.cpp
)
target_include_directories(kev-jinja PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kev_jinja_compat
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama-jinja
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/vendor)
target_compile_features(kev-jinja PRIVATE cxx_std_17)
if (MSVC)
    target_compile_options(kev-jinja PRIVATE /utf-8)
endif()

add_executable(test_model_prefix tests/test_model_prefix.cpp
    src/kev_api.cpp src/kev_model.cpp src/kev_batch.cpp src/kev_config.cpp
    src/kev_prefix.cpp src/kev_encode.cpp src/kev_backend_factory.cpp src/kev_chat_template.cpp)
target_compile_definitions(test_model_prefix PRIVATE KEV_BACKEND_BUILD)
target_compile_features(test_model_prefix PRIVATE cxx_std_17)
target_include_directories(test_model_prefix PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama-jinja
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/vendor)
target_link_libraries(test_model_prefix PRIVATE kev-jinja ${CMAKE_DL_LIBS})
if (MSVC)
    target_compile_options(test_model_prefix PRIVATE /utf-8)
endif()
add_test(NAME model_prefix COMMAND test_model_prefix)

# Isolated fake plugins exercise real KevModel and dynamic factory dispatch.
foreach(_plugin cpu vulkan cuda gpu ik sensenova-cpu sensenova-vulkan sensenova-cuda)
    add_library(test-routing-${_plugin} SHARED tests/test_model_routing_plugin.cpp)
    target_compile_definitions(test-routing-${_plugin} PRIVATE KEV_BACKEND_BUILD KEV_ROUTING_PLUGIN_NAME="${_plugin}")
    target_compile_features(test-routing-${_plugin} PRIVATE cxx_std_17)
    if (MSVC)
        target_compile_options(test-routing-${_plugin} PRIVATE /utf-8)
    endif()
    set_target_properties(test-routing-${_plugin} PROPERTIES OUTPUT_NAME "kev-backend-${_plugin}"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test-model-routing/plugins"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test-model-routing/plugins"
        ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test-model-routing/plugins")
endforeach()
add_dependencies(test_server_backend_selection test-routing-cpu)
if (WIN32)
    set_tests_properties(server_backend_selection PROPERTIES ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:test-routing-cpu>")
else()
    set_tests_properties(server_backend_selection PROPERTIES ENVIRONMENT_MODIFICATION "LD_LIBRARY_PATH=path_list_prepend:$<TARGET_FILE_DIR:test-routing-cpu>")
endif()
foreach(_plugin cpu vulkan cuda)
    add_library(test-routing-missing-${_plugin} SHARED tests/test_model_routing_plugin.cpp)
    target_compile_definitions(test-routing-missing-${_plugin} PRIVATE KEV_BACKEND_BUILD KEV_ROUTING_PLUGIN_NAME="${_plugin}")
    target_compile_features(test-routing-missing-${_plugin} PRIVATE cxx_std_17)
    if (MSVC)
        target_compile_options(test-routing-missing-${_plugin} PRIVATE /utf-8)
    endif()
    set_target_properties(test-routing-missing-${_plugin} PROPERTIES OUTPUT_NAME "kev-backend-${_plugin}"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test-model-routing/missing"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test-model-routing/missing"
        ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test-model-routing/missing")
endforeach()
add_executable(test_model_routing tests/test_model_routing.cpp
    src/kev_model.cpp src/kev_batch.cpp src/kev_config.cpp src/kev_prefix.cpp
    src/kev_encode.cpp src/kev_backend_factory.cpp src/kev_chat_template.cpp)
target_compile_definitions(test_model_routing PRIVATE KEV_BACKEND_USE_DLL)
target_compile_features(test_model_routing PRIVATE cxx_std_17)
target_include_directories(test_model_routing PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama-jinja
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/vendor)
target_link_libraries(test_model_routing PRIVATE kev-jinja ${CMAKE_DL_LIBS})
set_target_properties(test_model_routing PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test-model-routing/host")
if (MSVC)
    target_compile_options(test_model_routing PRIVATE /utf-8)
endif()
foreach(_plugin cpu vulkan cuda gpu ik sensenova-cpu sensenova-vulkan sensenova-cuda)
    add_dependencies(test_model_routing test-routing-${_plugin})
endforeach()
foreach(_plugin cpu vulkan cuda)
    add_dependencies(test_model_routing test-routing-missing-${_plugin})
endforeach()
if (WIN32)
    set(_routing_search_path PATH)
else()
    set(_routing_search_path LD_LIBRARY_PATH)
endif()
add_test(NAME model_routing COMMAND ${CMAKE_COMMAND} -E env
    "${_routing_search_path}=$<TARGET_FILE_DIR:test-routing-cpu>" $<TARGET_FILE:test_model_routing> full)
add_test(NAME model_routing_missing COMMAND ${CMAKE_COMMAND} -E env
    "${_routing_search_path}=$<TARGET_FILE_DIR:test-routing-missing-cpu>" $<TARGET_FILE:test_model_routing> missing)
set_tests_properties(model_routing model_routing_missing PROPERTIES
    WORKING_DIRECTORY "$<TARGET_FILE_DIR:test_model_routing>")

add_library(test-ik-plugin SHARED tests/test_backend_factory_plugin.cpp)
target_compile_definitions(test-ik-plugin PRIVATE KEV_BACKEND_BUILD)
target_compile_features(test-ik-plugin PRIVATE cxx_std_17)
set_target_properties(test-ik-plugin PROPERTIES OUTPUT_NAME "kev-backend-ik"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test-backend-factory"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test-backend-factory")

add_executable(test_backend_factory tests/test_backend_factory.cpp src/kev_backend_factory.cpp)
target_compile_definitions(test_backend_factory PRIVATE KEV_BACKEND_USE_DLL)
target_link_libraries(test_backend_factory PRIVATE ${CMAKE_DL_LIBS})
target_compile_features(test_backend_factory PRIVATE cxx_std_17)
if (MSVC)
    target_compile_options(test-ik-plugin PRIVATE /utf-8)
    target_compile_options(test_backend_factory PRIVATE /utf-8)
endif()
add_dependencies(test_backend_factory test-ik-plugin)
foreach(_location local search)
    add_library(test-plugin-path-${_location} SHARED tests/test_plugin_path_plugin.cpp)
    target_compile_definitions(test-plugin-path-${_location} PRIVATE KEV_BACKEND_BUILD
        KEV_TEST_PLUGIN_NAME="${_location}" KEV_TEST_PROBE_RESULT=$<STREQUAL:${_location},search>)
    target_compile_features(test-plugin-path-${_location} PRIVATE cxx_std_17)
    if (MSVC)
        target_compile_options(test-plugin-path-${_location} PRIVATE /utf-8)
    endif()
    set_target_properties(test-plugin-path-${_location} PROPERTIES OUTPUT_NAME "kev-backend-ik"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test-plugin-path-build/${_location}"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test-plugin-path-build/${_location}"
        ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test-plugin-path-build/${_location}")
endforeach()
add_executable(test_plugin_paths tests/test_plugin_paths.cpp src/kev_backend_factory.cpp)
target_compile_definitions(test_plugin_paths PRIVATE KEV_BACKEND_USE_DLL)
target_compile_features(test_plugin_paths PRIVATE cxx_std_17)
target_link_libraries(test_plugin_paths PRIVATE ${CMAKE_DL_LIBS})
if (MSVC)
    target_compile_options(test_plugin_paths PRIVATE /utf-8)
endif()
add_dependencies(test_plugin_paths test-plugin-path-local test-plugin-path-search)
add_test(NAME plugin_paths COMMAND ${CMAKE_COMMAND}
    "-DTEST_DIR=${CMAKE_BINARY_DIR}/test-plugin-path-run"
    "-DTEST_EXE=$<TARGET_FILE:test_plugin_paths>"
    "-DLOCAL_PLUGIN=$<TARGET_FILE:test-plugin-path-local>"
    "-DSEARCH_PLUGIN=$<TARGET_FILE:test-plugin-path-search>"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_plugin_paths.cmake")
if (WIN32)
    add_test(NAME backend_factory_dispatch COMMAND ${CMAKE_COMMAND} -E env
        "PATH=$<TARGET_FILE_DIR:test-ik-plugin>\;$ENV{PATH}" $<TARGET_FILE:test_backend_factory>)
else()
    add_test(NAME backend_factory_dispatch COMMAND ${CMAKE_COMMAND} -E env
        "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:test-ik-plugin>:$ENV{LD_LIBRARY_PATH}" $<TARGET_FILE:test_backend_factory>)
endif()

# ---- NMake + clang/HIP portability (Stage 1): ----
if (KEV_BUILD_BACKEND_GPU AND TARGET ggml-hip)
    target_compile_options(ggml-hip PRIVATE -UGGML_CUDA_FA_QUANTS)
endif()

#
# kev executable: minimal loader/prefill/verify (M0). Standalone llama C API;
# 不依赖 kevcpp 的 logits 判别装配层。
#
add_executable(kev
    src/main_cli.cpp
)

target_link_libraries(kev PRIVATE llama)
target_compile_features(kev PRIVATE cxx_std_17)

# M4 HTTP 服务 (TypeSafe /v1/systemone)
# Path B (pluggable-backend dll): main_server is the llama-free host executable.
# It does NOT link llama and does NOT compile any backend impl; it only includes
# kev_backend_factory.h / kev_backend.h (llama-free C ABI) and loads the backend
# plugin dll via load_plugin_dll() (KEV_BACKEND_USE_DLL). The backend (cpu today,
# gpu later) is the ONLY module that links llama — "single-llama rule", see
# docs/portable_backend_deployment.md. No clang/HIP ever touches this target.
add_executable(main_server
    src/main_server.cpp
    src/kev_api.cpp
    src/kev_model.cpp
    src/kev_batch.h
    src/kev_batch.cpp
    src/kev_config.cpp
    src/kev_prefix.cpp
    src/kev_encode.cpp
    src/kev_backend_factory.cpp
    src/kev_chat_template.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/vendor/cpp-httplib/httplib.cpp
)
# No target_link_libraries(main_server llama): llama is not linked here.
target_link_libraries(main_server PRIVATE kev-jinja ${CMAKE_DL_LIBS})
target_include_directories(main_server PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama-jinja)
target_compile_definitions(main_server PRIVATE KEV_BACKEND_USE_DLL)
target_include_directories(main_server PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/vendor)
target_compile_features(main_server PRIVATE cxx_std_17)
# cpp-httplib (vendored; 本版为 h + httplib.cpp 拆分, 需编译链接 httplib.cpp)
target_include_directories(main_server PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/vendor/cpp-httplib)
# 产物命名: main_server 作为项目对外交付的 HTTP 服务端, 编译产物输出为 kevcpp.exe
# (target 名保持 main_server 不变, 仅改 OUTPUT_NAME, 不破坏 build.ps1 / .vcxproj 引用)
set_target_properties(main_server PROPERTIES
    OUTPUT_NAME "kevcpp")

if (MSVC)
    target_compile_options(kev PRIVATE /utf-8)
    target_compile_options(main_server PRIVATE /utf-8)
endif()

# ---- cold_profile: 受控性能计时探针, 隔离 cold 请求的 图构建/调度固定开销 vs 前向带宽。
# 独立 bench, 只用 llama C API, 不经过 KevModel。
add_executable(cold_profile
    src/cold_profile.cpp
)
target_link_libraries(cold_profile PRIVATE llama)
target_include_directories(cold_profile PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/vendor)
target_compile_features(cold_profile PRIVATE cxx_std_17)
if (MSVC)
    target_compile_options(cold_profile PRIVATE /utf-8)
endif()

# ---- token_position_probe: 诊断工具。直接链接 vendored llama。
# 目的: 对 kevcpp 默认模板('...\nAnswer:')下的 prompt, 看模型从 Answer: 位置开始
# 实际(top-k)倾向输出什么,以及贪心滚动的头几 token, 判断"读 Lp-1 首 token logit"
# 这条线是否成立、首 token 常错是不是因为前面有解释/铺垫 token。零训练, 只诊断。
add_executable(token_position_probe
    src/token_position_probe.cpp
)
target_link_libraries(token_position_probe PRIVATE llama)
target_include_directories(token_position_probe PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/vendor)
target_compile_features(token_position_probe PRIVATE cxx_std_17)
if (MSVC)
    target_compile_options(token_position_probe PRIVATE /utf-8)
endif()

# ---- Pluggable backend (Path B): backend plugin dlls ----
# The production / portable path: each backend is a SHARED library that is the
# ONLY module linking llama ("single-llama rule"). main_server (llama-free host)
# loads the matching dll via load_plugin_dll() (KEV_BACKEND_USE_DLL). Each backend
# dll exports kev_backend_get_meta/ops/create/destroy (KEV_BACKEND_BUILD = dllexport).

# CPU backend dll: pure MSVC cl/link, statically links the ONE llama copy, never
# touches HIP. This is the MVP module that makes `--backend cpu` avoid amdhip /
# .hip_fat / clang entirely on user machines.
add_library(kev-backend-cpu SHARED
    src/kev_backend_cpu.cpp
)
target_link_libraries(kev-backend-cpu PRIVATE llama)
target_compile_definitions(kev-backend-cpu PRIVATE KEV_BACKEND_BUILD KEV_BACKEND_BUILD_SHARED)
target_include_directories(kev-backend-cpu PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/vendor)
target_compile_features(kev-backend-cpu PRIVATE cxx_std_17)
if (MSVC)
    target_compile_options(kev-backend-cpu PRIVATE /utf-8)
endif()
# ---- B1: single-ctx multi-sequence parallel-decode verification probe ----
# Links the CPU backend + wrapper in-process (NO KEV_BACKEND_USE_DLL, so
# load_cpu_inprocess() resolves kev_backend_get_* from kev_backend_cpu.cpp in the
# SAME binary — the safe single-llama state). Proves N independent-KV sequences
# decoded in one llama_decode(mlti-seq) are bit-identical to N serial decode_seq.
add_executable(b1_multi_seq_probe
    src/b1_multi_seq_probe.cpp
    src/kev_backend_factory.cpp
    src/kev_chat_template.cpp
    src/kev_backend_cpu.cpp
    src/kev_encode.cpp
)
target_link_libraries(b1_multi_seq_probe PRIVATE llama kev-jinja)
target_include_directories(b1_multi_seq_probe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama-jinja)
target_compile_features(b1_multi_seq_probe PRIVATE cxx_std_17)

# Standalone metadata extension smoke test. Like main_server, this host does
# not link llama and loads the CPU plugin dynamically.
add_executable(kev_chat_data_probe
    src/kev_chat_data_probe.cpp
    src/kev_backend_factory.cpp
    src/kev_chat_template.cpp
)
target_link_libraries(kev_chat_data_probe PRIVATE kev-jinja)
target_include_directories(kev_chat_data_probe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama-jinja)
target_compile_definitions(kev_chat_data_probe PRIVATE KEV_BACKEND_USE_DLL)
target_compile_features(kev_chat_data_probe PRIVATE cxx_std_17)
if (MSVC)
    target_compile_options(kev_chat_data_probe PRIVATE /utf-8)
endif()

add_executable(kev_encode_probe src/kev_encode_probe.cpp src/kev_encode.cpp)
target_compile_features(kev_encode_probe PRIVATE cxx_std_17)
if (MSVC)
    target_compile_options(kev_encode_probe PRIVATE /utf-8)
endif()

# Offline llama-free selected LM-head parity probe; loads the Vulkan plugin.
add_executable(kev_selected_head_probe
    src/kev_selected_head_probe.cpp
    src/kev_backend_factory.cpp
    src/kev_chat_template.cpp
    src/kev_encode.cpp
)
target_link_libraries(kev_selected_head_probe PRIVATE kev-jinja ${CMAKE_DL_LIBS})
target_include_directories(kev_selected_head_probe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama-jinja)
target_compile_definitions(kev_selected_head_probe PRIVATE KEV_BACKEND_USE_DLL)
target_compile_features(kev_selected_head_probe PRIVATE cxx_std_17)
if (MSVC)
    target_compile_options(kev_selected_head_probe PRIVATE /utf-8)
endif()

# Offline four-path prefix diagnostic; loads the requested plugin at runtime.
add_executable(kev_prefix_diagnostic
    src/kev_prefix_diagnostic.cpp
    src/kev_backend_factory.cpp
    src/kev_chat_template.cpp
    src/kev_encode.cpp
)
target_link_libraries(kev_prefix_diagnostic PRIVATE kev-jinja ${CMAKE_DL_LIBS})
target_include_directories(kev_prefix_diagnostic PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama-jinja
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/vendor)
target_compile_definitions(kev_prefix_diagnostic PRIVATE KEV_BACKEND_USE_DLL)
target_compile_features(kev_prefix_diagnostic PRIVATE cxx_std_17)
if (MSVC)
    target_compile_options(kev_prefix_diagnostic PRIVATE /utf-8)
endif()

# CPU-only graph tensor diagnostic, separate from all production targets.
add_executable(kev_tensor_diagnostic src/kev_tensor_diagnostic.cpp src/kev_chat_template.cpp)
target_link_libraries(kev_tensor_diagnostic PRIVATE llama kev-jinja)
target_include_directories(kev_tensor_diagnostic PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama-jinja
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/vendor)
target_compile_features(kev_tensor_diagnostic PRIVATE cxx_std_17)
if (MSVC)
    target_compile_options(kev_tensor_diagnostic PRIVATE /utf-8)
endif()

# Offline backend prefix-reuse comparison; loads the Vulkan plugin at runtime.
add_executable(kev_binary_prefix_probe
    src/kev_binary_prefix_probe.cpp
    src/kev_backend_factory.cpp
    src/kev_chat_template.cpp
    src/kev_encode.cpp
)
target_link_libraries(kev_binary_prefix_probe PRIVATE kev-jinja ${CMAKE_DL_LIBS})
target_include_directories(kev_binary_prefix_probe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama-jinja)
target_compile_definitions(kev_binary_prefix_probe PRIVATE KEV_BACKEND_USE_DLL)
target_compile_features(kev_binary_prefix_probe PRIVATE cxx_std_17)
if (MSVC)
    target_compile_options(kev_binary_prefix_probe PRIVATE /utf-8)
endif()
# In-process static build (no KEV_BACKEND_USE_DLL): kev_backend_cpu.cpp's exported
# factory symbols must be __declspec(dllexport) (not dllimport) so they are real
# definitions in this binary, resolving wrap_loaded() in the factory.
target_compile_definitions(b1_multi_seq_probe PRIVATE KEV_BACKEND_BUILD)
if (MSVC)
    target_compile_options(b1_multi_seq_probe PRIVATE /utf-8)
endif()

set_target_properties(kev-backend-cpu PROPERTIES OUTPUT_NAME "kev-backend-cpu")

# GPU (HIP) backend dll: ONLY compiled when KEV_BUILD_BACKEND_GPU=ON (needs the
# ROCm hipcc/clang + NMake toolchain). This is the sole module containing HIP /
# amdhip / .hip_fat. Post-MVP; not built/tested in the default CPU MSVC session.
if (KEV_BUILD_BACKEND_GPU)
    add_library(kev-backend-gpu SHARED
        src/kev_backend_gpu.cpp
    )
    target_link_libraries(kev-backend-gpu PRIVATE llama ggml-hip)
    target_compile_definitions(kev-backend-gpu PRIVATE KEV_BACKEND_BUILD KEV_BACKEND_BUILD_SHARED)
    target_include_directories(kev-backend-gpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/vendor)
    target_compile_features(kev-backend-gpu PRIVATE cxx_std_17)
    if (MSVC)
        target_compile_options(kev-backend-gpu PRIVATE /utf-8)
    endif()
    set_target_properties(kev-backend-gpu PROPERTIES OUTPUT_NAME "kev-backend-gpu")
endif()

# Vulkan backend dll: statically links the SAME llama copy built WITH GGML_VULKAN.
# ONLY compiled when KEV_BUILD_BACKEND_VULKAN=ON (a dedicated GGML_VULKAN build dir).
# This is the sole module containing the Vulkan backend (ggml-vulkan). Pure MSVC
# cl/link — ggml-vulkan builds fine under MSVC. Shader-gen uses the host compiler
# (cl) so no clang/hipcc is involved anywhere here. Default build dir stays clean
# (option OFF).
if (KEV_BUILD_BACKEND_VULKAN)
    add_library(kev-backend-vulkan SHARED
        src/kev_backend_vulkan.cpp
    )
    target_link_libraries(kev-backend-vulkan PRIVATE llama ggml-vulkan)
    target_compile_definitions(kev-backend-vulkan PRIVATE KEV_BACKEND_BUILD KEV_BACKEND_BUILD_SHARED)
    target_include_directories(kev-backend-vulkan PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/vendor)
    target_compile_features(kev-backend-vulkan PRIVATE cxx_std_17)
    if (MSVC)
        target_compile_options(kev-backend-vulkan PRIVATE /utf-8)
    endif()
    set_target_properties(kev-backend-vulkan PROPERTIES OUTPUT_NAME "kev-backend-vulkan")
endif()

# CUDA backend dll: statically links the SAME llama copy built WITH GGML_CUDA.
# ONLY compiled when KEV_BUILD_BACKEND_CUDA=ON (a dedicated GGML_CUDA build dir on
# an NVIDIA host with the CUDA toolkit). This is the sole module containing the
# CUDA backend (ggml-cuda, compiled by nvcc + MSVC host). Default build dir stays
# clean (option OFF).
if (KEV_BUILD_BACKEND_CUDA)
    find_package(CUDAToolkit REQUIRED)
    add_library(kev-backend-cuda SHARED
        src/kev_backend_cuda.cpp
    )
    target_link_libraries(kev-backend-cuda PRIVATE llama ggml-cuda CUDA::cudart)
    target_compile_definitions(kev-backend-cuda PRIVATE KEV_BACKEND_BUILD KEV_BACKEND_BUILD_SHARED)
    target_include_directories(kev-backend-cuda PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/vendor)
    target_compile_features(kev-backend-cuda PRIVATE cxx_std_17)
    if (MSVC)
        target_compile_options(kev-backend-cuda PRIVATE /utf-8)
    endif()
    set_target_properties(kev-backend-cuda PROPERTIES OUTPUT_NAME "kev-backend-cuda")
endif()
