cmake_minimum_required(VERSION 3.21)

set(KEV_VARIANT_OUTPUT_DIR "" CACHE PATH "Optional shared directory for variant deployment")
if (KEV_VARIANT_OUTPUT_DIR)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${KEV_VARIANT_OUTPUT_DIR}")
    # On Linux shared libraries follow CMAKE_LIBRARY_OUTPUT_DIRECTORY, not RUNTIME.
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${KEV_VARIANT_OUTPUT_DIR}")
else()
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()

set(KEV_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../..")
set(KEV_CPU_VARIANT "" CACHE STRING "x64, avx2, or avx512")
if (NOT KEV_CPU_VARIANT MATCHES "^(x64|avx2|avx512)$")
    message(FATAL_ERROR "Set KEV_CPU_VARIANT to x64, avx2, or avx512")
endif()

# Check both before and after project(): compiler detection itself uses flags.
function(check_cpu_flags)
    get_cmake_property(_variables VARIABLES)
    foreach(_var IN LISTS _variables)
        if (_var MATCHES "^CMAKE_(C|CXX)_FLAGS($|_)")
            string(TOLOWER "${${_var}}" _flags)
            if (_flags MATCHES "(^|[^a-z0-9_])[-/](arch:|favor:|qarch|xarch|march|mcpu|mtune|mavx|msse|mfma|mf16c|mbmi|mamx|mno-|clang:)|@|[-/]d[ \t]*_*(__avx|__sse|__fma|__f16c|__bmi|__amx|ggml_(avx|sse|fma|f16c|bmi|amx))")
                message(FATAL_ERROR "Unsafe architecture option in ${_var}: ${${_var}}")
            endif()
        endif()
    endforeach()
endfunction()
foreach(_env CFLAGS CXXFLAGS)
    if (DEFINED ENV{${_env}})
        set(CMAKE_C_FLAGS_ENV_CHECK "$ENV{${_env}}")
        check_cpu_flags()
    endif()
endforeach()
check_cpu_flags()
foreach(_var CL _CL_)
    if (DEFINED ENV{${_var}} AND NOT "$ENV{${_var}}" STREQUAL "")
        message(FATAL_ERROR "${_var} must be empty for CPU variant builds")
    endif()
endforeach()
project(kev_cpu_variant LANGUAGES C CXX)
if (WIN32)
    if (NOT CMAKE_CXX_COMPILER_ID STREQUAL "MSVC" OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8
        OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64)$")
        message(FATAL_ERROR "CPU variant builds on Windows require x64 MSVC")
    endif()
elseif (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    if (NOT CMAKE_SIZEOF_VOID_P EQUAL 8
        OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64)$"
        OR NOT CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang)$")
        message(FATAL_ERROR "CPU variant builds on Linux require x86_64 GCC or Clang")
    endif()
else()
    message(FATAL_ERROR "CPU variant builds currently support Windows x64 MSVC and Linux x86_64 GCC/Clang")
endif()
check_cpu_flags()
foreach(_var CMAKE_C_COMPILER_LAUNCHER CMAKE_CXX_COMPILER_LAUNCHER CMAKE_VS_GLOBALS
             GGML_CPU_ARM_ARCH GGML_CPU_POWERPC_CPUTYPE)
    if (DEFINED ${_var} AND NOT "${${_var}}" STREQUAL "")
        message(FATAL_ERROR "${_var} is not supported by CPU variant builds")
    endif()
endforeach()
foreach(_backend BLAS CANN CUDA ET HIP METAL MUSA RPC VIRTGPU VIRTGPU_BACKEND
                 SYCL VULKAN WEBGPU ZDNN OPENCL HEXAGON ZENDNN OPENVINO
                 CPU_ALL_VARIANTS CPU_HBM CPU_KLEIDIAI)
    if (GGML_${_backend})
        message(FATAL_ERROR "GGML_${_backend} is incompatible with CPU variant builds")
    endif()
endforeach()
foreach(_feature AMX_TILE AMX_INT8 AMX_BF16 AVX_VNNI AVX512_VBMI AVX512_VNNI AVX512_BF16)
    if (GGML_${_feature})
        message(FATAL_ERROR "GGML_${_feature} is not detected by the CPU dispatcher")
    endif()
endforeach()

add_custom_target(kev-cpu-build-environment-check
    COMMAND "${CMAKE_COMMAND}" -P "${CMAKE_CURRENT_LIST_DIR}/check_environment.cmake"
    VERBATIM)

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
# Candidates are shared libraries that statically link llama/ggml; the static
# archives must be position independent on Linux (-fPIC).
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_CPU_REPACK OFF CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE OFF CACHE BOOL "" FORCE)
set(GGML_CPU ON CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
foreach(feature SSE42 AVX AVX2 BMI2 FMA F16C AVX_VNNI AVX512 AVX512_VBMI AVX512_VNNI AVX512_BF16 AMX_TILE AMX_INT8 AMX_BF16)
    set(GGML_${feature} OFF CACHE BOOL "" FORCE)
endforeach()
if (KEV_CPU_VARIANT STREQUAL "avx2")
    set(GGML_AVX2 ON CACHE BOOL "" FORCE)
    if (NOT MSVC)
        # GCC/Clang -mavx2 does not imply FMA/F16C/BMI2 (MSVC /arch:AVX2 does);
        # the dispatcher contract requires them, so enable them explicitly.
        set(GGML_FMA ON CACHE BOOL "" FORCE)
        set(GGML_F16C ON CACHE BOOL "" FORCE)
        set(GGML_BMI2 ON CACHE BOOL "" FORCE)
    endif()
elseif (KEV_CPU_VARIANT STREQUAL "avx512")
    set(GGML_AVX512 ON CACHE BOOL "" FORCE)
    if (NOT MSVC)
        set(GGML_FMA ON CACHE BOOL "" FORCE)
        set(GGML_F16C ON CACHE BOOL "" FORCE)
        set(GGML_BMI2 ON CACHE BOOL "" FORCE)
    endif()
endif()
add_subdirectory("${KEV_SOURCE_DIR}/third_party/llama.cpp" "${CMAKE_BINARY_DIR}/llama")
# The vendored Q8 AVX-VNNI fast path has its own runtime gate, independent of
# the GGML feature options above. Keep it out of the experimental variants.
target_compile_definitions(ggml-cpu PRIVATE KEV_DISABLE_Q8_AVX_VNNI)
# The vendored llama project resets its own output directory only in its scope.
add_library(kev-cpu-candidate SHARED "${KEV_SOURCE_DIR}/src/kev_backend_cpu.cpp"
    "${KEV_SOURCE_DIR}/tests/test_cpu_kat.cpp")
target_compile_definitions(kev-cpu-candidate PRIVATE KEV_BACKEND_BUILD KEV_BACKEND_BUILD_SHARED KEV_CPU_KAT_EXPORT)
target_compile_features(kev-cpu-candidate PRIVATE cxx_std_17)
if (MSVC)
    target_compile_options(kev-cpu-candidate PRIVATE /utf-8)
endif()
target_link_libraries(kev-cpu-candidate PRIVATE llama)
set_target_properties(kev-cpu-candidate PROPERTIES OUTPUT_NAME "kev-backend-cpu-${KEV_CPU_VARIANT}")

if (KEV_CPU_VARIANT STREQUAL "x64")
    if (WIN32)
        # Keep the shared dispatcher untouched; substitute its feature check in a
        # build-tree copy so this experiment can enforce the MSVC ISA contract.
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${KEV_SOURCE_DIR}/src/kev_cpu_dispatch.cpp")
        file(READ "${KEV_SOURCE_DIR}/src/kev_cpu_dispatch.cpp" _dispatch)
        string(FIND "${_dispatch}" "int cpu_level() {" _begin)
        string(FIND "${_dispatch}" "bool probe(" _end)
        if (_begin LESS 0 OR _end LESS _begin)
            message(FATAL_ERROR "Unsupported dispatcher source: cpu_level not found")
        endif()
        string(SUBSTRING "${_dispatch}" 0 ${_begin} _before)
        string(SUBSTRING "${_dispatch}" ${_end} -1 _after)
        file(WRITE "${CMAKE_BINARY_DIR}/kev_cpu_dispatch_variant.cpp"
            "#include \"${CMAKE_CURRENT_LIST_DIR}/cpu_features.h\"\n${_before}#include \"${CMAKE_CURRENT_LIST_DIR}/cpu_level.inc\"\n\n${_after}")
        add_library(kev-cpu-dispatch SHARED "${CMAKE_BINARY_DIR}/kev_cpu_dispatch_variant.cpp")
    else()
        # POSIX dispatcher source is already cross-platform; build it directly.
        add_library(kev-cpu-dispatch SHARED "${KEV_SOURCE_DIR}/src/kev_cpu_dispatch.cpp")
    endif()
    target_include_directories(kev-cpu-dispatch PRIVATE "${KEV_SOURCE_DIR}/src")
    target_compile_definitions(kev-cpu-dispatch PRIVATE KEV_BACKEND_BUILD)
    target_compile_features(kev-cpu-dispatch PRIVATE cxx_std_17)
    if (MSVC)
        target_compile_options(kev-cpu-dispatch PRIVATE /utf-8)
    endif()
    set_target_properties(kev-cpu-dispatch PROPERTIES OUTPUT_NAME "kev-backend-cpu")
    add_executable(kev-cpu-variant-probe "${KEV_SOURCE_DIR}/src/kev_cpu_variant_probe.cpp")
    target_compile_features(kev-cpu-variant-probe PRIVATE cxx_std_17)
    if (MSVC)
        target_compile_options(kev-cpu-variant-probe PRIVATE /utf-8)
    endif()
    if (WIN32)
        add_executable(test_cpu_dispatch "${KEV_SOURCE_DIR}/tests/test_cpu_dispatch.cpp")
        target_compile_features(test_cpu_dispatch PRIVATE cxx_std_17)
        target_compile_options(test_cpu_dispatch PRIVATE /utf-8)
        add_executable(test_cpu_features "${CMAKE_CURRENT_LIST_DIR}/test_cpu_features.cpp")
        target_compile_features(test_cpu_features PRIVATE cxx_std_17)
        add_library(test-cpu-bad SHARED "${KEV_SOURCE_DIR}/tests/test_cpu_variant_bad.cpp")
        add_library(test-cpu-bad-abi SHARED "${KEV_SOURCE_DIR}/tests/test_cpu_variant_bad_abi.cpp")
        target_compile_definitions(test-cpu-bad-abi PRIVATE KEV_BACKEND_BUILD)
        target_compile_options(test-cpu-bad-abi PRIVATE /utf-8)
        enable_testing()
        add_test(NAME cpu_features COMMAND test_cpu_features)
        add_test(NAME cpu_variant_configuration COMMAND ${CMAKE_COMMAND}
            "-DSOURCE_DIR=${CMAKE_CURRENT_LIST_DIR}"
            "-DTEST_DIR=${CMAKE_BINARY_DIR}/configuration-test"
            "-DGENERATOR=${CMAKE_GENERATOR}"
            "-DPLATFORM=${CMAKE_GENERATOR_PLATFORM}"
            "-DTOOLSET=${CMAKE_GENERATOR_TOOLSET}"
            -P "${CMAKE_CURRENT_LIST_DIR}/test_configuration.cmake")
        add_test(NAME cpu_dispatch_isolation COMMAND ${CMAKE_COMMAND}
            "-DTEST_DIR=${CMAKE_BINARY_DIR}/dispatch-test"
            "-DDISPATCH=$<TARGET_FILE:kev-cpu-dispatch>"
            "-DCANDIDATE=$<TARGET_FILE:kev-cpu-candidate>"
            "-DHELPER=$<TARGET_FILE:kev-cpu-variant-probe>"
            "-DBAD=$<TARGET_FILE:test-cpu-bad>"
            "-DBAD_ABI=$<TARGET_FILE:test-cpu-bad-abi>"
            "-DTEST_EXE=$<TARGET_FILE:test_cpu_dispatch>"
            -P "${KEV_SOURCE_DIR}/tests/test_cpu_dispatch.cmake")
    endif()
endif()

# This runs at build time as well as configure time, before compiling any
# project object, so CL/_CL_ cannot silently change between the two steps.
foreach(_target ggml-base ggml-cpu ggml llama vendor-hash kev-cpu-candidate
                kev-cpu-dispatch kev-cpu-variant-probe test_cpu_dispatch test_cpu_features test-cpu-bad test-cpu-bad-abi)
    if (TARGET ${_target})
        add_dependencies(${_target} kev-cpu-build-environment-check)
    endif()
endforeach()
