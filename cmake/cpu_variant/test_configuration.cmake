set(generator_args -G "${GENERATOR}")
if (PLATFORM)
    list(APPEND generator_args -A "${PLATFORM}")
endif()
if (TOOLSET)
    list(APPEND generator_args -T "${TOOLSET}")
endif()

function(rejected name option expected)
    execute_process(COMMAND "${CMAKE_COMMAND}" -S "${SOURCE_DIR}" -B "${TEST_DIR}/${name}"
        ${generator_args} -DKEV_CPU_VARIANT=x64 "${option}"
        RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err TIMEOUT 120)
    if (rc STREQUAL "0" OR NOT "${out}${err}" MATCHES "${expected}")
        message(FATAL_ERROR "${name} was not rejected as expected (${rc}): ${out}${err}")
    endif()
endfunction()

rejected(global-arch "-DCMAKE_C_FLAGS=/arch:AVX2" "Unsafe architecture option")
rejected(config-arch "-DCMAKE_CXX_FLAGS_RELEASE=-arch:AVX512" "Unsafe architecture option")
rejected(custom-config "-DCMAKE_C_FLAGS_PROFILE=/ARCH:AVX2" "Unsafe architecture option")
rejected(external-arch "-DCMAKE_CXX_FLAGS_RELWITHDEBINFO=-march=native" "Unsafe architecture option")
rejected(response "-DCMAKE_C_FLAGS=@flags.rsp" "Unsafe architecture option")
rejected(macro "-DCMAKE_CXX_FLAGS=/D__AVX2__" "Unsafe architecture option")
rejected(cuda "-DGGML_CUDA=ON" "GGML_CUDA is incompatible")
rejected(vulkan "-DGGML_VULKAN=ON" "GGML_VULKAN is incompatible")
rejected(hip "-DGGML_HIP=ON" "GGML_HIP is incompatible")
rejected(sycl "-DGGML_SYCL=ON" "GGML_SYCL is incompatible")
rejected(blas "-DGGML_BLAS=ON" "GGML_BLAS is incompatible")
rejected(virtgpu "-DGGML_VIRTGPU=ON" "GGML_VIRTGPU is incompatible")
rejected(variants "-DGGML_CPU_ALL_VARIANTS=ON" "GGML_CPU_ALL_VARIANTS is incompatible")
rejected(amx "-DGGML_AMX_TILE=ON" "GGML_AMX_TILE is not detected")
rejected(vnni "-DGGML_AVX_VNNI=ON" "GGML_AVX_VNNI is not detected")
rejected(launcher "-DCMAKE_CXX_COMPILER_LAUNCHER=wrapper" "CMAKE_CXX_COMPILER_LAUNCHER is not supported")
rejected(vs-globals "-DCMAKE_VS_GLOBALS=EnableEnhancedInstructionSet=AdvancedVectorExtensions2" "CMAKE_VS_GLOBALS is not supported")

execute_process(COMMAND "${CMAKE_COMMAND}" -E env "CFLAGS=/arch:AVX2" "${CMAKE_COMMAND}"
    -S "${SOURCE_DIR}" -B "${TEST_DIR}/env-flags" ${generator_args} -DKEV_CPU_VARIANT=x64
    RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err TIMEOUT 120)
if (rc STREQUAL "0" OR NOT "${out}${err}" MATCHES "Unsafe architecture option")
    message(FATAL_ERROR "CFLAGS was not rejected as expected: ${out}${err}")
endif()

execute_process(COMMAND "${CMAKE_COMMAND}" -E env "CL=/arch:AVX2" "${CMAKE_COMMAND}"
    -P "${SOURCE_DIR}/check_environment.cmake" RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
if (rc STREQUAL "0" OR NOT "${out}${err}" MATCHES "CL must be empty")
    message(FATAL_ERROR "Build-time CL check failed: ${out}${err}")
endif()
execute_process(COMMAND "${CMAKE_COMMAND}" -E env "_CL_=/arch:AVX2" "${CMAKE_COMMAND}"
    -P "${SOURCE_DIR}/check_environment.cmake" RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
if (rc STREQUAL "0" OR NOT "${out}${err}" MATCHES "_CL_ must be empty")
    message(FATAL_ERROR "Build-time _CL_ check failed: ${out}${err}")
endif()
