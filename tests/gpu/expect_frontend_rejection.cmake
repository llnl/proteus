if(TEST_BACKEND STREQUAL "HIP")
    set(BackendFlags -DPROTEUS_ENABLE_HIP -D__HIP_ROCclr__=1
        --offload-arch=${TEST_ARCH} -x hip)
elseif(TEST_BACKEND STREQUAL "CUDA")
    set(BackendFlags -DPROTEUS_ENABLE_CUDA
        --cuda-gpu-arch=sm_${TEST_ARCH}
        --cuda-path=${TEST_CUDA_TOOLKIT} -x cuda)
else()
    message(FATAL_ERROR "Unsupported GPU backend: ${TEST_BACKEND}")
endif()

execute_process(
    COMMAND "${TEST_COMPILER}" ${BackendFlags}
        -I${TEST_INCLUDE_DIR} -std=c++17 -fsyntax-only
        -fplugin=${TEST_PLUGIN} "${TEST_SOURCE}"
    RESULT_VARIABLE CompileResult
    OUTPUT_VARIABLE CompileOutput
    ERROR_VARIABLE CompileErrors)

if(CompileResult STREQUAL "0" OR
   NOT CompileErrors MATCHES
       "error: a registered lambda cannot be constructed in storage whose automatic lifetime cannot be established")
    message(FATAL_ERROR
        "Expected strict frontend rejection of ${TEST_SOURCE}; compiler result: ${CompileResult}\n${CompileOutput}${CompileErrors}")
endif()
