set(PROTEUS_DIAG_GPU_CXX "")
set(PROTEUS_DIAG_FEATURES "")
if(PROTEUS_ENABLE_HIP)
    list(GET CMAKE_HIP_ARCHITECTURES 0 proteus_diag_arch)
    set(PROTEUS_DIAG_GPU_CXX "${CMAKE_HIP_COMPILER} -x hip --offload-arch=${proteus_diag_arch} -DPROTEUS_ENABLE_HIP -D__HIP_ROCclr__=1")
    set(PROTEUS_DIAG_FEATURES "'gpu'")
elseif(PROTEUS_ENABLE_CUDA)
    list(GET CMAKE_CUDA_ARCHITECTURES 0 proteus_diag_arch)
    set(PROTEUS_DIAG_GPU_CXX "${CMAKE_CUDA_COMPILER} -x cuda --cuda-gpu-arch=sm_${proteus_diag_arch} -DPROTEUS_ENABLE_CUDA")
    if(CUDAToolkit_ROOT)
        string(APPEND PROTEUS_DIAG_GPU_CXX " --cuda-path=${CUDAToolkit_ROOT}")
    endif()
    set(PROTEUS_DIAG_FEATURES "'gpu'")
endif()

file(GENERATE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/lit.cfg.py CONTENT "
import lit.formats
import os

config.name = 'Proteus annotation diagnostics tests'
config.test_format = lit.formats.ShTest(True)
config.environment = os.environ.copy()
config.suffixes = ['.cpp']
config.test_source_root = '${CMAKE_CURRENT_SOURCE_DIR}'
config.test_exec_root = '${CMAKE_CURRENT_BINARY_DIR}'
config.available_features.update([${PROTEUS_DIAG_FEATURES}])
common = ' -std=c++17 -fpass-plugin=$<TARGET_FILE:ProteusPass> -I${PROJECT_SOURCE_DIR}/include'
config.substitutions.append(('%host_cxx', '${CMAKE_CXX_COMPILER}' + common))
config.substitutions.append(('%gpu_cxx', '${PROTEUS_DIAG_GPU_CXX}' + common))
config.substitutions.append(('%FILECHECK', '${FILECHECK}'))
")

add_test(NAME annotation_diagnostics
  COMMAND ${LIT} -vv .)
set_tests_properties(annotation_diagnostics PROPERTIES LABELS "pass")
