# Find LLVM and Clang packages using the specified LLVM installation directory.
# The llvm/lib* suffixes are to support ROCm/LLVM installations.
find_package(LLVM REQUIRED CONFIG NO_DEFAULT_PATH
  HINTS "${LLVM_INSTALL_DIR}"
)
message(STATUS "Found LLVM package in: ${LLVM_DIR}")
message(STATUS "LLVM Version: ${LLVM_VERSION}")

# Upstream LLVM 22.1.0 moved PassPlugin.h from llvm/Passes to llvm/Plugins, while
# ROCm-packaged LLVM 22 keeps the old path. Probe only the selected LLVM's include
# directories: an unrelated system LLVM in /usr/include must not decide the path.
set(PROTEUS_LLVM_PASSPLUGIN_DEFINITIONS)
foreach(dir IN LISTS LLVM_INCLUDE_DIRS)
  if(EXISTS "${dir}/llvm/Plugins/PassPlugin.h")
    set(PROTEUS_LLVM_PASSPLUGIN_DEFINITIONS PROTEUS_LLVM_HAS_PLUGINS_PASSPLUGIN)
  endif()
endforeach()

find_package(Clang REQUIRED CONFIG NO_DEFAULT_PATH
  HINTS "${LLVM_INSTALL_PREFIX}"
)
message(STATUS "Found Clang package in: ${Clang_DIR}")
message(STATUS "Clang Version: ${Clang_VERSION}")

if(PROTEUS_ENABLE_HIP)
  find_package(LLD REQUIRED CONFIG NO_DEFAULT_PATH
  HINTS "${LLVM_INSTALL_PREFIX}"
  )
  message(STATUS "Found LLD package in: ${LLD_DIR}")
  message(STATUS "LLD Version: ${LLD_VERSION}")
endif()

if(PROTEUS_ENABLE_MLIR)
  find_package(MLIR REQUIRED CONFIG NO_DEFAULT_PATH
    HINTS "${LLVM_INSTALL_DIR}"
  )
  message(STATUS "Found MLIR package in: ${MLIR_DIR}")
  message(STATUS "MLIR Version: ${MLIR_VERSION}")
endif()
