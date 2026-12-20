#!/bin/bash

set -euo pipefail

BACKEND="${1:?usage: ci-build-and-run.sh cuda|hip}"
case "${BACKEND}" in
  cuda|hip) ;;
  *) echo "Unsupported backend: ${BACKEND}" >&2; exit 2 ;;
esac

: "${CI_PROJECT_DIR:?CI_PROJECT_DIR must point to the Proteus CI checkout}"
: "${LLVM_INSTALL_DIR:?LLVM_INSTALL_DIR must point to the CI LLVM installation}"

LOG_FILE="${PWD}/mfem-raja-build.log"
PROTEUS_INSTALL_DIR="${PWD}/install-proteus"
RAJA_INSTALL_DIR="${PWD}/install-raja"
MFEM_INSTALL_DIR="${PWD}/install-mfem"

run_logged() {
  "$@" 2>&1 | tee -a "${LOG_FILE}"
}

if [ "${BACKEND}" = "cuda" ]; then
  CUDA_VERSION="${PROTEUS_CI_CUDA_VERSION:-12.2.2}"
  CUDA_ARCH=90
  CLANG_VERSION="${PROTEUS_CI_LLVM_VERSION:-20.1.8}"
  RAJA_BUILD_SUFFIX="lc_toss4-nvcc${CUDA_VERSION}-${CUDA_ARCH}-clang${CLANG_VERSION}"
  RAJA_INSTALL_DIR="${PWD}/raja/install_${RAJA_BUILD_SUFFIX}"
  PROTEUS_BACKEND_OPTIONS=(
    -DPROTEUS_ENABLE_CUDA=ON
    -DCMAKE_CUDA_COMPILER="${LLVM_INSTALL_DIR}/bin/clang++"
    -DCMAKE_CUDA_ARCHITECTURES=90
    -DCMAKE_CUDA_FLAGS=-std=c++17
  )
  MFEM_BACKEND_OPTIONS=(
    -DMFEM_USE_CUDA=ON
    -DCMAKE_CUDA_COMPILER="${LLVM_INSTALL_DIR}/bin/clang++"
    -DCMAKE_CUDA_ARCHITECTURES=90
    -DCMAKE_CUDA_FLAGS=-std=c++17
  )
else
  case "${CI_MACHINE:?CI_MACHINE must identify the HIP cluster}" in
    tioga) HIP_ARCH=gfx90a ;;
    tuolumne) HIP_ARCH=gfx942 ;;
    *) echo "Unsupported HIP cluster: ${CI_MACHINE}" >&2; exit 2 ;;
  esac
  RAJA_BUILD_SUFFIX="lc_toss4-amdclang-proteus-${PROTEUS_CI_ROCM_VERSION}-${HIP_ARCH}"
  RAJA_INSTALL_DIR="${PWD}/raja/install_${RAJA_BUILD_SUFFIX}"

  PROTEUS_BACKEND_OPTIONS=(
    -DPROTEUS_ENABLE_HIP=ON
  )
  MFEM_BACKEND_OPTIONS=(
    -DMFEM_USE_HIP=ON
    -DCMAKE_HIP_COMPILER="${LLVM_INSTALL_DIR}/bin/clang++"
    "-DCMAKE_HIP_ARCHITECTURES=${HIP_ARCH}"
  )
fi

echo "Building MFEM/RAJA integration with Proteus ${CI_COMMIT_SHA:-working tree} (${BACKEND})"
echo "Log: ${LOG_FILE}"

# Build the exact Proteus source revision checked out by the CI job.
run_logged cmake -S "${CI_PROJECT_DIR}" -B build-proteus \
  -DLLVM_INSTALL_DIR="${LLVM_INSTALL_DIR}" \
  -DCMAKE_C_COMPILER="${LLVM_INSTALL_DIR}/bin/clang" \
  -DCMAKE_CXX_COMPILER="${LLVM_INSTALL_DIR}/bin/clang++" \
  -DCMAKE_INSTALL_PREFIX="${PROTEUS_INSTALL_DIR}" \
  "${PROTEUS_BACKEND_OPTIONS[@]}" \
  -DPROTEUS_INSTALL_IMPL_HEADERS=ON \
  -DENABLE_TESTS=OFF \
  -DBUILD_SHARED=OFF
run_logged cmake --build build-proteus --target install --parallel "${CI_BUILD_JOBS:-8}"
PROTEUS_CONFIG_FILE="$(find "${PROTEUS_INSTALL_DIR}" -type f -iname 'proteusconfig.cmake' -print -quit)"
if [ -z "${PROTEUS_CONFIG_FILE}" ]; then
  echo "Could not find the installed Proteus CMake package under ${PROTEUS_INSTALL_DIR}" >&2
  exit 1
fi
PROTEUS_CONFIG_DIR="$(dirname "${PROTEUS_CONFIG_FILE}")"

# RAJA discovers the CI Proteus installation and enables Proteus as its JIT
# backend. The accelerator backend matches the cluster running this job.
run_logged git clone --depth 1 --recurse-submodules \
  https://github.com/LLNL/RAJA.git raja
if [ "${BACKEND}" = "cuda" ]; then
  (
    cd raja
    run_logged bash scripts/lc-builds/toss4_nvcc_clang.sh \
      "${CUDA_VERSION}" "${CUDA_ARCH}" "${CLANG_VERSION}" \
      -DRAJA_ENABLE_JIT=ON \
      -DPROTEUS_INSTALL_DIR="${PROTEUS_INSTALL_DIR}" \
      -Dproteus_DIR="${PROTEUS_CONFIG_DIR}" \
      -DENABLE_TESTS=OFF \
      -DENABLE_EXAMPLES=OFF \
      -DENABLE_BENCHMARKS=OFF
  )
else
  (
    cd raja
    run_logged bash scripts/lc-builds/toss4_amdclang_proteus.sh \
      "${PROTEUS_CI_ROCM_VERSION}" "${HIP_ARCH}" \
      -DPROTEUS_INSTALL_DIR="${PROTEUS_INSTALL_DIR}" \
      -Dproteus_DIR="${PROTEUS_CONFIG_DIR}" \
      -DENABLE_TESTS=OFF \
      -DENABLE_EXAMPLES=OFF \
      -DENABLE_BENCHMARKS=OFF
  )
fi
run_logged cmake --build "raja/build_${RAJA_BUILD_SUFFIX}" \
  --target install --parallel "${CI_BUILD_JOBS:-8}"

RAJA_CONFIG_DIR="$(find "${RAJA_INSTALL_DIR}" -type f -iname '*raja*config.cmake' -print -quit)"
if [ -z "${RAJA_CONFIG_DIR}" ]; then
  echo "Could not find the installed RAJA CMake package under ${RAJA_INSTALL_DIR}" >&2
  exit 1
fi
RAJA_CONFIG_DIR="$(dirname "${RAJA_CONFIG_DIR}")"

run_logged git clone --depth 1 --single-branch \
  --branch feature/bowen/mfem-raja-integration \
  https://github.com/mfem/mfem.git mfem

# PROTEUS_DEBUG_OUTPUT is a runtime setting. Keeping it in the environment
# during configure and compilation ensures any JIT work performed by MFEM's
# build is included in the captured log.
export PROTEUS_DEBUG_OUTPUT=1
echo "PROTEUS_DEBUG_OUTPUT=${PROTEUS_DEBUG_OUTPUT}"
run_logged cmake -S mfem -B build-mfem \
  -DCMAKE_C_COMPILER="${LLVM_INSTALL_DIR}/bin/clang" \
  -DCMAKE_CXX_COMPILER="${LLVM_INSTALL_DIR}/bin/clang++" \
  -DCMAKE_CXX_STANDARD=20 \
  -DCMAKE_INSTALL_PREFIX="${MFEM_INSTALL_DIR}" \
  -DMFEM_USE_RAJA=ON \
  -DRAJA_DIR="${RAJA_CONFIG_DIR}" \
  -Dproteus_DIR="${PROTEUS_CONFIG_DIR}" \
  -DCMAKE_PREFIX_PATH="${RAJA_INSTALL_DIR};${PROTEUS_INSTALL_DIR};${LLVM_INSTALL_DIR}" \
  -DMFEM_USE_MPI=OFF \
  -DMFEM_USE_METIS=OFF \
  -DMFEM_USE_HYPRE=OFF \
  -DMFEM_BUILD_EXAMPLES=OFF \
  -DMFEM_BUILD_TESTS=OFF \
  "${MFEM_BACKEND_OPTIONS[@]}"
run_logged cmake --build build-mfem --parallel "${CI_BUILD_JOBS:-8}"

if grep -Fq 'WARNING]' "${LOG_FILE}"; then
  echo "Found WARNING] in ${LOG_FILE}" >&2
  exit 1
fi

echo "MFEM/RAJA integration build passed with no WARNING] entries."
