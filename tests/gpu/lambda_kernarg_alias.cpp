// clang-format off
// RUN: PROTEUS_DISABLE=1 %build/lambda_kernarg_alias.%ext | %FILECHECK %s --check-prefix=RESULT
// RUN: rm -rf "%t.$$.proteus"
// RUN: PROTEUS_CACHE_DIR="%t.$$.proteus" PROTEUS_TRACE_OUTPUT="specialization" %build/lambda_kernarg_alias.%ext | %FILECHECK %s --check-prefixes=RESULT,SPEC
// RUN: rm -rf "%t.$$.proteus"
// clang-format on

// The kernel reads its first pointer argument from the target's explicit
// argument area and passes its integer bits to a device helper. That read has
// no SSA edge from the ordinary pointer formal.
#include "gpu_common.h"
#include <cstdint>
#include <cstdio>
#include <new>
#include <proteus/JitInterface.h>

template <class F>
__device__ __attribute__((noinline)) void overwrite(std::uintptr_t Address) {
  static_assert(sizeof(F) == sizeof(int));
  void *Destination = reinterpret_cast<void *>(Address);
  int Replacement = 2209;
  __builtin_memcpy(Destination, &Replacement, sizeof(F));
}

template <class F>
__global__ __attribute__((annotate("jit"))) void invoke(F &Body, int *Result) {
  auto *Args = __builtin_amdgcn_kernarg_segment_ptr();
  using ArgWord = unsigned long long __attribute__((address_space(4)));
  auto *Words = __builtin_bit_cast(const ArgWord *, Args);
  overwrite<F>(Words[0]);
  *Result = Body();
}

static auto makeBody(int Value) {
  return proteus::register_lambda(
      [X = proteus::jit_variable(Value)] __host__ __device__ { return X; });
}

int main() {
  auto Initial = makeBody(2201);
  using F = decltype(Initial);
  F *Body;
  int *Result;
  gpuErrCheck(gpuMallocManaged(&Body, sizeof(F)));
  gpuErrCheck(gpuMallocManaged(&Result, sizeof(int)));
  new (Body) F(Initial);
  invoke<<<1, 1>>>(*Body, Result);
  gpuErrCheck(gpuDeviceSynchronize());
  printf("kernel argument alias overwrite %d\n", *Result);
  gpuErrCheck(gpuFree(Result));
  gpuErrCheck(gpuFree(Body));
}

// SPEC-NOT: [LambdaSpec] Replacing slot 0 with i32 2201
// RESULT: kernel argument alias overwrite 2209
