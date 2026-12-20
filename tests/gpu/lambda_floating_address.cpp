// clang-format off
// RUN: PROTEUS_DISABLE=1 %build/lambda_floating_address.%ext | %FILECHECK %s --check-prefix=RESULT
// RUN: rm -rf "%t.$$.proteus"
// RUN: PROTEUS_CACHE_DIR="%t.$$.proteus" PROTEUS_TRACE_OUTPUT="specialization" %build/lambda_floating_address.%ext | %FILECHECK %s --check-prefixes=RESULT,SPEC
// RUN: rm -rf "%t.$$.proteus"
// clang-format on

// Preserve a pointer's bits in a floating-point kernel argument, then recover
// them in a device helper that overwrites the registered closure.
#include "gpu_common.h"
#include <cstdint>
#include <cstdio>
#include <new>
#include <proteus/JitInterface.h>

template <class F>
__device__ __attribute__((noinline)) void overwrite(double AddressBits) {
  static_assert(sizeof(F) == sizeof(int));
  std::uintptr_t Address = __builtin_bit_cast(std::uintptr_t, AddressBits);
  int Replacement = 1809;
  __builtin_memcpy(reinterpret_cast<F *>(Address), &Replacement, sizeof(F));
}

template <class F>
__global__ __attribute__((annotate("jit"))) void
invoke(F &Body, double AliasBits, int *Result) {
  overwrite<F>(AliasBits);
  *Result = Body();
}

static auto makeBody(int Value) {
  return proteus::register_lambda(
      [X = proteus::jit_variable(Value)] __host__ __device__ { return X; });
}

int main() {
  auto Initial = makeBody(1801);
  using F = decltype(Initial);
  F *Body;
  int *Result;
  gpuErrCheck(gpuMallocManaged(&Body, sizeof(F)));
  gpuErrCheck(gpuMallocManaged(&Result, sizeof(int)));
  new (Body) F(Initial);
  auto Bits =
      __builtin_bit_cast(double, reinterpret_cast<std::uintptr_t>(Body));
  invoke<<<1, 1>>>(*Body, Bits, Result);
  gpuErrCheck(gpuDeviceSynchronize());
  printf("floating address overwrite %d\n", *Result);
  gpuErrCheck(gpuFree(Result));
  gpuErrCheck(gpuFree(Body));
}

// SPEC-NOT: [LambdaSpec] Replacing slot 0 with i32 1801
// RESULT: floating address overwrite 1809
