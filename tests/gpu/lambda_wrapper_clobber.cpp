// clang-format off
// RUN: rm -rf "%t.$$.proteus"
// RUN: PROTEUS_CACHE_DIR="%t.$$.proteus" %build/lambda_wrapper_clobber.%ext | %FILECHECK %s
// RUN: rm -rf "%t.$$.proteus"
// clang-format on

#include "gpu_common.h"
#include <cstdio>
#include <proteus/JitInterface.h>

template <class F, class W>
__global__ __attribute__((annotate("jit"))) static void
conditionalOverwrite(F Body, F Source, W Writer, bool Replace, int *Result) {
  if (Replace)
    Writer(&Body, &Source);
  *Result = Body();
}

template <class F, class W>
__global__ __attribute__((annotate("jit"))) static void
loopOverwrite(F Body, F Source, W Writer, int Count, int *Result) {
  int Sum = 0;
  for (int I = 0; I < Count; ++I) {
    Sum += Body();
    Writer(&Body, &Source);
  }
  *Result = Sum;
}

static auto makeBody(int Value) {
  return proteus::register_lambda(
      [Value = proteus::jit_variable(Value)] __host__ __device__ {
        return Value;
      });
}

int main() {
  auto Body = makeBody(11);
  auto Source = makeBody(37);
  // This operator is const, but writes through an explicit argument. Copying
  // a complete wrapper is legal under the production frontend contract.
  auto Writer = proteus::register_lambda(
      [] __host__ __device__(auto *Dst, const auto *Src) {
        __builtin_memcpy(Dst, Src, sizeof(*Dst));
      });
  int *Result = nullptr;
  gpuErrCheck(gpuMallocManaged(&Result, sizeof(*Result)));
  conditionalOverwrite<<<1, 1>>>(Body, Source, Writer, false, Result);
  gpuErrCheck(gpuDeviceSynchronize());
  std::printf("unchanged %d\n", *Result);
  conditionalOverwrite<<<1, 1>>>(Body, Source, Writer, true, Result);
  gpuErrCheck(gpuDeviceSynchronize());
  std::printf("overwritten %d\n", *Result);
  loopOverwrite<<<1, 1>>>(Body, Source, Writer, 3, Result);
  gpuErrCheck(gpuDeviceSynchronize());
  std::printf("loop %d\n", *Result);
  gpuErrCheck(gpuFree(Result));
}

// CHECK: unchanged 11
// CHECK: overwritten 37
// CHECK: loop 85
