// clang-format off
// RUN: PROTEUS_DISABLE=1 %build/lambda_constant_symbol_pointer.%ext | %FILECHECK %s --check-prefix=RESULT
// RUN: rm -rf "%t.$$.proteus"
// RUN: PROTEUS_CACHE_DIR="%t.$$.proteus" PROTEUS_TRACE_OUTPUT="specialization" %build/lambda_constant_symbol_pointer.%ext | %FILECHECK %s --check-prefixes=RESULT,SPEC
// RUN: rm -rf "%t.$$.proteus"
// clang-format on

// A host can update device constant symbols between launches. The pass must
// not assume that an LLVM constant global cannot hold a closure pointer.
#include "gpu_common.h"
#include <cstdio>
#include <new>
#include <proteus/JitInterface.h>

#if PROTEUS_ENABLE_HIP
#define copyToSymbol(Symbol, Source, Size)                                    \
  hipMemcpyToSymbol(HIP_SYMBOL(Symbol), Source, Size)
#else
#define copyToSymbol(Symbol, Source, Size)                                    \
  cudaMemcpyToSymbol(Symbol, Source, Size)
#endif

__device__ __constant__ void *Destination;
template <class F> __device__ __attribute__((noinline)) void overwrite() {
  static_assert(sizeof(F) == sizeof(int));
  int Replacement = 1709;
  __builtin_memcpy(Destination, &Replacement, sizeof(F));
}

template <class F>
__global__ __attribute__((annotate("jit"))) void invoke(F &Body, int *Result) {
  overwrite<F>();
  *Result = Body();
}

static auto makeBody(int Value) {
  return proteus::register_lambda(
      [X = proteus::jit_variable(Value)] __host__ __device__ { return X; });
}

int main() {
  auto Initial = makeBody(1701);
  using F = decltype(Initial);
  F *Body;
  int *Result;
  gpuErrCheck(gpuMallocManaged(&Body, sizeof(F)));
  gpuErrCheck(gpuMallocManaged(&Result, sizeof(int)));
  new (Body) F(Initial);
  gpuErrCheck(copyToSymbol(Destination, &Body, sizeof(Body)));
  invoke<<<1, 1>>>(*Body, Result);
  gpuErrCheck(gpuDeviceSynchronize());
  printf("constant symbol overwrite %d\n", *Result);
  gpuErrCheck(gpuFree(Result));
  gpuErrCheck(gpuFree(Body));
}

// SPEC-NOT: [LambdaSpec] Replacing slot 0 with i32 1701
// RESULT: constant symbol overwrite 1709
