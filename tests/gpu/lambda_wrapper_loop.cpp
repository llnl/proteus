// clang-format off
// RUN: rm -rf "%t.$$.proteus"
// RUN: PROTEUS_CACHE_DIR="%t.$$.proteus" PROTEUS_TRACE_OUTPUT="specialization" %build/lambda_wrapper_loop.%ext | %FILECHECK %s
// RUN: rm -rf "%t.$$.proteus"
// clang-format on

#include <cstdio>

#include "gpu_common.h"
#include <proteus/JitInterface.h>

template <typename F>
__global__ __attribute__((annotate("jit"))) static void
kernelWrapperLoop(F Body, int Iterations, int *Result) {
  int Sum = 0;
  for (int I = 0; I < Iterations; ++I)
    Sum += Body(I);
  *Result = Sum;
}

static auto makeBody(int Base) {
  return proteus::register_lambda(
      [Value = proteus::jit_variable(Base)] __host__ __device__(int I) {
        int Scratch[4];
        int Slot = I & 3;
        Scratch[Slot] = Value + I;
        return Scratch[Slot];
      });
}

static auto makeWritingBody(int Base, int *Values) {
  // A const operator can write through a capture. If the call-effect proof
  // cannot establish disjointness from the closure, keep the runtime path.
  return proteus::register_lambda(
      [Value = proteus::jit_variable(Base), Values] __host__ __device__(int I) {
        int Current = Value + I;
        Values[I] = Current;
        return Current;
      });
}

int main() {
  constexpr int Iterations = 3;
  int *Result = nullptr;
  int *Values = nullptr;
  gpuErrCheck(gpuMallocManaged(&Result, sizeof(*Result)));
  gpuErrCheck(gpuMallocManaged(&Values, Iterations * sizeof(*Values)));

  auto Body = makeBody(41);
  kernelWrapperLoop<<<1, 1>>>(Body, Iterations, Result);
  gpuErrCheck(gpuDeviceSynchronize());
  std::printf("wrapper loop result %d\n", *Result);

  auto WritingBody = makeWritingBody(51, Values);
  kernelWrapperLoop<<<1, 1>>>(WritingBody, Iterations, Result);
  gpuErrCheck(gpuDeviceSynchronize());
  std::printf("wrapper loop write result %d values %d %d %d\n", *Result,
              Values[0], Values[1], Values[2]);

  gpuErrCheck(gpuFree(Result));
  gpuErrCheck(gpuFree(Values));
  return 0;
}

// clang-format off
// CHECK: [LambdaSpec] Replacing slot 0 with i32 41
// CHECK: wrapper loop result 126
// CHECK: [KernelConfig] ID:{{.*}}kernelWrapperLoop
// CHECK-NOT: [LambdaSpec] Replacing slot
// CHECK: wrapper loop write result 156 values 51 52 53
// clang-format on
