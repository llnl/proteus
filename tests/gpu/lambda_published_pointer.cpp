// clang-format off
// RUN: PROTEUS_DISABLE=1 %build/lambda_published_pointer.%ext | %FILECHECK %s --check-prefix=RESULT
// RUN: rm -rf "%t.$$.proteus"
// RUN: PROTEUS_CACHE_DIR="%t.$$.proteus" PROTEUS_TRACE_OUTPUT="specialization" %build/lambda_published_pointer.%ext | %FILECHECK %s --check-prefixes=RESULT,SPEC
// RUN: rm -rf "%t.$$.proteus"
// clang-format on

// Pointer publication is outside the frontend contract. If byte copies bypass
// that diagnostic, the IR pass must still retain a possible global clobber.
// Publication happens in an earlier kernel, so the invocation's local graph
// has no edge connecting the writer to the closure.
#include "gpu_common.h"
#include <cstdio>
#include <new>
#include <proteus/JitInterface.h>
__device__ void *Destination;
__device__ const void *Source;
__device__ size_t CopySize;
template <class F> __global__ void publish(F *Body, const F *Replacement) {
  void *Alias = Body;
  const void *SourceAlias = Replacement;
  __builtin_memcpy(&Destination, &Alias, sizeof(Alias));
  __builtin_memcpy(&Source, &SourceAlias, sizeof(SourceAlias));
  CopySize = sizeof(F);
}
__device__ __attribute__((noinline)) void overwrite(const char *Message) {
  if (Message[0])
    __builtin_memcpy(Destination, Source, CopySize);
}
template <class F>
__global__ __attribute__((annotate("jit"))) void invoke(F &Body, int *Result) {
  overwrite("replace");
  *Result = Body();
}
static auto makeBody(int Value) {
  return proteus::register_lambda(
      [X = proteus::jit_variable(Value)] __host__ __device__ { return X; });
}
int main() {
  auto A = makeBody(1501), B = makeBody(1509);
  using F = decltype(A);
  F *Body, *Replacement;
  int *Result;
  gpuErrCheck(gpuMallocManaged(&Body, sizeof(F)));
  gpuErrCheck(gpuMallocManaged(&Replacement, sizeof(F)));
  gpuErrCheck(gpuMallocManaged(&Result, sizeof(int)));
  new (Body) F(A);
  new (Replacement) F(B);
  publish<<<1, 1>>>(Body, Replacement);
  gpuErrCheck(gpuDeviceSynchronize());
  invoke<<<1, 1>>>(*Body, Result);
  gpuErrCheck(gpuDeviceSynchronize());
  printf("published pointer %d\n", *Result);
  gpuErrCheck(gpuFree(Result));
  gpuErrCheck(gpuFree(Replacement));
  gpuErrCheck(gpuFree(Body));
}

// clang-format off
// SPEC-NOT: [LambdaSpec] Replacing slot 0 with i32 1501
// RESULT: published pointer 1509
// SPEC-NOT: [LambdaSpec] Replacing slot 0 with i32 1501
// clang-format on
