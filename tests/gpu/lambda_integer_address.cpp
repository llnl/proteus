// clang-format off
// RUN: PROTEUS_DISABLE=1 %build/lambda_integer_address.%ext | %FILECHECK %s --check-prefix=RESULT
// RUN: rm -rf "%t.$$.proteus"
// RUN: PROTEUS_CACHE_DIR="%t.$$.proteus" PROTEUS_TRACE_OUTPUT="specialization" %build/lambda_integer_address.%ext | %FILECHECK %s --check-prefixes=RESULT,SPEC
// RUN: rm -rf "%t.$$.proteus"
// clang-format on

// A kernel can receive the same closure as a reference and an integer address.
// The second argument has no device-side SSA edge to the first. A helper
// reconstructs the pointer and overwrites the whole closure before invocation.
#include "gpu_common.h"
#include <cstdint>
#include <cstdio>
#include <new>
#include <proteus/JitInterface.h>

template <class F>
__device__ __attribute__((noinline)) void
replaceThroughAddress(std::uintptr_t Destination, std::uintptr_t Source) {
  __builtin_memcpy(reinterpret_cast<F *>(Destination),
                   reinterpret_cast<const F *>(Source), sizeof(F));
}

template <int Mode, class F>
__global__ __attribute__((annotate("jit"))) void
invoke(F &Body, std::uintptr_t Alias, std::uintptr_t Source,
       std::uintptr_t Mask, int *Result) {
  if constexpr (Mode == 1)
    Alias ^= Mask;
  if constexpr (Mode == 2) {
    volatile std::uintptr_t Relay = Alias;
    Alias = Relay;
  }
  replaceThroughAddress<F>(Alias, Source);
  *Result = Body();
}

template <class F>
__device__ __attribute__((noinline, optnone)) void
invokeLocal(F *Body, std::uintptr_t Alias, std::uintptr_t Source, int *Result) {
  replaceThroughAddress<F>(Alias, Source);
  *Result = (*Body)();
}

template <class F>
__global__ __attribute__((annotate("jit"))) void
localKernel(F Initial, F Replacement, int *Result) {
  F Body = Initial;
  invokeLocal(&Body, reinterpret_cast<std::uintptr_t>(&Body),
              reinterpret_cast<std::uintptr_t>(&Replacement), Result);
}

template <int Case> static auto makeBody(int Value) {
  return proteus::register_lambda(
      [X = proteus::jit_variable(Value)] __host__ __device__ { return X; });
}

int main() {
  auto Initial = makeBody<0>(1601), Replacement = makeBody<0>(1609);
  using F = decltype(Initial);
  F *Body, *Source;
  int *Result;
  gpuErrCheck(gpuMallocManaged(&Body, sizeof(F)));
  gpuErrCheck(gpuMallocManaged(&Source, sizeof(F)));
  gpuErrCheck(gpuMallocManaged(&Result, sizeof(int)));
  new (Body) F(Initial);
  new (Source) F(Replacement);
  invoke<0><<<1, 1>>>(*Body, reinterpret_cast<std::uintptr_t>(Body),
                      reinterpret_cast<std::uintptr_t>(Source), 0, Result);
  gpuErrCheck(gpuDeviceSynchronize());
  printf("integer alias %d\n", *Result);
  new (Body) F(Initial);
  invoke<1><<<1, 1>>>(*Body, reinterpret_cast<std::uintptr_t>(Body),
                      reinterpret_cast<std::uintptr_t>(Source), 0, Result);
  gpuErrCheck(gpuDeviceSynchronize());
  printf("arithmetic integer alias %d\n", *Result);
  new (Body) F(Initial);
  invoke<2><<<1, 1>>>(*Body, reinterpret_cast<std::uintptr_t>(Body),
                      reinterpret_cast<std::uintptr_t>(Source), 0, Result);
  gpuErrCheck(gpuDeviceSynchronize());
  printf("spilled integer alias %d\n", *Result);
  localKernel<<<1, 1>>>(makeBody<1>(1611), makeBody<1>(1619), Result);
  gpuErrCheck(gpuDeviceSynchronize());
  printf("local integer alias %d\n", *Result);
  gpuErrCheck(gpuFree(Result));
  gpuErrCheck(gpuFree(Source));
  gpuErrCheck(gpuFree(Body));
}

// clang-format off
// SPEC-NOT: [LambdaSpec] Replacing slot 0 with i32 1601
// RESULT: integer alias 1609
// SPEC-NOT: [LambdaSpec] Replacing slot 0 with i32 1601
// RESULT: arithmetic integer alias 1609
// SPEC-NOT: [LambdaSpec] Replacing slot 0 with i32 1601
// RESULT: spilled integer alias 1609
// SPEC-NOT: [LambdaSpec] Replacing slot 0 with i32 1601
// RESULT: local integer alias 1619
// clang-format on
