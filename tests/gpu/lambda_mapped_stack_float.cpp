// clang-format off
// RUN: PROTEUS_DISABLE=1 %build/lambda_mapped_stack_float.%ext | %FILECHECK %s --check-prefix=RESULT
// RUN: rm -rf "%t.$$.proteus"
// RUN: PROTEUS_CACHE_DIR="%t.$$.proteus" PROTEUS_TRACE_OUTPUT="specialization" %build/lambda_mapped_stack_float.%ext | %FILECHECK %s --check-prefixes=RESULT,SPEC
// RUN: rm -rf "%t.$$.proteus"
// clang-format on

// The closure is an automatic C++ object mapped for device access. Its device
// address travels in a separate floating-point kernel argument, then a helper
// recovers the pointer and overwrites the closure before invocation. The
// strict frontend accepts this form: no registered lambda is heap allocated.
#include "gpu_common.h"
#include <cstdint>
#include <cstdio>
#include <proteus/JitInterface.h>

#if PROTEUS_ENABLE_HIP
#define registerHost(Ptr, Size)                                                \
  hipHostRegister(Ptr, Size, hipHostRegisterMapped)
#define getDevicePointer(Out, Ptr) hipHostGetDevicePointer(Out, Ptr, 0)
#define unregisterHost(Ptr) hipHostUnregister(Ptr)
#else
#define registerHost(Ptr, Size)                                                \
  cudaHostRegister(Ptr, Size, cudaHostRegisterMapped)
#define getDevicePointer(Out, Ptr) cudaHostGetDevicePointer(Out, Ptr, 0)
#define unregisterHost(Ptr) cudaHostUnregister(Ptr)
#endif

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
  struct alignas(4096) Storage {
    F Body;
    char Padding[4096 - sizeof(F)];
  } Local{Initial, {}};
  F *Body = nullptr;
  void *DeviceAddress = nullptr;
  void *ResultStorage = nullptr;
  gpuErrCheck(registerHost(&Local, sizeof(Local)));
  gpuErrCheck(getDevicePointer(&DeviceAddress, &Local));
  Body = static_cast<F *>(DeviceAddress);
  gpuErrCheck(gpuMalloc(&ResultStorage, sizeof(int)));
  int *Result = static_cast<int *>(ResultStorage);
  auto Bits =
      __builtin_bit_cast(double, reinterpret_cast<std::uintptr_t>(Body));
  invoke<<<1, 1>>>(*Body, Bits, Result);
  gpuErrCheck(gpuDeviceSynchronize());
  int HostResult = 0;
  gpuErrCheck(gpuMemcpy(&HostResult, Result, sizeof(HostResult),
                        gpuMemcpyDeviceToHost));
  printf("mapped stack float overwrite %d\n", HostResult);
  gpuErrCheck(gpuFree(Result));
  gpuErrCheck(unregisterHost(&Local));
}

// SPEC-NOT: [LambdaSpec] Replacing slot 0 with i32 1801
// RESULT: mapped stack float overwrite 1809
