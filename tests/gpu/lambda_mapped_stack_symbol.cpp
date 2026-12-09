// clang-format off
// RUN: PROTEUS_DISABLE=1 %build/lambda_mapped_stack_symbol.%ext | %FILECHECK %s --check-prefix=RESULT
// RUN: rm -rf "%t.$$.proteus"
// RUN: PROTEUS_CACHE_DIR="%t.$$.proteus" PROTEUS_TRACE_OUTPUT="specialization" %build/lambda_mapped_stack_symbol.%ext | %FILECHECK %s --check-prefixes=RESULT,SPEC
// RUN: rm -rf "%t.$$.proteus"
// clang-format on

// The closure is an automatic C++ object. Registering its stack page makes it
// device-accessible without placement construction, so the strict frontend
// contract accepts it. The host then publishes its device pointer through a
// constant symbol. A helper writes through that symbol before invocation.
#include "gpu_common.h"
#include <cstdio>
#include <proteus/JitInterface.h>

#if PROTEUS_ENABLE_HIP
#define copyToSymbol(Symbol, Source, Size)                                     \
  hipMemcpyToSymbol(HIP_SYMBOL(Symbol), Source, Size)
#define registerHost(Ptr, Size)                                                \
  hipHostRegister(Ptr, Size, hipHostRegisterMapped)
#define getDevicePointer(Out, Ptr) hipHostGetDevicePointer(Out, Ptr, 0)
#define unregisterHost(Ptr) hipHostUnregister(Ptr)
#else
#define copyToSymbol(Symbol, Source, Size)                                     \
  cudaMemcpyToSymbol(Symbol, Source, Size)
#define registerHost(Ptr, Size)                                                \
  cudaHostRegister(Ptr, Size, cudaHostRegisterMapped)
#define getDevicePointer(Out, Ptr) cudaHostGetDevicePointer(Out, Ptr, 0)
#define unregisterHost(Ptr) cudaHostUnregister(Ptr)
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
  struct alignas(4096) Storage {
    F Body;
    char Padding[4096 - sizeof(F)];
  } Local{Initial, {}};
  static_assert(sizeof(Storage) == 4096);
  F *Body = nullptr;
  void *DeviceAddress = nullptr;
  void *ResultStorage = nullptr;
  gpuErrCheck(registerHost(&Local, sizeof(Local)));
  gpuErrCheck(getDevicePointer(&DeviceAddress, &Local));
  Body = static_cast<F *>(DeviceAddress);
  gpuErrCheck(gpuMalloc(&ResultStorage, sizeof(int)));
  int *Result = static_cast<int *>(ResultStorage);
  gpuErrCheck(copyToSymbol(Destination, &Body, sizeof(Body)));
  invoke<<<1, 1>>>(*Body, Result);
  gpuErrCheck(gpuDeviceSynchronize());
  int HostResult = 0;
  gpuErrCheck(gpuMemcpy(&HostResult, Result, sizeof(HostResult),
                        gpuMemcpyDeviceToHost));
  printf("mapped stack symbol overwrite %d\n", HostResult);
  gpuErrCheck(gpuFree(Result));
  gpuErrCheck(unregisterHost(&Local));
}

// SPEC-NOT: [LambdaSpec] Replacing slot 0 with i32 1701
// RESULT: mapped stack symbol overwrite 1709
