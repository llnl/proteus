#include <cstdint>

#if PROTEUS_ENABLE_CUDA
#include <cuda_runtime.h>
#define gpuError_t cudaError_t
#define gpuStream_t cudaStream_t
#define gpuSuccess cudaSuccess
#define gpuGetErrorString cudaGetErrorString
#define gpuDeviceSynchronize cudaDeviceSynchronize
#define gpuMallocManaged cudaMallocManaged
#define gpuFree cudaFree
#define gpuLaunchKernel cudaLaunchKernel
#define gpuMemcpyFromSymbol cudaMemcpyFromSymbol
#define gpuMemcpyDeviceToHost cudaMemcpyDeviceToHost
#define gpuStreamCreate cudaStreamCreate
#define gpuStreamSynchronize cudaStreamSynchronize
#define gpuStreamDestroy cudaStreamDestroy
#define gpuMalloc cudaMalloc
#define gpuMemcpy cudaMemcpy
#define gpuMemcpyHostToDevice cudaMemcpyHostToDevice
#define gpuGetSymbolAddress cudaGetSymbolAddress
#define gpuMemcpyToSymbol(Symbol, Source, Size)                                \
  cudaMemcpyToSymbol(Symbol, Source, Size)
#define gpuHostRegister cudaHostRegister
#define gpuHostRegisterMapped cudaHostRegisterMapped
#define gpuHostGetDevicePointer cudaHostGetDevicePointer
#define gpuHostUnregister cudaHostUnregister
#elif PROTEUS_ENABLE_HIP
#include <hip/hip_runtime.h>
#define gpuError_t hipError_t
#define gpuStream_t hipStream_t
#define gpuSuccess hipSuccess
#define gpuGetErrorString hipGetErrorString
#define gpuDeviceSynchronize hipDeviceSynchronize
#define gpuMallocManaged hipMallocManaged
#define gpuFree hipFree
#define gpuLaunchKernel hipLaunchKernel
#define gpuMemcpyFromSymbol hipMemcpyFromSymbol
#define gpuMemcpyDeviceToHost hipMemcpyDeviceToHost
#define gpuStreamCreate hipStreamCreate
#define gpuStreamSynchronize hipStreamSynchronize
#define gpuStreamDestroy hipStreamDestroy
#define gpuMalloc hipMalloc
#define gpuMemcpy hipMemcpy
#define gpuMemcpyHostToDevice hipMemcpyHostToDevice
#define gpuGetSymbolAddress hipGetSymbolAddress
#define gpuMemcpyToSymbol(Symbol, Source, Size)                                \
  hipMemcpyToSymbol(HIP_SYMBOL(Symbol), Source, Size)
#define gpuHostRegister hipHostRegister
#define gpuHostRegisterMapped hipHostRegisterMapped
#define gpuHostGetDevicePointer hipHostGetDevicePointer
#define gpuHostUnregister hipHostUnregister
#else
#error "Must provide PROTEUS_ENABLE_HIP or PROTEUS_ENABLE_CUDA"
#endif

// This HIP-specific intrinsic helps us create more difficult edge cases
// for the LLVM IR based lambda analysis
template <class F>
__device__ std::uintptr_t
gpuFirstKernelArgumentAddress([[maybe_unused]] F &Body) {
#if PROTEUS_ENABLE_HIP && defined(__HIP_DEVICE_COMPILE__)
  // HIP exposes the raw kernel argument area, so this value has no SSA edge
  // from the typed formal parameter.
  auto *Args = __builtin_amdgcn_kernarg_segment_ptr();
  using ArgWord = unsigned long long __attribute__((address_space(4)));
  auto *Words = __builtin_bit_cast(const ArgWord *, Args);
  return Words[0];
#else
  // CUDA has no corresponding source-level argument-area builtin. The HIP
  // host compilation also needs an ordinary definition of this template.
  return reinterpret_cast<std::uintptr_t>(&Body);
#endif
}

#define gpuErrCheck(CALL)                                                      \
  {                                                                            \
    gpuError_t err = CALL;                                                     \
    if (err != gpuSuccess) {                                                   \
      printf("ERROR @ %s:%d ->  %s\n", __FILE__, __LINE__,                     \
             gpuGetErrorString(err));                                          \
      abort();                                                                 \
    }                                                                          \
  }
