// clang-format off
// RUN: %clang -std=c++17 -fsyntax-only -Xclang -verify -Xclang -verify-ignore-unexpected=note -I%proteus_include -fplugin=%plugin %s
// clang-format on

#include <proteus/JitInterface.h>

static auto makeBody(int Value) {
  return proteus::register_lambda(
      [X = proteus::jit_variable(Value)] { return X; });
}
using Registered = decltype(makeBody(0));

// These declarations model the CUDA and HIP runtime entry points without
// requiring either SDK for the frontend contract test.
int DeviceSymbol;
int cudaMemcpyToSymbol(const void *, const void *, unsigned long);
int hipMemcpyToSymbol(const void *, const void *, unsigned long);
enum CopyKind { cudaMemcpyHostToHost, cudaMemcpyHostToDevice };
enum HipCopyKind { hipMemcpyHostToHost, hipMemcpyHostToDevice };
int cudaMemcpy(void *, const void *, unsigned long, CopyKind);
void cudaMemcpy(const void *);
int hipMemcpy(void *, const void *, unsigned long, HipCopyKind);
int cudaHostGetDevicePointer(void **, void *, unsigned);
int hipHostGetDevicePointer(void **, void *, unsigned);
int hipHostRegister(void *, unsigned long, unsigned);
const char *hipGetErrorString(int);
const char *cudaGetErrorString(int);
int hipLaunchKernel(const void *, unsigned, unsigned, void **, unsigned long,
                    void *);
int cudaLaunchKernel(const void *, unsigned, unsigned, void **, unsigned long,
                     void *);
void reportError(const char *);
void *GlobalOpaqueSlot;

void publishByRuntimeCopy(Registered *Body) {
  Registered *Alias = Body;
  // expected-error@+1 {{cannot be stored in global-lifetime storage}}
  cudaMemcpyToSymbol(&DeviceSymbol, &Alias, sizeof(Alias));
  // expected-error@+1 {{cannot be stored in global-lifetime storage}}
  hipMemcpyToSymbol(&DeviceSymbol, &Alias, sizeof(Alias));
  // expected-error@+1 {{cannot be stored in global-lifetime storage}}
  cudaMemcpy(&GlobalOpaqueSlot, &Alias, sizeof(Alias), cudaMemcpyHostToHost);
  // expected-error@+1 {{cannot be stored in global-lifetime storage}}
  hipMemcpy(&GlobalOpaqueSlot, &Alias, sizeof(Alias), hipMemcpyHostToHost);
  void *LocalSlot = nullptr;
  // expected-error@+1 {{cannot be stored in global-lifetime storage}}
  cudaMemcpy(&LocalSlot, &Alias, sizeof(Alias), cudaMemcpyHostToDevice);
  // expected-error@+1 {{cannot be stored in global-lifetime storage}}
  hipMemcpy(&LocalSlot, &Alias, sizeof(Alias), hipMemcpyHostToDevice);
  cudaMemcpy(&LocalSlot, &Alias, sizeof(Alias), cudaMemcpyHostToHost);
  // expected-error@+1 {{cannot be stored in global-lifetime storage}}
  __builtin_memcpy(&GlobalOpaqueSlot, &Alias, sizeof(Alias));
  __builtin_memcpy(&LocalSlot, &Alias, sizeof(Alias));
}

void publishThroughHelper(const void *Source) {
  cudaMemcpyToSymbol(&DeviceSymbol, Source, sizeof(void *));
}

void helperCallCarriesPointer(Registered *Body) {
  // expected-error@+1 {{cannot be stored in global-lifetime storage}}
  publishThroughHelper(&Body);
}

void byteCopyCarriesPointer(Registered *Body) {
  unsigned char Bytes[sizeof(Body)];
  __builtin_memcpy(Bytes, &Body, sizeof(Body));
  // expected-error@+1 {{cannot be stored in global-lifetime storage}}
  cudaMemcpyToSymbol(&DeviceSymbol, Bytes, sizeof(Bytes));
}

void harmlessHelper(const void *Source) { (void)Source; }
void harmlessUse(Registered *Body) { harmlessHelper(&Body); }

void copyThroughHelper(void *Destination, const void *Source) {
  __builtin_memcpy(Destination, Source, sizeof(void *));
}
void helperDestinationContext(Registered *Body) {
  // expected-error@+1 {{cannot be stored in global-lifetime storage}}
  copyThroughHelper(&GlobalOpaqueSlot, &Body);
  void *LocalSlot = nullptr;
  copyThroughHelper(&LocalSlot, &Body);
}

void independentHelperCalls(Registered *Body, int *Unrelated) {
  void *LocalSlot = nullptr;
  copyThroughHelper(&LocalSlot, &Body);
  copyThroughHelper(&GlobalOpaqueSlot, &Unrelated);
}

void opaqueHelper(const void *Source);
void opaqueHelperMayPublish(Registered *Body) {
  // expected-error@+1 {{memory effects cannot be checked}}
  opaqueHelper(&Body);
}

__attribute__((pure)) int readOnlyOpaque(const void *Source);
void readOnlyOpaqueIsSafe(Registered *Body) { (void)readOnlyOpaque(Body); }

namespace user_api {
void cudaMemcpy(const void *Source);
}
void runtimeNameIsNotAProof(Registered *Body) {
  // expected-error@+1 {{memory effects cannot be checked}}
  user_api::cudaMemcpy(&Body);
}
void runtimeOverloadIsNotAProof(Registered *Body) {
  // expected-error@+1 {{memory effects cannot be checked}}
  cudaMemcpy(&Body);
}

void mappedPointerPublication(Registered *Body) {
  // expected-error@+1 {{cannot be stored in global-lifetime storage}}
  cudaHostGetDevicePointer(&GlobalOpaqueSlot, Body, 0);
}

void mappedPointerRelay(Registered *Body) {
  void *DeviceAddress = nullptr;
  hipHostGetDevicePointer(&DeviceAddress, Body, 0);
  // expected-error@+1 {{cannot be stored in global-lifetime storage}}
  hipMemcpyToSymbol(&DeviceSymbol, &DeviceAddress, sizeof(DeviceAddress));
}

using AddressBits = __UINTPTR_TYPE__;
AddressBits encodeAddress(Registered *Body) {
  return reinterpret_cast<AddressBits>(Body);
}
void publishBits(AddressBits);
void encodedReturnPublication(Registered *Body) {
  AddressBits Bits = encodeAddress(Body);
  // expected-error@+1 {{memory effects cannot be checked}}
  publishBits(Bits);
}

AddressBits unrelatedResult(Registered *Body) {
  return Body == nullptr ? 0 : 42;
}
void unrelatedScalarResultIsSafe(Registered *Body) {
  publishBits(unrelatedResult(Body));
}

void runtimeStatusIsNotAddressData(Registered *Body) {
  int Status = hipHostRegister(Body, sizeof(*Body), 0);
  if (Status)
    (void)hipGetErrorString(Status);
}

void launchStatusIsNotAddressData(Registered *Body, const void *Kernel) {
  void *Args[] = {Body};
  int HipStatus = hipLaunchKernel(Kernel, 1, 1, Args, 0, nullptr);
  if (HipStatus)
    reportError(hipGetErrorString(HipStatus));
  int CudaStatus = cudaLaunchKernel(Kernel, 1, 1, Args, 0, nullptr);
  if (CudaStatus)
    reportError(cudaGetErrorString(CudaStatus));
}

void reportValue(int);
void scalarOperatorArgumentIsNotPointerData(Registered *Body) {
  auto Caller = proteus::register_lambda([Body](int Index) {
    reportValue(Index);
    return (*Body)();
  });
  Caller(5);
}

struct ReturnRelay {
  Registered *Body;
  AddressBits encode() const { return reinterpret_cast<AddressBits>(Body); }
  AddressBits unrelated() const { return 42; }
};
void methodReturnPublication(Registered *Body) {
  ReturnRelay Relay{Body};
  // expected-error@+1 {{memory effects cannot be checked}}
  publishBits(Relay.encode());
  publishBits(Relay.unrelated());
}

// Const-callability does not make the object itself immutable. An explicit
// argument can alias the receiver and legally replace ordinary captures.
auto makeSelfWriter(int Value) {
  return proteus::register_lambda([Value](auto *Dst, const auto *Src) {
    __builtin_memcpy(Dst, Src, sizeof(*Dst));
    return Value;
  });
}
int selfWriterIsLegal() {
  auto Body = makeSelfWriter(11);
  auto Source = makeSelfWriter(37);
  return Body(&Body, &Source);
}
