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
int hipMemcpy(void *, const void *, unsigned long, HipCopyKind);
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
