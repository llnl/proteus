// clang-format off
// RUN: %clang -std=c++17 -fsyntax-only -Xclang -verify -Xclang -verify-ignore-unexpected=note -I%proteus_include -fplugin=%plugin %s
// clang-format on

#include <cstddef>

#include <proteus/JitInterface.h>

auto makeLoopBody(int Value) {
  return proteus::register_lambda(
      [X = proteus::jit_variable(Value)] { return X; });
}

using RegisteredLambda = decltype(makeLoopBody(0));

// This models the body object built by RAJA before launching a HIP kernel.
struct LaunchBody {
  RegisteredLambda LoopBody;
};

// Match RAJA's launcher boundary: the kernel entry point and an untyped array
// of argument addresses are handed to the HIP runtime.
using Kernel = void (*)(void *);
struct Dim3 {
  unsigned X;
};
int hipLaunchKernel(const void *Func, Dim3 Grid, Dim3 Block, void **Args,
                    std::size_t SharedMemory, void *Stream);
void opaqueLaunch(Kernel Func, unsigned Grid, unsigned Block, void **Args,
                  std::size_t SharedMemory);

void launchRegisteredBody(LaunchBody &Body, Kernel Func) {
  void *Args[] = {(void *)&Body};
  hipLaunchKernel(reinterpret_cast<const void *>(Func), {1}, {64}, Args, 0,
                  nullptr);
}

void publishRegisteredBody(LaunchBody &Body, Kernel Func) {
  void *Args[] = {(void *)&Body};
  // expected-error@+1 {{memory effects cannot be checked}}
  opaqueLaunch(Func, 1, 64, Args, 0);
}

void publishAliasedBody(LaunchBody &Body, Kernel Func) {
  void *Args[] = {static_cast<void *>(&Body)};
  auto *Alias = Args;
  // expected-error@+1 {{memory effects cannot be checked}}
  opaqueLaunch(Func, 1, 64, Alias, 0);
}

void indirectLaunch(LaunchBody &Body, decltype(&opaqueLaunch) Launch,
                    Kernel Func) {
  void *Args[] = {&Body};
  // expected-error@+1 {{memory effects cannot be checked}}
  Launch(Func, 1, 64, Args, 0);
}

struct DerivedBody : LaunchBody {};

void publishDerivedBody(DerivedBody &Body, Kernel Func) {
  void *Args[] = {&Body};
  // expected-error@+1 {{memory effects cannot be checked}}
  opaqueLaunch(Func, 1, 64, Args, 0);
}

void ordinaryArguments(int &Value, Kernel Func) {
  void *Args[] = {&Value};
  opaqueLaunch(Func, 1, 64, Args, 0);
}

// The IR analysis handles memory intrinsics and Proteus registration markers.
void copyRegisteredBody(LaunchBody &Destination, const LaunchBody &Source) {
  __builtin_memcpy(&Destination, &Source, sizeof(LaunchBody));
}

extern "C" int cudaLaunchKernel(const void *Func, Dim3 Grid, Dim3 Block,
                                 void **Args, std::size_t SharedMemory,
                                 void *Stream);

void cudaRegisteredBody(LaunchBody &Body, Kernel Func) {
  void *Args[] = {&Body};
  cudaLaunchKernel(reinterpret_cast<const void *>(Func), {1}, {64}, Args, 0,
                   nullptr);
}

namespace user {
void hipLaunchKernel(void **Args);
}

void unrelatedLaunchName(LaunchBody &Body) {
  void *Args[] = {&Body};
  // expected-error@+1 {{memory effects cannot be checked}}
  user::hipLaunchKernel(Args);
}
