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
