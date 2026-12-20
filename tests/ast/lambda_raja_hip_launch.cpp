// clang-format off
// RUN: %clang -std=c++17 -fsyntax-only -Xclang -verify -Xclang -verify-ignore-unexpected=note -I%proteus_include -fplugin=%plugin %s
// clang-format on

#include <cstddef>

#include <proteus/JitInterface.h>

// expected-no-diagnostics

auto makeLoopBody(int Value) {
  return proteus::register_lambda(
      [X = proteus::jit_variable(Value)] { return X; });
}

using RegisteredLambda = decltype(makeLoopBody(0));

struct LaunchBody {
  RegisteredLambda LoopBody;
};

namespace RAJA::hip {
void launch(const void *Func, unsigned Grid, unsigned Block, void **Args,
            std::size_t SharedMemory, void *Resource, bool Async);
}

void launchRegisteredBody(LaunchBody &Body, const void *Func) {
  // This is the RAJA HIP launcher boundary: Args contains the address of a
  // registered loop body, but the launcher only forwards it to the kernel.
  void *Args[] = {(void *)&Body};
  RAJA::hip::launch(Func, 1, 64, Args, 0, nullptr, false);
}
