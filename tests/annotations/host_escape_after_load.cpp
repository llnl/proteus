// clang-format off
// RUN: %host_cxx -O0 -c %s -o %t.o
// RUN: %host_cxx -O2 -c %s -o %t.o
// clang-format on

#include <proteus/JitInterface.h>

extern void reassign(int &N);

void hostFn(int N) {
  proteus::jit_arg(N);
  reassign(N);
}
