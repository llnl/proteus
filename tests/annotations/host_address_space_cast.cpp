// clang-format off
// RUN: %host_cxx -O0 -c %s -o %t.o
// RUN: %host_cxx -O2 -c %s -o %t.o
// clang-format on

#include <proteus/JitInterface.h>

using GlobalInt = int __attribute__((address_space(1)));

void hostFn(GlobalInt *P) { proteus::jit_arg((int *)P); }
