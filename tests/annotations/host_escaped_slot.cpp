// clang-format off
// RUN: ( %host_cxx -O0 -c %s -o %t.o; test $? -eq 1 ) 2>&1 | %FILECHECK %s
// RUN: ( %host_cxx -O2 -c %s -o %t.o; test $? -eq 1 ) 2>&1 | %FILECHECK %s
// clang-format on

#include <proteus/JitInterface.h>

__attribute__((noinline)) void reassign(double *&Q, double *Z) { Q = Z; }

void hostFn(double *Y, double *Z, long N) {
  double *Q = Y;
  reassign(Q, Z);
  proteus::jit_arg(Q);
  for (long I = 0; I < N; ++I)
    Q[I] = N;
}

// clang-format off
// CHECK: error: proteus::jit_arg in hostFn(double*, double*, long): cannot trace the value to an argument of the enclosing function: the address of the stack slot holding the value escapes
// clang-format on
