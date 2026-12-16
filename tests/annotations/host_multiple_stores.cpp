// clang-format off
// RUN: ( %host_cxx -O0 -c %s -o %t.o; test $? -eq 1 ) 2>&1 | %FILECHECK %s
// RUN: ( %host_cxx -O2 -c %s -o %t.o; test $? -eq 1 ) 2>&1 | %FILECHECK %s
// clang-format on

#include <proteus/JitInterface.h>

void hostFn(int N, int M) {
  // Keep the stack slot visible to the pass at -O2.
  volatile int Slot = N;
  Slot = M;
  proteus::jit_arg(Slot);
}

// clang-format off
// CHECK: error: proteus::jit_arg in hostFn(int, int): {{.*}}a stack slot that is stored more than once
// clang-format on
