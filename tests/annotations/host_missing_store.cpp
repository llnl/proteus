// clang-format off
// RUN: ( %host_cxx -O0 -c %s -o %t.o; test $? -eq 1 ) 2>&1 | %FILECHECK %s
// RUN: ( %host_cxx -O2 -c %s -o %t.o; test $? -eq 1 ) 2>&1 | %FILECHECK %s
// clang-format on

#include <proteus/JitInterface.h>

void hostFn() {
  // Keep the stack slot visible to the pass at -O2.
  volatile int N;
  proteus::jit_arg(N);
}

// clang-format off
// CHECK: error: proteus::jit_arg in hostFn(): {{.*}}a stack slot that is never stored
// clang-format on
