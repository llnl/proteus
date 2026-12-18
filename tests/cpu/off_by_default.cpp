// clang-format off
// RUN: env -u PROTEUS_DISABLE PROTEUS_TRACE_OUTPUT='specialization;kernel-trace' %build/off_by_default | %FILECHECK %s --check-prefix=DEFAULT
// RUN: PROTEUS_DISABLE=0 PROTEUS_TRACE_OUTPUT='specialization;kernel-trace' %build/off_by_default | %FILECHECK %s --check-prefix=ENABLED
// clang-format on

#include <iostream>

#include <proteus/JitInterface.h>

__attribute__((annotate("jit", 1))) int add_one(int Value) { return Value + 1; }

int main() {
  int Result = add_one(41);
  std::cout << "result " << Result << '\n';
}

// clang-format off
// DEFAULT-NOT: [proteus][JitEngineHost]
// DEFAULT: result 42
// DEFAULT-NOT: [proteus][JitEngineHost]
// ENABLED: [ArgSpec] Replaced Function _Z7add_onei ArgNo 0 with value i32 41
// ENABLED: result 42
// ENABLED: [proteus][JitEngineHost]   add_one(int)  rank=0  specializations=1  launches=1
// clang-format on
