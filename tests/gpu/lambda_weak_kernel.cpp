// clang-format off
// RUN: rm -rf "%t.$$.proteus"
// RUN: PROTEUS_CACHE_DIR="%t.$$.proteus" PROTEUS_TRACE_OUTPUT="specialization" %build/lambda_weak_kernel.%ext | %FILECHECK %s
// RUN: rm -rf "%t.$$.proteus"
// clang-format on

// The two translation units assign different callsite indices to the same
// weak kernel. Its capture records must come from the same unit as its bitcode.

#include "lambda_weak_kernel.h"

int main() {
  int Seven = 7;
  launchWeak([=, S = proteus::jit_variable(Seven)]() __attribute__((
                 annotate("jit"))) { printf("other S = %d\n", S); });
  launchWeak(makeSharedLambda(1));
  runTu2();
  return 0;
}

// CHECK: [LambdaSpec] Replacing slot 0 with i32 7
// CHECK: other S = 7
// CHECK: [LambdaSpec] Replacing slot 0 with i32 1
// CHECK: shared V = 1
// CHECK: [LambdaSpec] Replacing slot 0 with i32 2
// CHECK: shared V = 2
