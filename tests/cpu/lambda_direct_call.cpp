// clang-format off
// RUN: rm -rf "%t.$$.proteus"
// RUN: PROTEUS_CACHE_DIR="%t.$$.proteus" PROTEUS_TRACE_OUTPUT="specialization" %build/lambda_direct_call | %FILECHECK %s
// RUN: rm -rf "%t.$$.proteus"
// clang-format on

// Correct results alone cannot distinguish specialization from a normal call.

#include <cstdio>

#include <proteus/JitInterface.h>

static auto makeLambda(int N, double A) {
  return [=, N = proteus::jit_variable(N), A = proteus::jit_variable(A)]()
             __attribute__((annotate("jit"))) { return A * N; };
}

int main() {
  auto First = makeLambda(3, 2.0);
  auto Registered = proteus::register_lambda(First);
  std::printf("wrapper %g\n", Registered());

  std::printf("direct first %g\n", First());
  auto Second = makeLambda(5, 0.5);
  std::printf("direct second %g\n", Second());

  std::printf("wrapper again %g\n", Registered());
  return 0;
}

// CHECK-DAG: [LambdaSpec] Replacing slot 0 with i32 3
// CHECK-DAG: [LambdaSpec] Replacing slot 1 with double 2.000000e+00
// CHECK: wrapper 6
// CHECK-NOT: [LambdaSpec]
// CHECK: direct first 6
// CHECK-DAG: [LambdaSpec] Replacing slot 0 with i32 5
// CHECK-DAG: [LambdaSpec] Replacing slot 1 with double 5.000000e-01
// CHECK: direct second 2.5
// CHECK-NOT: [LambdaSpec]
// CHECK: wrapper again 6
