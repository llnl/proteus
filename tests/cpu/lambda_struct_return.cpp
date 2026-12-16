// clang-format off
// RUN: rm -rf "%t.$$.proteus"
// RUN: PROTEUS_CACHE_DIR="%t.$$.proteus" PROTEUS_TRACE_OUTPUT="specialization" %build/lambda_struct_return | %FILECHECK %s
// RUN: rm -rf "%t.$$.proteus"
// clang-format on

#include <cstdio>

#include <proteus/JitInterface.h>

// On x86-64 the return buffer for this result precedes the closure.
struct Result {
  int Values[6];
};

static auto makeLambda(int N) {
  return [N = proteus::jit_variable(N)]() __attribute__((annotate("jit"))) {
    return Result{{N, N, N, N, N, N}};
  };
}

int main() {
  auto First = makeLambda(3);
  auto Registered = proteus::register_lambda(First);
  std::printf("wrapper %d\n", Registered().Values[0]);
  auto Second = makeLambda(5);
  std::printf("direct %d\n", Second().Values[5]);
  std::printf("first %d\n", First().Values[0]);
}

// CHECK: [LambdaSpec] Replacing slot 0 with i32 3
// CHECK: wrapper 3
// CHECK: [LambdaSpec] Replacing slot 0 with i32 5
// CHECK: direct 5
// CHECK-NOT: [LambdaSpec]
// CHECK: first 3
