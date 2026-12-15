// clang-format off
// RUN: rm -rf "%t.$$.proteus"
// RUN: PROTEUS_CACHE_DIR="%t.$$.proteus" PROTEUS_TRACE_OUTPUT="specialization;cache-stats" %build/jit_annotation_order | %FILECHECK %s
// RUN: rm -rf "%t.$$.proteus"
// clang-format on

#include <iostream>

#include <proteus/JitInterface.h>

__attribute__((annotate("jit"), annotate("jit", 2))) int empty_first(int X,
                                                                     int Y) {
  proteus::jit_arg(X);
  return X + Y;
}

__attribute__((annotate("jit", 2), annotate("jit"))) int empty_last(int X,
                                                                    int Y) {
  proteus::jit_arg(X);
  return X * Y;
}

__attribute__((annotate("jit"))) int empty_only(int X) { return X + 1; }

int main() {
  std::cout << empty_first(2, 3) << '\n';
  std::cout << empty_last(4, 5) << '\n';
  std::cout << empty_only(41) << '\n';
}

// clang-format off
// CHECK-DAG: [ArgSpec] Replaced Function _Z11empty_firstii ArgNo 0 with value i32 2
// CHECK-DAG: [ArgSpec] Replaced Function _Z11empty_firstii ArgNo 1 with value i32 3
// CHECK: {{^5$}}
// CHECK-DAG: [ArgSpec] Replaced Function _Z10empty_lastii ArgNo 0 with value i32 4
// CHECK-DAG: [ArgSpec] Replaced Function _Z10empty_lastii ArgNo 1 with value i32 5
// CHECK: {{^20$}}
// CHECK: {{^42$}}
// CHECK: [proteus][JitEngineHost] MemoryCache rank 0 hits 0 accesses 3
// clang-format on
