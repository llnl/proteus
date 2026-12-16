// clang-format off
// RUN: rm -rf "%t.proteus"
// RUN: PROTEUS_CACHE_DIR="%t.proteus" PROTEUS_TRACE_OUTPUT=specialization %build/annotation_tables.%ext > %t.out
// RUN: %FILECHECK %s < %t.out
// RUN: rm -rf "%t.proteus"
// clang-format on

#include "gpu_common.h"
#include <proteus/JitInterface.h>

#include <cstdio>

__global__ void scalarKernel(int *Out, int N) {
  proteus::jit_arg(N);
  Out[0] = N;
}

__global__ void arrayKernel(int *A, int *Out) {
  proteus::jit_array(A, 3);
  Out[1] = A[0] + A[1] + A[2];
}

template <typename T> __global__ void lambdaKernel(T L) { L(); }

int main() {
  int *Input, *Out;
  gpuErrCheck(gpuMallocManaged(&Input, 3 * sizeof(int)));
  gpuErrCheck(gpuMallocManaged(&Out, 3 * sizeof(int)));
  Input[0] = 2;
  Input[1] = 3;
  Input[2] = 5;

  scalarKernel<<<1, 1>>>(Out, 17);
  arrayKernel<<<1, 1>>>(Input, Out);
  int A = 29;
  auto L = proteus::register_lambda(
      [=, A = proteus::jit_variable(A)] __device__() { Out[2] = A; });
  lambdaKernel<<<1, 1>>>(L);
  gpuErrCheck(gpuDeviceSynchronize());
  printf("Results: %d %d %d\n", Out[0], Out[1], Out[2]);
  gpuErrCheck(gpuFree(Input));
  gpuErrCheck(gpuFree(Out));
}

// clang-format off
// CHECK-DAG: [ArgSpec] Replaced Function {{.*}}scalarKernel{{.*}} ArgNo 1 with value i32 17
// CHECK-DAG: [ArgSpec] Replaced Function {{.*}}arrayKernel{{.*}} ArgNo 0 with value {{.*}}constant [3 x i32] [i32 2, i32 3, i32 5]
// CHECK-DAG: [LambdaSpec] Replacing slot 0 with i32 29
// CHECK: Results: 17 10 29
// clang-format on
