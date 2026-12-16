// REQUIRES: gpu
// clang-format off
// RUN: ( %gpu_cxx -O0 -c %s -o %t.o; test $? -eq 1 ) 2>&1 | %FILECHECK %s
// RUN: ( %gpu_cxx -O2 -c %s -o %t.o; test $? -eq 1 ) 2>&1 | %FILECHECK %s
// clang-format on

#include "diag_gpu.h"

__attribute__((noinline)) __device__ void reassign(double *&Q, double *Z) {
  Q = Z;
}

__global__ void kernel(double *Y, double *Z, long N) {
  double *Q = Y;
  reassign(Q, Z);
  proteus::jit_arg(Q);
  Q[threadIdx.x] = N;
}

// clang-format off
// CHECK: error: proteus::jit_arg in kernel(double*, double*, long): cannot trace the value to an argument of the enclosing function: the address of the stack slot holding the value escapes
// clang-format on
