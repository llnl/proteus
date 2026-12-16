// External linkage gives both translation units the same weak kernel.
#ifndef PROTEUS_TEST_LAMBDA_WEAK_KERNEL_H
#define PROTEUS_TEST_LAMBDA_WEAK_KERNEL_H

#include <cstdio>

#include "gpu_common.h"
#include <proteus/JitInterface.h>

template <typename T> __global__ void weakKernel(T LB) { LB(); }

inline auto makeSharedLambda(int V) {
  return [=, V = proteus::jit_variable(V)]()
             __attribute__((annotate("jit"))) { printf("shared V = %d\n", V); };
}

template <typename T> void launchWeak(T &&LB) {
  weakKernel<<<1, 1>>>(proteus::register_lambda(LB));
  gpuErrCheck(gpuDeviceSynchronize());
}

void runTu2();

#endif
