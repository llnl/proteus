// REQUIRES: gpu
// clang-format off
// RUN: ( %gpu_cxx -O0 -c -DCASE_PARAM %s -o %t.o; test $? -eq 1 ) 2>&1 | %FILECHECK %s --check-prefix=PARAM
// RUN: ( %gpu_cxx -O2 -c -DCASE_PARAM %s -o %t.o; test $? -eq 1 ) 2>&1 | %FILECHECK %s --check-prefix=PARAM
// RUN: ( %gpu_cxx -O0 -c -DCASE_CAPTURE %s -o %t.o; test $? -eq 1 ) 2>&1 | %FILECHECK %s --check-prefix=CAPTURE
// RUN: ( %gpu_cxx -O2 -c -DCASE_CAPTURE %s -o %t.o; test $? -eq 1 ) 2>&1 | %FILECHECK %s --check-prefix=CAPTURE
// RUN: ( %gpu_cxx -O0 -c -DCASE_ARRAY %s -o %t.o; test $? -eq 1 ) 2>&1 | %FILECHECK %s --check-prefix=ARRAY
// RUN: ( %gpu_cxx -O2 -c -DCASE_ARRAY %s -o %t.o; test $? -eq 1 ) 2>&1 | %FILECHECK %s --check-prefix=ARRAY
// clang-format on

#include "diag_gpu.h"

template <typename Body> __global__ void forall(int N, int M, Body B) {
  int I = blockIdx.x * blockDim.x + threadIdx.x;
  if (I < N)
    B(I, M);
}

void run(double *Y, const double *X, int N, int K) {
  auto L = proteus::register_lambda([=] __device__(int I, int M) {
#if defined(CASE_PARAM)
    proteus::jit_arg(M);
#elif defined(CASE_CAPTURE)
    proteus::jit_arg(K);
#elif defined(CASE_ARRAY)
    proteus::jit_array(X, N);
#endif
    Y[I] = X[I] * 2 + K + M;
  });
  forall<<<1, 64>>>(N, 3, L);
}

// clang-format off
// PARAM: error: proteus::jit_arg in {{.*}}operator(){{.*}}: the value is a parameter of a device lambda's operator(), which no kernel argument holds; remove the annotation
// CAPTURE: error: proteus::jit_arg in {{.*}}operator(){{.*}}: the value is a capture of a device lambda, which is not supported here; remove the annotation and mark the capture with proteus::jit_variable
// ARRAY: error: proteus::jit_array in {{.*}}operator(){{.*}}: the value is a capture of a device lambda, which is not supported here; remove the annotation
// clang-format on
