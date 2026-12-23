// clang-format off
// RUN: %clang -x cuda --cuda-host-only -nocudainc -nocudalib -std=c++17 -fsyntax-only -Xclang -verify -I%proteus_include -fplugin=%plugin %s
// RUN: %clang -x cuda --cuda-device-only --cuda-gpu-arch=sm_70 -nocudainc -nocudalib -std=c++17 -fsyntax-only -Xclang -verify -I%proteus_include -fplugin=%plugin %s
// Keep Clang verification directives and their relative locations intact.

// These syntax-only tests do not require a CUDA SDK or GPU.
#define __host__ __attribute__((host))
#define __device__ __attribute__((device))
#include <cstdlib>
#include <proteus/JitInterface.h>

using proteus::detail::__external_lambda_replacement;

void gpu(int *Data, int N) {
  __external_lambda_replacement(
      [Data, N] __device__(int I) { Data[I] = N; },
      [Data, N] __device__(int I) { Data[I] = N * 2; });
  __external_lambda_replacement(
      [Data, N] __host__ __device__(int I) { Data[I] = N; },
      [Data, N] __host__ __device__(int I) { Data[I] += N; });

  // expected-error@+1 {{host/device attributes}} expected-note@+1 {{original lambda is here}}
  __external_lambda_replacement([] __device__ {}, [] __host__ {});
  // expected-error@+1 {{host/device attributes}} expected-note@+1 {{original lambda is here}}
  __external_lambda_replacement([] __host__ __device__ {}, [] __device__ {});
  // expected-error@+1 {{host/device attributes}} expected-note@+1 {{original lambda is here}}
  __external_lambda_replacement([] __device__ {}, [] {});
}

// clang-format on
