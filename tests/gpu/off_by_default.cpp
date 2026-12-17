// clang-format off
// RUN: env -u PROTEUS_DISABLE PROTEUS_TRACE_OUTPUT='specialization;kernel-trace' %build/off_by_default.%ext | %FILECHECK %s --check-prefix=DEFAULT
// RUN: env -u PROTEUS_DISABLE PROTEUS_TRACE_OUTPUT='specialization;kernel-trace' %build/off_by_default.%ext enable | %FILECHECK %s --check-prefix=API
// RUN: PROTEUS_DISABLE=0 PROTEUS_TRACE_OUTPUT='specialization;kernel-trace' %build/off_by_default.%ext | %FILECHECK %s --check-prefix=ENABLED
// clang-format on

#include <cstdio>

#include "gpu_common.h"
#include <proteus/JitInterface.h>

__global__ __attribute__((annotate("jit", 1))) void kernel(int Value) {
  printf("Kernel %d\n", Value);
}

int main(int Argc, char **) {
  if (Argc > 1)
    proteus::enable();

  kernel<<<1, 1>>>(41);
  gpuErrCheck(gpuDeviceSynchronize());

  if (Argc > 1) {
    proteus::disable();
    kernel<<<1, 1>>>(42);
    gpuErrCheck(gpuDeviceSynchronize());
  }
}

// clang-format off
// DEFAULT-NOT: [proteus][JitEngineDevice]
// DEFAULT: Kernel 41
// DEFAULT-NOT: [proteus][JitEngineDevice]
// ENABLED: [ArgSpec] Replaced Function _Z6kerneli ArgNo 0 with value i32 41
// ENABLED: Kernel 41
// ENABLED: [proteus][JitEngineDevice]   kernel(int)  rank=0  specializations=1  launches=1
// API: [ArgSpec] Replaced Function _Z6kerneli ArgNo 0 with value i32 41
// API: Kernel 41
// API: Kernel 42
// API: [proteus][JitEngineDevice]   kernel(int)  rank=0  specializations=1  launches=1
// clang-format on
