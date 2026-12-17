// clang-format off
// RUN: env -u PROTEUS_DISABLE PROTEUS_TRACE_OUTPUT=kernel-trace %build/off_by_default.%ext | %FILECHECK %s --check-prefix=DEFAULT
// RUN: PROTEUS_DISABLE=0 PROTEUS_TRACE_OUTPUT=kernel-trace %build/off_by_default.%ext | %FILECHECK %s --check-prefix=ENABLED
// RUN: env -u PROTEUS_DISABLE PROTEUS_TRACE_OUTPUT=kernel-trace %build/off_by_default.%ext enable | %FILECHECK %s --check-prefix=API
// clang-format on

#include <cstdio>

#include "gpu_common.h"
#include <proteus/JitInterface.h>

__global__ __attribute__((annotate("jit"))) void kernel() {
  printf("Kernel\n");
}

int main(int Argc, char **) {
  if (Argc > 1)
    proteus::enable();

  kernel<<<1, 1>>>();
  gpuErrCheck(gpuDeviceSynchronize());

  if (Argc > 1) {
    proteus::disable();
    kernel<<<1, 1>>>();
    gpuErrCheck(gpuDeviceSynchronize());
  }
}

// clang-format off
// DEFAULT-NOT: [proteus][JitEngineDevice]
// DEFAULT: Kernel
// DEFAULT-NOT: [proteus][JitEngineDevice]
// ENABLED: Kernel
// ENABLED: [proteus][JitEngineDevice]   kernel()  rank=0  specializations=1  launches=1
// API: Kernel
// API: Kernel
// API: [proteus][JitEngineDevice]   kernel()  rank=0  specializations=1  launches=1
// clang-format on
