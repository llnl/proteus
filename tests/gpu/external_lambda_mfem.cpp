// clang-format off
// RUN: PROTEUS_CACHE_DIR="%t.cache" PROTEUS_TRACE_OUTPUT=cache-stats %build/external_lambda_mfem.%ext %S/Inputs/external_mfem.lambda | %FILECHECK %s
// RUN: PROTEUS_CACHE_DIR="%t.cache" PROTEUS_TRACE_OUTPUT=cache-stats %build/external_lambda_mfem.%ext %S/Inputs/external_mfem.lambda | %FILECHECK %s
// RUN: rm -rf "%t.cache"
// CHECK: external MFEM success
// CHECK: MemoryCache rank 0 hits 2 accesses 4
// clang-format on

#include "external_lambda_mfem_kernel.h"
#include <cstdio>

int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  int *Data;
  gpuErrCheck(gpuMallocManaged(&Data, 12 * sizeof(int)));
  for (int Weight : {3, 7}) {
    runMfem<5>(argv[1], {Data}, Weight);
    gpuErrCheck(gpuDeviceSynchronize());
    for (int I = 0; I < 12; ++I)
      if (Data[I] != Weight * I + 5 + 11) {
        std::printf("incorrect MFEM result at %d: %d\n", I, Data[I]);
        return 1;
      }
    runMfem<9>(argv[1], {Data}, Weight);
    gpuErrCheck(gpuDeviceSynchronize());
    for (int I = 0; I < 12; ++I)
      if (Data[I] != Weight * I + 9 + 11)
        return 1;
  }
  gpuErrCheck(gpuFree(Data));
  std::puts("external MFEM success");
}
