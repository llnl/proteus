// clang-format off
// RUN: %build/external_lambda_multiple.%ext %S/Inputs/external_left.lambda %S/Inputs/external_right.lambda | %FILECHECK %s
// CHECK: multiple external lambdas success
// clang-format on

#include "raja_style_launch.h"
#include <cstdio>
#include <proteus/JitInterface.h>

// Lambda identities must retain presumed paths/lines, not just absolute paths.
#line 100 "external_lambda_multiple.relative.cpp"
int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  int *Data;
  gpuErrCheck(gpuMallocManaged(&Data, 32 * sizeof(int)));
  auto Left = proteus::external_lambda(
      argv[1], [Data] PROTEUS_HOST_DEVICE(size_t I) { Data[I] = -111; });
  auto Right = proteus::external_lambda(
      argv[2], [Data] PROTEUS_HOST_DEVICE(size_t I) { Data[I] += -999; });
  MockRajaInterface::forall<true>(32,
                                  [Left, Right] PROTEUS_HOST_DEVICE(size_t I) {
                                    Left(I);
                                    Right(I);
                                  });
  gpuErrCheck(gpuDeviceSynchronize());
  for (int I = 0; I < 32; ++I)
    if (Data[I] != I + 30) {
      std::printf("incorrect combined result at %d: %d\n", I, Data[I]);
      return 1;
    }
  gpuErrCheck(gpuFree(Data));
  std::puts("multiple external lambdas success");
}
