// clang-format off
// RUN: cp %S/Inputs/external_raja.lambda %t.lambda
// RUN: PROTEUS_CACHE_DIR="%t.cache" %build/external_lambda_raja.%ext %t.lambda 17 | %FILECHECK %s
// RUN: PROTEUS_CACHE_DIR="%t.cache" %build/external_lambda_raja.%ext %t.lambda 17 | %FILECHECK %s
// A different body must invalidate the cache without rebuilding this executable.
// RUN: cp %S/Inputs/external_raja_v2.lambda %t.lambda
// RUN: PROTEUS_CACHE_DIR="%t.cache" %build/external_lambda_raja.%ext %t.lambda 29 | %FILECHECK %s
// RUN: PROTEUS_ASYNC_COMPILATION=1 %build/external_lambda_raja.%ext %S/Inputs/external_raja.lambda 17 | %FILECHECK %s
// Disabled Proteus executes the original without opening the external file.
// RUN: %build/external_lambda_raja.%ext %t.missing -999 disabled | %FILECHECK %s
// A file edit after first use is deferred until the next process run.
// RUN: cp %S/Inputs/external_raja.lambda %t.lambda
// RUN: %build/external_lambda_raja.%ext %t.lambda 17 snapshot | %FILECHECK %s
// RUN: python3 %S/Inputs/check_external_failure.py %build/external_lambda_raja.%ext %t.missing "Cannot read external lambda file"
// RUN: python3 %S/Inputs/check_external_failure.py %build/external_lambda_raja.%ext %S/Inputs/external_bad_capture.lambda "external lambda capture count"
// RUN: python3 %S/Inputs/check_external_failure.py %build/external_lambda_raja.%ext %S/Inputs/external_bad_signature.lambda "external lambda signature"
// RUN: python3 %S/Inputs/check_external_failure.py %build/external_lambda_raja.%ext %S/Inputs/external_bad_syntax.lambda "external lambda AST validation failed"
// RUN: rm -rf "%t.cache"
// CHECK: external RAJA success
// clang-format on

#include "raja_style_launch.h"
#include <cstdio>
#include <cstdlib>
#include <proteus/JitInterface.h>

void runRaja(int *Data, int Scale, const char *Filename) {
  MockRajaInterface::forall<true>(
      257, proteus::external_lambda(
               Filename, [Data, Scale] PROTEUS_HOST_DEVICE(size_t I) {
                 Data[I] = Scale * static_cast<int>(I) - 999;
               }));
}

int main(int argc, char **argv) {
  if (argc < 3)
    return 2;
  if (argc == 4 && std::string(argv[3]) == "disabled")
    proteus::disable();
  int *Data;
  gpuErrCheck(gpuMallocManaged(&Data, 257 * sizeof(int)));
  const int Offset = std::atoi(argv[2]);
  for (int Scale : {2, 5, 2}) {
    runRaja(Data, Scale, argv[1]);
    gpuErrCheck(gpuDeviceSynchronize());
    if (argc == 4 && std::string(argv[3]) == "snapshot") {
      auto *File = std::fopen(argv[1], "w");
      if (!File)
        return 2;
      std::fputs("invalid replacement after first use", File);
      std::fclose(File);
    }
    for (int I = 0; I < 257; ++I)
      if (Data[I] != Scale * I + Offset) {
        std::printf("incorrect result at %d: %d, expected %d\n", I, Data[I],
                    Scale * I + Offset);
        return 1;
      }
  }
  gpuErrCheck(gpuFree(Data));
  std::puts("external RAJA success");
}
