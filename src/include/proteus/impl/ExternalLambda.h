#ifndef PROTEUS_EXTERNAL_LAMBDA_H
#define PROTEUS_EXTERNAL_LAMBDA_H

#include "proteus/impl/Hashing.h"
#include <memory>
#include <string>
#include <vector>

namespace llvm {
class Module;
}

namespace proteus {

struct ExternalLambdaSource {
  std::string Filename;
  std::string Descriptor;
  std::string Code;
  const char *DescriptorAddress = nullptr;
  HashT Hash{0};
  bool Loaded = false;
};

struct ExternalLambdaReplay {
  std::vector<std::shared_ptr<const ExternalLambdaSource>> Sources;
  HashT Hash{0};
};

uint64_t externalLambdaGeneration();
std::shared_ptr<const ExternalLambdaReplay>
prepareExternalLambdaReplay(llvm::ArrayRef<uint64_t> IDs);
std::unique_ptr<llvm::Module>
replayExternalLambdas(llvm::Module &Original, llvm::StringRef KernelName,
                      const ExternalLambdaReplay &Replay,
                      llvm::StringRef DeviceArch);
} // namespace proteus

#endif
