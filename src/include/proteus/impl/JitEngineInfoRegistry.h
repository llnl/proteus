//===-- JitEngineInfoRegistry.h -- JIT engine info registry --===//
//
// Part of the Proteus Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Registry for JIT engine information: tracks registered fat binaries,
// linked binaries, functions, and variables used by Proteus JIT engines.
//===----------------------------------------------------------------------===//

#ifndef PROTEUS_JIT_ENGINE_INFO_REGISTRY_H
#define PROTEUS_JIT_ENGINE_INFO_REGISTRY_H

#include "proteus/Error.h"
#include "proteus/impl/AnnotationRecord.h"

#include <llvm/ADT/MapVector.h>
#include <llvm/ADT/SmallVector.h>

#include <cstdint>

namespace proteus {

struct RegisterVarInfo {
  void *Handle;
  const void *HostAddr;
  const char *VarName;
  uint64_t VarSize;
};

struct RegisterLinkedBinaryInfo {
  void *FatbinWrapper;
  const char *ModuleId;
};

struct RegisterFunctionInfo {
  void *Handle;
  void *Kernel;
  char *KernelName;
  const AnnotationTableHeader *AnnotationTable;
};

struct RegisterFatBinaryInfo {
  void *Handle;
  void *FatbinWrapper;
  const char *ModuleId;

  SmallVector<RegisterVarInfo> Vars;
  SmallVector<RegisterLinkedBinaryInfo> LinkedBinaries;
  SmallVector<RegisterFunctionInfo> Functions;

  RegisterFatBinaryInfo(void *Handle, void *FatbinWrapper, const char *ModuleId)
      : Handle(Handle), FatbinWrapper(FatbinWrapper), ModuleId(ModuleId) {}
};

class JitEngineInfoRegistry {
public:
  static JitEngineInfoRegistry &instance() {
    static JitEngineInfoRegistry Instance;
    return Instance;
  }

  // Keep registration order: JitEngineDevice binds the first registration of
  // a kernel that several fat binaries register, so this order decides which
  // copy every run uses.
  MapVector<void *, RegisterFatBinaryInfo> FatbinaryMap;
  SmallVector<RegisterLinkedBinaryInfo> RegisteredLinkedBinaries;

  void registerFatBinary(void *Handle, void *FatbinWrapper,
                         const char *ModuleId) {
    FatbinaryMap.try_emplace(Handle, Handle, FatbinWrapper, ModuleId);
  }

  // Register linked binary is CUDA specific.
  void registerLinkedBinary(void *FatbinWrapper, const char *ModuleId) {
    RegisteredLinkedBinaries.push_back({FatbinWrapper, ModuleId});
  }

  void registerFunction(void *Handle, void *Kernel, char *KernelName,
                        const AnnotationTableHeader *AnnotationTable) {
    auto &FatbinInfo = getFatbinInfo(Handle);
    FatbinInfo.Functions.push_back(
        {Handle, Kernel, KernelName, AnnotationTable});
  }

  void registerVar(void *Handle, const void *HostAddr, const char *VarName,
                   uint64_t VarSize) {
    auto &FatbinInfo = getFatbinInfo(Handle);
    FatbinInfo.Vars.push_back({Handle, HostAddr, VarName, VarSize});
  }

  void registerFatBinaryEnd(void *Handle) {
    // CUDA specific: associate any registered linked binary with this fat
    // binary.
    auto &FatbinInfo = getFatbinInfo(Handle);
    FatbinInfo.LinkedBinaries = RegisteredLinkedBinaries;
    RegisteredLinkedBinaries.clear();
  }

private:
  JitEngineInfoRegistry() = default;

  RegisterFatBinaryInfo &getFatbinInfo(void *Handle) {
    auto It = FatbinaryMap.find(Handle);
    if (It == FatbinaryMap.end())
      reportFatalError("Expected registered fat binary handle");
    return It->second;
  }
};

} // namespace proteus

#endif
