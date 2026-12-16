//===-- JitEngineHost.h -- JIT Engine for CPU header --===//
//
// Part of Proteus Project, under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Implements the JitEngine interface for dynamic compilation and optimization
// of CPU code.
//
//===----------------------------------------------------------------------===//

#ifndef PROTEUS_JITENGINEHOST_H
#define PROTEUS_JITENGINEHOST_H

#include <optional>
#include <string>

#include <llvm/ExecutionEngine/Orc/LLJIT.h>

#include "proteus/CompilerInterfaceTypes.h"
#include "proteus/Error.h"
#include "proteus/Init.h"
#include "proteus/impl/AnnotationRecord.h"
#include "proteus/impl/CompiledLibrary.h"
#include "proteus/impl/Config.h"
#include "proteus/impl/JitEngine.h"

namespace proteus {

using namespace llvm;

class DispatcherHost;

class JitEngineHost : public JitEngine {
public:
  std::unique_ptr<orc::LLJIT> LLJITPtr;
  ExitOnError ExitOnErr;

  static JitEngineHost &instance();

  static void dumpSymbolInfo(const object::ObjectFile &LoadedObj,
                             const RuntimeDyld::LoadedObjectInfo &ObjInfo);
  static void notifyLoaded(orc::MaterializationResponsibility &R,
                           const object::ObjectFile &Obj,
                           const RuntimeDyld::LoadedObjectInfo &LOI);
  ~JitEngineHost();

  void specializeIR(Module &M, StringRef FnName, StringRef Suffix,
                    ArrayRef<RuntimeConstant> RCArray,
                    const DenseMap<int32_t, RuntimeConstant> &LambdaJitValues);

  void *compileAndLink(StringRef FnName, char *IR, int IRSize, void **Args,
                       ArrayRef<AnnotationRecord> Records);

  std::unique_ptr<MemoryBuffer>
  compileOnly(Module &M, const CodeGenerationConfig &CGConfig);

  void loadCompiledLibrary(CompiledLibrary &Library);

  void *getFunctionAddress(StringRef FnName, CompiledLibrary &Library);

private:
  JitEngineHost();
  void addStaticLibrarySymbols();
  DispatcherHost &getDispatcher();
  std::unique_ptr<DispatcherHost> Dispatch;
};

} // namespace proteus

#endif
