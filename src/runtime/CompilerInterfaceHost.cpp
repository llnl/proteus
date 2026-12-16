//===-- CompilerInterfaceHost.cpp -- JIT library entry point for CPU --===//
//
// Part of the Proteus Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
//===----------------------------------------------------------------------===//

#include "proteus/CompilerInterfaceTypes.h"
#include "proteus/TimeTracing.h"
#include "proteus/impl/AnnotationGather.h"
#include "proteus/impl/AnnotationRecord.h"
#include "proteus/impl/JitEngineHost.h"

using namespace proteus;
using namespace llvm;

// NOLINTBEGIN(readability-identifier-naming)

extern "C" __attribute__((used)) void *
__proteus_jit_entry(char *FnName, char *IR, int IRSize, void **Args,
                    const void *AnnotationTable) {
  TIMESCOPE("__proteus_jit_entry");
  JitEngineHost &Jit = JitEngineHost::instance();
  const AnnotationTableHeader *Table =
      checkAnnotationTable(AnnotationTable, FnName);
  void *JitFnPtr =
      Jit.compileAndLink(FnName, IR, IRSize, Args, getAnnotationRecords(Table));

  return JitFnPtr;
}

extern "C" void __proteus_enable_host() {
  JitEngineHost &Jit = JitEngineHost::instance();
  Jit.enable();
}

extern "C" __attribute__((noinline)) void
__proteus_take_address(void const *) noexcept {}

extern "C" void __proteus_disable_host() {
  JitEngineHost &Jit = JitEngineHost::instance();
  Jit.disable();
}

// NOLINTEND(readability-identifier-naming)
