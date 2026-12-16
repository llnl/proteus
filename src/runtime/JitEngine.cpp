//===-- JitEngine.cpp -- Base JIT Engine implementation --===//
//
// Part of the Proteus Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
//===----------------------------------------------------------------------===//

#include "proteus/impl/JitEngine.h"
#include "proteus/TimeTracing.h"
#include "proteus/impl/Config.h"
#include "proteus/impl/TimeTracingInit.h"

#include <cstdlib>

namespace proteus {

static TimeTracerRAII TimeTracer(Config::get().ProteusEnableTimeTrace,
                                 Config::get().ProteusTimeTraceFile,
                                 Config::get().ProteusTimeTraceGrainUs);

using namespace llvm;

JitEngine::JitEngine() {
  if (Config::get().ProteusDebugOutput) {
    Config::get().dump(Logger::logs("proteus"));
  }
}

} // namespace proteus
