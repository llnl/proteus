//===-- ValueTracer.h -- Find where an annotated value comes from --===//
//
// Part of the Proteus Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef PROTEUS_PASS_VALUE_TRACER_H
#define PROTEUS_PASS_VALUE_TRACER_H

#include <llvm/ADT/Twine.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/InstrTypes.h>
#include <llvm/Support/Error.h>

namespace proteus {

using namespace llvm;

struct Origin {
  enum KindT { Const, Arg, ClosureField } Kind;
  Argument *ArgValue = nullptr;
};

struct TraceContext {
  Function &F;
  Argument *Closure = nullptr;
};

bool isLambdaFunction(const Function &F);

Argument *getLambdaClosureArg(Function &F);

Expected<Origin> traceOrigin(Value *Operand, const TraceContext &Ctx);

void reportAnnotationError(const CallBase &CB, StringRef Annotation,
                           const Twine &Reason);

} // namespace proteus

#endif
