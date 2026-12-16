//===-- ValueTracer.cpp -- Find where an annotated value comes from --===//
//
// Part of the Proteus Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ValueTracer.h"
#include "proteus/impl/LambdaCallsite.h"

#include <llvm/ADT/SmallVector.h>
#include <llvm/Demangle/Demangle.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/raw_ostream.h>

#include <string>

namespace proteus {

using namespace llvm;

static Error makeTraceError(const Twine &Reason) {
  return createStringError(inconvertibleErrorCode(), Reason);
}

static std::string printValue(const Value *V) {
  std::string S;
  raw_string_ostream OS(S);
  V->print(OS);
  return S;
}

static Value *peelCasts(Value *V) {
  while (auto *C = dyn_cast<CastInst>(V))
    V = C->getOperand(0);
  return V;
}

static Expected<Value *> stripSpills(Value *V) {
  V = peelCasts(V);
  while (auto *LI = dyn_cast<LoadInst>(V)) {
    auto *Slot =
        dyn_cast<AllocaInst>(LI->getPointerOperand()->stripPointerCasts());
    if (!Slot)
      return V;

    const bool InEntry = LI->getParent()->isEntryBlock();
    StoreInst *SingleStore = nullptr;
    SmallVector<Value *, 4> Work{Slot};
    while (!Work.empty()) {
      Value *P = Work.pop_back_val();
      for (User *U : P->users()) {
        // Only earlier entry-block instructions can affect an entry-block load.
        auto *I = cast<Instruction>(U);
        if (InEntry &&
            (I->getParent() != LI->getParent() || !I->comesBefore(LI)))
          continue;
        if (isa<AddrSpaceCastInst>(U) || isa<BitCastInst>(U)) {
          Work.push_back(U);
          continue;
        }
        if (isa<LoadInst>(U))
          continue;
        if (auto *II = dyn_cast<IntrinsicInst>(U);
            II && II->isLifetimeStartOrEnd())
          continue;
        auto *SI = dyn_cast<StoreInst>(U);
        // An escaped address can hide writes that invalidate the stored value.
        if (!SI || SI->getPointerOperand() != P)
          return makeTraceError(
              "the address of the stack slot holding the value escapes (" +
              printValue(Slot) + " is used by " + printValue(U) + ")");
        if (SingleStore)
          return makeTraceError(
              "the value comes from a stack slot that is stored more than "
              "once (" +
              printValue(Slot) + ")");
        SingleStore = SI;
      }
    }
    if (!SingleStore)
      return makeTraceError(
          "the value comes from a stack slot that is never stored (" +
          printValue(Slot) + ")");

    V = peelCasts(SingleStore->getValueOperand());
  }
  return V;
}

bool isLambdaFunction(const Function &F) {
  if (F.getMetadata("proteus.registered_lambda"))
    return true;
  std::string Demangled = demangle(F.getName().str());
  StringRef Name{Demangled};
  return (Name.contains("'lambda") || Name.contains("{lambda")) &&
         Name.contains(")::operator()");
}

Argument *getLambdaClosureArg(Function &F) {
  return isLambdaFunction(F) ? getLambdaThisArg(F) : nullptr;
}

Expected<Origin> traceOrigin(Value *Operand, const TraceContext &Ctx) {
  auto ExpectedV = stripSpills(Operand);
  if (!ExpectedV)
    return ExpectedV.takeError();
  Value *V = *ExpectedV;

  if (isa<ConstantInt>(V))
    return Origin{Origin::Const};

  if (auto *A = dyn_cast<Argument>(V)) {
    if (A == Ctx.Closure)
      return makeTraceError("the value is the closure of the lambda");
    return Origin{Origin::Arg, A};
  }

  if (auto *LI = dyn_cast<LoadInst>(V); LI && Ctx.Closure) {
    const DataLayout &DL = Ctx.F.getParent()->getDataLayout();
    APInt Off(DL.getIndexTypeSizeInBits(LI->getPointerOperandType()), 0);
    Value *Base = LI->getPointerOperand()->stripAndAccumulateConstantOffsets(
        DL, Off, /*AllowNonInbounds=*/true);
    auto ExpectedBase = stripSpills(Base);
    if (!ExpectedBase)
      return ExpectedBase.takeError();
    if (*ExpectedBase == Ctx.Closure)
      return Origin{Origin::ClosureField};
  }

  return makeTraceError(
      "the value is not an argument of the enclosing function, a lambda "
      "capture, or a constant (got: " +
      printValue(V) + ")");
}

void reportAnnotationError(const CallBase &CB, StringRef Annotation,
                           const Twine &Reason) {
  const Function &F = *CB.getFunction();
  std::string Msg = Annotation.str() + " in " + demangle(F.getName().str()) +
                    ": " + Reason.str();
  F.getContext().emitError(Msg);
}

} // namespace proteus
