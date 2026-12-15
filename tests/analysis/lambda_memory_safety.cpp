#include "KernelArgVisitor.h"
#include <cstdlib>
#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/SourceMgr.h>

using namespace llvm;
using namespace proteus;

static void require(bool OK, StringRef Message) {
  if (!OK) {
    errs() << "lambda-memory-safety: " << Message << '\n';
    std::exit(1);
  }
}

static bool analyze(Module &M, CallBase *Call) {
  LambdaArgVisitor Visitor(Call, M, 4);
  while (!Visitor.empty() && !Visitor.success() && !Visitor.failed()) {
    auto [Value, Boundary] = Visitor.back();
    Visitor.MemoryAnalysisPtrUse = Boundary;
    Visitor.popBack();
    if (Visitor.failed())
      break;
    if (Visitor.seen(Value))
      continue;
    Visitor.markAsSeen(Value);
    if (auto *I = dyn_cast<Instruction>(Value))
      Visitor.visit(*I);
    else if (auto *A = dyn_cast<Argument>(Value))
      Visitor.visitArgument(*A);
  }
  return Visitor.success() && !Visitor.failed();
}

// Retain an unoptimized shared DAG: visiting both arms with fresh visitors
// used to perform 2^Depth analyses. A small DAG succeeds; a large one must
// exhaust the shared work budget and conservatively decline.
static void checkBudget(Module &M, unsigned Depth, bool Expected) {
  auto &C = M.getContext();
  auto *Ptr = PointerType::getUnqual(C);
  auto *Ty =
      FunctionType::get(Type::getVoidTy(C), {Ptr, Type::getInt1Ty(C)}, false);
  auto *F = Function::Create(Ty, GlobalValue::ExternalLinkage,
                             "budget" + std::to_string(Depth), M);
  F->setCallingConv(CallingConv::AMDGPU_KERNEL);
  auto *BB = BasicBlock::Create(C, "entry", F);
  Value *Previous = F->getArg(0);
  for (unsigned I = 0; I < Depth; ++I)
    Previous = SelectInst::Create(F->getArg(1), Previous, Previous, "", BB);
  IRBuilder<> Builder(BB);
  auto *Call = Builder.CreateCall(M.getFunction("invoke"), {Previous});
  Builder.CreateRetVoid();
  require(!verifyFunction(*F, &errs()), "invalid budget fixture");
  require(analyze(M, Call) == Expected, "incorrect shared-budget result");
}

int main(int Argc, char **Argv) {
  require(Argc == 2, "expected IR filename");
  LLVMContext Context;
  SMDiagnostic Error;
  auto M = parseAssemblyFile(Argv[1], Error, Context);
  if (!M) {
    Error.print(Argv[0], errs());
    return 1;
  }
  require(!verifyModule(*M, &errs()), "invalid fixture");
  for (Function &F : *M) {
    if (F.getCallingConv() != CallingConv::PTX_Kernel)
      continue;
    bool Harmless = F.getName().starts_with("harmless");
    CallBase *Boundary = nullptr;
    for (BasicBlock &BB : F)
      for (Instruction &I : BB)
        if (auto *CB = dyn_cast<CallBase>(&I);
            CB && CB->getCalledFunction()->getName() == "invoke")
          Boundary = CB;
    require(Boundary, "missing invocation");
    MemorySSAClobberOracle Oracle;
    auto Result = Oracle.query(
        MemoryLocation(F.getArg(0), LocationSize::precise(4)), *Boundary);
    require((Result.Kind == MemorySSAClobberKind::LiveOnEntry) == Harmless,
            "wrapper annotation bypassed the location-specific write proof");
    require(analyze(*M, Boundary) == Harmless,
            "incorrect wrapper specialization decision");
  }
  checkBudget(*M, 4, true);
  checkBudget(*M, 28, false);
  outs() << "lambda memory safety checks passed\n";
}
