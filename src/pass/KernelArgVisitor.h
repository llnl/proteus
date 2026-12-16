#ifndef PROTEUS_KERNELARGVISITOR_H
#define PROTEUS_KERNELARGVISITOR_H

#include "Helpers.h"
#include "KernelArgPtrUseVisitor.h"
#include "PointerClobberAnalysis.h"
#include "proteus/CompilerInterfaceTypes.h"
#include "proteus/impl/Logger.h"
#include "proteus/impl/RuntimeConstantTypeHelpers.h"
#include <llvm/Analysis/PtrUseVisitor.h>
#include <llvm/Analysis/ValueTracking.h>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/Hashing.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallVector.h>

#include <limits>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/DebugInfo.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/InstrTypes.h>
#include <llvm/IR/Instruction.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/PassManager.h>
#include <llvm/IR/Type.h>
#include <llvm/Support/ErrorHandling.h>
#include <memory>
#include <optional>

namespace proteus {
using namespace llvm;

inline int64_t getValueIndicesOffset(const DataLayout &DL, Type *AggTy,
                                     ArrayRef<unsigned> Indices) {
  LLVMContext &Ctx = AggTy->getContext();
  SmallVector<Value *, 8> GEPIndices;
  GEPIndices.push_back(ConstantInt::get(Type::getInt32Ty(Ctx), 0));
  for (unsigned Idx : Indices)
    GEPIndices.push_back(ConstantInt::get(Type::getInt32Ty(Ctx), Idx));
  return DL.getIndexedOffsetInType(AggTy, GEPIndices);
}

struct LambdaKernelArgAnalysis {
  Function *KernelFunction = nullptr;
  uint32_t KernelArgIndex = 0;
  int64_t Offset = 0;
  // Sometimes instructions like ptrtoint --> inttoptr change the layout of
  // the kernel args.
  std::optional<RuntimeConstantType> ChangedRCLayout = std::nullopt;
};

using LambdaKernelArgAnalysisList = SmallVector<LambdaKernelArgAnalysis, 2>;

// One lambda call can flow through multiple device kernels. Retain all distinct
// kernel symbols, but a single kernel/callsite must have one unambiguous
// argument location and runtime-constant layout.
inline bool
appendLambdaKernelArgAnalysis(LambdaKernelArgAnalysisList &Results,
                              const LambdaKernelArgAnalysis &Candidate) {
  for (const auto &Existing : Results) {
    if (Existing.KernelFunction != Candidate.KernelFunction)
      continue;
    return Existing.KernelArgIndex == Candidate.KernelArgIndex &&
           Existing.Offset == Candidate.Offset &&
           Existing.ChangedRCLayout == Candidate.ChangedRCLayout;
  }
  Results.push_back(Candidate);
  return true;
}

inline bool
appendLambdaKernelArgAnalyses(LambdaKernelArgAnalysisList &Results,
                              const LambdaKernelArgAnalysisList &Candidates) {
  for (const auto &Candidate : Candidates)
    if (!appendLambdaKernelArgAnalysis(Results, Candidate))
      return false;
  return true;
}

struct FunctionAnalysis {
  Value *PtrArgToCB = nullptr;
  uint32_t ArgIndex = 0;
  int64_t Offset = 0;
  // Sometimes instructions like ptrtoint --> inttoptr change the layout of
  // the kernel args.
  std::optional<RuntimeConstantType> ChangedRCLayout = std::nullopt;
};

struct WorkItem {
  Value *CurVal;
  Instruction *Src;
};

class LambdaArgVisitor : public InstVisitor<LambdaArgVisitor> {
private:
  CallBase *LambdaCB;
  const DataLayout &DL;
  std::shared_ptr<MemorySSAClobberOracle> ClobberOracle;
  SmallVector<WorkItem> WorkList;
  SmallDenseSet<Value *> Seen;
  // The size of the struct, a pointer to this is passed to the call operator
  uint64_t FunctorSize;
  int64_t Offset;
  // Query a pointer's pointee at the use that consumes its closure bytes.
  // A memory transfer starts a new such history at its source; ordinary
  // SSA value transfers do not.
  bool FollowingInvocationPointee = true;
  // The byte-consuming use can be later than the SSA use that introduced a
  // pointer (for example, an early spill of a formal followed by memcpy).
  Instruction *PointeeUseBoundary = nullptr;
  // A live-on-entry pointer load starts a distinct history for the pointer's
  // storage. Restore the pointed-to entity when that history reaches a store.
  struct PendingPointee {
    TrackedRange Range;
    Instruction *UseBoundary;
    bool TrackPointee;
  };
  SmallVector<PendingPointee, 2> PendingPointees;
  uint32_t KernelArg = 0;
  Function *KernelFunction = nullptr;
  // instructions like inttoptr can change the runtimeconstant type
  // we to read from the Blob
  std::optional<RuntimeConstantType> ChangedRC = std::nullopt;
  bool AnalysisSuccess = false;
  bool AnalysisFailed = false;
  LambdaKernelArgAnalysisList ResolvedKernelArgInfos;

  // The two flags are a unit: never both true. Every conservative decline
  // routes through here.
  void fail() {
    AnalysisFailed = true;
    AnalysisSuccess = false;
  }
  // Depth of nested clone/function sub-analyses. Cyclic PHI webs and
  // recursive pointer-returning callees otherwise recurse without bound,
  // because each sub-analysis starts with a fresh Seen set.
  int AnalysisDepth = 0;
  static constexpr int MaxAnalysisDepth = 32;
  // A depth limit alone still allows exponential work on shared PHI/select
  // DAGs. All sub-analyses for one invocation consume the same work budget.
  std::shared_ptr<unsigned> RemainingWork = std::make_shared<unsigned>(4096);

  // Constructor used for cloning and merging branches of phi node analysis
  LambdaArgVisitor(Value *Start, Instruction *LastSeen, CallBase *LambdaCBArg,
                   int64_t Off, const DataLayout &Dl,
                   std::shared_ptr<MemorySSAClobberOracle> Oracle,
                   uint64_t FunctorSizeArg)
      : LambdaCB(LambdaCBArg), DL(Dl), ClobberOracle(std::move(Oracle)),
        FunctorSize(FunctorSizeArg), Offset(Off) {
    WorkList.push_back({Start, LastSeen});
  }

public:
  LambdaKernelArgAnalysisList getKernelArgInfos() {
    if (!ResolvedKernelArgInfos.empty())
      return ResolvedKernelArgInfos;
    if (!KernelFunction)
      return {};
    return {
        LambdaKernelArgAnalysis{KernelFunction, KernelArg, Offset, ChangedRC}};
  }
  // Whenever the analysis encounters an instruction returning a Ptr
  // memory analysis is required to identify a dominating write,
  // which is where the LambdaArgVisitor continues its analysis.
  // This pointer identifies which Ptr use the main analysis used
  // to discover the Ptr needing analysis, so as to prevent cycles.
  Instruction *MemoryAnalysisPtrUse = nullptr;
  auto back() { return WorkList.back(); }
  void popBack() {
    WorkList.pop_back();
    --*RemainingWork;
  }
  bool seen(Value *Val) { return Seen.contains(Val); }
  void markAsSeen(Value *Val) { Seen.insert(Val); }
  bool empty() { return WorkList.empty(); }
  bool success() { return AnalysisSuccess; }
  bool failed() { return AnalysisFailed || !*RemainingWork; }
  auto getOffset() { return Offset; }

private:
  inline std::optional<LambdaKernelArgAnalysisList>
  cloneAndAnalyze(Value *Start, Instruction *MemoryAnalysisPtrUse,
                  int64_t StartOffset) {
    if (AnalysisDepth >= MaxAnalysisDepth) {
      DEBUG(Logger::logs("proteus-pass")
            << "[Lambda arg analysis]: Sub-analysis depth limit reached at "
            << *Start << "\n");
      return std::nullopt;
    }
    LambdaArgVisitor Visitor(Start, MemoryAnalysisPtrUse, LambdaCB, StartOffset,
                             DL, ClobberOracle, FunctorSize);
    Visitor.AnalysisDepth = AnalysisDepth + 1;
    Visitor.RemainingWork = RemainingWork;
    Visitor.FollowingInvocationPointee = FollowingInvocationPointee;
    Visitor.PointeeUseBoundary = PointeeUseBoundary;
    Visitor.PendingPointees = PendingPointees;
    while (!Visitor.empty() && !Visitor.success() && !Visitor.failed()) {
      auto [V, AccessedFrom] = Visitor.back();
      Visitor.MemoryAnalysisPtrUse = AccessedFrom;
      Visitor.popBack();
      if (Visitor.failed())
        break;
      // Prevent loops/infinite recursion
      if (Visitor.seen(V))
        continue;
      Visitor.markAsSeen(V);
      // Analyze the instruction
      if (auto *I = dyn_cast<Instruction>(V))
        Visitor.visit(*I);
      else if (auto *A = dyn_cast<Argument>(V))
        Visitor.visitArgument(*A);
      else
        continue;
    }
    if (!Visitor.success() || Visitor.failed())
      return std::nullopt;
    auto Results = Visitor.getKernelArgInfos();
    if (Results.empty())
      return std::nullopt;
    return Results;
  }

  inline std::optional<FunctionAnalysis> analyzeFunction(CallBase &CB,
                                                         int64_t StartOffset) {
    if (AnalysisDepth >= MaxAnalysisDepth) {
      DEBUG(Logger::logs("proteus-pass")
            << "[Lambda arg analysis]: Sub-analysis depth limit reached at "
            << CB << "\n");
      return std::nullopt;
    }
    FunctionAnalysis Result;
    auto &F = *CB.getCalledFunction();
    // Analyzing one return of a multi-return callee would specialize every
    // path through it from a single path's provenance. Require exactly one
    // value-returning ReturnInst, matching the forward use visitor.
    const auto Returns = getReturnInstructions(F);
    if (Returns.size() != 1 || !Returns.front()->getReturnValue()) {
      DEBUG(Logger::logs("proteus-pass")
            << "[Lambda arg analysis]: Expected exactly one value-returning "
               "ReturnInst in "
            << F.getName() << "; found " << Returns.size() << "\n");
      return std::nullopt;
    }
    LambdaArgVisitor Visitor(Returns.front()->getReturnValue(),
                             MemoryAnalysisPtrUse, LambdaCB, StartOffset, DL,
                             ClobberOracle, FunctorSize);
    Visitor.AnalysisDepth = AnalysisDepth + 1;
    Visitor.RemainingWork = RemainingWork;
    // This sub-analysis recovers the returned pointer's identity. Its caller
    // subsequently checks the mapped pointee at the original consuming use,
    // including this call's writes; do not query caller memory in this frame.
    Visitor.FollowingInvocationPointee = false;
    while (!Visitor.empty() && !Visitor.success() && !Visitor.failed()) {
      auto [V, AccessedFrom] = Visitor.back();
      DEBUG(Logger::logs("proteus-pass")
            << "Function analysis visiting " << *V << " with offset "
            << Visitor.getOffset() << "\n");
      Visitor.MemoryAnalysisPtrUse = AccessedFrom;
      Visitor.popBack();
      if (Visitor.failed())
        break;
      // Prevent loops/infinite recursion
      if (Visitor.seen(V))
        continue;
      Visitor.markAsSeen(V);
      // Analyze the instruction
      if (auto *I = dyn_cast<Instruction>(V))
        Visitor.visit(*I);
      else if (auto *A = dyn_cast<Argument>(V)) {
        if (A->getParent() == CB.getCalledFunction()) {
          Result.PtrArgToCB = CB.getArgOperand(A->getArgNo());
          Result.Offset = Visitor.Offset;
          Result.ArgIndex = A->getArgNo();
          DEBUG(Logger::logs("proteus-pass")
                << "Function analysis found termination case "
                << *Result.PtrArgToCB << " with offset " << Visitor.getOffset()
                << "\n");
          return Result;
        }
        Visitor.visitArgument(*A);

      } else
        continue;
    }

    return std::nullopt;
  }

public:
  LambdaArgVisitor(CallBase *LambdaCB, Module &M, uint64_t FunctorSize_)
      : LambdaArgVisitor(LambdaCB, M, FunctorSize_,
                         std::make_shared<MemorySSAClobberOracle>()) {}

  LambdaArgVisitor(CallBase *LambdaCB, Module &M, uint64_t FunctorSize_,
                   std::shared_ptr<MemorySSAClobberOracle> Oracle)
      : LambdaCB(LambdaCB), DL(M.getDataLayout()),
        ClobberOracle(std::move(Oracle)), FunctorSize(FunctorSize_), Offset(0),
        PointeeUseBoundary(LambdaCB) {

    auto *ClosurePtr = LambdaCB->getArgOperand(0);
    WorkList.push_back({ClosurePtr, LambdaCB});
  }

  void visitStoreInst(StoreInst &SI) {
    if (!SI.getValueOperand()->getType()->isPointerTy())
      FollowingInvocationPointee = false;
    WorkList.push_back({SI.getValueOperand(), &SI});
  }

  void visitCallBase(CallBase &CB) {
    if (!CB.getCalledFunction() || CB.getCalledFunction()->isDeclaration()) {
      DEBUG(Logger::logs("proteus-pass")
            << "[Lambda arg analysis]: Cannot trace indirect or declaration "
               "call "
            << CB << "\n");
      fail();
      return;
    }
    // Clone the visitor to determine if this function (a) returns a ptr
    // and (b) which arg determines the value of that ptr, and at which offset
    auto SubAnalysis = analyzeFunction(CB, Offset);
    if (SubAnalysis) {
      WorkList.push_back({SubAnalysis.value().PtrArgToCB, &CB});
      Offset = SubAnalysis.value().Offset;
      return;
    }
    DEBUG(Logger::logs("proteus-pass")
          << "Function analysis of \n"
          << *CB.getCalledFunction() << " failed \n");
    fail();
  }

  void visitLoadInst(LoadInst &LI) {
    DEBUG(Logger::logs("proteus-pass") << "Load inst analysis \n")
    MemorySSAClobber Clobber = ClobberOracle->query(LI);
    if (Clobber.Kind == MemorySSAClobberKind::LiveOnEntry) {
      if (LI.getType()->isPointerTy() && FollowingInvocationPointee) {
        // First discharge this frame's writes to the pointee. Following the
        // address below resolves different bytes: the stored pointer itself.
        if (!PointeeUseBoundary ||
            PointeeUseBoundary->getFunction() != LI.getFunction() ||
            Offset < 0 ||
            static_cast<uint64_t>(Offset) > UINT64_MAX - FunctorSize ||
            ClobberOracle
                    ->query(MemoryLocation(&LI, LocationSize::precise(
                                                    Offset + FunctorSize)),
                            *PointeeUseBoundary)
                    .Kind != MemorySSAClobberKind::LiveOnEntry) {
          fail();
          return;
        }
        PendingPointees.push_back({{Offset, FunctorSize}, nullptr, true});
        Offset = 0;
        FunctorSize = DL.getPointerTypeSize(LI.getType());
        PointeeUseBoundary = &LI;
      }
      DEBUG(Logger::logs("proteus-pass")
            << "[Lambda arg analysis]: Load reads live-on-entry memory; "
               "continuing from its address\n");
      WorkList.push_back({LI.getPointerOperand(), &LI});
      return;
    }

    if (Clobber.Kind == MemorySSAClobberKind::Definition) {
      int64_t AddressOffset = 0;
      Value *AddressBase = GetPointerBaseWithConstantOffset(
          LI.getPointerOperand(), AddressOffset, DL);
      if (!AddressBase) {
        fail();
        return;
      }

      // MemorySSA tells us which memory definition reaches this load, but a
      // definition may be a store, memory transfer, or a call that writes the
      // tracked storage.  Let LambdaInstUseVisitor interpret that definition
      // and cross any required call boundary.  Start at the underlying object
      // so the forward use walk can see every pointer expression used to
      // reach the selected write.
      int64_t OriginalOffset = Offset;
      int64_t TargetOffset = AddressOffset;
      if (!LI.getType()->isPointerTy())
        TargetOffset += OriginalOffset;
      DEBUG({
        auto &OS = Logger::logs("proteus-pass");
        OS << "[Lambda arg analysis]: Resolving load definition from base "
           << *AddressBase << " at byte offset " << TargetOffset
           << "; MemorySSA selected ";
        if (Clobber.ClobberingInstruction)
          OS << *Clobber.ClobberingInstruction;
        else
          OS << "<no instruction>";
        OS << "\n";
      });

      // The entity under resolution is the functor storage for value loads,
      // or the spilled pointer itself for pointer loads -- the pointer's own
      // store size, so partial corruption of a spill slot is range-checked.
      uint64_t QueryEntitySize = LI.getType()->isPointerTy()
                                     ? DL.getTypeStoreSize(LI.getType())
                                     : FunctorSize;
      std::optional<TrackedRange> PostLoadRange;
      if (LI.getType()->isPointerTy())
        PostLoadRange = TrackedRange{OriginalOffset, FunctorSize};
      auto Res =
          getDominatingUse(DL, AddressBase, &LI, TargetOffset, LambdaCB,
                           ClobberOracle, QueryEntitySize, PostLoadRange);
      if (!Res) {
        fail();
        return;
      }

      WorkList.push_back({Res->DominatingWrite, Res->WriteBoundary});
      Offset = OriginalOffset + AddressOffset - Res->Offset;
      if (isa<MemTransferInst>(Res->WriteBoundary)) {
        if (LI.getType()->isPointerTy()) {
          PendingPointees.push_back({{OriginalOffset, FunctorSize},
                                     PointeeUseBoundary,
                                     FollowingInvocationPointee});
          FunctorSize = QueryEntitySize;
          Offset = AddressOffset - Res->Offset;
        }
        FollowingInvocationPointee = true;
        PointeeUseBoundary = Res->WriteBoundary;
      } else if (!LI.getType()->isPointerTy()) {
        FollowingInvocationPointee = false;
      }
      return;
    }

    if (Clobber.Kind == MemorySSAClobberKind::Phi) {
      DEBUG(Logger::logs("proteus-pass")
            << "[Lambda arg analysis]: MemorySSA selected a MemoryPhi for "
            << LI << "\n");
    } else {
      DEBUG(Logger::logs("proteus-pass")
            << "[Lambda arg analysis]: MemorySSA clobber query failed for "
            << LI << "\n");
    }

    // Unknown and MemoryPhi results cannot identify one reaching value.
    fail();
  }

  void visitGetElementPtrInst(GetElementPtrInst &GEP) {
    APInt StepOffset(DL.getIndexTypeSizeInBits(GEP.getType()), 0);
    if (!GEP.accumulateConstantOffset(DL, StepOffset)) {
      fail();
      return;
    }
    Offset += StepOffset.getSExtValue();
    WorkList.push_back({GEP.getPointerOperand(), MemoryAnalysisPtrUse});
  }

  void visitExtractValueInst(ExtractValueInst &EVI) {
    int64_t EVIOffset = getValueIndicesOffset(
        DL, EVI.getAggregateOperand()->getType(), EVI.getIndices());
    Offset += EVIOffset;
    WorkList.push_back({EVI.getAggregateOperand(), &EVI});
  }

  // The analysis always encounters IVI chains in a backwards direction, meaning
  // we always see the final IVI in a chain of writes. We assert this shape in
  // our analysis, stopping at the location within the aggregate where we know
  // our closure ptr lives
  void visitInsertValueInst(InsertValueInst &IVI) {
    auto *AggregateOperand = IVI.getAggregateOperand();
    auto *Cur = &IVI;

    while (Cur && AggregateOperand) {
      int64_t CurOffset = getValueIndicesOffset(
          DL, Cur->getAggregateOperand()->getType(), Cur->getIndices());
      TypeSize InsertedSize =
          DL.getTypeAllocSize(Cur->getInsertedValueOperand()->getType());
      DEBUG(Logger::logs("proteus-pass")
            << "Curr offset " << CurOffset << "\nOffset " << Offset << "\n");
      if (!InsertedSize.isScalable() && Offset >= CurOffset &&
          static_cast<uint64_t>(Offset - CurOffset) <
              InsertedSize.getFixedValue()) {
        // We are now following the value inserted into this aggregate field,
        // so make the tracked offset relative to that value.  Leaving the
        // aggregate-field offset in place causes it to be counted again when
        // the inserted value came from a GEP into another aggregate.
        Offset -= CurOffset;
        WorkList.push_back({Cur->getInsertedValueOperand(), &IVI});
        return;
      }
      Cur = dyn_cast<InsertValueInst>(AggregateOperand);
      if (Cur)
        AggregateOperand = Cur->getAggregateOperand();
    }
    fail();
  }

  Instruction *memoryBoundary() const {
    return FollowingInvocationPointee ? PointeeUseBoundary
                                      : MemoryAnalysisPtrUse;
  }

  void restoreStoredPointee(const LambdaPtrUseAnalysis &Res) {
    if (PendingPointees.empty() || !isa<StoreInst>(Res.WriteBoundary) ||
        !Res.DominatingWrite->getType()->isPointerTy())
      return;
    PendingPointee Pointee = PendingPointees.pop_back_val();
    Offset += Pointee.Range.Offset;
    FunctorSize = Pointee.Range.Extent;
    FollowingInvocationPointee = Pointee.TrackPointee;
    if (Pointee.UseBoundary)
      PointeeUseBoundary = Pointee.UseBoundary;
  }

  void visitAllocaInst(AllocaInst &Alloca) {
    auto Res = getDominatingUse(DL, &Alloca, memoryBoundary(), Offset, LambdaCB,
                                ClobberOracle, FunctorSize);
    if (!Res)
      return;

    WorkList.push_back({Res->DominatingWrite, Res->WriteBoundary});
    FollowingInvocationPointee = isa<MemTransferInst>(Res->WriteBoundary);
    if (FollowingInvocationPointee)
      PointeeUseBoundary = Res->WriteBoundary;
    // Res->Offset converts the current allocation-relative byte offset into
    // the coordinate system of DominatingWrite. For a field store it removes
    // the field displacement; for a memory transfer it translates destination
    // displacement into the corresponding source displacement.
    Offset -= Res->Offset;
    restoreStoredPointee(*Res);
  }

  void visitBitCastInst(BitCastInst &BC) {
    auto Res = getDominatingUse(DL, &BC, memoryBoundary(), Offset, LambdaCB,
                                ClobberOracle, FunctorSize);
    if (!Res)
      return;
    WorkList.push_back({Res->DominatingWrite, Res->WriteBoundary});
    FollowingInvocationPointee = isa<MemTransferInst>(Res->WriteBoundary);
    if (FollowingInvocationPointee)
      PointeeUseBoundary = Res->WriteBoundary;
    // Res->Offset converts the current cast-relative byte offset into the
    // coordinate system of DominatingWrite.
    Offset -= Res->Offset;
    restoreStoredPointee(*Res);
  }

  void visitAddrSpaceCastInst(AddrSpaceCastInst &ASC) {
    // An address-space cast of an SSA argument does not load through the
    // pointer. Continue along the direct use-def edge; there is no memory
    // definition for MemorySSA to resolve.
    if (isa<Argument>(ASC.getPointerOperand())) {
      WorkList.push_back({ASC.getPointerOperand(), &ASC});
      return;
    }

    // LLVM 23 materializes by-value AMDGPU arguments in addrspace(5), copies
    // the argument into that alloca, and only then casts the alloca to the
    // generic pointer address space.  Starting the forward use walk at the
    // cast misses the initializing memcpy because that memcpy uses the
    // alloca, not the cast result. Analyze the underlying alloca so its users
    // (including the memcpy) remain visible to the clobber analysis.
    Value *AnalysisBase = &ASC;
    if (auto *Alloca =
            dyn_cast<AllocaInst>(getUnderlyingObject(ASC.getPointerOperand())))
      AnalysisBase = Alloca;

    auto Res = getDominatingUse(DL, AnalysisBase, memoryBoundary(), Offset,
                                LambdaCB, ClobberOracle, FunctorSize);
    if (!Res)
      return;

    WorkList.push_back({Res->DominatingWrite, Res->WriteBoundary});
    FollowingInvocationPointee = isa<MemTransferInst>(Res->WriteBoundary);
    if (FollowingInvocationPointee)
      PointeeUseBoundary = Res->WriteBoundary;
    // Res->Offset converts the current cast-relative byte offset into the
    // coordinate system of DominatingWrite.
    Offset -= Res->Offset;
    restoreStoredPointee(*Res);
  }

  void visitIntToPtr(IntToPtrInst &ITP) {
    auto *IntegerVal = ITP.getOperand(0);
    auto *Ptr = dyn_cast<PtrToIntInst>(IntegerVal);
    if (!Ptr) {
      fail();
      return;
    }
    ChangedRC = convertTypeToRuntimeConstantType(Ptr->getType());

    WorkList.push_back({Ptr->getPointerOperand(), &ITP});
  }

  void visitMemIntrinsic(MemIntrinsic &) {
    // The worklist contains pointer/aggregate values, never void-valued
    // memory intrinsics. LambdaInstUseVisitor handles memory-intrinsic
    // candidates and owns the functor-extent coverage check.
    llvm_unreachable("MemIntrinsic entered LambdaArgVisitor worklist");
  }

  // Value-producing intrinsics can be enqueued as operands by calls or
  // stores, so keep this conservative fallback for pointer-producing
  // intrinsics. Void memory intrinsics cannot enter the value worklist.
  void visitIntrinsicInst(IntrinsicInst &) {
    fail();
    return;
  }

  void visitTruncInst(TruncInst &TI) {
    WorkList.push_back({TI.getOperand(0), &TI});
  }

  void visitArgument(Argument &A) {
    Function *F = A.getParent();
    DEBUG(Logger::logs("proteus-pass")
          << "Visiting argument with parent function = \n"
          << *F << "\n");

    // Before crossing this frame, validate its complete memory history at
    // the use of these bytes, even when the forward scan finds no writer.
    bool InPointeeFrame =
        PointeeUseBoundary && PointeeUseBoundary->getFunction() == F;
    if (FollowingInvocationPointee && A.getType()->isPointerTy() &&
        InPointeeFrame) {
      if (Offset < 0 ||
          static_cast<uint64_t>(Offset) >
              std::numeric_limits<uint64_t>::max() - FunctorSize) {
        fail();
        return;
      }
      // Cover the argument-relative range. The invocation operand can denote
      // a loaded pointer rather than this argument's storage.
      uint64_t LocationSize = static_cast<uint64_t>(Offset) + FunctorSize;
      MemoryLocation Location(&A, llvm::LocationSize::precise(LocationSize));
      auto Res =
          getDominatingUse(DL, &A, PointeeUseBoundary, Offset, LambdaCB,
                           ClobberOracle, FunctorSize, std::nullopt, Location);
      if (!Res) {
        fail();
        return;
      }
      if (Res->Kind == LambdaPtrUseKind::Definition) {
        WorkList.push_back({Res->DominatingWrite, Res->WriteBoundary});
        Offset -= Res->Offset;
        FollowingInvocationPointee = isa<MemTransferInst>(Res->WriteBoundary);
        if (FollowingInvocationPointee)
          PointeeUseBoundary = Res->WriteBoundary;
        restoreStoredPointee(*Res);
        return;
      }
      // MemorySSA proved that no write in this frame reaches the use that
      // consumes these bytes. Continue to the caller/kernel argument below.
    }

    auto ArgNum = A.getArgNo();
    // termination case:  we have reached the parent calling kernel
    // todo: we could just pass in the kernel pointer here and check equality

    if (F->getCallingConv() == CallingConv::AMDGPU_KERNEL ||
        F->getCallingConv() == CallingConv::PTX_Kernel ||
        (F->hasMetadata("proteus.jit") &&
         !F->hasMetadata("proteus.wrapper_call") &&
         !F->hasMetadata("proteus.registered_lambda"))) {
      if (!PendingPointees.empty() ||
          (FollowingInvocationPointee && !InPointeeFrame)) {
        fail();
        return;
      }
      DEBUG(Logger::logs("proteus-pass")
            << "Found termination case from function " << F->getName() << "\n");
      DEBUG(Logger::logs("proteus-pass").flush());

      AnalysisSuccess = true;
      KernelArg = ArgNum;
      KernelFunction = F;
      return;
    }

    // Only direct callsites of F can supply this argument. Any other use --
    // F passed as a call operand, its address stored -- means the address
    // escapes, so an unseen indirect callsite could also supply the lambda
    // and single-caller reasoning no longer holds.
    SmallVector<CallBase *, 2> CallSites;
    bool AddressEscapes = false;
    for (Use &U : F->uses()) {
      auto *CB = dyn_cast<CallBase>(U.getUser());
      if (!CB || !CB->isCallee(&U)) {
        AddressEscapes = true;
        continue;
      }
      if (ArgNum < CB->arg_size())
        CallSites.push_back(CB);
    }

    // Analyze direct callers independently. A helper may be shared by multiple
    // kernels; retain the locations when they are unambiguous per kernel.
    if (AddressEscapes || CallSites.empty()) {
      DEBUG(Logger::logs("proteus-pass")
            << "[Lambda arg analysis]: Expected one direct caller for argument "
            << A << "; found " << CallSites.size()
            << (AddressEscapes ? " plus address-escaping uses" : "") << "\n");
      fail();
      return;
    }

    if (CallSites.size() > 1) {
      Instruction *OriginalPointeeUseBoundary = PointeeUseBoundary;
      LambdaKernelArgAnalysisList Results;
      for (CallBase *Call : CallSites) {
        if (FollowingInvocationPointee && InPointeeFrame)
          PointeeUseBoundary = Call;
        auto Analysis =
            cloneAndAnalyze(Call->getArgOperand(ArgNum), Call, Offset);
        PointeeUseBoundary = OriginalPointeeUseBoundary;
        if (!Analysis) {
          DEBUG(Logger::logs("proteus-pass")
                << "[Lambda arg analysis]: A direct caller failed to resolve "
                   "argument "
                << A << " to a kernel argument\n");
          fail();
          return;
        }
        for (const auto &Info : *Analysis) {
          if (!appendLambdaKernelArgAnalysis(Results, Info)) {
            DEBUG(Logger::logs("proteus-pass")
                  << "[Lambda arg analysis]: Direct callers resolve to "
                     "different locations for the same kernel and argument "
                  << A << "\n");
            fail();
            return;
          }
        }
      }
      if (Results.empty()) {
        fail();
        return;
      }
      ResolvedKernelArgInfos = std::move(Results);
      KernelFunction = ResolvedKernelArgInfos.front().KernelFunction;
      KernelArg = ResolvedKernelArgInfos.front().KernelArgIndex;
      Offset = ResolvedKernelArgInfos.front().Offset;
      ChangedRC = ResolvedKernelArgInfos.front().ChangedRCLayout;
      AnalysisSuccess = true;
      AnalysisFailed = false;
      return;
    }

    CallBase *CB = CallSites.front();
    // A pointer-slot definition may supply a formal from a nested writer.
    // Project it back into the consuming frame before querying its pointee.
    // That query includes the writer call, so its effects are not skipped.
    if (FollowingInvocationPointee && InPointeeFrame)
      PointeeUseBoundary = CB;
    DEBUG(Logger::logs("proteus-pass")
          << "Analysis crossed interprocedural boundary at "
          << *CB->getArgOperand(ArgNum) << "\n");
    WorkList.push_back({CB->getArgOperand(ArgNum), CB});
  }

  void visitInstruction(Instruction &I) {
    DEBUG(Logger::logs("proteus-pass")
          << "[Lambda arg analysis]: Unhandled instruction "
          << I.getOpcodeName() << ": " << I << "\n");
    fail();
    return;
  }

  void visitPHINode(PHINode &P) {
    if (P.getNumIncomingValues() == 0) {
      fail();
      return;
    }

    auto FirstAnalysis =
        cloneAndAnalyze(P.getIncomingValue(0), MemoryAnalysisPtrUse, Offset);
    if (!FirstAnalysis) {
      fail();
      return;
    }
    LambdaKernelArgAnalysisList Results;
    if (!appendLambdaKernelArgAnalyses(Results, *FirstAnalysis)) {
      fail();
      return;
    }

    for (size_t Idx = 1; Idx < P.getNumIncomingValues(); ++Idx) {
      auto Analysis = cloneAndAnalyze(P.getIncomingValue(Idx),
                                      MemoryAnalysisPtrUse, Offset);
      if (!Analysis || !appendLambdaKernelArgAnalyses(Results, *Analysis)) {
        fail();
        return;
      }
    }
    ResolvedKernelArgInfos = std::move(Results);
    KernelFunction = ResolvedKernelArgInfos.front().KernelFunction;
    Offset = ResolvedKernelArgInfos.front().Offset;
    KernelArg = ResolvedKernelArgInfos.front().KernelArgIndex;
    ChangedRC = ResolvedKernelArgInfos.front().ChangedRCLayout;
    AnalysisSuccess = true;
    AnalysisFailed = false;
  }

  void visitSelectInst(SelectInst &S) {
    // A select can merge call results or loads as well as simple GEPs.  Base
    // pointer equality rejects semantically identical paths in those shapes,
    // so analyze both arms exactly as we do for a PHI and retain the result
    // only when they resolve to one kernel argument and byte offset.
    auto TrueAnalysis =
        cloneAndAnalyze(S.getTrueValue(), MemoryAnalysisPtrUse, Offset);
    auto FalseAnalysis =
        cloneAndAnalyze(S.getFalseValue(), MemoryAnalysisPtrUse, Offset);
    LambdaKernelArgAnalysisList Results;
    if (!TrueAnalysis || !FalseAnalysis ||
        !appendLambdaKernelArgAnalyses(Results, *TrueAnalysis) ||
        !appendLambdaKernelArgAnalyses(Results, *FalseAnalysis)) {
      DEBUG(Logger::logs("proteus-pass")
            << "[Lambda arg analysis]: Select arms do not resolve to the "
               "same location per kernel: "
            << S << "\n");
      fail();
      return;
    }

    ResolvedKernelArgInfos = std::move(Results);
    KernelFunction = ResolvedKernelArgInfos.front().KernelFunction;
    KernelArg = ResolvedKernelArgInfos.front().KernelArgIndex;
    Offset = ResolvedKernelArgInfos.front().Offset;
    ChangedRC = ResolvedKernelArgInfos.front().ChangedRCLayout;
    AnalysisSuccess = true;
    AnalysisFailed = false;
  }
};

inline bool analyzeLambdaUses(
    llvm::Module &M,
    DenseMap<CallBase *, LambdaKernelArgAnalysisList> &CallBaseToArgOffset,
    const SmallVector<CallBase *> &CBToAnalyze, uint64_t FunctorStructSize,
    std::shared_ptr<MemorySSAClobberOracle> Oracle) {
  DEBUG(Logger::logs("proteus-pass") << "Beginning analysis " << "\n");
  for (auto *FunctorCB : CBToAnalyze) {
    LambdaArgVisitor Visitor(FunctorCB, M, FunctorStructSize, Oracle);
    while (!Visitor.empty() && !Visitor.success() && !Visitor.failed()) {
      auto [V, LastSeen] = Visitor.back();
      Visitor.MemoryAnalysisPtrUse = LastSeen;
      Visitor.popBack();
      if (Visitor.failed())
        break;
      // Prevent loops/infinite recursion
      if (Visitor.seen(V))
        continue;
      Visitor.markAsSeen(V);
      DEBUG(Logger::logs("proteus-pass") << "Visiting value " << *V << "\n");
      // Analyze the instruction
      if (auto *I = dyn_cast<Instruction>(V))
        Visitor.visit(*I);
      else if (auto *A = dyn_cast<Argument>(V))
        Visitor.visitArgument(*A);
      else
        continue;
    }
    if (!Visitor.success() || Visitor.failed()) {
      DEBUG(Logger::logs("proteus-pass")
            << "[WARNING]: Kernel arg analysis failed for functor beginning at "
            << *FunctorCB << "\n");
      return false;
    }
    LambdaKernelArgAnalysisList Infos = Visitor.getKernelArgInfos();
    if (Infos.empty() || llvm::any_of(Infos, [](const auto &Info) {
          return !Info.KernelFunction;
        }))
      return false;
    CallBaseToArgOffset[FunctorCB] = std::move(Infos);
  }
  return true;
}
} // namespace proteus

#endif
