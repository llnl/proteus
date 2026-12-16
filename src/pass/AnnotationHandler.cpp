#include "AnnotationHandler.h"

#include "Helpers.h"
#include "Types.h"
#include "ValueTracer.h"

#include "proteus/Error.h"
#include "proteus/impl/RuntimeConstantTypeHelpers.h"

#include <llvm/ADT/SetVector.h>
#include <llvm/Demangle/Demangle.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/PatternMatch.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/Debug.h>
#include <llvm/Support/JSON.h>
#include <llvm/Support/MemoryBuffer.h>

namespace proteus {

using namespace llvm;
using namespace llvm::PatternMatch;

// LLVM 17 misses the m_GEP pattern match method, so we define it here guarded
// on the LLVM version.
#if LLVM_VERSION_MAJOR == 17
/// Matches instructions with Opcode and any number of operands
template <unsigned Opcode, typename... OperandTypes> struct AnyOps_match {
  std::tuple<OperandTypes...> Operands;

  AnyOps_match(const OperandTypes &...Ops) : Operands(Ops...) {}

  // Operand matching works by recursively calling match_operands, matching the
  // operands left to right. The first version is called for each operand but
  // the last, for which the second version is called. The second version of
  // match_operands is also used to match each individual operand.
  template <int Idx, int Last>
  std::enable_if_t<Idx != Last, bool> match_operands(const Instruction *I) {
    return match_operands<Idx, Idx>(I) && match_operands<Idx + 1, Last>(I);
  }

  template <int Idx, int Last>
  std::enable_if_t<Idx == Last, bool> match_operands(const Instruction *I) {
    return std::get<Idx>(Operands).match(I->getOperand(Idx));
  }

  template <typename OpTy> bool match(OpTy *V) {
    if (V->getValueID() == Value::InstructionVal + Opcode) {
      auto *I = cast<Instruction>(V);
      return I->getNumOperands() == sizeof...(OperandTypes) &&
             match_operands<0, sizeof...(OperandTypes) - 1>(I);
    }
    return false;
  }
};
/// Matches GetElementPtrInst.
template <typename... OperandTypes>
inline auto m_GEP(const OperandTypes &...Ops) {
  return AnyOps_match<Instruction::GetElementPtr, OperandTypes...>(Ops...);
}
#endif

// Strip intermittent casts.
inline static Value *stripAllCasts(Value *V) {
  while (auto *C = dyn_cast<CastInst>(V))
    V = C->getOperand(0);

  return V;
};

static void requireEntryBlock(const Instruction *AnnotCall) {
  // Pattern rules to identify an originating argument.
  if (AnnotCall->getParent() != &AnnotCall->getFunction()->getEntryBlock())
    reportFatalError(
        "Expected instrumentation annotation to be in the entry basic block");
}

static Argument *findMemcpySourceArg(Value *V, const Instruction *AnnotCall) {
  const BasicBlock &EntryBB = AnnotCall->getFunction()->getEntryBlock();
  // AMDGPU IR may pass by-value objects to jit_object through an addrspacecast
  // of the private alloca. Normalize both destinations before matching the
  // memcpy that initialized that alloca.
  V = stripAllCasts(V);
  for (auto &I : EntryBB) {
    // Iterate up to the instrumentation function call.
    if (&I == AnnotCall)
      break;

    if (auto *Memcpy = dyn_cast<MemCpyInst>(&I);
        Memcpy && stripAllCasts(Memcpy->getRawDest()) == V) {
      if (auto *Arg = dyn_cast<Argument>(stripAllCasts(Memcpy->getRawSource())))
        return Arg;
    }
  }

  return nullptr;
}

static Argument *traceToArgument(CallBase &CB, StringRef Annotation,
                                 StringRef What, Value *V) {
  if (Argument *Arg = findMemcpySourceArg(V, &CB))
    return Arg;

  auto ExpectedOrigin = traceOrigin(V, TraceContext{*CB.getFunction()});
  if (!ExpectedOrigin) {
    reportAnnotationError(CB, Annotation,
                          "cannot trace " + What +
                              " to an argument of the enclosing function: " +
                              toString(ExpectedOrigin.takeError()));
    return nullptr;
  }
  if (ExpectedOrigin->Kind != Origin::Arg) {
    reportAnnotationError(CB, Annotation,
                          What +
                              " must be an argument of the enclosing function");
    return nullptr;
  }
  return ExpectedOrigin->ArgValue;
}

// Only kernels have launch arguments from which to read device annotations.
static void reportUnsupportedDeviceFunction(CallBase &CB, StringRef Annotation,
                                            Value *V) {
  Function &F = *CB.getFunction();
  Argument *Closure = getLambdaClosureArg(F);
  auto ExpectedOrigin = traceOrigin(V, TraceContext{F, Closure});
  std::string Reason;
  if (ExpectedOrigin && ExpectedOrigin->Kind == Origin::ClosureField) {
    Reason = "the value is a capture of a device lambda, which is not "
             "supported here; remove the annotation";
    if (Annotation == "proteus::jit_arg")
      Reason += " and mark the capture with proteus::jit_variable in the "
                "capture list of a registered lambda instead";
  } else if (ExpectedOrigin && ExpectedOrigin->Kind == Origin::Arg && Closure) {
    Reason = "the value is a parameter of a device lambda's operator(), which "
             "no kernel argument holds; remove the annotation";
  } else {
    if (!ExpectedOrigin)
      consumeError(ExpectedOrigin.takeError());
    Reason = "annotations are supported only in kernels and host functions, "
             "not in other device functions; remove the annotation";
  }
  reportAnnotationError(CB, Annotation, Reason);
}

static SmallPtrSet<Argument *, 16>
tryGatherCoercedArguments(Value *Obj, const Instruction *AnnotCall) {
  // The annotation receives the generic (addrspace 0) pointer.  For objects
  // passed by value Clang materializes the object in the alloca address space
  // and inserts an addrspacecast before calling jit_object.  Strip that cast
  // before looking for the stack slot; otherwise this routine aborts even
  // though the underlying value is an alloca.
  Obj = stripAllCasts(Obj);
  AllocaInst *AI = dyn_cast<AllocaInst>(Obj);
  if (!AI)
    reportFatalError("Expected object in local alloca");

  // Pattern rules to identify arguments for coerced objects.
  if (AnnotCall->getParent() != &AnnotCall->getFunction()->getEntryBlock())
    reportFatalError(
        "Expected instrumentation annotation to be in the entry basic block");

  const BasicBlock &EntryBB = AnnotCall->getFunction()->getEntryBlock();

  // We keep track of coerced arguments in a set because there are cases where
  // the same function argument is used multiple times to initialize an object,
  // for example if it is a static array to extract values from.
  SmallPtrSet<Argument *, 16> CoercedArgs;

  auto MatchStore = [](const Instruction &I, Value *Dst) -> Argument * {
    Value *V = nullptr;
    ConstantInt *OffsetCI = nullptr;
    ConstantInt *Idx0 = nullptr;
    ConstantInt *Idx1 = nullptr;

    if (match(&I, m_Store(m_Value(V),
                          m_GEP(m_Specific(Dst), m_ConstantInt(OffsetCI))))) {
      Argument *Arg = dyn_cast<Argument>(V);
      if (Arg)
        return Arg;

      Value *Src = nullptr;

      if (match(stripAllCasts(V), m_ExtractValue(m_Value(Src)))) {
        Arg = dyn_cast<Argument>(Src);
        if (Arg)
          return Arg;
      }

      reportFatalError("Expected argument");
    }

    if (match(&I, m_Store(m_Value(V), m_Specific(Dst)))) {
      Argument *Arg = dyn_cast<Argument>(V);
      if (Arg)
        return Arg;

      Value *Src = nullptr;

      if (match(V, m_ExtractValue(m_Value(Src)))) {
        Arg = dyn_cast<Argument>(Src);
        if (Arg)
          return Arg;
      }

      reportFatalError("Expected argument");
    }

    if (match(&I,
              m_Store(m_Value(V), m_GEP(m_Specific(Dst), m_ConstantInt(Idx0),
                                        m_ConstantInt(Idx1))))) {
      Argument *Arg = dyn_cast<Argument>(V);
      if (Arg)
        return Arg;

      Value *Src = nullptr;
      if (match(V, m_ExtractValue(m_Value(Src)))) {
        Arg = dyn_cast<Argument>(Src);
        if (Arg)
          return Arg;
      }

      reportFatalError("Expected argument");
    }

    return nullptr;
  };

  for (auto &I : EntryBB) {
    // Iterate up to the instrumentation function call.
    if (&I == AnnotCall)
      break;

    if (auto *Arg = MatchStore(I, AI)) {
      CoercedArgs.insert(Arg);
    } else if (auto *Memcpy = dyn_cast<MemCpyInst>(&I);
               Memcpy && stripAllCasts(Memcpy->getRawDest()) == AI) {
      if (!CoercedArgs.empty())
        reportFatalError("Expected empty coerced arguments");

      Value *Src = Memcpy->getRawSource();

      // The source of the copy is the by-value kernel argument in current
      // LLVM/Clang.  Older IR used stores into another temporary, which is
      // why the store walk below is still retained.
      if (auto *Arg = dyn_cast<Argument>(stripAllCasts(Src)))
        CoercedArgs.insert(Arg);

      // Restart detection for the Src operand.
      const Instruction &E = I;
      for (auto &I : EntryBB) {
        if (&I == &E)
          break;

        if (auto *Arg = MatchStore(I, Src))
          CoercedArgs.insert(Arg);
      }

      break;
    }
  }

  return CoercedArgs;
}

static AnnotationRecord createVectorRecord(const Argument *Arg) {
  VectorType *VecTy = dyn_cast<VectorType>(Arg->getType());
  if (!VecTy)
    reportFatalError("Expected vector type");

  ElementCount EC = VecTy->getElementCount();
  int32_t NumElts = EC.getKnownMinValue();
  if (EC.isScalable())
    reportFatalError("Unsupported scalable vector type");

  Type *EltTy = VecTy->getElementType();
  RuntimeConstantType EltRCType = convertTypeToRuntimeConstantType(EltTy);
  return makeInPlaceArrayRecord(RuntimeConstantType::VECTOR,
                                static_cast<int32_t>(Arg->getArgNo()),
                                EltRCType, NumElts);
}

static bool isLambdaFunctorWrapperOperator(const Function &F) {
  std::string DemangledName = demangle(F.getName().str());
  return StringRef{DemangledName}.contains("LambdaFunctorWrapper") &&
         StringRef{DemangledName}.contains("::operator()");
}

static void addRecord(SmallVectorImpl<AnnotationRecord> &Records,
                      const AnnotationRecord &R) {
  for (const AnnotationRecord &Existing : Records)
    if (Existing.LambdaID == R.LambdaID && Existing.Slot == R.Slot &&
        Existing.Type == R.Type)
      reportFatalError("Duplicate JIT annotation for argument (0-index): " +
                       std::to_string(R.Slot));
  Records.push_back(R);
}

namespace {

enum AnnotationContext : unsigned {
  KernelContext = 1,
  HostFunctionContext = 2,
  DeviceFunctionContext = 4,
};

using BuildFn = bool (*)(CallBase &, SmallVectorImpl<AnnotationRecord> &);

struct AnnotationKindDesc {
  StringRef Marker;
  unsigned Contexts;
  BuildFn Build;
};

} // namespace

static AnnotationContext getAnnotationContext(Module &M, Function &F) {
  if (!isDeviceCompilation(M))
    return HostFunctionContext;
  return isDeviceKernel(&F) ? KernelContext : DeviceFunctionContext;
}

static bool buildScalar(CallBase &CB, SmallVectorImpl<AnnotationRecord> &Out) {
  assert(CB.arg_size() == 1 && "Expected single argument");
  Argument *Arg =
      traceToArgument(CB, "proteus::jit_arg", "the value", CB.getArgOperand(0));
  if (!Arg)
    return false;

  Out.push_back(
      makeScalarRecord(convertTypeToRuntimeConstantType(Arg->getType()),
                       static_cast<int32_t>(Arg->getArgNo())));
  return true;
}

static bool buildArray(CallBase &CB, SmallVectorImpl<AnnotationRecord> &Out) {
  assert(CB.arg_size() == 3 &&
         "Expected three arguments (value, size, element)");
  auto *V = CB.getArgOperand(0);
  auto *Size = CB.getArgOperand(1);
  auto *Elt = CB.getArgOperand(2);

  Argument *Arg =
      traceToArgument(CB, "proteus::jit_array", "the array pointer", V);
  if (!Arg)
    return false;

  int32_t ArgNo = Arg->getArgNo();
  RuntimeConstantType EltType =
      convertTypeToRuntimeConstantType(Elt->getType());
  if (auto *ConstInt = dyn_cast<ConstantInt>(Size)) {
    int32_t NumElts = ConstInt->getZExtValue();
    Out.push_back(makeArrayRecord(ArgNo, EltType, NumElts));
    return true;
  }

  Argument *NumEltsArg =
      traceToArgument(CB, "proteus::jit_array", "the element count", Size);
  if (!NumEltsArg)
    return false;

  Out.push_back(makeArrayRecord(
      ArgNo, EltType, convertTypeToRuntimeConstantType(NumEltsArg->getType()),
      NumEltsArg->getArgNo()));
  return true;
}

static bool buildObject(CallBase &CB, SmallVectorImpl<AnnotationRecord> &Out) {
  assert(CB.arg_size() == 2 && "Expected two arguments (value, size)");
  auto *Ptr = CB.getArgOperand(0);
  auto *SizeV = CB.getArgOperand(1);

  Argument *Arg = findMemcpySourceArg(Ptr, &CB);
  if (!Arg && !isa<AllocaInst>(stripAllCasts(Ptr))) {
    Arg = traceToArgument(CB, "proteus::jit_object", "the object pointer", Ptr);
    if (!Arg)
      return false;
  }

  if (Arg) {
    ConstantInt *SizeCI = dyn_cast<ConstantInt>(SizeV);
    if (!SizeCI)
      reportFatalError("Expected constant for the size argument of "
                       "proteus::jit_object");
    int32_t Size = SizeCI->getZExtValue();

    // A byref or byval argument already points directly to the object.
    bool PassByValue = Arg->hasByRefAttr() || Arg->hasByValAttr();
    Out.push_back(makeObjectRecord(Arg->getArgNo(), Size, PassByValue));
    return true;
  }

  // The ABI can split a by-value object across several scalar arguments.
  SmallPtrSet<Argument *, 16> CoercedArgs = tryGatherCoercedArguments(Ptr, &CB);
  if (CoercedArgs.empty())
    reportFatalError(
        "Expected non-null argument. Possible cause: "
        "proteus::jit_object "
        "argument is not an argument of the enclosing function and "
        "coercion could not be detected.");

  for (Argument *CArg : CoercedArgs) {
    RuntimeConstantType RCType =
        convertTypeToRuntimeConstantType(CArg->getType());
    int32_t ArgNo = CArg->getArgNo();
    if (isScalarRuntimeConstantType(RCType)) {
      Out.push_back(makeScalarRecord(RCType, ArgNo));
    } else if (RCType == RuntimeConstantType::STATIC_ARRAY) {
      int32_t NumElts = CArg->getType()->getArrayNumElements();
      Type *EltTy = CArg->getType()->getArrayElementType();
      Out.push_back(makeInPlaceArrayRecord(
          RCType, ArgNo, convertTypeToRuntimeConstantType(EltTy), NumElts));
    } else if (RCType == RuntimeConstantType::VECTOR) {
      Out.push_back(createVectorRecord(CArg));
    } else {
      reportFatalError("Expected scalar or static array type for "
                       "argument " +
                       std::to_string(ArgNo));
    }
  }
  return true;
}

static const AnnotationKindDesc AnnotationKinds[] = {
    {"proteus::jit_arg", KernelContext | HostFunctionContext, buildScalar},
    {"proteus::jit_array", KernelContext | HostFunctionContext, buildArray},
    {"proteus::jit_object", KernelContext | HostFunctionContext, buildObject},
};

void AnnotationHandler::parseMarkerAnnotations(RecordMap &Records) {
  for (const AnnotationKindDesc &Kind : AnnotationKinds) {
    SmallPtrSet<Function *, 32> Markers;
    for (auto &F : M.getFunctionList()) {
      std::string DemangledName = demangle(F.getName().str());
      if (StringRef{DemangledName}.contains(Kind.Marker))
        Markers.insert(&F);
    }
    if (Markers.empty())
      continue;

    SmallVector<CallBase *> CallsToDelete;
    for (Function *MarkerF : Markers) {
      for (User *Usr : MarkerF->users()) {
        CallBase *CB = dyn_cast<CallBase>(Usr);
        if (!CB)
          continue;

        if (CB->getNumUses() != 0)
          reportFatalError("Expected zero uses of the annotation function");

        CallsToDelete.push_back(CB);

        Function *JitFunction = CB->getFunction();
        if (!(Kind.Contexts & getAnnotationContext(M, *JitFunction))) {
          reportUnsupportedDeviceFunction(*CB, Kind.Marker,
                                          CB->getArgOperand(0));
          continue;
        }
        requireEntryBlock(CB);

        SmallVector<AnnotationRecord, 4> NewRecords;
        if (!Kind.Build(*CB, NewRecords))
          continue;

        auto &FnRecords = Records[JitFunction];
        for (const AnnotationRecord &R : NewRecords)
          addRecord(FnRecords, R);
      }
    }

    // At -O0, surviving markers can trigger manifest generation during LTO,
    // when the merged module has no source file.
    for (CallBase *CB : CallsToDelete)
      CB->eraseFromParent();

    for (Function *MarkerF : Markers)
      MarkerF->eraseFromParent();

    if (verifyModule(M, &errs()))
      reportFatalError("Broken JIT module found, compilation aborted!");
  }
}

AnnotationHandler::AnnotationHandler(Module &M) : M(M), Types(M) {}

void AnnotationHandler::parseAnnotations(
    MapVector<Function *, JitFunctionInfo> &JitFunctionInfoMap,
    const DenseMap<Value *, GlobalVariable *> &StubToKernelMap,
    bool ForceJitAnnotateAll, DeviceManifest &Manifest) {
  auto AttachMetadata = [](Function &F) {
    // Add metadata to JIT compiled functions so that they are identifiable
    // by HIP LTO when assembling JIT modules from the linked LTO module.
    MDString *MDStr = MDString::get(F.getContext(), "proteus.jit");
    MDNode *MD = MDNode::get(F.getContext(), MDStr);
    F.setMetadata("proteus.jit", MD);
  };
  // Forcing annotations overrides any user annotations and makes all kernels
  // jit annotated without any runtime constant arguments.
  if (ForceJitAnnotateAll) {
    // Remove any pre-existing global annotations.
    removeJitGlobalAnnotations();
    removeProteusLambdaAnnotations();

    // Create jit annotations for all kernel functions.
    for (auto &F : M.getFunctionList()) {
      if (F.isDeclaration())
        continue;
      if (!(isDeviceKernel(&F) || StubToKernelMap.contains(&F)))
        continue;

      // Communicate back in the JitFunctionInfoMap.
      JitFunctionInfoMap.insert({&F, JitFunctionInfo{{}, ""}});
      AttachMetadata(F);
    }

    return;
  }

  // Parse any proteus::jit_arg, proteus::jit_array, proteus::jit_object
  // annotations.
  RecordMap Records;
  parseMarkerAnnotations(Records);

  // Lastly, parse global annotations and remove them after parsing.
  parseJitGlobalAnnotations(StubToKernelMap, Records);
  removeJitGlobalAnnotations();
  removeProteusLambdaAnnotations();

  if (isDeviceCompilation(M))
    addKernelRecordsToManifest(Records, Manifest);
  else
    parseManifestRecords(StubToKernelMap, Manifest, Records);

  for (auto &[F, FnRecords] : Records) {
    // Keep the emitted table deterministic across compilations.
    sortRecords(FnRecords);
    JitFunctionInfoMap.insert({F, JitFunctionInfo{std::move(FnRecords), ""}});
    AttachMetadata(*F);
  }
}

static Function *
findKernelStub(const DenseMap<Value *, GlobalVariable *> &StubToKernelMap,
               StringRef KernelSym) {
  for (auto [Stub, KernelSymGV] : StubToKernelMap) {
    ConstantDataArray *CDA =
        dyn_cast<ConstantDataArray>(KernelSymGV->getInitializer());
    if (!CDA)
      reportFatalError("Expected ConstantDataArray");
    if (!CDA->isString())
      reportFatalError("Expected string constant storing the kernel symbol");

    StringRef MappedKernelSym = CDA->getAsCString();
    if (MappedKernelSym == KernelSym) {
      Function *F = dyn_cast<Function>(Stub);
      if (!F)
        reportFatalError("Expected stub function");
      return F;
    }
  }
  return nullptr;
}

void AnnotationHandler::parseManifestRecords(
    const DenseMap<Value *, GlobalVariable *> &StubToKernelMap,
    const DeviceManifest &Manifest, RecordMap &Records) {
  for (const auto &[KernelSym, Entry] : Manifest.Kernels) {
    if (!Entry.Records)
      continue;

    // Find the device stub function searching the StubToKernelMap.
    Function *F = findKernelStub(StubToKernelMap, KernelSym);
    if (!F) {
      DEBUG(Logger::logs("proteus-pass")
            << "Warning: missing device stub Function for kernel sym "
            << KernelSym << " in the device manifest, for source file: "
            << M.getSourceFileName() << ", kernel may be unused" << "\n");
      continue;
    }

    auto &FnRecords = Records[F];
    for (const AnnotationRecord &R : *Entry.Records)
      addRecord(FnRecords, R);
  }
}

void AnnotationHandler::addKernelRecordsToManifest(const RecordMap &Records,
                                                   DeviceManifest &Manifest) {
  for (const auto &[F, FnRecords] : Records) {
    // Skip non-kernel device functions that were JIT annotated (e.g., a lambda)
    // as their argument handling is independent of the manifest.
    if (!isDeviceKernel(F))
      continue;
    Manifest.Kernels[F->getName().str()].Records.emplace(FnRecords.begin(),
                                                         FnRecords.end());
  }
}

static AnnotationRecord parseAttributeJsonArray(RuntimeConstantType RCType,
                                                int32_t ArgNo,
                                                json::Object *JsonArrInfo) {
  RuntimeConstantType EltType;
  std::optional<int32_t> OptNumElts = std::nullopt;
  std::optional<int32_t> OptNumEltsPos = std::nullopt;
  std::optional<RuntimeConstantType> OptNumEltsType = std::nullopt;

  for (auto &[K, V] : *JsonArrInfo) {
    if (K == "elt-type") {
      auto OptEltType = V.getAsInteger();
      if (!OptEltType)
        reportFatalError(
            "Expected integer value for array info key 'elt-type'");
      EltType = static_cast<RuntimeConstantType>(*OptEltType);
    } else if (K == "num-elts") {
      OptNumElts = V.getAsInteger();
      if (!OptNumElts)
        reportFatalError(
            "Expected integer value for array info key 'num-elts'");
    } else if (K == "num-elts-pos") {
      OptNumEltsPos = V.getAsInteger();
      if (!OptNumEltsPos)
        reportFatalError(
            "Expected integer value for array info key 'num-elts-pos'");
    } else if (K == "num-elts-type") {
      auto OptV = V.getAsInteger();
      if (!OptV)
        reportFatalError(
            "Expected integer value for array info key 'num-elts-type'");
      OptNumEltsType = static_cast<RuntimeConstantType>(*OptV);
    }
  }

  // Semantic checks for num-elts and num-elts-pos keys.
  if (OptNumElts && OptNumEltsPos)
    reportFatalError("Expected either of mutually exclusive keys 'num-elts' "
                     "and 'num-elts-pos' to be set, but they are both set "
                     "for array info of runtime constant");

  if (!OptNumElts && !OptNumEltsPos)
    reportFatalError("Expected either NumElts or NumEltsPos set for array "
                     "info of runtime constant");

  if (OptNumEltsPos && !OptNumEltsType)
    reportFatalError("Expected NumEltsType is set when NumEltsPos is set for "
                     "array info of runtime constant");

  if (!OptNumEltsPos && OptNumEltsType)
    reportFatalError("Expected NumEltsPos is set when NumEltrType is set "
                     "for array info of runtime constant");

  if (OptNumElts) {
    if (RCType == RuntimeConstantType::ARRAY)
      return makeArrayRecord(ArgNo, EltType, *OptNumElts);
    return makeInPlaceArrayRecord(RCType, ArgNo, EltType, *OptNumElts);
  }

  if (RCType != RuntimeConstantType::ARRAY)
    reportFatalError("Expected array runtime constant but type is " +
                     std::to_string(RCType));
  return makeArrayRecord(ArgNo, EltType, *OptNumEltsType, *OptNumEltsPos);
}

static AnnotationRecord parseAttributeJsonObject(int32_t ArgNo,
                                                 json::Object *JsonObjInfo) {
  int32_t Size;
  bool PassByValue;

  for (auto &[K, V] : *JsonObjInfo) {
    if (K == "size") {
      auto OptSize = V.getAsInteger();
      if (!OptSize)
        reportFatalError("Expected integer value for key 'size'");
      Size = *OptSize;

      continue;
    }

    if (K == "pass-by-value") {
      auto OptPassByValue = V.getAsBoolean();
      if (!OptPassByValue)
        reportFatalError("Expected integer value for key 'size'");
      PassByValue = *OptPassByValue;

      continue;
    }

    reportFatalError("Unsupported key " + K.str());
  }

  return makeObjectRecord(ArgNo, Size, PassByValue);
}

void AnnotationHandler::parseJitGlobalAnnotations(
    const DenseMap<Value *, GlobalVariable *> &StubToKernelMap,
    RecordMap &Records) {
  auto *GlobalAnnotations = M.getNamedGlobal("llvm.global.annotations");
  if (!GlobalAnnotations)
    return;

  if (GlobalAnnotations->getInitializer()->isNullValue())
    return;

  auto *Array = cast<ConstantArray>(GlobalAnnotations->getOperand(0));
  DEBUG(Logger::logs("proteus-pass") << "Annotation Array " << *Array << "\n");
  for (unsigned int I = 0; I < Array->getNumOperands(); I++) {
    auto *Entry = cast<ConstantStruct>(Array->getOperand(I));
    DEBUG(Logger::logs("proteus-pass") << "Entry " << *Entry << "\n");
    if (Entry->isNullValue()) {
      DEBUG(Logger::logs("proteus-pass") << "Skipping null entry...\n");
      continue;
    }

    auto *Fn = dyn_cast<Function>(Entry->getOperand(0)->stripPointerCasts());
    auto *AnnotName = dyn_cast<GlobalVariable>(Entry->getOperand(1));
    auto AnnotStr = getGlobalString(*AnnotName);

    assert(Fn && "Expected function in entry operands");

    if (isDeviceCompilation(M) && AnnotStr.contains("jit")) {
      // Check the annotated function is a kernel function or a device
      // lambda for device compilation.
      if (!isDeviceKernel(Fn) && !isLambdaFunction(*Fn) &&
          !isLambdaFunctorWrapperOperator(*Fn))
        reportFatalError(
            std::string{} + __FILE__ + ":" + std::to_string(__LINE__) +
            " => Expected the annotated Fn " + Fn->getName() + " (" +
            demangle(Fn->getName().str()) +
            ") to be a kernel function or device lambda function!");
    } else {
      // Skip device kernel host stub functions for host compilation, to be
      // handled by device compilation and manifest generation.
      if (isDeviceKernelHostStub(StubToKernelMap, *Fn)) {
        DEBUG(Logger::logs("proteus-pass")
              << "Skip annotation for device kernel host stub function: "
              << Fn->getName()
              << " , this is handled separately through device compilation and "
                 "manifest generation.\n");
        continue;
      }
    }

    DEBUG(Logger::logs("proteus-pass")
          << "JIT Function " << Fn->getName() << "\n");

    auto *Annotation =
        cast<ConstantDataArray>(Entry->getOperand(1)->getOperand(0));

    DEBUG(Logger::logs("proteus-pass")
          << "Annotation " << Annotation->getAsCString() << "\n");

    // Needs CString for comparison to strip extract null byte character.
    if (Annotation->getAsCString().compare("jit"))
      continue;

    auto &FnRecords = Records[Fn];

    if (Entry->getOperand(4)->isNullValue()) {
      FnRecords = {};
      continue;
    }

    DEBUG(Logger::logs("proteus-pass")
          << "AnnotArgs " << *Entry->getOperand(4)->getOperand(0) << "\n");
    DEBUG(Logger::logs("proteus-pass")
          << "Type AnnotArgs "
          << *Entry->getOperand(4)->getOperand(0)->getType() << "\n");
    auto *AnnotArgs = cast<ConstantStruct>(Entry->getOperand(4)->getOperand(0));

    SmallVector<AnnotationRecord, 8> ParsedRecords;
    auto InsertRecord = [&ParsedRecords](const AnnotationRecord &R) {
      addRecord(ParsedRecords, R);
    };

    for (unsigned int J = 0; J < AnnotArgs->getNumOperands(); ++J) {
      Constant *C = AnnotArgs->getOperand(J)->stripPointerCasts();
      // We parse either numeric arguments in short form or the key-value
      // pairs in long form.
      if (isa<ConstantInt>(C)) {
        auto *Index = cast<ConstantInt>(AnnotArgs->getOperand(J));
        // We subtract 1 to convert to 0-start index.
        size_t ArgNo = Index->getValue().getZExtValue() - 1;
        if (ArgNo >= Fn->arg_size())
          reportFatalError("Expected ArgNo (0-index) " + std::to_string(ArgNo) +
                           " < arg_size " + std::to_string(Fn->arg_size()) +
                           " for function " + Fn->getName());

        RuntimeConstantType RCType =
            convertTypeToRuntimeConstantType(Fn->getArg(ArgNo)->getType());
        if (!isScalarRuntimeConstantType(RCType))
          reportFatalError(
              "Expected scalar type for attribute annotation, found " +
              toString(RCType));

        InsertRecord(makeScalarRecord(RCType, static_cast<int32_t>(ArgNo)));
      } else {
        auto *CDA = dyn_cast<ConstantDataArray>(C->getOperand(0));
        if (!CDA)
          reportFatalError("Expected constant data array string");

        StringRef RCDictStr = CDA->getAsCString();
        auto ExpectedRCDict = json::parse(RCDictStr);
        if (auto E = ExpectedRCDict.takeError())
          reportFatalError("Failed to parse runtime constant info json dict");

        json::Value RCDictV = *ExpectedRCDict;
        json::Object *RCDict = RCDictV.getAsObject();

        // Parse 'arg' and 'type' keys common across all runtime constant info
        // types.
        auto OptArgNo = RCDict->getInteger("arg");
        if (!OptArgNo)
          reportFatalError(
              "Expected 'arg' key in runtime constant info json dict");
        // We subtract 1 to convert to 0-start index.
        int32_t ArgNo = *OptArgNo - 1;

        auto OptRCType = RCDict->getInteger("type");
        if (!OptRCType) {
          // Auto-detect type for a scalar argument.
          Type *ArgType = Fn->getArg(ArgNo)->getType();
          if (ArgType->isPointerTy())
            reportFatalError(
                "Cannot auto-detect runtime type from argument "
                "LLVM type because it is a pointer. Expected 'type' key in "
                "runtime constant info json dict");
          OptRCType = convertTypeToRuntimeConstantType(ArgType);
        }
        RuntimeConstantType RCType =
            static_cast<RuntimeConstantType>(*OptRCType);

        if (RCType == RuntimeConstantType::OBJECT) {
          json::Object *JsonObjInfo = RCDict->getObject("objinfo");
          if (!JsonObjInfo)
            reportFatalError(
                "Expected 'objinfo' key for runtime constant object");
          InsertRecord(parseAttributeJsonObject(ArgNo, JsonObjInfo));
        } else if (RCType == RuntimeConstantType::ARRAY ||
                   RCType == RuntimeConstantType::STATIC_ARRAY) {
          json::Object *JsonArrInfo = RCDict->getObject("arrinfo");
          if (!JsonArrInfo)
            reportFatalError(
                "Expected 'objinfo' key for runtime constant object");
          InsertRecord(parseAttributeJsonArray(RCType, ArgNo, JsonArrInfo));
        } else if (RCType == RuntimeConstantType::VECTOR) {
          InsertRecord(createVectorRecord(Fn->getArg(ArgNo)));
        } else if (isScalarRuntimeConstantType(RCType)) {
          InsertRecord(makeScalarRecord(RCType, ArgNo));
        } else {
          reportFatalError("Unexpected runtime constant type: " +
                           std::to_string(static_cast<int32_t>(RCType)) +
                           " for function " + Fn->getName());
        }
      }
    }

    for (auto &R : ParsedRecords)
      addRecord(FnRecords, R);
  }
}

void AnnotationHandler::removeProteusLambdaAnnotations() {
  // Remove Proteus JIT global annotations after parsing.

  auto *GlobalAnnotations = M.getNamedGlobal("llvm.global.annotations");
  if (!GlobalAnnotations)
    return;

  Constant *Init = GlobalAnnotations->getInitializer();
  if (!Init)
    return;

  // Iterate over the annotations and keep only those that are not related to
  // proteus JIT.
  SmallVector<Constant *> KeepAnnotations;
  unsigned N = Init->getNumOperands();
  for (unsigned I = 0; I != N; ++I) {
    auto *Entry = dyn_cast<ConstantStruct>(Init->getOperand(I));
    if (!Entry) {
      DEBUG(Logger::logs("proteus-pass")
            << "Expected constant struct in global annotations, skipping null"
               "entry...\n");
      continue;
    }

    auto *Annotation =
        dyn_cast<ConstantDataArray>(Entry->getOperand(1)->getOperand(0));
    if (!Annotation)
      reportFatalError("Expected constant data array as annotation string");

    StringRef AStr = Annotation->getAsCString();
    if (AStr.contains("proteus.register_lambda_impl") ||
        AStr.contains("proteus.register_call") ||
        AStr.contains("proteus.wrapper_call"))
      continue;

    KeepAnnotations.push_back(cast<Constant>(Init->getOperand(I)));
  }

  GlobalAnnotations->eraseFromParent();

  if (KeepAnnotations.empty())
    return;

  // Create new llvm.global.annotations global variable with the remaining
  // annotations.
  ArrayType *AT =
      ArrayType::get(Types.GlobalAnnotationEltTy, KeepAnnotations.size());
  Constant *NewInit = ConstantArray::get(AT, KeepAnnotations);
  auto *AnnotationsGV = new GlobalVariable(M, NewInit->getType(), false,
                                           GlobalValue::AppendingLinkage,
                                           NewInit, "llvm.global.annotations");
  AnnotationsGV->setSection("llvm.metadata");
}

void AnnotationHandler::removeJitGlobalAnnotations() {
  // Remove Proteus JIT global annotations after parsing.

  auto *GlobalAnnotations = M.getNamedGlobal("llvm.global.annotations");
  if (!GlobalAnnotations)
    return;

  Constant *Init = GlobalAnnotations->getInitializer();
  if (!Init)
    return;

  // Iterate over the annotations and keep only those that are not related to
  // proteus JIT.
  SmallVector<Constant *> KeepAnnotations;
  unsigned N = Init->getNumOperands();
  for (unsigned I = 0; I != N; ++I) {
    auto *Entry = dyn_cast<ConstantStruct>(Init->getOperand(I));
    if (!Entry) {
      DEBUG(Logger::logs("proteus-pass")
            << "Expected constant struct in global annotations, skipping null"
               "entry...\n");
      continue;
    }

    auto *Annotation =
        dyn_cast<ConstantDataArray>(Entry->getOperand(1)->getOperand(0));
    if (!Annotation)
      reportFatalError("Expected constant data array as annotation string");

    StringRef AStr = Annotation->getAsCString();
    if (AStr == "jit")
      continue;

    KeepAnnotations.push_back(cast<Constant>(Init->getOperand(I)));
  }

  GlobalAnnotations->eraseFromParent();

  if (KeepAnnotations.empty())
    return;

  // Create new llvm.global.annotations global variable with the remaining
  // annotations.
  ArrayType *AT =
      ArrayType::get(Types.GlobalAnnotationEltTy, KeepAnnotations.size());
  Constant *NewInit = ConstantArray::get(AT, KeepAnnotations);
  auto *AnnotationsGV = new GlobalVariable(M, NewInit->getType(), false,
                                           GlobalValue::AppendingLinkage,
                                           NewInit, "llvm.global.annotations");
  AnnotationsGV->setSection("llvm.metadata");
}

} // namespace proteus
