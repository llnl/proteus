//===-- LambdaASTChecker.cpp - Validate Proteus lambda API use -----------===//
//
// Part of the Proteus Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/AST/ASTConsumer.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/Attr.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/Basic/Diagnostic.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Frontend/FrontendPluginRegistry.h"
#include "clang/Lex/Lexer.h"
#include "clang/Lex/PreprocessorOptions.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/FoldingSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/Path.h"

#include <algorithm>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

namespace {

bool isProteusFunction(const clang::CallExpr *Call, llvm::StringRef Name) {
  const clang::FunctionDecl *Callee = Call->getDirectCallee();
  return Callee && Callee->getQualifiedNameAsString() == Name;
}

const clang::Expr *ignoreTransparentExprs(const clang::Expr *Expr) {
  while (Expr) {
    const clang::Expr *Next = Expr->IgnoreParens();
    if (Next != Expr) {
      Expr = Next;
      continue;
    }
    if (const auto *E = llvm::dyn_cast<clang::CastExpr>(Expr))
      Next = E->getSubExpr();
    else if (const auto *E = llvm::dyn_cast<clang::ExprWithCleanups>(Expr))
      Next = E->getSubExpr();
    else if (const auto *E =
                 llvm::dyn_cast<clang::MaterializeTemporaryExpr>(Expr))
      Next = E->getSubExpr();
    else if (const auto *E = llvm::dyn_cast<clang::CXXBindTemporaryExpr>(Expr))
      Next = E->getSubExpr();
    if (Next == Expr)
      break;
    Expr = Next;
  }
  return Expr;
}

const clang::Expr *ignoreCaptureInitWrappers(const clang::Expr *Expr) {
  Expr = ignoreTransparentExprs(Expr);
  if (const auto *List = llvm::dyn_cast_or_null<clang::InitListExpr>(Expr);
      List && List->getNumInits() == 1)
    return ignoreTransparentExprs(List->getInit(0));
  return Expr;
}

bool isExternalLambdaReplacement(const clang::CallExpr *Call) {
  return isProteusFunction(Call,
                           "proteus::detail::__external_lambda_replacement");
}

// Replay validation retains both expressions in the same lexical context.
// Comparing canonical AST types here avoids type-name strings and allows us to
// distinguish captures of different variables with otherwise identical types.
// This is an interface check, not a host/device ABI compatibility proof.
void checkExternalLambdaReplacement(const clang::CallExpr *Call,
                                    clang::ASTContext &Context) {
  auto &Diagnostics = Context.getDiagnostics();
  const unsigned Invalid = Diagnostics.getCustomDiagID(
      clang::DiagnosticsEngine::Error,
      "external lambda validation requires two direct lambda expressions");
  if (Call->getNumArgs() != 2) {
    Diagnostics.Report(Call->getExprLoc(), Invalid);
    return;
  }
  const auto *Original = llvm::dyn_cast<clang::LambdaExpr>(
      ignoreTransparentExprs(Call->getArg(0)));
  const auto *Replacement = llvm::dyn_cast<clang::LambdaExpr>(
      ignoreTransparentExprs(Call->getArg(1)));
  if (!Original || !Replacement ||
      Call->getArg(0)->getType()->getAsCXXRecordDecl() !=
          Original->getLambdaClass() ||
      Call->getArg(1)->getType()->getAsCXXRecordDecl() !=
          Replacement->getLambdaClass()) {
    Diagnostics.Report(Call->getExprLoc(), Invalid);
    return;
  }

  const unsigned Mismatch = Diagnostics.getCustomDiagID(
      clang::DiagnosticsEngine::Error,
      "external lambda %0 does not match the original lambda");
  const unsigned Unsupported = Diagnostics.getCustomDiagID(
      clang::DiagnosticsEngine::Error,
      "external lambda validation does not support %0");
  const unsigned OriginalNote = Diagnostics.getCustomDiagID(
      clang::DiagnosticsEngine::Note, "original lambda is here");
  auto Report = [&](unsigned ID, llvm::StringRef What) {
    Diagnostics.Report(Replacement->getBeginLoc(), ID) << What;
    Diagnostics.Report(Original->getBeginLoc(), OriginalNote);
  };

  const auto *OriginalMethod = Original->getCallOperator();
  const auto *ReplacementMethod = Replacement->getCallOperator();
  if (Original->isGenericLambda() || Replacement->isGenericLambda() ||
      OriginalMethod->getType()->isDependentType() ||
      ReplacementMethod->getType()->isDependentType()) {
    Report(Unsupported, "generic or dependent lambda signatures");
    return;
  }

  if (!Context.hasSameType(OriginalMethod->getType(),
                           ReplacementMethod->getType()) ||
      OriginalMethod->isStatic() != ReplacementMethod->isStatic() ||
      OriginalMethod->isConsteval() != ReplacementMethod->isConsteval() ||
      OriginalMethod->isExplicitObjectMemberFunction() !=
          ReplacementMethod->isExplicitObjectMemberFunction()) {
    // Function types include parameter/return types, variadicness, method
    // qualifiers (mutable), calling convention, and noexcept in C++17.
    Report(Mismatch, "signature");
    return;
  }
  if (OriginalMethod->hasAttr<clang::CUDAHostAttr>() !=
          ReplacementMethod->hasAttr<clang::CUDAHostAttr>() ||
      OriginalMethod->hasAttr<clang::CUDADeviceAttr>() !=
          ReplacementMethod->hasAttr<clang::CUDADeviceAttr>()) {
    Report(Mismatch, "host/device attributes");
    return;
  }
  if (Original->getCaptureDefault() != Replacement->getCaptureDefault()) {
    Report(Mismatch, "capture default");
    return;
  }
  if (Original->capture_size() != Replacement->capture_size()) {
    Report(Mismatch, "capture count");
    return;
  }

  // Clang emits closure fields in capture order, including init-captures.
  // getCaptureFields() omits init-captures, so use the ordered fields directly.
  const auto *OriginalClass = Original->getLambdaClass();
  const auto *ReplacementClass = Replacement->getLambdaClass();
  if (std::distance(OriginalClass->field_begin(), OriginalClass->field_end()) !=
          Original->capture_size() ||
      std::distance(ReplacementClass->field_begin(),
                    ReplacementClass->field_end()) !=
          Replacement->capture_size()) {
    Report(Unsupported, "closures without one field per capture");
    return;
  }
  auto OriginalField = OriginalClass->field_begin();
  auto ReplacementField = ReplacementClass->field_begin();
  auto OriginalInit = Original->capture_init_begin();
  auto ReplacementInit = Replacement->capture_init_begin();
  for (unsigned I = 0; I < Original->capture_size(); ++I, ++OriginalField,
                ++ReplacementField, ++OriginalInit, ++ReplacementInit) {
    const auto &A = Original->capture_begin()[I];
    const auto &B = Replacement->capture_begin()[I];
    const std::string Slot = "capture " + std::to_string(I + 1);
    if (A.capturesVLAType() || B.capturesVLAType() || A.isPackExpansion() ||
        B.isPackExpansion()) {
      Report(Unsupported, "VLA or pack captures");
      return;
    }
    if (A.getCaptureKind() != B.getCaptureKind() ||
        A.isImplicit() != B.isImplicit()) {
      Report(Mismatch, Slot + " mode");
      return;
    }
    if (!Context.hasSameType((*OriginalField)->getType(),
                             (*ReplacementField)->getType())) {
      Report(Mismatch, Slot + " type");
      return;
    }
    if (!A.capturesVariable())
      continue; // this / *this: kind and field type were checked above.
    const auto *AVar = A.getCapturedVar();
    const auto *BVar = B.getCapturedVar();
    if (AVar->getName() != BVar->getName() ||
        AVar->isInitCapture() != BVar->isInitCapture() ||
        (!AVar->isInitCapture() &&
         AVar->getCanonicalDecl() != BVar->getCanonicalDecl())) {
      Report(Mismatch, Slot + " binding/order");
      return;
    }
    if (AVar->isInitCapture()) {
      // Initializers establish the captured values in the AOT executable.
      // A replacement such as [P = Y] cannot consume the old [P = X] closure.
      llvm::FoldingSetNodeID AProfile, BProfile;
      (*OriginalInit)->Profile(AProfile, Context, /*Canonical=*/true);
      (*ReplacementInit)->Profile(BProfile, Context, /*Canonical=*/true);
      if (AProfile != BProfile) {
        Report(Mismatch, Slot + " initializer");
        return;
      }
    }
  }
}

const clang::CXXRecordDecl *getCanonicalRecord(clang::QualType Type) {
  Type = Type.getNonReferenceType().getUnqualifiedType();
  if (const auto *Record = Type->getAsCXXRecordDecl())
    return Record->getCanonicalDecl();
  return nullptr;
}

bool isLambdaFunctorWrapper(const clang::CXXRecordDecl *Record) {
  const auto *Specialization =
      llvm::dyn_cast_or_null<clang::ClassTemplateSpecializationDecl>(Record);
  return Specialization &&
         Specialization->getSpecializedTemplate()->getQualifiedNameAsString() ==
             "proteus::detail::LambdaFunctorWrapper";
}

bool directlyReferencesTarget(
    const clang::Expr *Expr,
    const llvm::DenseSet<const clang::VarDecl *> &Targets) {
  Expr = ignoreTransparentExprs(Expr);
  const auto *Reference = llvm::dyn_cast_or_null<clang::DeclRefExpr>(Expr);
  const auto *Variable =
      Reference ? llvm::dyn_cast<clang::VarDecl>(Reference->getDecl())
                : nullptr;
  return Variable && Targets.contains(Variable->getCanonicalDecl());
}

bool takesAddressOfTarget(
    const clang::Expr *Expr,
    const llvm::DenseSet<const clang::VarDecl *> &Targets) {
  Expr = ignoreTransparentExprs(Expr);
  const auto *Operator = llvm::dyn_cast_or_null<clang::UnaryOperator>(Expr);
  return Operator && Operator->getOpcode() == clang::UO_AddrOf &&
         directlyReferencesTarget(Operator->getSubExpr(), Targets);
}

bool directlyWritesTarget(
    const clang::Expr *Expr,
    const llvm::DenseSet<const clang::VarDecl *> &Targets) {
  Expr = ignoreTransparentExprs(Expr);
  if (directlyReferencesTarget(Expr, Targets))
    return true;
  const auto *Dereference = llvm::dyn_cast_or_null<clang::UnaryOperator>(Expr);
  return Dereference && Dereference->getOpcode() == clang::UO_Deref &&
         takesAddressOfTarget(Dereference->getSubExpr(), Targets);
}

bool isMutableReference(clang::QualType Type) {
  if (!Type->isReferenceType())
    return false;
  return !Type.getNonReferenceType().isConstQualified();
}

bool isMutablePointer(clang::QualType Type) {
  return Type->isPointerType() && !Type->getPointeeType().isConstQualified();
}

const clang::VarDecl *getDirectReferencedVariable(const clang::Expr *Expr) {
  Expr = ignoreTransparentExprs(Expr);
  const auto *Reference = llvm::dyn_cast_or_null<clang::DeclRefExpr>(Expr);
  return Reference ? llvm::dyn_cast<clang::VarDecl>(Reference->getDecl())
                   : nullptr;
}

const clang::VarDecl *getAddressedVariable(const clang::Expr *Expr) {
  Expr = ignoreTransparentExprs(Expr);
  const auto *Operator = llvm::dyn_cast_or_null<clang::UnaryOperator>(Expr);
  if (!Operator || Operator->getOpcode() != clang::UO_AddrOf)
    return nullptr;
  return getDirectReferencedVariable(Operator->getSubExpr());
}

bool isPointerToLambdaFunctorWrapper(clang::QualType Type,
                                     unsigned MinimumDepth = 1) {
  unsigned Depth = 0;
  Type = Type.getNonReferenceType();
  while (Type->isPointerType()) {
    ++Depth;
    Type = Type->getPointeeType();
  }
  return Depth >= MinimumDepth &&
         isLambdaFunctorWrapper(getCanonicalRecord(Type));
}

class VariableReferenceVisitor
    : public clang::RecursiveASTVisitor<VariableReferenceVisitor> {
public:
  explicit VariableReferenceVisitor(const clang::VarDecl *Target)
      : Target(Target->getCanonicalDecl()) {}

  bool VisitDeclRefExpr(clang::DeclRefExpr *Reference) {
    const auto *Variable = llvm::dyn_cast<clang::VarDecl>(Reference->getDecl());
    Found |= Variable && Variable->getCanonicalDecl() == Target;
    return !Found;
  }

  bool found() const { return Found; }

private:
  const clang::VarDecl *Target;
  bool Found = false;
};

bool referencesVariable(const clang::Stmt *Statement,
                        const clang::VarDecl *Variable) {
  VariableReferenceVisitor Visitor(Variable);
  Visitor.TraverseStmt(const_cast<clang::Stmt *>(Statement));
  return Visitor.found();
}

class GlobalReferenceVisitor
    : public clang::RecursiveASTVisitor<GlobalReferenceVisitor> {
public:
  bool VisitDeclRefExpr(clang::DeclRefExpr *Reference) {
    const auto *Variable = llvm::dyn_cast<clang::VarDecl>(Reference->getDecl());
    Found |= Variable && Variable->hasGlobalStorage() &&
             !llvm::isa<clang::ParmVarDecl>(Variable);
    return !Found;
  }

  bool found() const { return Found; }

private:
  bool Found = false;
};

bool referencesGlobalStorage(const clang::Stmt *Statement) {
  GlobalReferenceVisitor Visitor;
  Visitor.TraverseStmt(const_cast<clang::Stmt *>(Statement));
  return Visitor.found();
}

struct ParameterEffects {
  bool Written = false;
  bool Escaped = false;
};

class ParameterEffectVisitor
    : public clang::RecursiveASTVisitor<ParameterEffectVisitor> {
public:
  ParameterEffectVisitor(const clang::ParmVarDecl *Parameter,
                         ParameterEffects &Effects)
      : Parameter(Parameter), Effects(Effects) {}

  bool VisitBinaryOperator(clang::BinaryOperator *Operator) {
    if (!Operator->isAssignmentOp())
      return true;
    if (referencesVariable(Operator->getLHS(), Parameter))
      Effects.Written = true;
    if (referencesVariable(Operator->getRHS(), Parameter) &&
        referencesGlobalStorage(Operator->getLHS()))
      Effects.Escaped = true;
    return true;
  }

  bool VisitUnaryOperator(clang::UnaryOperator *Operator) {
    if (Operator->isIncrementDecrementOp() &&
        referencesVariable(Operator->getSubExpr(), Parameter))
      Effects.Written = true;
    return true;
  }

private:
  const clang::ParmVarDecl *Parameter;
  ParameterEffects &Effects;
};

ParameterEffects getParameterEffects(const clang::FunctionDecl *Function,
                                     unsigned ParameterIndex) {
  ParameterEffects Effects;
  if (!Function || ParameterIndex >= Function->getNumParams())
    return Effects;
  if (const clang::FunctionDecl *Definition = Function->getDefinition()) {
    ParameterEffectVisitor Visitor(Definition->getParamDecl(ParameterIndex),
                                   Effects);
    Visitor.TraverseStmt(Definition->getBody());
  }
  return Effects;
}

// Launchers commonly erase a body object's type into a void* argument array.
// Follow local initializers so an opaque call cannot hide registered storage
// behind that array (or a local alias of it).
bool containsRegisteredStorage(
    clang::QualType Type, llvm::DenseSet<const clang::CXXRecordDecl *> &Seen) {
  Type = Type.getNonReferenceType();
  if (const auto *Array = llvm::dyn_cast<clang::ArrayType>(Type.getTypePtr()))
    return containsRegisteredStorage(Array->getElementType(), Seen);
  const auto *Record = getCanonicalRecord(Type);
  if (!Record || !Seen.insert(Record).second)
    return false;
  if (isLambdaFunctorWrapper(Record))
    return true;
  Record = Record->getDefinition();
  if (!Record)
    return false;
  for (const auto *Field : Record->fields())
    if (containsRegisteredStorage(Field->getType(), Seen))
      return true;
  for (const auto &Base : Record->bases())
    if (containsRegisteredStorage(Base.getType(), Seen))
      return true;
  return false;
}

bool referencesErasedRegisteredStorage(
    const clang::Expr *Expr, llvm::DenseSet<const clang::VarDecl *> &Seen) {
  Expr = ignoreTransparentExprs(Expr);
  if (!Expr)
    return false;
  if (const auto *Address = llvm::dyn_cast<clang::UnaryOperator>(Expr);
      Address && Address->getOpcode() == clang::UO_AddrOf) {
    llvm::DenseSet<const clang::CXXRecordDecl *> Records;
    if (containsRegisteredStorage(Address->getSubExpr()->getType(), Records))
      return true;
  }
  if (const auto *Variable = getDirectReferencedVariable(Expr);
      Variable && Seen.insert(Variable->getCanonicalDecl()).second &&
      Variable->hasInit())
    return referencesErasedRegisteredStorage(Variable->getInit(), Seen);
  // Do not inspect the implementation of calls that produce an argument.
  if (llvm::isa<clang::CallExpr>(Expr))
    return false;
  for (const auto *Child : Expr->children())
    if (const auto *ChildExpr = llvm::dyn_cast_or_null<clang::Expr>(Child);
        ChildExpr && referencesErasedRegisteredStorage(ChildExpr, Seen))
      return true;
  return false;
}

bool isDeviceRuntimeLaunch(const clang::FunctionDecl *Function) {
  if (!Function ||
      !Function->getDeclContext()->getRedeclContext()->isTranslationUnit() ||
      !Function->getIdentifier())
    return false;
  const auto Name = Function->getIdentifier()->getName();
  return Name == "hipLaunchKernel" || Name == "hipLaunchKernel_spt" ||
         Name == "cudaLaunchKernel" || Name == "cudaLaunchKernel_ptsz";
}

enum class StorageHazard : unsigned {
  MultipleCallWrites,
  TypeErasedSlot,
  EscapedSlot,
  MergedSlot,
  AmbiguousField,
  OpaqueCall,
};

class FunctionStorageHazardVisitor
    : public clang::RecursiveASTVisitor<FunctionStorageHazardVisitor> {
public:
  FunctionStorageHazardVisitor(clang::DiagnosticsEngine &Diagnostics,
                               unsigned MultipleCallWrites,
                               unsigned TypeErasedSlot, unsigned EscapedSlot,
                               unsigned OpaqueCall,
                               llvm::DenseSet<uint64_t> &Reported)
      : Diagnostics(Diagnostics), MultipleCallWrites(MultipleCallWrites),
        TypeErasedSlot(TypeErasedSlot), EscapedSlot(EscapedSlot),
        OpaqueCall(OpaqueCall), Reported(Reported) {}

  bool VisitCXXReinterpretCastExpr(clang::CXXReinterpretCastExpr *Cast) {
    if (isPointerToLambdaFunctorWrapper(Cast->getType(), 2))
      report(Cast->getExprLoc(), Cast->getSourceRange(),
             StorageHazard::TypeErasedSlot, TypeErasedSlot);
    return true;
  }

  bool VisitCallExpr(clang::CallExpr *Call) {
    const clang::FunctionDecl *Callee = Call->getDirectCallee();
    // The AOT pass consumes this marker without executing an opaque call.
    const bool IsRegistrationMarker =
        isProteusFunction(Call, "__proteus_take_address");
    if ((!Callee || (!Callee->hasBody() && !Callee->getBuiltinID())) &&
        !isDeviceRuntimeLaunch(Callee) &&
        !IsRegistrationMarker) {
      for (const auto *Argument : Call->arguments()) {
        auto Type = Argument->getType().getNonReferenceType();
        if (!Type->isPointerType())
          continue;
        while (Type->isPointerType())
          Type = Type->getPointeeType();
        if (!Type->isVoidType())
          continue;
        llvm::DenseSet<const clang::VarDecl *> Seen;
        if (referencesErasedRegisteredStorage(Argument, Seen)) {
          report(Call->getExprLoc(), Call->getSourceRange(),
                 StorageHazard::OpaqueCall, OpaqueCall);
          break;
        }
      }
    }
    if (!Callee)
      return true;
    const unsigned Count = std::min(Call->getNumArgs(), Callee->getNumParams());
    for (unsigned I = 0; I < Count; ++I) {
      const clang::VarDecl *Variable = getAddressedVariable(Call->getArg(I));
      if (!Variable || !isPointerToLambdaFunctorWrapper(Variable->getType()))
        continue;

      ParameterEffects Effects = getParameterEffects(Callee, I);
      if (Effects.Written && ++CallWrites[Variable->getCanonicalDecl()] == 2)
        report(Call->getExprLoc(), Call->getSourceRange(),
               StorageHazard::MultipleCallWrites, MultipleCallWrites);
      if (Effects.Escaped)
        report(Call->getExprLoc(), Call->getSourceRange(),
               StorageHazard::EscapedSlot, EscapedSlot);
    }
    return true;
  }

private:
  void report(clang::SourceLocation Location, clang::SourceRange Range,
              StorageHazard Hazard, unsigned Diagnostic) {
    const uint64_t Key =
        (static_cast<uint64_t>(Hazard) << 32) | Location.getRawEncoding();
    if (Reported.insert(Key).second)
      Diagnostics.Report(Location, Diagnostic) << Range;
  }

  clang::DiagnosticsEngine &Diagnostics;
  unsigned MultipleCallWrites;
  unsigned TypeErasedSlot;
  unsigned EscapedSlot;
  unsigned OpaqueCall;
  llvm::DenseSet<uint64_t> &Reported;
  llvm::DenseMap<const clang::VarDecl *, unsigned> CallWrites;
};

class ReturnStorageHazardVisitor
    : public clang::RecursiveASTVisitor<ReturnStorageHazardVisitor> {
public:
  bool VisitBinaryOperator(clang::BinaryOperator *Operator) {
    if (!Operator->isAssignmentOp())
      return true;
    if (const clang::VarDecl *Variable =
            getDirectReferencedVariable(Operator->getLHS()))
      ++Assignments[Variable->getCanonicalDecl()];
    return true;
  }

  bool VisitReturnStmt(clang::ReturnStmt *Return) {
    Returns.push_back(Return);
    return true;
  }

  llvm::DenseMap<const clang::VarDecl *, unsigned> Assignments;
  llvm::SmallVector<clang::ReturnStmt *, 4> Returns;
};
class CaptureMutationVisitor
    : public clang::RecursiveASTVisitor<CaptureMutationVisitor> {
public:
  CaptureMutationVisitor(const llvm::DenseSet<const clang::VarDecl *> &Targets,
                         llvm::SmallVectorImpl<clang::SourceRange> &Mutations)
      : Targets(Targets), Mutations(Mutations) {}

  bool VisitBinaryOperator(clang::BinaryOperator *Operator) {
    if (!Operator->isAssignmentOp())
      return true;
    if (directlyWritesTarget(Operator->getLHS(), Targets) ||
        (isMutablePointer(Operator->getLHS()->getType()) &&
         takesAddressOfTarget(Operator->getRHS(), Targets)))
      Mutations.push_back(Operator->getSourceRange());
    return true;
  }

  bool VisitUnaryOperator(clang::UnaryOperator *Operator) {
    if (Operator->isIncrementDecrementOp() &&
        directlyReferencesTarget(Operator->getSubExpr(), Targets))
      Mutations.push_back(Operator->getSourceRange());
    return true;
  }

  bool VisitVarDecl(clang::VarDecl *Variable) {
    if (!Variable->hasInit())
      return true;
    clang::QualType Type = Variable->getType();
    if (isMutableReference(Type) &&
        directlyReferencesTarget(Variable->getInit(), Targets))
      Mutations.push_back(Variable->getSourceRange());
    else if (isMutablePointer(Type) &&
             takesAddressOfTarget(Variable->getInit(), Targets))
      Mutations.push_back(Variable->getSourceRange());
    return true;
  }

  bool VisitCallExpr(clang::CallExpr *Call) {
    const clang::FunctionDecl *Callee = Call->getDirectCallee();
    if (!Callee)
      return true;
    // Member operator calls pass the object as argument 0, ahead of the
    // parameters.
    const auto *Method = llvm::dyn_cast<clang::CXXMethodDecl>(Callee);
    const unsigned FirstArgument =
        llvm::isa<clang::CXXOperatorCallExpr>(Call) && Method &&
                Method->isImplicitObjectMemberFunction()
            ? 1
            : 0;
    const unsigned Count =
        std::min(Call->getNumArgs() - FirstArgument, Callee->getNumParams());
    for (unsigned I = 0; I < Count; ++I) {
      const clang::Expr *Argument = Call->getArg(I + FirstArgument);
      clang::QualType ParameterType = Callee->getParamDecl(I)->getType();
      if ((isMutableReference(ParameterType) &&
           directlyReferencesTarget(Argument, Targets)) ||
          (isMutablePointer(ParameterType) &&
           takesAddressOfTarget(Argument, Targets)))
        Mutations.push_back(Argument->getSourceRange());
    }
    return true;
  }

  bool VisitCXXConstructExpr(clang::CXXConstructExpr *ConstructorCall) {
    const clang::CXXConstructorDecl *Constructor =
        ConstructorCall->getConstructor();
    const unsigned Count =
        std::min(ConstructorCall->getNumArgs(), Constructor->getNumParams());
    for (unsigned I = 0; I < Count; ++I) {
      const clang::Expr *Argument = ConstructorCall->getArg(I);
      clang::QualType ParameterType = Constructor->getParamDecl(I)->getType();
      if ((isMutableReference(ParameterType) &&
           directlyReferencesTarget(Argument, Targets)) ||
          (isMutablePointer(ParameterType) &&
           takesAddressOfTarget(Argument, Targets)))
        Mutations.push_back(Argument->getSourceRange());
    }
    return true;
  }

private:
  const llvm::DenseSet<const clang::VarDecl *> &Targets;
  llvm::SmallVectorImpl<clang::SourceRange> &Mutations;
};

class LambdaVisitor : public clang::RecursiveASTVisitor<LambdaVisitor> {
public:
  bool shouldVisitTemplateInstantiations() const { return true; }

  // Only instantiations show which closure types reach register_lambda, so
  // template patterns are skipped.
  bool TraverseDecl(clang::Decl *Decl) {
    if (const auto *Context = llvm::dyn_cast_or_null<clang::DeclContext>(Decl);
        Context && Context->isDependentContext())
      return true;
    return RecursiveASTVisitor::TraverseDecl(Decl);
  }

  bool VisitFunctionDecl(clang::FunctionDecl *Function) {
    if (Function->hasBody())
      Functions.push_back(Function);
    return true;
  }

  bool VisitLambdaExpr(clang::LambdaExpr *Lambda) {
    Lambdas.push_back(Lambda);
    return true;
  }

  bool VisitCallExpr(clang::CallExpr *Call) {
    if (isProteusFunction(Call, "proteus::jit_variable"))
      JitVariableCalls.push_back(Call);
    else if (isExternalLambdaReplacement(Call))
      ExternalLambdaReplacementCalls.push_back(Call);
    else if (isProteusFunction(Call, "proteus::external_lambda") &&
             Call->getNumArgs() == 3) {
      ExternalLambdaCalls.push_back(Call);
      recordRegisteredArgument(Call->getArg(1));
    } else if (isProteusFunction(Call, "proteus::register_lambda") &&
               Call->getNumArgs() != 0 && !Call->getArg(0)->isTypeDependent()) {
      RegisterLambdaCalls.push_back(Call);
      recordRegisteredArgument(Call->getArg(0));
    }
    return true;
  }

  llvm::SmallVector<clang::LambdaExpr *, 16> Lambdas;
  llvm::SmallVector<clang::FunctionDecl *, 32> Functions;
  llvm::SmallVector<clang::CallExpr *, 16> JitVariableCalls;
  llvm::SmallVector<clang::CallExpr *, 16> RegisterLambdaCalls;
  llvm::SmallVector<clang::CallExpr *, 4> ExternalLambdaReplacementCalls;
  llvm::SmallVector<clang::CallExpr *, 4> ExternalLambdaCalls;
  llvm::DenseSet<const clang::LambdaExpr *> DirectlyRegisteredLambdas;
  llvm::DenseSet<unsigned> DirectlyRegisteredLambdaLocations;
  llvm::DenseSet<const clang::CXXRecordDecl *> RegisteredLambdaTypes;

private:
  void recordRegisteredArgument(const clang::Expr *Argument) {
    Argument = ignoreTransparentExprs(Argument);
    if (const auto *Call = llvm::dyn_cast<clang::CallExpr>(Argument);
        Call && isExternalLambdaReplacement(Call)) {
      // Both expressions stand for the same registered lambda during the
      // syntax-only validation pass. Preserve jit_variable checks on both.
      for (const auto *Arg : Call->arguments())
        recordRegisteredArgument(Arg);
    }
    if (const auto *Lambda = llvm::dyn_cast<clang::LambdaExpr>(Argument)) {
      DirectlyRegisteredLambdas.insert(Lambda);
      DirectlyRegisteredLambdaLocations.insert(
          Lambda->getBeginLoc().getRawEncoding());
    }
    if (const auto *Record = getCanonicalRecord(Argument->getType());
        Record && Record->isLambda())
      RegisteredLambdaTypes.insert(Record);
  }
};

class LambdaASTConsumer : public clang::ASTConsumer {
public:
  explicit LambdaASTConsumer(clang::CompilerInstance &CI,
                             bool CaptureReplaySource = true)
      : CI(CI), CaptureReplaySource(CaptureReplaySource) {}

  bool HandleTopLevelDecl(clang::DeclGroupRef Group) override {
    if (!CaptureReplaySource)
      return true;
    LambdaVisitor Visitor;
    for (auto *D : Group)
      Visitor.TraverseDecl(D);
    for (auto *Call : Visitor.ExternalLambdaCalls)
      captureReplaySource(Call);
    return true;
  }

  void HandleTranslationUnit(clang::ASTContext &Context) override {
    LambdaVisitor Visitor;
    Visitor.TraverseDecl(Context.getTranslationUnitDecl());

    if (CaptureReplaySource)
      for (auto *Call : Visitor.ExternalLambdaCalls)
        captureReplaySource(Call);

    for (const auto *Call : Visitor.ExternalLambdaReplacementCalls)
      checkExternalLambdaReplacement(Call, Context);

    llvm::DenseMap<const clang::CallExpr *, const clang::LambdaExpr *>
        CaptureInitializers;
    llvm::DenseMap<const clang::CallExpr *, clang::QualType> CaptureTypes;
    llvm::DenseMap<const clang::LambdaExpr *,
                   llvm::SmallVector<const clang::VarDecl *, 4>>
        JitCaptureVariables;
    for (const clang::LambdaExpr *Lambda : Visitor.Lambdas) {
      auto Init = Lambda->capture_init_begin();
      for (const clang::LambdaCapture &Capture : Lambda->captures()) {
        const clang::Expr *CaptureInit = *Init++;
        if (!Capture.capturesVariable() ||
            !Capture.getCapturedVar()->isInitCapture())
          continue;
        clang::QualType CaptureType = CaptureInit->getType();
        CaptureInit = ignoreCaptureInitWrappers(CaptureInit);
        const auto *Call = llvm::dyn_cast_or_null<clang::CallExpr>(CaptureInit);
        if (Call && isProteusFunction(Call, "proteus::jit_variable")) {
          CaptureInitializers.try_emplace(Call, Lambda);
          CaptureTypes.try_emplace(Call, CaptureType);
          JitCaptureVariables[Lambda].push_back(llvm::cast<clang::VarDecl>(
              Capture.getCapturedVar()->getCanonicalDecl()));
        }
      }
    }

    clang::DiagnosticsEngine &Diagnostics = CI.getDiagnostics();
    const unsigned InvalidUse = Diagnostics.getCustomDiagID(
        clang::DiagnosticsEngine::Error,
        "proteus::jit_variable must be used directly as a lambda "
        "init-capture initializer");
    const unsigned Unregistered = Diagnostics.getCustomDiagID(
        clang::DiagnosticsEngine::Error,
        "lambda containing proteus::jit_variable must be registered with "
        "proteus::register_lambda");
    const unsigned UnsupportedType = Diagnostics.getCustomDiagID(
        clang::DiagnosticsEngine::Error,
        "proteus::jit_variable does not support capture type %0");
    const unsigned InvalidRegisterArgument = Diagnostics.getCustomDiagID(
        clang::DiagnosticsEngine::Error,
        "proteus::register_lambda requires a lambda closure object");
    const unsigned AlreadyRegistered = Diagnostics.getCustomDiagID(
        clang::DiagnosticsEngine::Error,
        "a lambda returned by proteus::register_lambda cannot be registered "
        "again");
    const unsigned MutatedCapture = Diagnostics.getCustomDiagID(
        clang::DiagnosticsEngine::Error,
        "proteus::jit_variable capture must remain read-only");
    const unsigned MultipleCallWrites = Diagnostics.getCustomDiagID(
        clang::DiagnosticsEngine::Error,
        "registered lambda pointer slot cannot be overwritten by multiple "
        "function calls");
    const unsigned TypeErasedSlot = Diagnostics.getCustomDiagID(
        clang::DiagnosticsEngine::Error,
        "registered lambda pointer slots cannot be accessed through "
        "type-erased byte offsets");
    const unsigned EscapedSlot = Diagnostics.getCustomDiagID(
        clang::DiagnosticsEngine::Error,
        "registered lambda pointer slot cannot escape to global storage");
    const unsigned MergedSlot = Diagnostics.getCustomDiagID(
        clang::DiagnosticsEngine::Error,
        "registered lambda pointer slot cannot be selected from multiple "
        "control-flow assignments");
    const unsigned AmbiguousField = Diagnostics.getCustomDiagID(
        clang::DiagnosticsEngine::Error,
        "registered lambda pointer slot cannot be selected from different "
        "aggregate fields at runtime");
    const unsigned OpaqueCall = Diagnostics.getCustomDiagID(
        clang::DiagnosticsEngine::Error,
        "registered lambda storage cannot be passed to an opaque call whose "
        "memory effects cannot be checked");

    llvm::DenseSet<uint64_t> ReportedStorageHazards;
    for (clang::FunctionDecl *Function : Visitor.Functions) {
      FunctionStorageHazardVisitor StorageVisitor(
          Diagnostics, MultipleCallWrites, TypeErasedSlot, EscapedSlot, OpaqueCall,
          ReportedStorageHazards);
      StorageVisitor.TraverseStmt(Function->getBody());

      if (!isPointerToLambdaFunctorWrapper(Function->getReturnType(), 2))
        continue;

      ReturnStorageHazardVisitor ReturnVisitor;
      ReturnVisitor.TraverseStmt(Function->getBody());
      llvm::DenseSet<const clang::ValueDecl *> ReturnedMembers;
      for (clang::ReturnStmt *Return : ReturnVisitor.Returns) {
        const clang::Expr *Returned = Return->getRetValue();
        if (!Returned)
          continue;
        if (const clang::VarDecl *Variable =
                getDirectReferencedVariable(Returned)) {
          if (ReturnVisitor.Assignments.lookup(Variable->getCanonicalDecl()) >=
              2)
            reportStorageHazard(Diagnostics, ReportedStorageHazards,
                                Return->getReturnLoc(),
                                Return->getSourceRange(),
                                StorageHazard::MergedSlot, MergedSlot);
        }

        Returned = ignoreTransparentExprs(Returned);
        if (const auto *Address =
                llvm::dyn_cast_or_null<clang::UnaryOperator>(Returned);
            Address && Address->getOpcode() == clang::UO_AddrOf)
          Returned = ignoreTransparentExprs(Address->getSubExpr());
        const auto *Member =
            llvm::dyn_cast_or_null<clang::MemberExpr>(Returned);
        if (!Member)
          continue;
        const clang::ValueDecl *MemberDeclaration = Member->getMemberDecl();
        if (!ReturnedMembers.empty() &&
            !ReturnedMembers.contains(MemberDeclaration))
          reportStorageHazard(Diagnostics, ReportedStorageHazards,
                              Return->getReturnLoc(), Return->getSourceRange(),
                              StorageHazard::AmbiguousField, AmbiguousField);
        ReturnedMembers.insert(MemberDeclaration);
      }
    }

    for (const clang::CallExpr *Call : Visitor.RegisterLambdaCalls) {
      const clang::Expr *Argument = Call->getArg(0);
      const auto *Record = getCanonicalRecord(Argument->getType());
      if (isLambdaFunctorWrapper(Record))
        Diagnostics.Report(Argument->getExprLoc(), AlreadyRegistered)
            << Argument->getSourceRange();
      else if (!Record || !Record->isLambda())
        Diagnostics.Report(Argument->getExprLoc(), InvalidRegisterArgument)
            << Argument->getSourceRange();
    }

    for (const auto &Entry : JitCaptureVariables) {
      llvm::DenseSet<const clang::VarDecl *> Targets;
      Targets.insert(Entry.second.begin(), Entry.second.end());
      llvm::SmallVector<clang::SourceRange, 4> Mutations;
      CaptureMutationVisitor MutationVisitor(Targets, Mutations);
      MutationVisitor.TraverseStmt(Entry.first->getBody());
      for (clang::SourceRange Range : Mutations)
        Diagnostics.Report(Range.getBegin(), MutatedCapture) << Range;
    }

    for (const clang::CallExpr *Call : Visitor.JitVariableCalls) {
      // Dependent template patterns are checked when their specializations are
      // instantiated, once both the closure and captured value types are known.
      if (Call->isTypeDependent())
        continue;

      auto CaptureIt = CaptureInitializers.find(Call);
      if (CaptureIt == CaptureInitializers.end()) {
        Diagnostics.Report(Call->getExprLoc(), InvalidUse)
            << Call->getSourceRange();
        continue;
      }

      const clang::LambdaExpr *Lambda = CaptureIt->second;
      const auto *LambdaType = Lambda->getLambdaClass()->getCanonicalDecl();
      if (!Visitor.DirectlyRegisteredLambdas.contains(Lambda) &&
          !Visitor.DirectlyRegisteredLambdaLocations.contains(
              Lambda->getBeginLoc().getRawEncoding()) &&
          !Visitor.RegisteredLambdaTypes.contains(LambdaType)) {
        Diagnostics.Report(Call->getExprLoc(), Unregistered)
            << Lambda->getSourceRange();
      }

      clang::QualType Type = CaptureTypes.lookup(Call).getUnqualifiedType();
      if (!isSupportedRuntimeConstantType(Type, Context))
        Diagnostics.Report(Call->getExprLoc(), UnsupportedType)
            << Type << Call->getSourceRange();
    }
  }

private:
  void captureReplaySource(clang::CallExpr *Call) {
    if (!llvm::isa<clang::CXXDefaultArgExpr>(Call->getArg(2)))
      return;
    if (!CaptureAttempts.insert(Call).second)
      return;
    auto &Context = CI.getASTContext();
    auto &SM = CI.getSourceManager();
    const auto *Lambda = llvm::dyn_cast<clang::LambdaExpr>(
        ignoreTransparentExprs(Call->getArg(1)));
    auto Reject = [&](llvm::StringRef Message) {
      unsigned ID = CI.getDiagnostics().getCustomDiagID(
          clang::DiagnosticsEngine::Error, "proteus::external_lambda %0");
      CI.getDiagnostics().Report(Call->getExprLoc(), ID) << Message;
    };
    if (!Lambda || Lambda->getBeginLoc().isMacroID() ||
        Lambda->getEndLoc().isMacroID()) {
      Reject("requires a direct lambda expression outside macro expansions");
      return;
    }
    if (Lambda->isGenericLambda()) {
      Reject("does not support generic lambdas");
      return;
    }
    auto Begin = SM.getDecomposedLoc(Lambda->getBeginLoc());
    auto EndLoc = clang::Lexer::getLocForEndOfToken(Lambda->getEndLoc(), 0, SM,
                                                    Context.getLangOpts());
    auto End = SM.getDecomposedLoc(EndLoc);
    if (Begin.first != End.first) {
      Reject("requires a lambda contained in one source file");
      return;
    }
    auto Path = [&](clang::FileID FID) {
      llvm::SmallString<256> P(SM.getFileEntryRefForID(FID)->getName());
      llvm::sys::fs::make_absolute(P);
      llvm::sys::path::remove_dots(P, true);
      return P.str().str();
    };
    llvm::json::Object Replay;
    Replay["version"] = 1;
    Replay["main"] = Path(SM.getMainFileID());
    Replay["file"] = Path(Begin.first);
    Replay["source"] = SM.getBufferData(Begin.first).str();
    Replay["main-source"] = SM.getBufferData(SM.getMainFileID()).str();
    llvm::json::Object Files;
    for (auto It = SM.fileinfo_begin(); It != SM.fileinfo_end(); ++It) {
      auto FID = SM.translateFile(It->first);
      if (FID.isInvalid() || SM.isInSystemHeader(SM.getLocForStartOfFile(FID)))
        continue;
      Files[Path(FID)] = SM.getBufferData(FID).str();
    }
    Replay["files"] = std::move(Files);
    Replay["begin"] = Begin.second;
    Replay["end"] = End.second;
    auto BeginPresumed = SM.getPresumedLoc(Lambda->getBeginLoc());
    auto EndPresumed = SM.getPresumedLoc(EndLoc);
    Replay["presumed-file"] = BeginPresumed.getFilename();
    Replay["end-presumed-file"] = EndPresumed.getFilename();
    Replay["line"] = BeginPresumed.getLine();
    Replay["column"] = BeginPresumed.getColumn();
    Replay["end-line"] = EndPresumed.getLine();
    Replay["end-column"] = EndPresumed.getColumn();
    llvm::json::Array Args;
    for (const auto &Arg : CI.getInvocation().getCC1CommandLine())
      Args.push_back(Arg);
    Replay["cc1"] = std::move(Args);
    llvm::SmallString<256> CWD;
    llvm::sys::fs::current_path(CWD);
    Replay["cwd"] = CWD.str().str();
    std::string Text;
    llvm::raw_string_ostream OS(Text);
    OS << llvm::json::Value(std::move(Replay));
    auto Type = Context.getConstantArrayType(
        Context.CharTy.withConst(), llvm::APInt(64, Text.size() + 1), nullptr,
        clang::ArraySizeModifier::Normal, 0);
    auto *Literal = clang::StringLiteral::Create(
        Context, Text, clang::StringLiteralKind::Ordinary, false, Type,
        Call->getExprLoc());
    Call->setArg(2, clang::ImplicitCastExpr::Create(
                        Context,
                        Context.getPointerType(Context.CharTy.withConst()),
                        clang::CK_ArrayToPointerDecay, Literal, nullptr,
                        clang::VK_PRValue, clang::FPOptionsOverride()));
  }

  static void reportStorageHazard(clang::DiagnosticsEngine &Diagnostics,
                                  llvm::DenseSet<uint64_t> &Reported,
                                  clang::SourceLocation Location,
                                  clang::SourceRange Range,
                                  StorageHazard Hazard, unsigned Diagnostic) {
    const uint64_t Key =
        (static_cast<uint64_t>(Hazard) << 32) | Location.getRawEncoding();
    if (Reported.insert(Key).second)
      Diagnostics.Report(Location, Diagnostic) << Range;
  }

  static bool isSupportedRuntimeConstantType(clang::QualType Type,
                                             clang::ASTContext &Context) {
    if (Type->isPointerType() || Type->isBooleanType() ||
        (Type->isRealFloatingType() &&
         (Type->isSpecificBuiltinType(clang::BuiltinType::Float) ||
          Type->isSpecificBuiltinType(clang::BuiltinType::Double) ||
          Type->isSpecificBuiltinType(clang::BuiltinType::LongDouble))))
      return true;

    if (!Type->isIntegralOrEnumerationType())
      return false;
    const uint64_t Width = Context.getTypeSize(Type);
    return Width == 8 || Width == 32 || Width == 64;
  }

  clang::CompilerInstance &CI;
  bool CaptureReplaySource;
  llvm::DenseSet<const clang::CallExpr *> CaptureAttempts;
};

class LambdaASTCheckerAction : public clang::PluginASTAction {
protected:
  std::unique_ptr<clang::ASTConsumer>
  CreateASTConsumer(clang::CompilerInstance &CI, llvm::StringRef) override {
    return std::make_unique<LambdaASTConsumer>(CI);
  }

  bool ParseArgs(const clang::CompilerInstance &,
                 const std::vector<std::string> &) override {
    return true;
  }

  ActionType getActionType() override { return AddBeforeMainAction; }
};

} // namespace

#ifndef PROTEUS_AST_CHECKER_RUNTIME
static clang::FrontendPluginRegistry::Add<LambdaASTCheckerAction>
    X("proteus-lambda-checker", "validate Proteus lambda API usage");
#endif

namespace proteus {
std::unique_ptr<clang::ASTConsumer>
createLambdaASTConsumer(clang::CompilerInstance &CI, bool CaptureReplaySource) {
  return std::make_unique<LambdaASTConsumer>(CI, CaptureReplaySource);
}
} // namespace proteus
