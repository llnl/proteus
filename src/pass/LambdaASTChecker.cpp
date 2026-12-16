//===-- LambdaASTChecker.cpp - Validate Proteus lambda API use -----------===//
//
// Part of the Proteus Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/AST/ASTConsumer.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/RecordLayout.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/Basic/Builtins.h"
#include "clang/Basic/Diagnostic.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Frontend/FrontendPluginRegistry.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <functional>
#include <memory>
#include <optional>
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

// Whether Type is, or transitively holds by value, a registered lambda
// wrapper. This is the storage the kernel-arg analysis specializes from;
// envelopes and enclosing closures that capture a wrapper by value count.
bool typeContainsLambdaFunctorWrapper(clang::QualType Type, unsigned Depth = 0,
                                      bool FollowPointers = false) {
  if (Depth > 8)
    return false;
  Type = Type.getNonReferenceType();
  if (FollowPointers && Type->isPointerType())
    return typeContainsLambdaFunctorWrapper(Type->getPointeeType(), Depth + 1,
                                            true);
  if (const auto *Array = Type->getAsArrayTypeUnsafe())
    return typeContainsLambdaFunctorWrapper(Array->getElementType(), Depth + 1,
                                            FollowPointers);
  const clang::CXXRecordDecl *Record = getCanonicalRecord(Type);
  if (!Record)
    return false;
  if (isLambdaFunctorWrapper(Record))
    return true;
  if (!Record->hasDefinition())
    return false;
  for (const clang::CXXBaseSpecifier &Base : Record->bases())
    if (typeContainsLambdaFunctorWrapper(Base.getType(), Depth + 1,
                                         FollowPointers))
      return true;
  for (const clang::FieldDecl *Field : Record->fields())
    if (typeContainsLambdaFunctorWrapper(Field->getType(), Depth + 1,
                                         FollowPointers))
      return true;
  return false;
}

// Accept a placement destination only when it is rooted directly in an
// automatic object. A pointer variable, even a local one, may point to managed
// or otherwise externally accessible storage.
bool hasAutomaticPlacementStorage(const clang::Expr *Expr) {
  Expr = ignoreTransparentExprs(Expr);
  if (const auto *Address = llvm::dyn_cast_or_null<clang::UnaryOperator>(Expr);
      Address && Address->getOpcode() == clang::UO_AddrOf)
    return hasAutomaticPlacementStorage(Address->getSubExpr());
  if (const auto *Element =
          llvm::dyn_cast_or_null<clang::ArraySubscriptExpr>(Expr)) {
    if (Element->getType()->isPointerType())
      return false;
    return hasAutomaticPlacementStorage(Element->getBase());
  }
  if (const auto *Member = llvm::dyn_cast_or_null<clang::MemberExpr>(Expr)) {
    if (Member->getType()->isPointerType())
      return false;
    return hasAutomaticPlacementStorage(Member->getBase());
  }
  const auto *Reference = llvm::dyn_cast_or_null<clang::DeclRefExpr>(Expr);
  const auto *Variable =
      Reference ? llvm::dyn_cast<clang::VarDecl>(Reference->getDecl())
                : nullptr;
  return Variable && Variable->hasLocalStorage() &&
         !Variable->getType()->isPointerType() &&
         !Variable->getType()->isReferenceType();
}

// Destination of a memory intrinsic, resolved through the implicit void*
// decay: the pointee type plus the byte offset of the denoted lvalue within
// its outermost containing object (so &Envelope->Body yields Body's type at
// Body's offset inside Envelope, with the envelope as the root).
struct IntrinsicDestination {
  clang::QualType PointeeType; // type the pointer denotes
  clang::QualType RootType;    // outermost object the write lands in
  uint64_t OffsetInRoot = 0;   // byte offset of PointeeType within RootType
};

std::optional<IntrinsicDestination>
getIntrinsicDestination(const clang::Expr *Arg, clang::ASTContext &Context) {
  Arg = ignoreTransparentExprs(Arg);
  const clang::Expr *Lvalue = nullptr;
  if (const auto *AddrOf = llvm::dyn_cast_or_null<clang::UnaryOperator>(Arg);
      AddrOf && AddrOf->getOpcode() == clang::UO_AddrOf)
    Lvalue = ignoreTransparentExprs(AddrOf->getSubExpr());
  else if (Arg && Arg->getType()->isArrayType())
    Lvalue = Arg; // ignoreTransparentExprs removed the array-to-pointer decay.
  else if (Arg && Arg->getType()->isPointerType())
    return IntrinsicDestination{Arg->getType()->getPointeeType(),
                                Arg->getType()->getPointeeType(), 0};
  if (!Lvalue)
    return std::nullopt;

  // Accumulate member offsets and constant indices into known arrays. For an
  // unknown containing object, retain the destination's own typed extent.
  uint64_t OffsetBits = 0;
  const clang::Expr *Current = Lvalue;
  while (true) {
    Current = ignoreTransparentExprs(Current);
    if (const auto *Index =
            llvm::dyn_cast<clang::ArraySubscriptExpr>(Current)) {
      clang::Expr::EvalResult Result;
      const clang::Expr *Base = ignoreTransparentExprs(Index->getBase());
      if (!Base->getType()->isArrayType() ||
          !Index->getIdx()->EvaluateAsInt(Result, Context) ||
          Result.Val.getInt().isNegative())
        return IntrinsicDestination{Lvalue->getType(), Lvalue->getType(), 0};
      OffsetBits += Result.Val.getInt().getZExtValue() *
                    Context.getTypeSize(Index->getType());
      Current = Base;
      continue;
    }
    const auto *Member = llvm::dyn_cast<clang::MemberExpr>(Current);
    if (!Member)
      break;
    const auto *Field =
        llvm::dyn_cast<clang::FieldDecl>(Member->getMemberDecl());
    if (!Field)
      return IntrinsicDestination{Lvalue->getType(), Lvalue->getType(), 0};
    OffsetBits += Context.getFieldOffset(Field);
    Current = Member->getBase();
    if (Member->isArrow()) {
      // The root is the pointee of the base pointer; stop the walk here.
      return IntrinsicDestination{Lvalue->getType(),
                                  Current->getType()->getPointeeType(),
                                  OffsetBits / 8};
    }
  }
  return IntrinsicDestination{Lvalue->getType(),
                              ignoreTransparentExprs(Current)->getType(),
                              OffsetBits / 8};
}

// Check every wrapper intersected by a write. A whole-object copy may cover
// several wrappers; covering the first says nothing about a partial last one.
// Array elements repeat the same layout, so only the two boundary elements and
// one complete interior element need inspection, even for very large arrays.
bool violatesWrapperCopy(clang::QualType Type, clang::ASTContext &Context,
                         uint64_t ObjectBegin, uint64_t WriteBegin,
                         std::optional<uint64_t> WriteEnd, bool IsSet,
                         unsigned &Budget, unsigned Depth = 0) {
  Type = Type.getNonReferenceType();
  if (Type->isDependentType() || Type->isIncompleteType())
    return false;
  const auto *Record = getCanonicalRecord(Type);
  const auto *Array = Context.getAsConstantArrayType(Type);
  if (!Record && !Array)
    return false;
  uint64_t ObjectSize = Context.getTypeSizeInChars(Type).getQuantity();
  uint64_t ObjectEnd = ObjectBegin + ObjectSize;
  if (WriteBegin >= ObjectEnd || (WriteEnd && *WriteEnd <= ObjectBegin))
    return false;
  if (!IsSet && WriteEnd && WriteBegin <= ObjectBegin && *WriteEnd >= ObjectEnd)
    return false;
  if (!Budget || Depth >= 64)
    return true; // An incomplete check cannot certify a partial copy.
  --Budget;
  if (Record && isLambdaFunctorWrapper(Record))
    return true;
  auto Check = [&](clang::QualType Child, uint64_t Offset) {
    return violatesWrapperCopy(Child, Context, ObjectBegin + Offset, WriteBegin,
                               WriteEnd, IsSet, Budget, Depth + 1);
  };
  if (Array) {
    uint64_t ElementSize =
        Context.getTypeSizeInChars(Array->getElementType()).getQuantity();
    if (!ElementSize || !ObjectSize)
      return false;
    uint64_t First =
        (std::max(WriteBegin, ObjectBegin) - ObjectBegin) / ElementSize;
    uint64_t End = WriteEnd ? std::min(*WriteEnd, ObjectEnd) : ObjectEnd;
    uint64_t Last = (End - 1 - ObjectBegin) / ElementSize;
    return Check(Array->getElementType(), First * ElementSize) ||
           (Last != First &&
            Check(Array->getElementType(), Last * ElementSize)) ||
           (Last > First + 1 &&
            Check(Array->getElementType(), (First + 1) * ElementSize));
  }
  Record = Record->getDefinition();
  if (!Record)
    return false;
  const clang::ASTRecordLayout &Layout = Context.getASTRecordLayout(Record);
  for (const clang::CXXBaseSpecifier &Base : Record->bases()) {
    const auto *BaseDecl = getCanonicalRecord(Base.getType());
    uint64_t Offset = (Base.isVirtual() ? Layout.getVBaseClassOffset(BaseDecl)
                                        : Layout.getBaseClassOffset(BaseDecl))
                          .getQuantity();
    if (Check(Base.getType(), Offset))
      return true;
  }
  for (const clang::FieldDecl *Field : Record->fields())
    if (Check(Field->getType(), Context.getFieldOffset(Field) / 8))
      return true;
  return false;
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

// Whether Statement transitively contains exactly the given expression node.
class ExpressionSearchVisitor
    : public clang::RecursiveASTVisitor<ExpressionSearchVisitor> {
public:
  explicit ExpressionSearchVisitor(const clang::Expr *Target)
      : Target(Target) {}

  bool VisitStmt(clang::Stmt *Statement) {
    Found |= Statement == Target;
    return !Found;
  }

  bool found() const { return Found; }

private:
  const clang::Expr *Target;
  bool Found = false;
};

bool expressionContains(const clang::Expr *Haystack,
                        const clang::Expr *Needle) {
  ExpressionSearchVisitor Visitor(Needle);
  Visitor.TraverseStmt(const_cast<clang::Expr *>(Haystack));
  return Visitor.found();
}

class WrapperPointerTypeVisitor
    : public clang::RecursiveASTVisitor<WrapperPointerTypeVisitor> {
public:
  explicit WrapperPointerTypeVisitor(
      const llvm::DenseSet<const clang::VarDecl *> *Aliases = nullptr,
      std::function<bool(const clang::CallExpr *)> ReturnsPointerBits = {},
      bool TaggedThis = false)
      : Aliases(Aliases), ReturnsPointerBits(std::move(ReturnsPointerBits)),
        TaggedThis(TaggedThis) {}

  bool TraverseLambdaExpr(clang::LambdaExpr *Lambda) {
    // Pointer provenance in a closure comes from its captures. Walking the
    // body here is unnecessary and can recurse through deeply nested HIP/CAMP
    // templates when a launch argument contains a lambda expression.
    for (clang::Expr *CaptureInit : Lambda->capture_inits())
      if (!TraverseStmt(CaptureInit))
        return false;
    return true;
  }

  bool TraverseStmt(clang::Stmt *Statement) {
    // Publication tracks pointer values, not all computations that consume a
    // pointer. Keep explicit pointer-to-integer casts so address encoding does
    // not hide publication. Scalar calls use their return provenance below;
    // scalar loads and comparisons do not carry the address value.
    if (Aliases) {
      if (const auto *Expression =
              llvm::dyn_cast_or_null<clang::Expr>(Statement)) {
        clang::QualType Type = Expression->getType();
        bool Scalar = !Type->isPointerType() && !Type->isRecordType() &&
                      !Type->isArrayType();
        if (Scalar && llvm::isa<clang::CallExpr>(Expression)) {
          if (ReturnsPointerBits)
            Found |=
                ReturnsPointerBits(llvm::cast<clang::CallExpr>(Expression));
          return !Found;
        }
        if (Type->isBooleanType() ||
            llvm::isa<clang::UnaryExprOrTypeTraitExpr>(Expression) ||
            (Scalar && (llvm::isa<clang::MemberExpr>(Expression) ||
                        llvm::isa<clang::ArraySubscriptExpr>(Expression))))
          return true;
        if (const auto *Unary =
                llvm::dyn_cast<clang::UnaryOperator>(Expression))
          if (Scalar && Unary->getOpcode() == clang::UO_Deref)
            return true;
        if (auto *Binary = llvm::dyn_cast<clang::BinaryOperator>(Statement)) {
          if (Binary->isComparisonOp() || Binary->isLogicalOp() ||
              (Binary->getOpcode() == clang::BO_Sub &&
               Binary->getLHS()->getType()->isPointerType() &&
               Binary->getRHS()->getType()->isPointerType()))
            return true;
          if (Binary->getOpcode() == clang::BO_Comma)
            return TraverseStmt(Binary->getRHS());
        }
        if (auto *Conditional =
                llvm::dyn_cast<clang::ConditionalOperator>(Statement))
          return TraverseStmt(Conditional->getTrueExpr()) &&
                 TraverseStmt(Conditional->getFalseExpr());
      }
    }
    return RecursiveASTVisitor::TraverseStmt(Statement);
  }

  bool VisitDeclRefExpr(clang::DeclRefExpr *Reference) {
    const auto *Variable = llvm::dyn_cast<clang::VarDecl>(Reference->getDecl());
    Found |=
        Aliases && Variable && Aliases->contains(Variable->getCanonicalDecl());
    return !Found;
  }

  bool VisitCXXThisExpr(clang::CXXThisExpr *) {
    Found |= TaggedThis;
    return !Found;
  }

  bool VisitExpr(clang::Expr *Expression) {
    clang::QualType Type = Expression->getType();
    Found |= Type->isPointerType() &&
             typeContainsLambdaFunctorWrapper(Type->getPointeeType());
    return !Found;
  }

  bool found() const { return Found; }

private:
  const llvm::DenseSet<const clang::VarDecl *> *Aliases;
  std::function<bool(const clang::CallExpr *)> ReturnsPointerBits;
  bool TaggedThis;
  bool Found = false;
};

bool expressionContainsWrapperPointer(
    const clang::Expr *Expression,
    const llvm::DenseSet<const clang::VarDecl *> *Aliases = nullptr,
    std::function<bool(const clang::CallExpr *)> ReturnsPointerBits = {},
    bool TaggedThis = false) {
  WrapperPointerTypeVisitor Visitor(Aliases, std::move(ReturnsPointerBits),
                                    TaggedThis);
  Visitor.TraverseStmt(const_cast<clang::Expr *>(Expression));
  return Visitor.found();
}

bool referencesVariable(const clang::Stmt *Statement,
                        const clang::VarDecl *Variable) {
  VariableReferenceVisitor Visitor(Variable);
  Visitor.TraverseStmt(const_cast<clang::Stmt *>(Statement));
  return Visitor.found();
}

// Follow the storage expression, not index/offset computations. In particular,
// a global used to index a local array does not give that array global
// lifetime.
const clang::VarDecl *storageVariable(const clang::Expr *Expression) {
  Expression = ignoreTransparentExprs(Expression);
  if (const auto *Ref = llvm::dyn_cast<clang::DeclRefExpr>(Expression))
    return llvm::dyn_cast<clang::VarDecl>(Ref->getDecl());
  if (const auto *Member = llvm::dyn_cast<clang::MemberExpr>(Expression))
    return storageVariable(Member->getBase());
  if (const auto *Index = llvm::dyn_cast<clang::ArraySubscriptExpr>(Expression))
    return storageVariable(Index->getBase());
  if (const auto *Unary = llvm::dyn_cast<clang::UnaryOperator>(Expression))
    if (Unary->getOpcode() == clang::UO_Deref ||
        Unary->getOpcode() == clang::UO_AddrOf)
      return storageVariable(Unary->getSubExpr());
  if (const auto *Binary = llvm::dyn_cast<clang::BinaryOperator>(Expression)) {
    if (Binary->getOpcode() == clang::BO_Comma)
      return storageVariable(Binary->getRHS());
    if (Binary->isAdditiveOp()) {
      if (Binary->getLHS()->getType()->isPointerType())
        return storageVariable(Binary->getLHS());
      if (Binary->getRHS()->getType()->isPointerType())
        return storageVariable(Binary->getRHS());
    }
  }
  return nullptr;
}

bool referencesGlobalStorage(
    const clang::Expr *Expression,
    const llvm::DenseSet<const clang::VarDecl *> *GlobalAliases = nullptr,
    bool FollowPointer = false) {
  Expression = ignoreTransparentExprs(Expression);
  if (const auto *Conditional =
          llvm::dyn_cast<clang::ConditionalOperator>(Expression))
    return referencesGlobalStorage(Conditional->getTrueExpr(), GlobalAliases,
                                   FollowPointer) ||
           referencesGlobalStorage(Conditional->getFalseExpr(), GlobalAliases,
                                   FollowPointer);
  if (const auto *Member = llvm::dyn_cast<clang::MemberExpr>(Expression))
    return referencesGlobalStorage(Member->getBase(), GlobalAliases,
                                   Member->isArrow());
  if (const auto *Index = llvm::dyn_cast<clang::ArraySubscriptExpr>(Expression))
    return referencesGlobalStorage(Index->getBase(), GlobalAliases, true);
  if (const auto *Unary = llvm::dyn_cast<clang::UnaryOperator>(Expression)) {
    if (Unary->getOpcode() == clang::UO_Deref)
      return referencesGlobalStorage(Unary->getSubExpr(), GlobalAliases, true);
    if (Unary->getOpcode() == clang::UO_AddrOf)
      return referencesGlobalStorage(Unary->getSubExpr(), GlobalAliases, false);
  }
  if (const auto *Binary = llvm::dyn_cast<clang::BinaryOperator>(Expression)) {
    if (Binary->getOpcode() == clang::BO_Comma)
      return referencesGlobalStorage(Binary->getRHS(), GlobalAliases,
                                     FollowPointer);
    if (Binary->isAdditiveOp()) {
      if (Binary->getLHS()->getType()->isPointerType())
        return referencesGlobalStorage(Binary->getLHS(), GlobalAliases, true);
      if (Binary->getRHS()->getType()->isPointerType())
        return referencesGlobalStorage(Binary->getRHS(), GlobalAliases, true);
    }
  }
  const auto *Variable = storageVariable(Expression);
  if (!Variable)
    return false;
  if (Variable->hasGlobalStorage() && !llvm::isa<clang::ParmVarDecl>(Variable))
    return true;
  // A pointer variable referring to a global is still itself local. Consult
  // its pointee fact only when dereferencing it (or a reference variable).
  return GlobalAliases &&
         (FollowPointer || Variable->getType()->isReferenceType()) &&
         GlobalAliases->contains(Variable->getCanonicalDecl());
}

bool isMemoryCopy(const clang::CallExpr *Call) {
  const clang::FunctionDecl *Callee = Call->getDirectCallee();
  if (!Callee)
    return false;
  std::string QualifiedName = Callee->getQualifiedNameAsString();
  llvm::StringRef Name(QualifiedName);
  return Call->getNumArgs() >= 3 &&
         (Name == "memcpy" || Name == "memmove" || Name == "__builtin_memcpy" ||
          Name == "__builtin_memmove" || Name == "__builtin_memcpy_inline" ||
          Name == "std::memcpy" || Name == "std::memmove");
}

bool isRuntimeCopy(llvm::StringRef Name) {
  return Name == "cudaMemcpy" || Name == "cudaMemcpyAsync" ||
         Name == "hipMemcpy" || Name == "hipMemcpyAsync";
}

bool isSymbolCopy(llvm::StringRef Name) {
  return Name == "cudaMemcpyToSymbol" || Name == "cudaMemcpyToSymbolAsync" ||
         Name == "hipMemcpyToSymbol" || Name == "hipMemcpyToSymbolAsync";
}

bool isMappedPointerQuery(llvm::StringRef Name) {
  return Name == "cudaHostGetDevicePointer" ||
         Name == "hipHostGetDevicePointer";
}

bool hasUntypedKernelArguments(const clang::CallExpr *Call, unsigned Index) {
  if (Call->getNumArgs() <= Index)
    return false;
  clang::QualType ArgsType = Call->getArg(Index)->getType();
  return ArgsType->isPointerType() &&
         ArgsType->getPointeeType()->isVoidPointerType();
}

bool isRuntimeKernelLaunch(const clang::CallExpr *Call) {
  const clang::FunctionDecl *Callee = Call->getDirectCallee();
  if (!Callee || Call->getNumArgs() != 6)
    return false;
  std::string QualifiedName = Callee->getQualifiedNameAsString();
  llvm::StringRef Name(QualifiedName);
  if (Name != "cudaLaunchKernel" && Name != "hipLaunchKernel")
    return false;
  return hasUntypedKernelArguments(Call, 3);
}

bool isRajaHipKernelLaunch(const clang::CallExpr *Call) {
  const clang::FunctionDecl *Callee = Call->getDirectCallee();
  if (!Callee || Call->getNumArgs() != 7 ||
      Callee->getQualifiedNameAsString() != "RAJA::hip::launch")
    return false;
  return hasUntypedKernelArguments(Call, 3);
}

bool copyPublishesWrapperData(
    const clang::CallExpr *Call,
    const llvm::DenseSet<const clang::VarDecl *> &Sources,
    const llvm::DenseSet<const clang::VarDecl *> &GlobalAliases,
    std::function<bool(const clang::CallExpr *)> ReturnsPointerBits = {}) {
  const clang::FunctionDecl *Callee = Call->getDirectCallee();
  if (!Callee || Call->getNumArgs() < 2)
    return false;
  std::string QualifiedName = Callee->getQualifiedNameAsString();
  llvm::StringRef Name(QualifiedName);
  bool ToSymbol = Call->getNumArgs() >= 3 && isSymbolCopy(Name);
  bool OrdinaryCopy = Call->getNumArgs() >= 4 && isRuntimeCopy(Name);
  bool MemoryCopy = isMemoryCopy(Call);
  bool MappedPointer = Call->getNumArgs() >= 3 && isMappedPointerQuery(Name);
  if (!ToSymbol && !OrdinaryCopy && !MemoryCopy && !MappedPointer)
    return false;
  bool KnownCopyToHost = false;
  if (OrdinaryCopy && Call->getNumArgs() >= 4) {
    const auto *Kind = llvm::dyn_cast_or_null<clang::DeclRefExpr>(
        ignoreTransparentExprs(Call->getArg(3)));
    if (const auto *Enumerator =
            Kind ? llvm::dyn_cast<clang::EnumConstantDecl>(Kind->getDecl())
                 : nullptr) {
      llvm::StringRef Direction = Enumerator->getName();
      KnownCopyToHost = Direction == "cudaMemcpyHostToHost" ||
                        Direction == "cudaMemcpyDeviceToHost" ||
                        Direction == "hipMemcpyHostToHost" ||
                        Direction == "hipMemcpyDeviceToHost";
    }
  }
  bool GlobalDestination =
      referencesGlobalStorage(Call->getArg(0), &GlobalAliases, true);
  return (ToSymbol ||
          (OrdinaryCopy && (!KnownCopyToHost || GlobalDestination)) ||
          ((MemoryCopy || MappedPointer) && GlobalDestination)) &&
         expressionContainsWrapperPointer(Call->getArg(1), &Sources,
                                          std::move(ReturnsPointerBits));
}

bool hasModeledPublicationBehavior(const clang::CallExpr *Call) {
  const clang::FunctionDecl *Callee = Call->getDirectCallee();
  if (!Callee)
    return false;
  if (Callee->hasAttr<clang::ConstAttr>() || Callee->hasAttr<clang::PureAttr>())
    return true;
  std::string QualifiedName = Callee->getQualifiedNameAsString();
  llvm::StringRef Name(QualifiedName);
  // The marker observes an address; host registration maps an object but does
  // not publish its pointer into user-visible device storage. Copy operations
  // are handled by copyPublishesWrapperData and local transfer edges. A kernel
  // launch consumes its argument array to supply the kernel's explicit
  // arguments; it does not publish those addresses to device global storage.
  return (Name == "__proteus_take_address" && Call->getNumArgs() == 1) ||
         isRuntimeKernelLaunch(Call) || isRajaHipKernelLaunch(Call) ||
         isMemoryCopy(Call) ||
         (Call->getNumArgs() >= 3 &&
          (Name == "memset" || Name == "__builtin_memset" ||
           Name == "__builtin_memset_inline" || isSymbolCopy(Name) ||
           Name == "cudaHostRegister" || Name == "hipHostRegister" ||
           isMappedPointerQuery(Name))) ||
         (Call->getNumArgs() >= 4 && isRuntimeCopy(Name)) ||
         (Call->getNumArgs() >= 1 &&
          (Name == "cudaHostUnregister" || Name == "hipHostUnregister"));
}

bool returnsRuntimeStatus(const clang::CallExpr *Call) {
  const clang::FunctionDecl *Callee = Call->getDirectCallee();
  if (!Callee)
    return false;
  std::string QualifiedName = Callee->getQualifiedNameAsString();
  llvm::StringRef Name(QualifiedName);
  return isRuntimeKernelLaunch(Call) ||
         (Call->getNumArgs() >= 3 &&
          (Name == "cudaHostRegister" || Name == "hipHostRegister" ||
           Name == "cudaHostGetDevicePointer" ||
           Name == "hipHostGetDevicePointer" || isSymbolCopy(Name))) ||
         (Call->getNumArgs() >= 4 && isRuntimeCopy(Name)) ||
         (Call->getNumArgs() >= 1 &&
          (Name == "cudaHostUnregister" || Name == "hipHostUnregister"));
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

enum class StorageHazard : unsigned {
  MultipleCallWrites,
  TypeErasedSlot,
  EscapedSlot,
  MergedSlot,
  AmbiguousField,
  TypeErasedWrapperStorage,
  MemoryBuiltinOnWrapper,
  UnionOverWrapper,
};

class FunctionStorageHazardVisitor
    : public clang::RecursiveASTVisitor<FunctionStorageHazardVisitor> {
public:
  FunctionStorageHazardVisitor(clang::DiagnosticsEngine &Diagnostics,
                               unsigned MultipleCallWrites,
                               unsigned TypeErasedSlot, unsigned EscapedSlot,
                               unsigned TypeErasedWrapperStorage,
                               unsigned MemoryBuiltinOnWrapper,
                               llvm::DenseSet<uint64_t> &Reported)
      : Diagnostics(Diagnostics), MultipleCallWrites(MultipleCallWrites),
        TypeErasedSlot(TypeErasedSlot), EscapedSlot(EscapedSlot),
        TypeErasedWrapperStorage(TypeErasedWrapperStorage),
        MemoryBuiltinOnWrapper(MemoryBuiltinOnWrapper), Reported(Reported) {}

  bool VisitCastExpr(clang::CastExpr *Cast) {
    // Implicit conversions into builtin void* parameters are part of ordinary
    // whole-object memory operations. The erased-storage contract concerns an
    // explicit cast chosen by the source program (C-style, static, or
    // reinterpret cast).
    if (!llvm::isa<clang::ExplicitCastExpr>(Cast))
      return true;
    if (isPointerToLambdaFunctorWrapper(Cast->getType(), 2))
      report(Cast->getExprLoc(), Cast->getSourceRange(),
             StorageHazard::TypeErasedSlot, TypeErasedSlot);
    // Record explicit cast chains that erase wrapper-containing
    // storage into a mutable pointer. The cast alone is legal; only a write
    // through the erased pointer breaks the whole-object discipline. Search
    // the whole source expression so chains such as
    // static_cast<uint32_t *>(static_cast<void *>(&Copy)) stay tainted.
    clang::QualType Dest = Cast->getType();
    if (expressionContainsWrapperPointer(Cast->getSubExpr()) &&
        Dest->isPointerType() &&
        !typeContainsLambdaFunctorWrapper(
            Dest->getPointeeType().getNonReferenceType()) &&
        !Dest->getPointeeType().isConstQualified())
      ErasedWrapperCasts.push_back(Cast);
    return true;
  }

  // Collect assignments; the erased-pointer write scan runs after the
  // traversal (diagnoseErasedPointerWrites), because this visitor fires in
  // pre-order -- a cast inside this assignment's LHS has not been recorded
  // yet when the assignment itself is visited.
  bool VisitBinaryOperator(clang::BinaryOperator *Operator) {
    if (Operator->isAssignmentOp())
      Assignments.push_back(Operator);
    return true;
  }

  bool VisitUnaryOperator(clang::UnaryOperator *Operator) {
    if (Operator->isIncrementDecrementOp())
      Mutations.push_back(Operator);
    return true;
  }

  // A write whose destination goes through an erased pointer: *p = v or
  // p[i] = v where p is a recorded erased cast or a variable holding one.
  void diagnoseErasedPointerWrites() {
    // Variables initialized from an erased cast propagate its taint:
    // auto *Words = reinterpret_cast<...>(&Copy); Words[1] = ...;
    for (const clang::VarDecl *Variable : InitializedVariables) {
      if (Variable->getType().isConstQualified() ||
          !Variable->getType()->isPointerType() ||
          Variable->getType()->getPointeeType().isConstQualified())
        continue;
      for (const clang::CastExpr *Cast : ErasedWrapperCasts)
        if (expressionContains(Variable->getInit(), Cast))
          ErasedPointerVariables.insert(Variable->getCanonicalDecl());
    }
    for (const clang::BinaryOperator *Operator : Assignments) {
      if (writesThroughErasedPointer(Operator->getLHS()))
        report(Operator->getOperatorLoc(), Operator->getSourceRange(),
               StorageHazard::TypeErasedWrapperStorage,
               TypeErasedWrapperStorage);
    }
    for (const clang::UnaryOperator *Operator : Mutations)
      if (writesThroughErasedPointer(Operator->getSubExpr()))
        report(Operator->getOperatorLoc(), Operator->getSourceRange(),
               StorageHazard::TypeErasedWrapperStorage,
               TypeErasedWrapperStorage);
    for (const clang::CallExpr *Call : Calls) {
      const clang::FunctionDecl *Callee = Call->getDirectCallee();
      if (!Callee)
        continue;
      const unsigned Count =
          std::min(Call->getNumArgs(), Callee->getNumParams());
      for (unsigned I = 0; I < Count; ++I) {
        if (!isErasedPointerExpression(Call->getArg(I)))
          continue;
        bool Writes = false;
        const unsigned Builtin = Callee->getBuiltinID();
        if (I == 0 && (Builtin == clang::Builtin::BImemcpy ||
                       Builtin == clang::Builtin::BImemmove ||
                       Builtin == clang::Builtin::BImemset ||
                       Builtin == clang::Builtin::BI__builtin_memcpy ||
                       Builtin == clang::Builtin::BI__builtin_memmove ||
                       Builtin == clang::Builtin::BI__builtin_memset ||
                       Builtin == clang::Builtin::BI__builtin_memcpy_inline ||
                       Builtin == clang::Builtin::BI__builtin_memset_inline))
          Writes = true;
        else if (I < Callee->getNumParams() &&
                 Callee->getParamDecl(I)->getType()->isPointerType() &&
                 !Callee->getParamDecl(I)
                      ->getType()
                      ->getPointeeType()
                      .isConstQualified()) {
          const clang::FunctionDecl *Definition = Callee->getDefinition();
          Writes = !Definition || getParameterEffects(Definition, I).Written;
        }
        if (Writes)
          report(Call->getExprLoc(), Call->getSourceRange(),
                 StorageHazard::TypeErasedWrapperStorage,
                 TypeErasedWrapperStorage);
      }
    }
  }

  bool VisitDeclStmt(clang::DeclStmt *Stmt) {
    // Collected for the post-traversal scan: a variable's initializer may
    // contain a cast that has not been recorded yet in this pre-order visit.
    for (const clang::Decl *Decl : Stmt->decls())
      if (const auto *Variable = llvm::dyn_cast<clang::VarDecl>(Decl);
          Variable && Variable->hasInit())
        InitializedVariables.push_back(Variable);
    return true;
  }

  bool VisitCallExpr(clang::CallExpr *Call) {
    Calls.push_back(Call);
    const clang::FunctionDecl *Callee = Call->getDirectCallee();
    if (!Callee)
      return true;

    // Memory builtins writing into wrapper storage can bypass the closure's
    // whole-object copy discipline: a wrong length splices two sources into
    // one functor (the classic wrong-sizeof bug). Writes that provably cover
    // the whole wrapper, or provably miss it, are the discipline itself and
    // stay legal; only a PARTIAL overlap of the wrapper's bytes -- or an
    // overlap whose extent cannot be computed -- is diagnosed. Memset is
    // stricter: any overlap destroys registered-slot provenance.
    bool IsSet = false;
    switch (Callee->getBuiltinID()) {
    case clang::Builtin::BImemset:
    case clang::Builtin::BI__builtin_memset:
    case clang::Builtin::BI__builtin_memset_inline:
      IsSet = true;
      [[fallthrough]];
    case clang::Builtin::BImemcpy:
    case clang::Builtin::BImemmove:
    case clang::Builtin::BI__builtin_memcpy:
    case clang::Builtin::BI__builtin_memmove:
    case clang::Builtin::BI__builtin_memcpy_inline: {
      if (Call->getNumArgs() < 3)
        break;
      clang::ASTContext &Context = Callee->getASTContext();
      auto Destination = getIntrinsicDestination(Call->getArg(0), Context);
      if (!Destination)
        break;
      uint64_t WriteBegin = Destination->OffsetInRoot;
      clang::Expr::EvalResult Length;
      std::optional<uint64_t> WriteEnd;
      if (Call->getArg(2)->EvaluateAsInt(Length, Context)) {
        uint64_t Bytes = Length.Val.getInt().getZExtValue();
        if (!Bytes)
          break;
        if (Bytes <= UINT64_MAX - WriteBegin)
          WriteEnd = WriteBegin + Bytes;
      }
      unsigned Budget = 4096;
      if (violatesWrapperCopy(Destination->RootType, Context, 0, WriteBegin,
                              WriteEnd, IsSet, Budget))
        report(Call->getExprLoc(), Call->getSourceRange(),
               StorageHazard::MemoryBuiltinOnWrapper, MemoryBuiltinOnWrapper);
      break;
    }
    default:
      break;
    }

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
  bool isErasedPointerExpression(const clang::Expr *Expression) const {
    for (const clang::CastExpr *Cast : ErasedWrapperCasts)
      if (expressionContains(Expression, Cast))
        return true;
    for (const clang::VarDecl *Variable : ErasedPointerVariables)
      if (referencesVariable(Expression, Variable))
        return true;
    return false;
  }

  bool writesThroughErasedPointer(const clang::Expr *Lvalue) const {
    Lvalue = ignoreTransparentExprs(Lvalue);
    if (const auto *Array =
            llvm::dyn_cast_or_null<clang::ArraySubscriptExpr>(Lvalue))
      return isErasedPointerExpression(Array->getBase()) ||
             writesThroughErasedPointer(Array->getBase());
    if (const auto *Unary =
            llvm::dyn_cast_or_null<clang::UnaryOperator>(Lvalue)) {
      if (Unary->getOpcode() == clang::UO_Deref)
        return isErasedPointerExpression(Unary->getSubExpr()) ||
               writesThroughErasedPointer(Unary->getSubExpr());
      return false;
    }
    if (const auto *Member =
            llvm::dyn_cast_or_null<clang::MemberExpr>(Lvalue)) {
      if (Member->isArrow())
        return isErasedPointerExpression(Member->getBase()) ||
               writesThroughErasedPointer(Member->getBase());
      return writesThroughErasedPointer(Member->getBase());
    }
    return false;
  }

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
  unsigned TypeErasedWrapperStorage;
  unsigned MemoryBuiltinOnWrapper;
  llvm::DenseSet<uint64_t> &Reported;
  llvm::DenseMap<const clang::VarDecl *, unsigned> CallWrites;
  llvm::SmallVector<const clang::CastExpr *, 4> ErasedWrapperCasts;
  llvm::SmallPtrSet<const clang::VarDecl *, 4> ErasedPointerVariables;
  llvm::SmallVector<const clang::BinaryOperator *, 8> Assignments;
  llvm::SmallVector<const clang::UnaryOperator *, 8> Mutations;
  llvm::SmallVector<const clang::CallExpr *, 8> Calls;
  llvm::SmallVector<const clang::VarDecl *, 8> InitializedVariables;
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

// Follow only the data that can publish a registered closure pointer. The
// ordinary AST walk identifies typed sources; this walk supplies the missing
// local memory-copy and caller-to-formal edges for erased helper parameters.
struct VariableTransfer {
  const clang::VarDecl *Destination;
  const clang::Expr *Source;
};

class ReferencedVariables
    : public clang::RecursiveASTVisitor<ReferencedVariables> {
public:
  bool VisitDeclRefExpr(clang::DeclRefExpr *Reference) {
    if (const auto *Variable =
            llvm::dyn_cast<clang::VarDecl>(Reference->getDecl()))
      Values.insert(Variable->getCanonicalDecl());
    return true;
  }

  llvm::SmallPtrSet<const clang::VarDecl *, 8> Values;
};

template <typename CarriesData>
void closeVariableTransfers(llvm::ArrayRef<VariableTransfer> Transfers,
                            llvm::DenseSet<const clang::VarDecl *> &Tags,
                            CarriesData Carries) {
  llvm::DenseMap<const clang::VarDecl *, llvm::SmallVector<unsigned, 4>> Uses;
  llvm::SmallVector<const clang::VarDecl *, 32> Pending;
  for (const clang::VarDecl *Variable : Tags)
    Pending.push_back(Variable);
  auto Add = [&](const clang::VarDecl *Variable) {
    Variable = Variable->getCanonicalDecl();
    if (Tags.insert(Variable).second)
      Pending.push_back(Variable);
  };
  for (unsigned I = 0; I < Transfers.size(); ++I) {
    ReferencedVariables References;
    References.TraverseStmt(const_cast<clang::Expr *>(Transfers[I].Source));
    for (const clang::VarDecl *Variable : References.Values)
      Uses[Variable].push_back(I);
    if (Carries(Transfers[I].Source, Tags))
      Add(Transfers[I].Destination);
  }
  while (!Pending.empty()) {
    const clang::VarDecl *Variable = Pending.pop_back_val();
    for (unsigned I : Uses.lookup(Variable))
      if (Carries(Transfers[I].Source, Tags))
        Add(Transfers[I].Destination);
  }
}

class PublicationFlowStatements
    : public clang::RecursiveASTVisitor<PublicationFlowStatements> {
public:
  bool VisitVarDecl(clang::VarDecl *Variable) {
    if (Variable->hasInit())
      Initializers.push_back(Variable);
    return true;
  }
  bool VisitBinaryOperator(clang::BinaryOperator *Operator) {
    if (Operator->isAssignmentOp())
      Assignments.push_back(Operator);
    return true;
  }
  bool VisitCallExpr(clang::CallExpr *Call) {
    Calls.push_back(Call);
    return true;
  }
  bool VisitReturnStmt(clang::ReturnStmt *Return) {
    Returns.push_back(Return);
    return true;
  }

  llvm::SmallVector<const clang::VarDecl *, 16> Initializers;
  llvm::SmallVector<const clang::BinaryOperator *, 16> Assignments;
  llvm::SmallVector<const clang::CallExpr *, 16> Calls;
  llvm::SmallVector<const clang::ReturnStmt *, 4> Returns;
};

struct ActivePublicationFunction {
  llvm::SmallPtrSetImpl<const clang::FunctionDecl *> &Functions;
  const clang::FunctionDecl *Function;

  ~ActivePublicationFunction() { Functions.erase(Function); }
};

class PublicationFlow {
public:
  bool unresolvedCall() const { return UnresolvedCall; }

  const clang::Expr *
  find(const clang::FunctionDecl *Function,
       llvm::DenseSet<const clang::VarDecl *> Tags,
       llvm::DenseSet<const clang::VarDecl *> GlobalAliases) {
    const clang::FunctionDecl *Definition = Function->getDefinition();
    if (!Definition || !Definition->hasBody() ||
        !Active.insert(Definition->getCanonicalDecl()).second)
      return nullptr;
    ActivePublicationFunction ClearActive{Active,
                                          Definition->getCanonicalDecl()};
    PublicationFlowStatements Statements;
    Statements.TraverseStmt(const_cast<clang::Stmt *>(Definition->getBody()));
    auto Transfers = collectTransfers(Statements);
    closeVariableTransfers(
        Transfers, Tags, [this](const clang::Expr *Source, const auto &Known) {
          return carries(Source, Known);
        });

    for (const clang::BinaryOperator *Assignment : Statements.Assignments)
      if (referencesGlobalStorage(Assignment->getLHS(), &GlobalAliases) &&
          carries(Assignment->getRHS(), Tags))
        return Assignment;
    for (const clang::CallExpr *Call : Statements.Calls) {
      if (copyPublishesWrapperData(
              Call, Tags, GlobalAliases,
              [this, &Tags](const clang::CallExpr *Result) {
                return callReturnsPointerBits(Result, Tags);
              }))
        return Call;
      // Apply known call models before inspecting an available function body.
      // RAJA's HIP launcher is a host-side marshalling wrapper; recursively
      // tracing its CAMP error-reporting path otherwise mistakes its temporary
      // kernel argument array for a pointer publication.
      if (hasModeledPublicationBehavior(Call))
        continue;
      const clang::FunctionDecl *Callee = Call->getDirectCallee();
      if (!Callee || !Callee->hasBody()) {
        for (const clang::Expr *Argument : Call->arguments())
          if (carries(Argument, Tags)) {
            UnresolvedCall = true;
            return Call;
          }
        continue;
      }
      llvm::DenseSet<const clang::VarDecl *> Incoming;
      llvm::DenseSet<const clang::VarDecl *> IncomingGlobals = GlobalAliases;
      // A member operator call's argument zero is its implicit object, not
      // the first formal. Mapping it to a scalar formal taints ordinary
      // indices/status values with the wrapper pointer's provenance.
      const auto *Method = llvm::dyn_cast<clang::CXXMethodDecl>(Callee);
      unsigned FirstArgument = llvm::isa<clang::CXXOperatorCallExpr>(Call) &&
                                       Method &&
                                       Method->isImplicitObjectMemberFunction()
                                   ? 1
                                   : 0;
      unsigned Count =
          std::min(Call->getNumArgs() - FirstArgument, Callee->getNumParams());
      for (unsigned I = 0; I < Count; ++I) {
        const clang::Expr *Argument = Call->getArg(I + FirstArgument);
        const clang::ParmVarDecl *Formal = Callee->getParamDecl(I);
        if (referencesGlobalStorage(Argument, &GlobalAliases, true))
          IncomingGlobals.insert(Formal->getCanonicalDecl());
        // Typed formals are handled by the direct checker in their own body.
        if (!typeContainsLambdaFunctorWrapper(Formal->getType(), 0, true) &&
            carries(Argument, Tags))
          Incoming.insert(Formal->getCanonicalDecl());
      }
      if (!Incoming.empty() &&
          find(Callee, std::move(Incoming), std::move(IncomingGlobals)))
        return Call;
    }
    return nullptr;
  }

private:
  static llvm::SmallVector<VariableTransfer, 16>
  collectTransfers(const PublicationFlowStatements &Statements) {
    llvm::SmallVector<VariableTransfer, 16> Transfers;
    for (const clang::VarDecl *Variable : Statements.Initializers)
      Transfers.push_back({Variable, Variable->getInit()});
    for (const clang::BinaryOperator *Assignment : Statements.Assignments)
      if (const clang::VarDecl *Destination =
              storageVariable(Assignment->getLHS()))
        Transfers.push_back({Destination, Assignment->getRHS()});
    for (const clang::CallExpr *Call : Statements.Calls) {
      const clang::FunctionDecl *Callee = Call->getDirectCallee();
      bool TransfersPointer =
          isMemoryCopy(Call) ||
          (Callee && isMappedPointerQuery(Callee->getQualifiedNameAsString()));
      if (!TransfersPointer || Call->getNumArgs() < 2)
        continue;
      if (const clang::VarDecl *Destination = storageVariable(Call->getArg(0)))
        Transfers.push_back({Destination, Call->getArg(1)});
    }
    return Transfers;
  }

  bool carries(const clang::Expr *Expression,
               const llvm::DenseSet<const clang::VarDecl *> &Tags,
               bool TaggedThis = false) {
    return expressionContainsWrapperPointer(
        Expression, &Tags,
        [this, &Tags, TaggedThis](const clang::CallExpr *Call) {
          return callReturnsPointerBits(Call, Tags, TaggedThis);
        },
        TaggedThis);
  }

  bool callReturnsPointerBits(
      const clang::CallExpr *Call,
      const llvm::DenseSet<const clang::VarDecl *> &CallerTags,
      bool CallerThisTagged = false) {
    // These modeled runtime APIs report an error code; address transfer, if
    // any, occurs through their output arguments and is handled separately.
    if (returnsRuntimeStatus(Call))
      return false;
    const clang::FunctionDecl *Callee = Call->getDirectCallee();
    llvm::DenseSet<const clang::VarDecl *> Tags;
    bool TaggedThis = false;
    unsigned FirstExplicitArgument = 0;
    if (const auto *Operator = llvm::dyn_cast<clang::CXXOperatorCallExpr>(Call);
        Operator && llvm::isa_and_nonnull<clang::CXXMethodDecl>(Callee) &&
        Operator->getNumArgs()) {
      TaggedThis = carries(Operator->getArg(0), CallerTags, CallerThisTagged);
      FirstExplicitArgument = 1;
    } else if (const auto *Member =
                   llvm::dyn_cast<clang::CXXMemberCallExpr>(Call)) {
      TaggedThis = carries(Member->getImplicitObjectArgument(), CallerTags,
                           CallerThisTagged);
    }
    for (unsigned I = FirstExplicitArgument; I < Call->getNumArgs(); ++I) {
      if (!carries(Call->getArg(I), CallerTags, CallerThisTagged))
        continue;
      unsigned FormalIndex = I - FirstExplicitArgument;
      if (!Callee || FormalIndex >= Callee->getNumParams())
        return true; // An unknown return may contain the address bits.
      Tags.insert(Callee->getParamDecl(FormalIndex)->getCanonicalDecl());
    }
    if (Tags.empty() && !TaggedThis)
      return false;
    if (!Callee)
      return true;
    const clang::FunctionDecl *Definition = Callee->getDefinition();
    if (!Definition || !Definition->hasBody() ||
        !ReturnActive.insert(Definition->getCanonicalDecl()).second)
      return true;
    ActivePublicationFunction ClearActive{ReturnActive,
                                          Definition->getCanonicalDecl()};
    PublicationFlowStatements Statements;
    Statements.TraverseStmt(const_cast<clang::Stmt *>(Definition->getBody()));
    auto Transfers = collectTransfers(Statements);
    closeVariableTransfers(
        Transfers, Tags,
        [this, TaggedThis](const clang::Expr *Source, const auto &Known) {
          return carries(Source, Known, TaggedThis);
        });
    for (const clang::ReturnStmt *Return : Statements.Returns)
      if (const clang::Expr *Result = Return->getRetValue())
        if (carries(Result, Tags, TaggedThis))
          return true;
    return false;
  }

  llvm::SmallPtrSet<const clang::FunctionDecl *, 8> Active;
  llvm::SmallPtrSet<const clang::FunctionDecl *, 8> ReturnActive;
  bool UnresolvedCall = false;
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

  bool VisitVarDecl(clang::VarDecl *Variable) {
    Variables.push_back(Variable);
    if (Variable->hasInit())
      PointerAssignments.emplace_back(Variable->getCanonicalDecl(),
                                      Variable->getInit());
    return true;
  }

  bool VisitBinaryOperator(clang::BinaryOperator *Operator) {
    if (Operator->isAssignmentOp()) {
      Assignments.push_back(Operator);
      if (const auto *Variable = storageVariable(Operator->getLHS()))
        PointerAssignments.emplace_back(Variable->getCanonicalDecl(),
                                        Operator->getRHS());
    }
    return true;
  }

  void collectGlobalPublications() {
    // Close local assignment edges before inspecting publication sinks. This
    // enforces the frontend contract; it is not an alias proof used by the
    // device provenance analysis.
    llvm::DenseSet<const clang::VarDecl *> Aliases;
    llvm::DenseSet<const clang::VarDecl *> GlobalAliases;
    llvm::SmallVector<VariableTransfer, 32> PointerTransfers;
    llvm::SmallVector<VariableTransfer, 32> GlobalTransfers;
    for (const auto &[Destination, Source] : PointerAssignments) {
      PointerTransfers.push_back({Destination, Source});
      if (Destination->getType()->isPointerType() ||
          Destination->getType()->isReferenceType())
        GlobalTransfers.push_back({Destination, Source});
    }
    closeVariableTransfers(PointerTransfers, Aliases,
                           [](const clang::Expr *Source, const auto &Known) {
                             return expressionContainsWrapperPointer(Source,
                                                                     &Known);
                           });
    closeVariableTransfers(GlobalTransfers, GlobalAliases,
                           [](const clang::Expr *Source, const auto &Known) {
                             return referencesGlobalStorage(Source, &Known,
                                                            true);
                           });

    for (clang::VarDecl *Variable : Variables) {
      if (!Variable->hasGlobalStorage())
        continue;
      if (typeContainsLambdaFunctorWrapper(Variable->getType()))
        GlobalWrapperStorage.push_back(Variable);
      else if (typeContainsLambdaFunctorWrapper(Variable->getType(), 0, true) ||
               (Variable->hasInit() && expressionContainsWrapperPointer(
                                           Variable->getInit(), &Aliases)))
        GlobalWrapperPointerStorage.push_back(Variable);
    }
    for (clang::BinaryOperator *Operator : Assignments)
      if (!typeContainsLambdaFunctorWrapper(Operator->getLHS()->getType(), 0,
                                            true) &&
          referencesGlobalStorage(Operator->getLHS(), &GlobalAliases) &&
          expressionContainsWrapperPointer(Operator->getRHS(), &Aliases))
        GlobalWrapperPublications.push_back(Operator);
    // A host runtime copy can publish pointer bytes without an assignment in
    // the AST. Symbol copies always write global device storage. An ordinary
    // CUDA/HIP copy can also put those bytes in device-accessible storage;
    // only a known host-to-host or device-to-host copy into local storage is
    // exempt. A language-level memcpy into a visible global is the same
    // publication even though no assignment expression appears in the AST.
    for (const clang::CallExpr *Call : Calls)
      if (copyPublishesWrapperData(Call, Aliases, GlobalAliases))
        GlobalWrapperPublications.push_back(Call);
    for (clang::FunctionDecl *Function : Functions) {
      PublicationFlow Flow;
      if (const clang::Expr *Publication =
              Flow.find(Function, Aliases, GlobalAliases)) {
        if (Flow.unresolvedCall())
          OpaqueWrapperEscapes.push_back(Publication);
        else
          GlobalWrapperPublications.push_back(Publication);
      }
    }
  }

  bool VisitCXXRecordDecl(clang::CXXRecordDecl *Record) {
    if (Record->isUnion() && Record->isCompleteDefinition())
      Unions.push_back(Record);
    return true;
  }

  bool VisitCallExpr(clang::CallExpr *Call) {
    Calls.push_back(Call);
    if (isProteusFunction(Call, "proteus::jit_variable"))
      JitVariableCalls.push_back(Call);
    else if (isProteusFunction(Call, "proteus::register_lambda") &&
             Call->getNumArgs() != 0 && !Call->getArg(0)->isTypeDependent()) {
      RegisterLambdaCalls.push_back(Call);
      const clang::Expr *Argument = ignoreTransparentExprs(Call->getArg(0));
      if (const auto *Lambda = llvm::dyn_cast<clang::LambdaExpr>(Argument)) {
        DirectlyRegisteredLambdas.insert(Lambda);
        DirectlyRegisteredLambdaLocations.insert(
            Lambda->getBeginLoc().getRawEncoding());
      }
      if (const auto *Record = getCanonicalRecord(Argument->getType());
          Record && Record->isLambda())
        RegisteredLambdaTypes.insert(Record);
    }
    return true;
  }

  bool VisitCXXNewExpr(clang::CXXNewExpr *New) {
    if (typeContainsLambdaFunctorWrapper(New->getAllocatedType()) &&
        (New->getNumPlacementArgs() != 1 ||
         !hasAutomaticPlacementStorage(New->getPlacementArg(0))))
      ExternalWrapperConstructions.push_back(New);
    return true;
  }

  llvm::SmallVector<clang::LambdaExpr *, 16> Lambdas;
  llvm::SmallVector<clang::CXXRecordDecl *, 8> Unions;
  llvm::SmallVector<clang::VarDecl *, 8> GlobalWrapperStorage;
  llvm::SmallVector<clang::VarDecl *, 8> GlobalWrapperPointerStorage;
  llvm::SmallVector<const clang::Expr *, 8> GlobalWrapperPublications;
  llvm::SmallVector<const clang::Expr *, 8> OpaqueWrapperEscapes;
  llvm::SmallVector<clang::VarDecl *, 32> Variables;
  llvm::SmallVector<clang::BinaryOperator *, 32> Assignments;
  llvm::SmallVector<clang::CallExpr *, 16> Calls;
  llvm::SmallVector<std::pair<const clang::VarDecl *, const clang::Expr *>, 32>
      PointerAssignments;
  llvm::SmallVector<clang::FunctionDecl *, 32> Functions;
  llvm::SmallVector<clang::CallExpr *, 16> JitVariableCalls;
  llvm::SmallVector<clang::CallExpr *, 16> RegisterLambdaCalls;
  llvm::SmallVector<clang::CXXNewExpr *, 8> ExternalWrapperConstructions;
  llvm::DenseSet<const clang::LambdaExpr *> DirectlyRegisteredLambdas;
  llvm::DenseSet<unsigned> DirectlyRegisteredLambdaLocations;
  llvm::DenseSet<const clang::CXXRecordDecl *> RegisteredLambdaTypes;
};

class LambdaASTConsumer : public clang::ASTConsumer {
public:
  LambdaASTConsumer(clang::CompilerInstance &CI, bool ContractWarnOnly)
      : CI(CI), ContractWarnOnly(ContractWarnOnly) {}

  void HandleTranslationUnit(clang::ASTContext &Context) override {
    LambdaVisitor Visitor;
    Visitor.TraverseDecl(Context.getTranslationUnitDecl());
    Visitor.collectGlobalPublications();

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
    const unsigned GlobalWrapperStorage = Diagnostics.getCustomDiagID(
        clang::DiagnosticsEngine::Error,
        "a registered lambda cannot be stored in global-lifetime storage");
    const unsigned GlobalWrapperPointerStorage = Diagnostics.getCustomDiagID(
        ContractWarnOnly ? clang::DiagnosticsEngine::Warning
                         : clang::DiagnosticsEngine::Error,
        "a pointer to a registered lambda cannot be stored in "
        "global-lifetime storage");
    const unsigned UncheckedPointerEscape = Diagnostics.getCustomDiagID(
        ContractWarnOnly ? clang::DiagnosticsEngine::Warning
                         : clang::DiagnosticsEngine::Error,
        "a registered lambda pointer cannot be passed to a function whose "
        "memory effects cannot be checked");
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
        clang::DiagnosticsEngine::Warning,
        "registered lambda pointer has been passed through "
        "control-flow assignments.  Analysis will try to specialize but "
        "failure to specialize lambda may occur.");
    const unsigned AmbiguousField = Diagnostics.getCustomDiagID(
        clang::DiagnosticsEngine::Error,
        "registered lambda pointer slot cannot be selected from different "
        "aggregate fields at runtime");
    const clang::DiagnosticsEngine::Level ContractLevel =
        ContractWarnOnly ? clang::DiagnosticsEngine::Warning
                         : clang::DiagnosticsEngine::Error;
    const unsigned TypeErasedWrapperStorage = Diagnostics.getCustomDiagID(
        ContractLevel,
        "storage containing a registered lambda cannot be reinterpreted "
        "through a type-erased mutable pointer; the specialization analysis "
        "requires closures to be written only as whole objects");
    const unsigned MemoryBuiltinOnWrapper = Diagnostics.getCustomDiagID(
        ContractLevel,
        "memory builtins cannot write into storage containing a registered "
        "lambda; copy the closure object instead");
    const unsigned UnionOverWrapper = Diagnostics.getCustomDiagID(
        ContractLevel,
        "a registered lambda cannot be a member of a union; union storage "
        "reuse defeats the specialization analysis");
    const unsigned ExternalWrapperConstruction = Diagnostics.getCustomDiagID(
        ContractLevel,
        "a registered lambda cannot be constructed in storage whose "
        "automatic lifetime cannot be established");

    for (const clang::CXXNewExpr *New : Visitor.ExternalWrapperConstructions)
      Diagnostics.Report(New->getExprLoc(), ExternalWrapperConstruction)
          << New->getSourceRange();

    for (const clang::CXXRecordDecl *Union : Visitor.Unions)
      for (const clang::FieldDecl *Field : Union->fields())
        if (typeContainsLambdaFunctorWrapper(Field->getType()))
          Diagnostics.Report(Field->getLocation(), UnionOverWrapper)
              << Field->getSourceRange();

    for (const clang::VarDecl *Variable : Visitor.GlobalWrapperStorage)
      Diagnostics.Report(Variable->getLocation(), GlobalWrapperStorage)
          << Variable->getSourceRange();
    llvm::DenseSet<const clang::VarDecl *> ReportedGlobalPointers;
    for (const clang::VarDecl *Variable : Visitor.GlobalWrapperPointerStorage)
      if (ReportedGlobalPointers.insert(Variable->getCanonicalDecl()).second)
        Diagnostics.Report(Variable->getLocation(), GlobalWrapperPointerStorage)
            << Variable->getSourceRange();
    llvm::DenseSet<unsigned> ReportedPublications;
    for (const clang::Expr *Publication : Visitor.GlobalWrapperPublications)
      if (ReportedPublications
              .insert(Publication->getExprLoc().getRawEncoding())
              .second)
        Diagnostics.Report(Publication->getExprLoc(),
                           GlobalWrapperPointerStorage)
            << Publication->getSourceRange();
    for (const clang::Expr *Call : Visitor.OpaqueWrapperEscapes)
      if (ReportedPublications.insert(Call->getExprLoc().getRawEncoding())
              .second)
        Diagnostics.Report(Call->getExprLoc(), UncheckedPointerEscape)
            << Call->getSourceRange();

    llvm::DenseSet<uint64_t> ReportedStorageHazards;
    for (clang::FunctionDecl *Function : Visitor.Functions) {
      FunctionStorageHazardVisitor StorageVisitor(
          Diagnostics, MultipleCallWrites, TypeErasedSlot, EscapedSlot,
          TypeErasedWrapperStorage, MemoryBuiltinOnWrapper,
          ReportedStorageHazards);
      StorageVisitor.TraverseStmt(Function->getBody());
      StorageVisitor.diagnoseErasedPointerWrites();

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
  bool ContractWarnOnly;
};

class LambdaASTCheckerAction : public clang::PluginASTAction {
protected:
  std::unique_ptr<clang::ASTConsumer>
  CreateASTConsumer(clang::CompilerInstance &CI, llvm::StringRef) override {
    return std::make_unique<LambdaASTConsumer>(CI, ContractWarnOnly);
  }

  bool ParseArgs(const clang::CompilerInstance &,
                 const std::vector<std::string> &Args) override {
    for (const std::string &Arg : Args)
      if (Arg == "-contract-warn")
        ContractWarnOnly = true;
    return true;
  }

private:
  // Downgrades the wrapper-storage contract diagnostics (type-erased writes,
  // partial memory builtins, unions) from error to warning. For test code
  // that deliberately violates the contract to exercise the IR analysis's
  // conservative declines -- the second line of defense for IR that never
  // passed this checker. Pass via:
  //   -Xclang -plugin-arg-proteus-lambda-checker -Xclang -contract-warn
  bool ContractWarnOnly = false;

  ActionType getActionType() override { return AddBeforeMainAction; }
};

} // namespace

static clang::FrontendPluginRegistry::Add<LambdaASTCheckerAction>
    X("proteus-lambda-checker", "validate Proteus lambda API usage");
