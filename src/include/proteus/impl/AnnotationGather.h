//===-- AnnotationGather.h -- Read annotated values at launch --===//
//
// Part of the Proteus Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef PROTEUS_ANNOTATION_GATHER_H
#define PROTEUS_ANNOTATION_GATHER_H

#include "proteus/CompilerInterfaceTypes.h"
#include "proteus/Error.h"
#include "proteus/impl/AnnotationRecord.h"
#include "proteus/impl/LambdaCallsite.h"
#include "proteus/impl/RuntimeConstantTypeHelpers.h"

#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/SmallVector.h>

#include <cstring>
#include <memory>
#include <string>

namespace proteus {

using namespace llvm;

inline const AnnotationTableHeader *checkAnnotationTable(const void *Table,
                                                         const char *FnName) {
  if (!Table)
    reportFatalError(std::string("Missing annotation table for ") + FnName);
  const auto *Header = static_cast<const AnnotationTableHeader *>(Table);
  if (Header->Version != AnnotationTableVersion ||
      Header->RecordSize != sizeof(AnnotationRecord))
    reportFatalError(
        std::string("Annotation table of ") + FnName + " has version " +
        std::to_string(Header->Version) + " and record size " +
        std::to_string(Header->RecordSize) + ", expected version " +
        std::to_string(AnnotationTableVersion) + " and record size " +
        std::to_string(sizeof(AnnotationRecord)) +
        ": the object was compiled with a different Proteus pass");
  return Header;
}

inline ArrayRef<AnnotationRecord>
getAnnotationRecords(const AnnotationTableHeader *Table) {
  return {getRecords(Table), Table->NumRecords};
}

struct LaunchValues {
  SmallVector<RuntimeConstant> ArgRCs;
  LambdaCallsiteRuntimeConstantsMap CallsiteRCs;

  void clear() {
    ArgRCs.clear();
    CallsiteRCs.clear();
  }
};

inline const void *resolve(const ValueLoc &L, void *const *Args) {
  const char *P = static_cast<const char *>(Args[L.ArgIndex]) + L.ClosureOffset;
  if (L.Indirect != static_cast<uint8_t>(ValueIndirect::None)) {
    static_assert(sizeof(const char *) == sizeof(uint64_t));
    const char *Closure;
    std::memcpy(&Closure, static_cast<const void *>(P), sizeof(Closure));
    P = Closure;
  }
  return P + L.FieldOffset;
}

// The compile hash covers the entire union, so unused bytes must stay zero.
inline RuntimeConstantValue readScalar(RuntimeConstantType T, const void *P) {
  RuntimeConstantValue V;
  std::memset(&V, 0, sizeof(V));
  switch (T) {
  case RuntimeConstantType::BOOL:
    std::memcpy(&V.BoolVal, P, sizeof(V.BoolVal));
    break;
  case RuntimeConstantType::INT8:
    std::memcpy(&V.Int8Val, P, sizeof(V.Int8Val));
    break;
  case RuntimeConstantType::INT32:
    std::memcpy(&V.Int32Val, P, sizeof(V.Int32Val));
    break;
  case RuntimeConstantType::INT64:
    std::memcpy(&V.Int64Val, P, sizeof(V.Int64Val));
    break;
  case RuntimeConstantType::FLOAT:
    std::memcpy(&V.FloatVal, P, sizeof(V.FloatVal));
    break;
  case RuntimeConstantType::DOUBLE:
    std::memcpy(&V.DoubleVal, P, sizeof(V.DoubleVal));
    break;
  case RuntimeConstantType::LONG_DOUBLE:
    // A bytewise copy could include indeterminate x87 padding.
    V.LongDoubleVal = *static_cast<const long double *>(P);
    break;
  case RuntimeConstantType::PTR:
    std::memcpy(&V.PtrVal, P, sizeof(V.PtrVal));
    break;
  default:
    reportFatalError("readScalar: unsupported scalar type " +
                     std::to_string(static_cast<int32_t>(T)));
  }
  return V;
}

inline int32_t readCount(const AnnotationRecord &R, void *const *Args) {
  auto CountType = R.getCountType();
  if (CountType == RuntimeConstantType::NONE)
    return static_cast<int32_t>(R.Count);
  RuntimeConstant CountRC{CountType, -1};
  CountRC.Value = readScalar(CountType, resolve(R.CountLoc, Args));
  return getValue<int32_t>(CountRC);
}

inline std::shared_ptr<unsigned char[]> copyBlob(const void *Src, size_t Size) {
  std::shared_ptr<unsigned char[]> Blob{new unsigned char[Size]};
  std::memcpy(Blob.get(), Src, Size);
  return Blob;
}

inline const void *loadPointer(const void *P) {
  const void *Ptr;
  std::memcpy(&Ptr, P, sizeof(Ptr));
  return Ptr;
}

inline void gather(ArrayRef<AnnotationRecord> Records, void *const *Args,
                   LaunchValues &Out) {
  for (const AnnotationRecord &R : Records) {
    auto Type = R.getType();
    auto EltType = R.getEltType();
    const void *P = resolve(R.Value, Args);
    RuntimeConstant RC{Type, R.Slot, R.Value.FieldOffset};
    switch (Type) {
    case RuntimeConstantType::ARRAY: {
      int32_t NumElts = readCount(R, Args);
      RC.ArrInfo = ArrayInfo{
          NumElts, EltType,
          copyBlob(loadPointer(P), NumElts * getSizeInBytes(EltType))};
      break;
    }
    case RuntimeConstantType::STATIC_ARRAY:
    case RuntimeConstantType::VECTOR: {
      auto NumElts = static_cast<int32_t>(R.Count);
      RC.ArrInfo = ArrayInfo{NumElts, EltType,
                             copyBlob(P, NumElts * getSizeInBytes(EltType))};
      break;
    }
    case RuntimeConstantType::OBJECT: {
      auto Size = static_cast<int32_t>(R.Count);
      RC.ObjInfo = ObjectInfo{Size, R.ByValue != 0,
                              copyBlob(R.ByValue ? P : loadPointer(P), Size)};
      break;
    }
    default:
      RC.Value = readScalar(Type, P);
      break;
    }

    if (R.LambdaID == 0)
      Out.ArgRCs.push_back(std::move(RC));
    else
      Out.CallsiteRCs[R.CallsiteIndex].push_back(std::move(RC));
  }
}

} // namespace proteus

#endif
