//===-- AnnotationBuilder.h -- Build annotation records in the pass --===//
//
// Part of the Proteus Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef PROTEUS_PASS_ANNOTATION_BUILDER_H
#define PROTEUS_PASS_ANNOTATION_BUILDER_H

#include "proteus/CompilerInterfaceTypes.h"
#include "proteus/impl/AnnotationRecord.h"
#include "proteus/impl/RuntimeConstantTypeHelpers.h"

#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SmallVector.h>

#include <cstring>

namespace proteus {

inline AnnotationRecord
bindLambdaRecord(AnnotationRecord R, uint32_t CallsiteIndex, ValueLoc Closure) {
  Closure.FieldOffset = R.Value.FieldOffset;
  R.Value = Closure;
  R.CallsiteIndex = CallsiteIndex;
  return R;
}

inline AnnotationRecord makeArgRecord(RuntimeConstantType Type, int32_t ArgNo) {
  AnnotationRecord R;
  std::memset(&R, 0, sizeof(R));
  R.Type = static_cast<uint8_t>(Type);
  R.Slot = ArgNo;
  R.Value = makeArgLoc(ArgNo);
  return R;
}

inline AnnotationRecord makeScalarRecord(RuntimeConstantType Type,
                                         int32_t ArgNo) {
  if (!isScalarRuntimeConstantType(Type))
    reportFatalError("Expected scalar annotation type, found " +
                     toString(Type));
  return makeArgRecord(Type, ArgNo);
}

inline AnnotationRecord
makeArrayRecord(int32_t ArgNo, RuntimeConstantType EltType, int64_t NumElts) {
  AnnotationRecord R = makeArgRecord(RuntimeConstantType::ARRAY, ArgNo);
  R.EltType = static_cast<uint8_t>(EltType);
  R.CountType = static_cast<uint8_t>(RuntimeConstantType::NONE);
  R.Count = NumElts;
  return R;
}

inline AnnotationRecord makeArrayRecord(int32_t ArgNo,
                                        RuntimeConstantType EltType,
                                        RuntimeConstantType CountType,
                                        int32_t CountArgNo) {
  AnnotationRecord R = makeArgRecord(RuntimeConstantType::ARRAY, ArgNo);
  R.EltType = static_cast<uint8_t>(EltType);
  R.CountType = static_cast<uint8_t>(CountType);
  R.CountLoc = makeArgLoc(CountArgNo);
  return R;
}

inline AnnotationRecord makeInPlaceArrayRecord(RuntimeConstantType Type,
                                               int32_t ArgNo,
                                               RuntimeConstantType EltType,
                                               int64_t NumElts) {
  AnnotationRecord R = makeArgRecord(Type, ArgNo);
  R.EltType = static_cast<uint8_t>(EltType);
  R.CountType = static_cast<uint8_t>(RuntimeConstantType::NONE);
  R.Count = NumElts;
  return R;
}

inline AnnotationRecord makeObjectRecord(int32_t ArgNo, int64_t Size,
                                         bool ByValue) {
  AnnotationRecord R = makeArgRecord(RuntimeConstantType::OBJECT, ArgNo);
  R.Count = Size;
  R.ByValue = ByValue ? 1 : 0;
  return R;
}

inline bool recordLess(const AnnotationRecord &L, const AnnotationRecord &R) {
  bool LArg = (L.LambdaID == 0);
  bool RArg = (R.LambdaID == 0);
  if (LArg != RArg)
    return LArg;
  if (!LArg && L.CallsiteIndex != R.CallsiteIndex)
    return L.CallsiteIndex < R.CallsiteIndex;
  return L.Slot < R.Slot;
}

inline void sortRecords(llvm::SmallVectorImpl<AnnotationRecord> &Records) {
  llvm::stable_sort(Records, recordLess);
}

} // namespace proteus

#endif
