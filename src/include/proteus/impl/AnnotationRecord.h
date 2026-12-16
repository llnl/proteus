//===-- AnnotationRecord.h -- Shared annotation records --===//
//
// Part of the Proteus Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef PROTEUS_ANNOTATION_RECORD_H
#define PROTEUS_ANNOTATION_RECORD_H

#include "proteus/CompilerInterfaceTypes.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace proteus {

enum class ValueIndirect : uint8_t {
  None = 0,
  Ptr = 1,
  Int64 = 2,
};

struct ValueLoc {
  uint16_t ArgIndex;
  uint8_t Indirect;
  uint8_t Pad;
  int32_t FieldOffset;   // Fields are relative to the closure.
  int64_t ClosureOffset; // The argument holds the closure or its pointer here.
};

// The pass uses this sentinel until it binds a capture to a launch argument.
inline constexpr uint16_t ClosureRelArgIndex = 0xFFFF;

inline ValueLoc makeArgLoc(uint32_t ArgNo) {
  return ValueLoc{static_cast<uint16_t>(ArgNo), 0, 0, 0, 0};
}

struct AnnotationRecord {
  uint8_t Reserved;
  uint8_t Type;
  uint8_t EltType;
  uint8_t CountType; // NONE selects Count instead of the value at CountLoc.
  uint8_t ByValue;   // A zero value means Value holds a pointer to the object.
  uint8_t Pad[3];
  int32_t Slot; // Captures use a closure slot instead of an argument index.
  uint32_t CallsiteIndex;
  uint64_t LambdaID; // Zero identifies arguments of the JIT function itself.
  int64_t Count;     // Objects use a byte size instead of an element count.
  ValueLoc Value;
  ValueLoc CountLoc;

  RuntimeConstantType getType() const {
    return static_cast<RuntimeConstantType>(Type);
  }
  RuntimeConstantType getEltType() const {
    return static_cast<RuntimeConstantType>(EltType);
  }
  RuntimeConstantType getCountType() const {
    return static_cast<RuntimeConstantType>(CountType);
  }
};

struct AnnotationTableHeader {
  uint32_t Version;
  uint32_t RecordSize;
  uint32_t NumRecords;
  uint32_t Pad;
};

inline constexpr uint32_t AnnotationTableVersion = 1;

// The pass emits raw bytes, so the compiler host and target must agree on
// endianness and record layout.
static_assert(std::is_trivially_copyable_v<ValueLoc>);
static_assert(std::is_trivially_copyable_v<AnnotationRecord>);
static_assert(sizeof(ValueLoc) == 16);
static_assert(offsetof(ValueLoc, ArgIndex) == 0);
static_assert(offsetof(ValueLoc, Indirect) == 2);
static_assert(offsetof(ValueLoc, FieldOffset) == 4);
static_assert(offsetof(ValueLoc, ClosureOffset) == 8);
static_assert(sizeof(AnnotationRecord) == 64);
static_assert(offsetof(AnnotationRecord, Reserved) == 0);
static_assert(offsetof(AnnotationRecord, Type) == 1);
static_assert(offsetof(AnnotationRecord, EltType) == 2);
static_assert(offsetof(AnnotationRecord, CountType) == 3);
static_assert(offsetof(AnnotationRecord, ByValue) == 4);
static_assert(offsetof(AnnotationRecord, Slot) == 8);
static_assert(offsetof(AnnotationRecord, CallsiteIndex) == 12);
static_assert(offsetof(AnnotationRecord, LambdaID) == 16);
static_assert(offsetof(AnnotationRecord, Count) == 24);
static_assert(offsetof(AnnotationRecord, Value) == 32);
static_assert(offsetof(AnnotationRecord, CountLoc) == 48);
static_assert(sizeof(AnnotationTableHeader) == 16);
static_assert(alignof(AnnotationRecord) == 8);

inline const AnnotationRecord *getRecords(const AnnotationTableHeader *Table) {
  return reinterpret_cast<const AnnotationRecord *>(Table + 1);
}

} // namespace proteus

#endif
