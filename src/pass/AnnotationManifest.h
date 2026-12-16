//===-- AnnotationManifest.h -- Device-to-host annotation manifest --===//
//
// Part of the Proteus Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef PROTEUS_PASS_ANNOTATION_MANIFEST_H
#define PROTEUS_PASS_ANNOTATION_MANIFEST_H

#include "proteus/impl/AnnotationRecord.h"

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/JSON.h>

#include <map>
#include <optional>
#include <string>

namespace proteus {

using namespace llvm;

json::Value toJSON(const AnnotationRecord &R);
AnnotationRecord recordFromJSON(const json::Value &V);

struct LambdaCallsite {
  uint64_t LambdaID;
  uint32_t CallsiteIndex;
  ValueLoc Closure;
};

// Empty records still mark a JIT kernel. Empty callsites mean the kernel
// calls a registered lambda whose closure could not be located.
struct KernelManifestEntry {
  std::optional<SmallVector<AnnotationRecord, 8>> Records;
  std::optional<SmallVector<LambdaCallsite, 4>> LambdaCallsites;
};

struct DeviceManifest {
  static constexpr int64_t Version = 1;

  std::map<std::string, KernelManifestEntry> Kernels;

  bool empty() const { return Kernels.empty(); }

  static std::string getFilename(Module &M);

  void write(StringRef Filename) const;
  // A missing file is valid when the device pass has nothing to emit.
  static DeviceManifest readAndRemove(StringRef Filename);
};

void addLambdaRecordsMetadata(Module &M, uint64_t LambdaID,
                              ArrayRef<AnnotationRecord> Records);
DenseMap<uint64_t, SmallVector<AnnotationRecord, 4>>
readLambdaRecordsMetadata(Module &M);

} // namespace proteus

#endif
