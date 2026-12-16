#ifndef PROTEUS_PASS_ANNOTATIONS_PARSER_H
#define PROTEUS_PASS_ANNOTATIONS_PARSER_H

#include <llvm/ADT/SetVector.h>
#include <llvm/Demangle/Demangle.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/Debug.h>
#include <llvm/Support/JSON.h>
#include <llvm/Support/MemoryBuffer.h>

#include "AnnotationBuilder.h"
#include "AnnotationManifest.h"
#include "Helpers.h"
#include "Types.h"

// The annotation handler supports two types of attribute-based annotations:
// Short form, which uses an annotate attribute to specify an 1-indexed,
// comma-separated list of scalar arguments as integers to specialize for:
//
//        __attibute__((annotate("jit", [<argument list>])))
//
// Long form, which uses the annotate attributes in a JSON dict format to
// specify arguments to specialize for. Although it is technically possible for
// users to directly provide the long form notation, the expected usage is that
// they call proteus::jit_arg or proteus::jit_array instrumentation functions,
// esp. since reconstructing the expected JSON form and providing explicit
// runtime type enum values is not ideal.
//
// Both annotations forms populate the global variable llvm.global.annotations
// in the LLVM IR. For split device compilation, the handler also emits a
// JSON manifest file for the host compilation to parse, since there is no other
// direct channel between the split device and host compilation.
//
// The source of truth is the device manifest file, which the host compilation
// pass parses to reconstruct the runtime constant info for instrumentation.

namespace proteus {

using namespace llvm;

class AnnotationHandler {
public:
  AnnotationHandler(Module &M);

  void
  parseAnnotations(MapVector<Function *, JitFunctionInfo> &JitFunctionInfoMap,
                   const DenseMap<Value *, GlobalVariable *> &StubToKernelMap,
                   bool ForceJitAnnotateAll, DeviceManifest &Manifest);

private:
  using RecordMap = MapVector<Function *, SmallVector<AnnotationRecord, 8>>;

  Module &M;
  ProteusTypes Types;

  void addKernelRecordsToManifest(const RecordMap &Records,
                                  DeviceManifest &Manifest);

  void parseMarkerAnnotations(RecordMap &Records);

  void parseJitGlobalAnnotations(
      const DenseMap<Value *, GlobalVariable *> &StubToKernelMap,
      RecordMap &Records);

  void parseManifestRecords(
      const DenseMap<Value *, GlobalVariable *> &StubToKernelMap,
      const DeviceManifest &Manifest, RecordMap &Records);

  void removeJitGlobalAnnotations();
  void removeProteusLambdaAnnotations();
};

} // namespace proteus

#endif
