//===-- AnnotationManifest.cpp -- Device-to-host annotation manifest --===//
//
// Part of the Proteus Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AnnotationManifest.h"
#include "Helpers.h"

#include "proteus/Error.h"
#include "proteus/impl/LambdaCallsite.h"

#include <llvm/IR/Constants.h>
#include <llvm/IR/Metadata.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/FormatVariadic.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/raw_ostream.h>

#include <cstdio>
#include <cstring>
#include <filesystem>

#if defined(_WIN32)
#include <tlhelp32.h>
#include <windows.h>
#else
#include <sys/types.h>
#include <unistd.h>
#endif

namespace proteus {

using namespace llvm;

static uint32_t getParentProcessId() {
#if defined(_WIN32)
  DWORD pid = GetCurrentProcessId();
  uint32_t ppid = 0;
  HANDLE h = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
  if (h == INVALID_HANDLE_VALUE)
    return 0;
  PROCESSENTRY32 pe;
  pe.dwSize = sizeof(pe);
  if (Process32First(h, &pe)) {
    do {
      if (pe.th32ProcessID == pid) {
        ppid = pe.th32ParentProcessID;
        break;
      }
    } while (Process32Next(h, &pe));
  }
  CloseHandle(h);
  return ppid;
#else
  return static_cast<uint32_t>(getppid());
#endif
}

static json::Value toJSON(const ValueLoc &L) {
  return json::Object{{"arg", static_cast<int64_t>(L.ArgIndex)},
                      {"indirect", static_cast<int64_t>(L.Indirect)},
                      {"field", static_cast<int64_t>(L.FieldOffset)},
                      {"closure", L.ClosureOffset}};
}

static int64_t getInt(const json::Object &O, StringRef Key) {
  auto V = O.getInteger(Key);
  if (!V)
    reportFatalError("Malformed annotation record: missing integer '" + Key +
                     "'");
  return *V;
}

static const json::Object &getObject(const json::Object &O, StringRef Key) {
  const json::Object *V = O.getObject(Key);
  if (!V)
    reportFatalError("Malformed annotation record: missing object '" + Key +
                     "'");
  return *V;
}

static ValueLoc valueLocFromJSON(const json::Object &O) {
  ValueLoc L;
  std::memset(&L, 0, sizeof(L));
  L.ArgIndex = static_cast<uint16_t>(getInt(O, "arg"));
  L.Indirect = static_cast<uint8_t>(getInt(O, "indirect"));
  L.FieldOffset = static_cast<int32_t>(getInt(O, "field"));
  L.ClosureOffset = getInt(O, "closure");
  return L;
}

json::Value toJSON(const AnnotationRecord &R) {
  json::Object O{{"type", static_cast<int64_t>(R.Type)},
                 {"slot", static_cast<int64_t>(R.Slot)},
                 {"value", toJSON(R.Value)}};
  if (R.EltType)
    O["elt-type"] = static_cast<int64_t>(R.EltType);
  if (R.CountType) {
    O["count-type"] = static_cast<int64_t>(R.CountType);
    O["count-loc"] = toJSON(R.CountLoc);
  }
  if (R.Count)
    O["count"] = R.Count;
  if (R.ByValue)
    O["by-value"] = true;
  if (R.LambdaID) {
    // Preserve all functor ID bits through signed JSON integers.
    O["lambda-id"] = static_cast<int64_t>(R.LambdaID);
    O["callsite-index"] = static_cast<int64_t>(R.CallsiteIndex);
  }
  return O;
}

AnnotationRecord recordFromJSON(const json::Value &V) {
  const json::Object *O = V.getAsObject();
  if (!O)
    reportFatalError("Malformed annotation record: expected an object");

  AnnotationRecord R;
  std::memset(&R, 0, sizeof(R));
  R.Type = static_cast<uint8_t>(getInt(*O, "type"));
  R.Slot = static_cast<int32_t>(getInt(*O, "slot"));
  R.Value = valueLocFromJSON(getObject(*O, "value"));
  R.EltType = static_cast<uint8_t>(O->getInteger("elt-type").value_or(0));
  R.CountType = static_cast<uint8_t>(O->getInteger("count-type").value_or(0));
  if (R.CountType)
    R.CountLoc = valueLocFromJSON(getObject(*O, "count-loc"));
  R.Count = O->getInteger("count").value_or(0);
  R.ByValue = O->getBoolean("by-value").value_or(false) ? 1 : 0;
  R.LambdaID = static_cast<uint64_t>(O->getInteger("lambda-id").value_or(0));
  R.CallsiteIndex =
      static_cast<uint32_t>(O->getInteger("callsite-index").value_or(0));
  return R;
}

static json::Array toJSON(ArrayRef<AnnotationRecord> Records) {
  json::Array A;
  for (const AnnotationRecord &R : Records)
    A.push_back(toJSON(R));
  return A;
}

template <typename VecT>
static void recordsFromJSON(const json::Array &A, VecT &Out) {
  for (const json::Value &V : A)
    Out.push_back(recordFromJSON(V));
}

std::string DeviceManifest::getFilename(Module &M) {
  auto TmpPath = std::filesystem::temp_directory_path();

  // Both compilations share a driver process and source file.
  return TmpPath.string() + "/proteus-device-manifest-" +
         std::to_string(getParentProcessId()) + "-" + getUniqueFileID(M) +
         ".json";
}

void DeviceManifest::write(StringRef Filename) const {
  json::Array KernelArray;
  for (const auto &[Symbol, Entry] : Kernels) {
    json::Object KernelObject;
    KernelObject["symbol"] = Symbol;
    if (Entry.Records)
      KernelObject["records"] = toJSON(*Entry.Records);
    if (Entry.LambdaCallsites) {
      json::Array CallsiteArray;
      for (const LambdaCallsite &C : *Entry.LambdaCallsites)
        CallsiteArray.push_back(json::Object{
            {"lambda-id", static_cast<int64_t>(C.LambdaID)},
            {"callsite-index", static_cast<int64_t>(C.CallsiteIndex)},
            {"closure", toJSON(C.Closure)}});
      KernelObject["lambda-callsites"] = std::move(CallsiteArray);
    }
    KernelArray.push_back(std::move(KernelObject));
  }

  json::Object ManifestInfo{{"version", Version},
                            {"kernels", std::move(KernelArray)}};

  int FD = -1;
  std::error_code EC = sys::fs::openFileForWrite(Filename, FD);
  if (EC)
    reportFatalError("Error creating device manifest file: " + Filename +
                     ", error: " + EC.message());
  raw_fd_ostream OS(FD, /*shouldClose=*/true);
  if (OS.has_error())
    reportFatalError("Error opening device manifest file: " + Filename +
                     ", error: " + OS.error().message());
  OS << formatv("{0:2}", json::Value(std::move(ManifestInfo)));
  OS.close();
}

DeviceManifest DeviceManifest::readAndRemove(StringRef Filename) {
  DeviceManifest Manifest;
  if (!sys::fs::exists(Filename))
    return Manifest;

  auto ErrorOrManifestBuf = MemoryBuffer::getFile(Filename);
  if (!ErrorOrManifestBuf)
    reportFatalError("Error reading json manifest file " + Filename);

  auto ExpectedJsonValue = json::parse((*ErrorOrManifestBuf)->getBuffer());
  if (auto E = ExpectedJsonValue.takeError())
    reportFatalError("Failed to parse json: " + toString(std::move(E)));

  json::Object *Root = ExpectedJsonValue->getAsObject();
  if (!Root)
    reportFatalError("Failed to parse json: manifest object");
  if (Root->getInteger("version") != Version)
    reportFatalError("Unexpected device manifest version in " + Filename);

  json::Array *KernelArray = Root->getArray("kernels");
  if (!KernelArray)
    reportFatalError("Failed to parse json: kernel array");

  for (auto &KernelValue : *KernelArray) {
    json::Object *KernelObject = KernelValue.getAsObject();
    if (!KernelObject)
      reportFatalError("Failed parsing json: kernel object");
    auto Symbol = KernelObject->getString("symbol");
    if (!Symbol)
      reportFatalError("Failed parsing json: kernel symbol");

    KernelManifestEntry &Entry = Manifest.Kernels[Symbol->str()];
    if (json::Array *Records = KernelObject->getArray("records")) {
      Entry.Records.emplace();
      recordsFromJSON(*Records, *Entry.Records);
    }
    if (json::Array *Callsites = KernelObject->getArray("lambda-callsites")) {
      Entry.LambdaCallsites.emplace();
      for (auto &CallsiteValue : *Callsites) {
        json::Object *C = CallsiteValue.getAsObject();
        if (!C)
          reportFatalError("Failed parsing lambda callsite object");
        Entry.LambdaCallsites->push_back(
            LambdaCallsite{static_cast<uint64_t>(getInt(*C, "lambda-id")),
                           static_cast<uint32_t>(getInt(*C, "callsite-index")),
                           valueLocFromJSON(getObject(*C, "closure"))});
      }
    }
  }

  std::remove(Filename.str().c_str());
  return Manifest;
}

void addLambdaRecordsMetadata(Module &M, uint64_t LambdaID,
                              ArrayRef<AnnotationRecord> Records) {
  json::Object O{{"lambda-id", static_cast<int64_t>(LambdaID)},
                 {"records", toJSON(Records)}};
  std::string Str;
  raw_string_ostream OS(Str);
  OS << json::Value(std::move(O));
  OS.flush();

  LLVMContext &Ctx = M.getContext();
  NamedMDNode *MD = M.getOrInsertNamedMetadata(LambdaSchemaMetadataName);
  MD->addOperand(MDNode::get(Ctx, MDString::get(Ctx, Str)));
}

DenseMap<uint64_t, SmallVector<AnnotationRecord, 4>>
readLambdaRecordsMetadata(Module &M) {
  DenseMap<uint64_t, SmallVector<AnnotationRecord, 4>> Map;
  NamedMDNode *MD = M.getNamedMetadata(LambdaSchemaMetadataName);
  if (!MD)
    return Map;

  for (MDNode *Node : MD->operands()) {
    auto *Str = Node && Node->getNumOperands() == 1
                    ? dyn_cast<MDString>(Node->getOperand(0))
                    : nullptr;
    if (!Str)
      reportFatalError("Malformed lambda records metadata");
    auto ExpectedJsonValue = json::parse(Str->getString());
    if (auto E = ExpectedJsonValue.takeError())
      reportFatalError("Malformed lambda records metadata: " +
                       toString(std::move(E)));
    json::Object *O = ExpectedJsonValue->getAsObject();
    json::Array *Records = O ? O->getArray("records") : nullptr;
    if (!Records)
      reportFatalError("Malformed lambda records metadata payload");
    auto &Out = Map[static_cast<uint64_t>(getInt(*O, "lambda-id"))];
    recordsFromJSON(*Records, Out);
  }
  return Map;
}

} // namespace proteus
