#include "proteus/impl/ExternalLambda.h"
#include "proteus/impl/Cloning.h"
#include "proteus/impl/CoreLLVM.h"
#include "proteus/impl/Frontend/CppJitCompiler.h"

#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/Support/JSON.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/TargetParser/Triple.h>

#include <atomic>
#include <map>
#include <mutex>
#include <unordered_map>

namespace proteus {
namespace {
struct Registry {
  std::mutex Mutex;
  std::unordered_map<uint64_t, std::shared_ptr<ExternalLambdaSource>> Sources;
  std::atomic<uint64_t> Generation{0};
};
Registry &registry() {
  static Registry R;
  return R;
}

std::string requiredString(const llvm::json::Object &O, llvm::StringRef Key) {
  auto V = O.getString(Key);
  if (!V)
    reportFatalError("Invalid external lambda source descriptor: " + Key);
  return V->str();
}
unsigned requiredInt(const llvm::json::Object &O, llvm::StringRef Key) {
  auto V = O.getInteger(Key);
  if (!V || *V < 0 || *V > UINT32_MAX)
    reportFatalError("Invalid external lambda source descriptor: " + Key);
  return *V;
}

struct Edit {
  unsigned Begin, End, Line, Column, EndLine, EndColumn;
  std::string PresumedFile, EndPresumedFile;
  std::string Code;
};

// Preserve presumed source locations, which participate in Clang's lambda
// identities and therefore in LambdaFunctorWrapper template instantiations.
std::string editSource(std::string Source, std::vector<Edit> Edits,
                       bool Validate) {
  llvm::sort(Edits,
             [](const Edit &A, const Edit &B) { return A.Begin > B.Begin; });
  unsigned Previous = Source.size();
  for (const auto &E : Edits) {
    if (E.Begin >= E.End || E.End > Previous || !E.Column || !E.EndColumn)
      reportFatalError("Invalid or overlapping external lambda source ranges");
    std::string Body = E.Code;
    std::string Quoted, EndQuoted;
    llvm::raw_string_ostream(Quoted) << llvm::json::Value(E.PresumedFile);
    llvm::raw_string_ostream(EndQuoted) << llvm::json::Value(E.EndPresumedFile);
    if (Validate)
      Body = "proteus::detail::__external_lambda_replacement(" +
             Source.substr(E.Begin, E.End - E.Begin) + ",\n" + Body + ")";
    std::string Replacement = "\n#line " + std::to_string(E.Line) + " " +
                              Quoted + "\n" + std::string(E.Column - 1, ' ') +
                              Body + "\n#line " + std::to_string(E.EndLine) +
                              " " + EndQuoted + "\n" +
                              std::string(E.EndColumn - 1, ' ');
    Source.replace(E.Begin, E.End - E.Begin, Replacement);
    Previous = E.Begin;
  }
  return Source;
}

std::unique_ptr<llvm::MemoryBuffer>
compileReplay(const ExternalLambdaReplay &Replay, TargetModelType Target,
              llvm::StringRef DeviceArch) {
  std::string MainPath, WorkingDirectory;
  std::vector<std::string> CC1Args;
  std::map<std::string, std::string> Files;
  std::map<std::string, std::map<unsigned, Edit>> FileEdits;
  for (const auto &Source : Replay.Sources) {
    auto Json = llvm::json::parse(Source->Descriptor);
    if (!Json)
      reportFatalError("Invalid external lambda descriptor: " +
                       llvm::toString(Json.takeError()));
    auto *O = Json->getAsObject();
    if (!O || requiredInt(*O, "version") != 1)
      reportFatalError("Unsupported external lambda descriptor version");
    std::string Main = requiredString(*O, "main");
    if (!MainPath.empty() && MainPath != Main)
      reportFatalError("External lambdas in one kernel must originate in the "
                       "same translation unit");
    MainPath = Main;
    WorkingDirectory = requiredString(*O, "cwd");
    auto *Args = O->getArray("cc1");
    auto *SavedFiles = O->getObject("files");
    if (!Args || !SavedFiles)
      reportFatalError("Incomplete external lambda compiler context");
    std::vector<std::string> CurrentArgs;
    for (const auto &Arg : *Args) {
      auto S = Arg.getAsString();
      if (!S)
        reportFatalError("Invalid external lambda compiler argument");
      CurrentArgs.push_back(S->str());
    }
    if (!CC1Args.empty() && CC1Args != CurrentArgs)
      reportFatalError("Conflicting external lambda compiler contexts");
    CC1Args = std::move(CurrentArgs);
    for (const auto &KV : *SavedFiles) {
      auto Text = KV.second.getAsString();
      if (!Text)
        reportFatalError("Invalid external lambda source snapshot");
      auto [It, Inserted] = Files.emplace(KV.first.str(), Text->str());
      if (!Inserted && It->second != *Text)
        reportFatalError("Conflicting external lambda source snapshots");
    }
    const std::string Path = requiredString(*O, "file");
    Files[Main] = requiredString(*O, "main-source");
    Files[Path] = requiredString(*O, "source");
    Edit E{requiredInt(*O, "begin"),
           requiredInt(*O, "end"),
           requiredInt(*O, "line"),
           requiredInt(*O, "column"),
           requiredInt(*O, "end-line"),
           requiredInt(*O, "end-column"),
           requiredString(*O, "presumed-file"),
           requiredString(*O, "end-presumed-file"),
           Source->Code};
    auto [It, Inserted] = FileEdits[Path].emplace(E.Begin, E);
    if (!Inserted && (It->second.Code != E.Code || It->second.End != E.End))
      reportFatalError("Conflicting replacements for one external lambda site");
  }

  std::vector<std::string> ExtraArgs;
  auto Compiler = createCppJitCompilerClang();
  std::unique_ptr<llvm::MemoryBuffer> Result;
  // The validation pass keeps both expressions. Codegen sees only the new one.
  for (bool Validate : {true, false}) {
    auto Sources = Files;
    for (const auto &[Path, EditsByOffset] : FileEdits) {
      std::vector<Edit> Edits;
      for (const auto &KV : EditsByOffset)
        Edits.push_back(KV.second);
      Sources[Path] = editSource(Sources.at(Path), std::move(Edits), Validate);
    }
    CppJitCompileRequest Request{Target,
                                 CppJitCompilerBackend::Clang,
                                 Sources.at(MainPath),
                                 ExtraArgs,
                                 Replay.Hash,
                                 DeviceArch.str()};
    Request.SourcePath = MainPath;
    Request.WorkingDirectory = WorkingDirectory;
    Request.OriginalCC1Args = CC1Args;
    Request.ValidateOnly = Validate;
    for (const auto &KV : Sources)
      Request.RemappedSources.push_back(KV);
    auto Artifact = Compiler->compile(Request);
    if (!Validate) {
      // Replay uses the AOT kernel registration and does not consume global
      // annotations. Drop them before serialization: some HIP Clang versions
      // emit mixed address spaces for annotation arguments, producing an array
      // with inconsistent element types that the bitcode reader rejects.
      if (auto *Annotations =
              Artifact.Mod->getNamedGlobal("llvm.global.annotations"))
        Annotations->eraseFromParent();
      llvm::SmallVector<char> Buffer;
      llvm::raw_svector_ostream OS(Buffer);
      llvm::WriteBitcodeToFile(*Artifact.Mod, OS);
      Result = llvm::MemoryBuffer::getMemBufferCopy(
          llvm::StringRef(Buffer.data(), Buffer.size()));
    }
  }
  return Result;
}
} // namespace

uint64_t externalLambdaGeneration() { return registry().Generation.load(); }

std::shared_ptr<const ExternalLambdaReplay>
prepareExternalLambdaReplay(llvm::ArrayRef<uint64_t> IDs) {
  auto &R = registry();
  std::lock_guard<std::mutex> Lock(R.Mutex);
  auto Plan = std::make_shared<ExternalLambdaReplay>();
  Plan->Hash = hash(std::string("external-lambda-v1"));
  for (auto ID : IDs) {
    auto It = R.Sources.find(ID);
    if (It == R.Sources.end())
      continue;
    auto &S = *It->second;
    if (!S.Loaded) {
      auto Buffer = llvm::MemoryBuffer::getFile(S.Filename);
      if (!Buffer)
        reportFatalError("Cannot read external lambda file '" + S.Filename +
                         "': " + Buffer.getError().message());
      S.Code = (*Buffer)->getBuffer().trim().str();
      if (S.Code.empty() || S.Code.front() != '[')
        reportFatalError("External lambda file must contain a complete lambda "
                         "expression beginning with '[': " +
                         S.Filename);
      S.Hash = hash(S.Descriptor, S.Code);
      S.Loaded = true;
    }
    Plan->Sources.push_back(It->second);
    Plan->Hash = hash(Plan->Hash, ID, S.Hash);
  }
  return Plan->Sources.empty() ? nullptr : Plan;
}

std::unique_ptr<llvm::Module>
replayExternalLambdas(llvm::Module &Original, llvm::StringRef KernelName,
                      const ExternalLambdaReplay &Replay,
                      llvm::StringRef DeviceArch) {
  // Cache frontend work independently of launch dimensions/specializations.
  static std::mutex Mutex;
  static std::unordered_map<std::string, std::unique_ptr<llvm::MemoryBuffer>>
      Cache;
  std::lock_guard<std::mutex> Lock(Mutex);
  auto Target = llvm::Triple(Original.getTargetTriple()).isAMDGPU()
                    ? TargetModelType::HIP
                    : TargetModelType::CUDA;
  auto Key = hash(Replay.Hash, DeviceArch, static_cast<int>(Target)).toString();
  auto &Buffer = Cache[Key];
  if (!Buffer)
    Buffer = compileReplay(Replay, Target, DeviceArch);
  auto Parsed =
      llvm::parseBitcodeFile(Buffer->getMemBufferRef(), Original.getContext());
  if (!Parsed)
    reportFatalError("Cannot read replay IR: " +
                     llvm::toString(Parsed.takeError()));
  auto Replayed = std::move(*Parsed);
  auto *Kernel = Replayed->getFunction(KernelName);
  auto *OldKernel = Original.getFunction(KernelName);
  if (!Kernel || Kernel->isDeclaration())
    reportFatalError("External lambda replay did not emit kernel '" +
                     KernelName +
                     "'; its launch must be in the saved translation unit");
  if (Kernel->getFunctionType() != OldKernel->getFunctionType() ||
      Kernel->getCallingConv() != OldKernel->getCallingConv() ||
      Replayed->getDataLayout() != Original.getDataLayout())
    reportFatalError("External lambda replay changed the kernel interface");
  auto M = cloneKernelFromModules({*Replayed, Original}, KernelName);
  internalize(*M, KernelName);
  runCleanupPassPipeline(*M);
  return M;
}
} // namespace proteus

extern "C" void __proteus_register_external_lambda(uint64_t ID,
                                                   const char *Filename,
                                                   const char *Descriptor) {
  if (!Filename || !*Filename || !Descriptor || !*Descriptor)
    proteus::reportFatalError(
        "external_lambda requires a filename and source "
        "metadata; compile with ProteusASTChecker enabled");
  auto &R = proteus::registry();
  std::lock_guard<std::mutex> Lock(R.Mutex);
  auto It = R.Sources.find(ID);
  if (It != R.Sources.end()) {
    if (It->second->Filename != Filename ||
        (It->second->DescriptorAddress != Descriptor &&
         It->second->Descriptor != Descriptor))
      proteus::reportFatalError(
          "An external lambda site cannot change its file "
          "or source context within a process");
    return;
  }
  auto S = std::make_shared<proteus::ExternalLambdaSource>();
  S->Filename = Filename;
  S->Descriptor = Descriptor;
  S->DescriptorAddress = Descriptor;
  R.Sources.emplace(ID, std::move(S));
  ++R.Generation;
}
