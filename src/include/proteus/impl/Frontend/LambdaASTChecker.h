#ifndef PROTEUS_FRONTEND_LAMBDA_AST_CHECKER_H
#define PROTEUS_FRONTEND_LAMBDA_AST_CHECKER_H

#include <memory>

namespace clang {
class ASTConsumer;
class CompilerInstance;
} // namespace clang

namespace proteus {
std::unique_ptr<clang::ASTConsumer>
createLambdaASTConsumer(clang::CompilerInstance &CI, bool CaptureReplaySource);
}

#endif
