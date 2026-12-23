// clang-format off
// RUN: %clang -std=c++17 -fsyntax-only -Xclang -verify -I%proteus_include -fplugin=%plugin %s
// Keep Clang verification directives and their relative locations intact.

#include <proteus/JitInterface.h>

void api(const std::string &Filename, int X) {
  (void)proteus::external_lambda(Filename, [X] { return X; });
  (void)proteus::external_lambda(
      Filename, [X = proteus::jit_variable(X)] { return X; });
  auto Indirect = [X] { return X; };
  // expected-error@+1 {{requires a direct lambda expression outside macro expansions}}
  (void)proteus::external_lambda(Filename, Indirect);
  // expected-error@+1 {{does not support generic lambdas}}
  (void)proteus::external_lambda(Filename, [](auto X) { return X; });
}

#define WHOLE_LAMBDA [X] { return X; }
void macro(int X) {
  // expected-error@+1 {{requires a direct lambda expression outside macro expansions}}
  (void)proteus::external_lambda("kernel.lambda", WHOLE_LAMBDA);
}

// clang-format on
