// clang-format off
// RUN: %clang -std=c++17 -O0 -c -o %t.o -Xclang -verify -I%proteus_include -fplugin=%plugin %s
// Keep Clang verification directives and their relative locations intact.

#include <proteus/JitInterface.h>

void cannot_execute_validation_hook() {
  // expected-error@+1 {{external lambda validation hook requires syntax-only compilation}}
  proteus::detail::__external_lambda_replacement([] {}, [] {});
}

// clang-format on
