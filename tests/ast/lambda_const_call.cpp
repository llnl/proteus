// Test the header contract independently of the AST plugin.
// clang-format off
// RUN: %clang -std=c++17 -fsyntax-only -I%proteus_include %s
// RUN: %clang -std=c++17 -fsyntax-only -I%proteus_include -DTEST_MUTABLE -Xclang -verify -Xclang -verify-ignore-unexpected=note %s
// clang-format on

#include <proteus/JitInterface.h>

void valid() {
  auto Ordinary = proteus::register_lambda([X = 1](int Y) { return X + Y; });
  auto Generic = proteus::register_lambda([X = 1](auto Y) { return X + Y; });
  auto Noexcept = proteus::register_lambda([](auto Y) noexcept { return Y; });
  static_assert(std::is_same_v<decltype(Ordinary(2)), int>);
  static_assert(std::is_same_v<decltype(Generic(2)), int>);
  static_assert(std::is_same_v<decltype(Generic(2.0)), double>);
  static_assert(std::is_same_v<decltype(Noexcept(2)), int>);

  auto Forward = proteus::register_lambda([](auto &&Value) -> decltype(auto) {
    return std::forward<decltype(Value)>(Value);
  });
  int Value = 0;
  static_assert(std::is_same_v<decltype(Forward(Value)), int &>);
  static_assert(std::is_same_v<decltype(Forward(1)), int &&>);

  // Writing through a captured pointer does not require a mutable lambda.
  auto Output = proteus::register_lambda([P = &Value](auto V) { *P = V; });
  Output(1);
}

#ifdef TEST_MUTABLE
// expected-error@* 4 {{mutable lambdas are unsupported}}
void invalid() {
  proteus::register_lambda([X = 1]() mutable { return ++X; })();
  proteus::register_lambda([X = 1](auto Y) mutable { return X += Y; })(2);
  // These must not bypass the check through function-pointer conversion.
  proteus::register_lambda([](int X) mutable { return X; })(2);
  proteus::register_lambda([](auto X) mutable { return X; })(2);
}
#endif
