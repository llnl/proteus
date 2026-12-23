// clang-format off
// RUN: %clang -std=c++17 -fsyntax-only -ferror-limit=0 -Xclang -verify -I%proteus_include -fplugin=%plugin %s
// RUN: %clang -std=c++23 -fsyntax-only -ferror-limit=0 -Xclang -verify -I%proteus_include -fplugin=%plugin %s
// clang-format on

#include <proteus/JitInterface.h>

using proteus::detail::__external_lambda_replacement;

void signatures() {
  // expected-error@+1 {{external lambda signature}} expected-note@+1 {{original
  // lambda is here}}
  __external_lambda_replacement([](int) {}, [](long) {});
  // expected-error@+1 {{external lambda signature}} expected-note@+1 {{original
  // lambda is here}}
  __external_lambda_replacement([](int) {}, [](int, int) {});
  // expected-error@+1 {{external lambda signature}} expected-note@+1 {{original
  // lambda is here}}
  __external_lambda_replacement([](int) {}, [](int, ...) {});
  // expected-error@+1 {{external lambda signature}} expected-note@+1 {{original
  // lambda is here}}
  __external_lambda_replacement([] { return 1; }, [] { return 1.0; });
  // expected-error@+1 {{external lambda signature}} expected-note@+1 {{original
  // lambda is here}}
  __external_lambda_replacement([](int &) {}, [](const int &) {});
  // expected-error@+1 {{external lambda signature}} expected-note@+1 {{original
  // lambda is here}}
  __external_lambda_replacement([](int *) {}, [](const int *) {});
  // expected-error@+1 {{external lambda signature}} expected-note@+1 {{original
  // lambda is here}}
  __external_lambda_replacement([] {}, []() mutable {});
  // expected-error@+1 {{external lambda signature}} expected-note@+1 {{original
  // lambda is here}}
  __external_lambda_replacement([]() noexcept {}, [] {});
  // expected-error@+1 {{does not support generic or dependent lambda
  // signatures}} expected-note@+1 {{original lambda is here}}
  __external_lambda_replacement([](auto) {}, [](auto) {});
#if __cplusplus >= 202302L
  // expected-error@+1 {{external lambda signature}} expected-note@+1 {{original
  // lambda is here}}
  __external_lambda_replacement([]() consteval { return 1; }, [] { return 1; });
  // expected-error@+1 {{external lambda signature}} expected-note@+1 {{original
  // lambda is here}}
  __external_lambda_replacement([]() static {}, [] {});
#endif
}

void captures(int X, int Y, int *P, const int *Q) {
  // Same number and types of fields do not imply the same bindings.
  // expected-error@+1 {{capture 1 binding/order}} expected-note@+1 {{original
  // lambda is here}}
  __external_lambda_replacement([X] {}, [Y] {});
  // expected-error@+1 {{capture 1 binding/order}} expected-note@+1 {{original
  // lambda is here}}
  __external_lambda_replacement([X, Y] {}, [Y, X] {});
  // expected-error@+1 {{capture count}} expected-note@+1 {{original lambda is
  // here}}
  __external_lambda_replacement([X] {}, [X, Y] {});
  // expected-error@+1 {{capture count}} expected-note@+1 {{original lambda is
  // here}}
  __external_lambda_replacement([X, Y] {}, [X] {});
  // expected-error@+1 {{capture 1 mode}} expected-note@+1 {{original lambda is
  // here}}
  __external_lambda_replacement([X] {}, [&X] {});
  // expected-error@+1 {{capture default}} expected-note@+1 {{original lambda is
  // here}}
  __external_lambda_replacement([=] { return X; }, [&] { return X; });
  // A changed body can change the implicit capture list despite identical [=].
  // expected-error@+1 {{capture count}} expected-note@+1 {{original lambda is
  // here}}
  __external_lambda_replacement([=] { return X; }, [=] { return X + Y; });
  // expected-error@+1 {{capture 1 binding/order}} expected-note@+1 {{original
  // lambda is here}}
  __external_lambda_replacement([=] { return X + Y; }, [=] { return Y + X; });
  // expected-error@+1 {{capture 1 mode}} expected-note@+1 {{original lambda is
  // here}}
  __external_lambda_replacement([&] { return X; }, [&, X] { return X; });
  // expected-error@+1 {{capture 1 type}} expected-note@+1 {{original lambda is
  // here}}
  __external_lambda_replacement([Ptr = P] {}, [Ptr = Q] {});
  // expected-error@+1 {{capture 1 type}} expected-note@+1 {{original lambda is
  // here}}
  __external_lambda_replacement([V = 1] {}, [V = 1L] {});
  // expected-error@+1 {{capture 1 binding/order}} expected-note@+1 {{original
  // lambda is here}}
  __external_lambda_replacement([A = X] {}, [B = X] {});
  // expected-error@+1 {{capture 1 binding/order}} expected-note@+1 {{original
  // lambda is here}}
  __external_lambda_replacement([X] {}, [X = X] {});
  // expected-error@+1 {{capture 1 initializer}} expected-note@+1 {{original
  // lambda is here}}
  __external_lambda_replacement([V = X] {}, [V = Y] {});
  // expected-error@+1 {{capture 1 initializer}} expected-note@+1 {{original
  // lambda is here}}
  __external_lambda_replacement([V = 1] {}, [V = 2] {});
  // expected-error@+1 {{capture 1 initializer}} expected-note@+1 {{original
  // lambda is here}}
  __external_lambda_replacement([&V = X] {}, [&V = Y] {});
  // expected-error@+1 {{external lambda signature}} expected-note@+1 {{original
  // lambda is here}}
  __external_lambda_replacement([P]() -> int & { return *P; },
                                [P] { return *P; });
}

struct Owner {
  int Value;
  void invalid() {
    // expected-error@+1 {{capture 1 mode}} expected-note@+1 {{original lambda
    // is here}}
    __external_lambda_replacement([this] {}, [*this] {});
  }
};

template <typename T> void instantiated(T Value) {
  // expected-error@+1 {{external lambda signature}} expected-note@+1 {{original
  // lambda is here}}
  __external_lambda_replacement([Value](T) {}, [Value](T *) {});
}

void invalid_arguments() {
  // expected-error@+1 {{requires two direct lambda expressions}}
  __external_lambda_replacement(1, [] {});
  auto Original = [] {};
  // expected-error@+1 {{requires two direct lambda expressions}}
  __external_lambda_replacement(Original, [] {});
  // An explicit conversion must not be stripped to expose a different type.
  // expected-error@+1 {{requires two direct lambda expressions}}
  __external_lambda_replacement(+[] {}, +[] {});
  instantiated(1);
}

void still_check_capture_mutation(int N) {
  (void)proteus::register_lambda(__external_lambda_replacement(
      [X = proteus::jit_variable(N)]() mutable { return X; },
      // expected-error@+1 {{capture must remain read-only}}
      [X = proteus::jit_variable(N)]() mutable { return ++X; }));
}
