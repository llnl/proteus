// RUN: %clang -std=c++17 -fsyntax-only -I%proteus_include -fplugin=%plugin %s

#include <proteus/JitInterface.h>

using proteus::detail::__external_lambda_replacement;

using Index = int;
struct View {
  int *Data;
};

void valid(int *Data, int N, View V) {
  __external_lambda_replacement(
      [Data, N](int I) { Data[I] = N; },
      [Data, N](Index J) -> void { Data[J] = N * 2; });
  __external_lambda_replacement([](int) { return 1; },
                                [](Index) -> int { return 2; });
  __external_lambda_replacement([] {}, []() noexcept(false) {});
  __external_lambda_replacement([&N]() mutable noexcept { ++N; },
                                [&N]() mutable noexcept(true) { N += 2; });
  __external_lambda_replacement([V](int I) { V.Data[I] = 1; },
                                [V](int I) { V.Data[I] = 2; });
  __external_lambda_replacement(
      [P = Data, Count = N](int I) { P[I] = Count; },
      [P = Data, Count = N](int I) { P[I] += Count; });
  __external_lambda_replacement([&Ref = N] { return Ref; },
                                [&Ref = N] { return 2 * Ref; });
  __external_lambda_replacement([Copy = V] { return Copy.Data; },
                                [Copy = V] { return Copy.Data + 1; });
  // Implicit captures still compare the actual bindings and capture order.
  __external_lambda_replacement([=](int I) { Data[I] = N; },
                                [=](int I) { Data[I] += N; });
  int Array[3] = {};
  __external_lambda_replacement([Array](int I) { return Array[I]; },
                                [Array](int I) { return Array[I] + 1; });
  // The new body can change even when inferred return types are references.
  __external_lambda_replacement([Data]() -> int & { return Data[0]; },
                                [Data]() -> int & { return Data[1]; });
  // Preserve the existing registration rules in generated validation source.
  (void)proteus::register_lambda(__external_lambda_replacement(
      [X = proteus::jit_variable(N)] { return X; },
      [X = proteus::jit_variable(N)] { return X + 1; }));
}

struct Owner {
  int Value;
  void valid() {
    __external_lambda_replacement([this] { return Value; },
                                  [this] { return Value + 1; });
    __external_lambda_replacement([*this] { return Value; },
                                  [*this] { return Value + 1; });
  }
};

template <typename T> void instantiated(T Value) {
  __external_lambda_replacement([Value](T I) { return Value + I; },
                                [Value](T I) { return Value - I; });
}

void instantiate() {
  instantiated(1);
  instantiated(1.0);
}
