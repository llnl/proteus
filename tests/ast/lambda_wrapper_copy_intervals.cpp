// clang-format off
// RUN: %clang -std=c++17 -fsyntax-only -Xclang -verify -Xclang -verify-ignore-unexpected=note -I%proteus_include -fplugin=%plugin %s
// clang-format on

#include <proteus/JitInterface.h>

auto makeBody(int A, int B) {
  return proteus::register_lambda(
      [A = proteus::jit_variable(A), B = proteus::jit_variable(B)] {
        return A + B;
      });
}
using Body = decltype(makeBody(1, 2));
struct Pair {
  Body First;
  Body Second;
  int Suffix;
};
struct Derived : Pair {
  Body Third;
};

void pairs(Pair *Dst, const Pair *Src, unsigned Length) {
  __builtin_memcpy(Dst, Src, sizeof(*Dst));
  __builtin_memcpy(Dst, Src, sizeof(Body));
  __builtin_memcpy(&Dst->Second, &Src->Second, sizeof(Body));
  __builtin_memset(&Dst->Suffix, 0, sizeof(Dst->Suffix));
  __builtin_memset(Dst, 0, 0);
  // expected-error@+1 {{memory builtins cannot write}}
  __builtin_memcpy(Dst, Src, sizeof(Body) + sizeof(int));
  // expected-error@+1 {{memory builtins cannot write}}
  __builtin_memmove(Dst, Src, sizeof(Body) + sizeof(int));
  // expected-error@+1 {{memory builtins cannot write}}
  __builtin_memcpy(&Dst->Second, &Src->Second, Length);
  // expected-error@+1 {{memory builtins cannot write}}
  __builtin_memset(&Dst->Second, 0, sizeof(Body));
}

void bases(Derived *Dst, const Derived *Src) {
  __builtin_memcpy(Dst, Src, sizeof(*Dst));
  // expected-error@+1 {{memory builtins cannot write}}
  __builtin_memcpy(Dst, Src, sizeof(Pair) + sizeof(int));
}

void pointerIndex(Body *Dst, const Body *Src, unsigned Index) {
  __builtin_memcpy(&Dst[Index], &Src[Index], sizeof(Body));
  // expected-error@+1 {{memory builtins cannot write}}
  __builtin_memcpy(&Dst[1], &Src[1], sizeof(int));
}

struct Array {
  Body Elements[1000000];
  int Suffix;
};

void arrays(Array *Dst, const Array *Src) {
  __builtin_memcpy(Dst, Src, sizeof(*Dst));
  __builtin_memcpy(Dst, Src, sizeof(Body) * 999999);
  __builtin_memcpy(&Dst->Elements[1], &Src->Elements[1], sizeof(Body) * 2);
  __builtin_memset(&Dst->Suffix, 0, sizeof(Dst->Suffix));
  // expected-error@+1 {{memory builtins cannot write}}
  __builtin_memcpy(Dst, Src, sizeof(Body) * 999999 + sizeof(int));
  // expected-error@+1 {{memory builtins cannot write}}
  __builtin_memcpy(Dst->Elements, Src->Elements,
                   sizeof(Body) * 999999 + sizeof(int));
  // expected-error@+1 {{memory builtins cannot write}}
  __builtin_memcpy(&Dst->Elements[1], &Src->Elements[1],
                   sizeof(Body) + sizeof(int));
}
