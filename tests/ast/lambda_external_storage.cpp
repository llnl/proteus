// clang-format off
// RUN: %clang -std=c++17 -fsyntax-only -Xclang -verify -Xclang -verify-ignore-unexpected=note -I%proteus_include -fplugin=%plugin %s
// clang-format on

#include <new>
#include <proteus/JitInterface.h>

static auto makeBody(int Value) {
  return proteus::register_lambda(
      [X = proteus::jit_variable(Value)] { return X; });
}
using Registered = decltype(makeBody(0));
struct Envelope {
  Registered Body;
};

void *externalStorage();

void constructExternally(const Registered &Initial) {
  void *Storage = externalStorage();
  // expected-error@+1 {{automatic lifetime cannot be established}}
  new (Storage) Registered(Initial);
}

void constructThroughPointer(Registered *Destination,
                             const Registered &Initial) {
  // expected-error@+1 {{automatic lifetime cannot be established}}
  new (Destination) Registered(Initial);
}

template <typename F>
void constructThroughTemplate(F *Destination, const F &Initial) {
  // expected-error@+1 {{automatic lifetime cannot be established}}
  new (Destination) F(Initial);
}
void instantiateConstruction(Registered *Destination,
                             const Registered &Initial) {
  constructThroughTemplate(Destination, Initial);
}

void constructOnHeap(const Registered &Initial) {
  // expected-error@+1 {{automatic lifetime cannot be established}}
  auto *Body = new Registered(Initial);
  (void)Body;
}

alignas(Registered) unsigned char GlobalStorage[sizeof(Registered)];
void constructGlobally(const Registered &Initial) {
  // expected-error@+1 {{automatic lifetime cannot be established}}
  new (GlobalStorage) Registered(Initial);
}

void constructEnvelope(void *Storage, const Registered &Initial) {
  // expected-error@+1 {{automatic lifetime cannot be established}}
  new (Storage) Envelope{Initial};
}

void constructLocally(const Registered &Initial) {
  alignas(Registered) unsigned char Buffer[sizeof(Registered)];
  auto *Body = new (Buffer) Registered(Initial);
  (void)Body;

  struct Local {
    alignas(Registered) unsigned char Buffer[sizeof(Registered)];
  } LocalStorage;
  Body = new (LocalStorage.Buffer) Registered(Initial);
  (void)Body;
}

void constructThroughLocalPointer(const Registered &Initial) {
  alignas(Registered) unsigned char Buffer[sizeof(Registered)];
  void *Alias = Buffer;
  // expected-error@+1 {{automatic lifetime cannot be established}}
  new (Alias) Registered(Initial);
}

void constructThroughLocalPointerContainers(const Registered &Initial,
                                            void *External) {
  struct Local {
    void *Pointer;
  } Slot{External};
  // expected-error@+1 {{automatic lifetime cannot be established}}
  new (Slot.Pointer) Registered(Initial);
  void *Pointers[1] = {External};
  // expected-error@+1 {{automatic lifetime cannot be established}}
  new (Pointers[0]) Registered(Initial);
}
