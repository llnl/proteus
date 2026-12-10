// clang-format off
// RUN: %clang -std=c++17 -fsyntax-only -Xclang -verify -Xclang -verify-ignore-unexpected=note -I%proteus_include -fplugin=%plugin %s
// clang-format on

#include <proteus/JitInterface.h>

static auto makeBody(int Value) {
  return proteus::register_lambda(
      [X = proteus::jit_variable(Value)] { return X; });
}
using Registered = decltype(makeBody(0));

// Reject publication even though the closure itself has automatic or dynamic
// storage. A later invocation need not contain the publishing store in its IR.
template <typename F>
// clang-format off
// expected-error@+2 {{a pointer to a registered lambda cannot be stored in global-lifetime storage}}
// clang-format on
F *PublishedDestination;
template <typename F>
// clang-format off
// expected-error@+2 {{a pointer to a registered lambda cannot be stored in global-lifetime storage}}
// clang-format on
const F *PublishedSource;

void publish(Registered *Destination, const Registered *Source) {
  // expected-error@+1 {{cannot be stored in global-lifetime storage}}
  PublishedDestination<Registered> = Destination;
  PublishedSource<Registered> = Source;
}

void overwrite(const char *Message) {
  if (Message[0])
    // expected-error@+1 {{cannot be stored in global-lifetime storage}}
    __builtin_memcpy(PublishedDestination<Registered>,
                     PublishedSource<Registered>, sizeof(Registered));
}

struct Plan {
  Registered *Destination;
  const Registered *Source;
};
// clang-format off
// expected-error@+2 {{a pointer to a registered lambda cannot be stored in global-lifetime storage}}
// clang-format on
Plan GlobalPlan;
// clang-format off
// expected-error@+2 {{a pointer to a registered lambda cannot be stored in global-lifetime storage}}
// clang-format on
Registered *GlobalSlots[2];

void staticSlot(Registered *Body) {
  // clang-format off
  // expected-error@+2 {{a pointer to a registered lambda cannot be stored in global-lifetime storage}}
  // clang-format on
  static Registered *Slot = Body;
}

void *ErasedGlobal;
void publishErased(Registered *Body) {
  // clang-format off
  // expected-error@+2 {{a pointer to a registered lambda cannot be stored in global-lifetime storage}}
  // clang-format on
  ErasedGlobal = static_cast<void *>(Body);
}

// Local containers and pointer slots remain legal, including the local-slot
// aliasing-memcpy regression in the GPU suite.
void localStorage(Registered *Body) {
  Registered *Slot = Body;
  Plan LocalPlan{Body, Body};
  (void)Slot;
  (void)LocalPlan;
}

// Erasing the type in a local variable must not hide later publication.
template <typename F> void publishLocalAlias(F *Body) {
  void *Alias = Body;
  const void *SecondAlias = Alias;
  // expected-error@+1 {{cannot be stored in global-lifetime storage}}
  ErasedGlobal = const_cast<void *>(SecondAlias);
}
template void publishLocalAlias<Registered>(Registered *);

void publishAssignedAlias(Registered *Body, bool Flag) {
  void *Alias = nullptr;
  void *Next = nullptr;
  // Propagate through the back edge, not just lexical initializer order.
  do {
    Next = Alias;
    Alias = Body;
  } while (Flag);
  // expected-error@+1 {{cannot be stored in global-lifetime storage}}
  ErasedGlobal = Next;
}

void initializeStaticAlias(Registered *Body) {
  void *Alias = Body;
  // expected-error@+1 {{cannot be stored in global-lifetime storage}}
  static void *Slot = Alias;
}

unsigned GlobalIndex;
void localErasedStorage(Registered *Body) {
  void *Slots[2] = {};
  Slots[GlobalIndex & 1] = Body;
  // Pointer arithmetic and reversed subscripts also address local storage.
  *(Slots + (GlobalIndex & 1)) = Body;
  (GlobalIndex & 1)[Slots] = Body;
  struct {
    void *Slots[2];
  } Local{};
  Local.Slots[GlobalIndex & 1] = Body;
}

void *ErasedGlobalSlots[2];
void publishIndexedAlias(Registered *Body) {
  void *Alias = Body;
  // expected-error@+1 {{cannot be stored in global-lifetime storage}}
  ErasedGlobalSlots[GlobalIndex & 1] = Alias;
}

void publishConditionalDestination(Registered *Body, bool Flag) {
  void *Local[2] = {};
  // expected-error@+1 {{cannot be stored in global-lifetime storage}}
  (Flag ? ErasedGlobalSlots : Local)[0] = Body;
}

// Follow aliases of the destination slot as well as the stored pointer.
void publishDestinationAlias(Registered *Body) {
  void **Slot = &ErasedGlobal;
  // expected-error@+1 {{cannot be stored in global-lifetime storage}}
  *Slot = Body;
}

void publishAssignedDestination(Registered *Body, bool Flag) {
  void **Slot = nullptr;
  void **Next = nullptr;
  do {
    Next = Slot;
    Slot = &ErasedGlobal;
  } while (Flag);
  // expected-error@+1 {{cannot be stored in global-lifetime storage}}
  *Next = Body;
}

// Merely computing a scalar from a closure does not publish its address.
int GlobalResult;
bool GlobalPresent;
void observeClosure(Registered *Body) {
  int Result = (*Body)();
  bool Present = Body != nullptr;
  GlobalResult = Result;
  GlobalPresent = Present;
  GlobalResult = (*Body)();
  GlobalPresent = Body != nullptr;
}

void reassignLocalSlot(Registered *Body) {
  void **Slot = &ErasedGlobal;
  // Replacing a local pointer variable does not write through its old value.
  Slot = reinterpret_cast<void **>(Body);
}

void saveLocally(void **Slot, void *Pointer) { *Slot = Pointer; }
void localSlotHelper(Registered *Body) {
  void *Slot = nullptr;
  saveLocally(&Slot, Body);
}

// Scalar loads remain values even when reached through a local pointer alias.
void observeScalarLoad(Registered *Body) {
  const int *Data = reinterpret_cast<const int *>(Body);
  int Result = Data[0];
  GlobalResult = Result;
  GlobalResult = *Data;
}

// An explicit integer encoding of the address still publishes the pointer.
__UINTPTR_TYPE__ GlobalAddress;
void publishEncodedAddress(Registered *Body) {
  auto Address = reinterpret_cast<__UINTPTR_TYPE__>(Body);
  // expected-error@+1 {{cannot be stored in global-lifetime storage}}
  GlobalAddress = Address;
}

// A generic helper's source and destination must not be combined across calls.
// Detailed interprocedural publication diagnostics are deferred; IR clobber
// validation does not depend on those diagnostics.
void storePointer(void **Slot, void *Value) { *Slot = Value; }
void independentCalls(Registered *Body, int *Unrelated) {
  void *Local = nullptr;
  storePointer(&Local, Body);
  storePointer(&ErasedGlobal, Unrelated);
}
