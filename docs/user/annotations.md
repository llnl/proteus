# Code Annotations

This page covers Proteus's annotation-based interface for runtime
specialization.
It includes both attribute-based annotations and the C++ annotation helpers for
specializing scalars, arrays, objects, and captured lambda state.

This interface requires compiling the user application with Clang so the
Proteus pass can observe the annotations and instrument the annotated regions.

If you want to construct JIT code directly instead of annotating existing code,
see the [C++ frontend API](cpp-frontend.md) or the [DSL API](dsl.md).

## Kernels / Functions

The interface for host functions and device kernel functions is the same.
Proteus relies on the `annotate` attribute, which allows metadata to be
attached to any function, whether it runs on the CPU or as a GPU kernel.

Here is a DAXPY (double-precision scaled vector addition) example:

```cpp title="Host"
__attribute__((annotate("jit", 1, 2)))
void daxpy(double A, size_t N, double *X, double *Y) {
  for (size_t I = 0; I < N; ++I)
    Y[I] = A * X[I] + Y[I];
}
```

```cuda title="Device"
__global__
__attribute__((annotate("jit", 1, 2)))
void daxpy(double A, size_t N, double *X, double *Y) {
  int Tid = threadIdx.x + (blockIdx.x * blockDim.x);
  int Stride = blockDim.x * gridDim.x;
  for (int I = Tid; I < N; I += Stride)
    X[I] = A * X[I] + Y[I];
}
```

Here, the `annotate("jit", 1, 2)` attribute marks the function for JIT
compilation.
The comma-separated list after `jit` specifies which arguments
(1-indexed) Proteus should specialize: in this case, the scaling factor `A` and
the vector size `N`.

!!! note
    Function arguments are **1-indexed**.

When specializing, Proteus folds the designated arguments into constants.
This allows the downstream compiler optimization pipeline (for example at `-O3`)
to apply stronger transformations.
Folding runtime values into constants enhances analysis precision and unlocks
optimizations such as constant propagation, control-flow simplification, and
loop unrolling.

## Lambdas

Portability libraries such as RAJA and Kokkos make heavy use of lambdas, so
captured lambda state is an important specialization target.

Lambdas are slightly more complex than plain functions because they capture
variables in closures.
In practice, the greatest opportunities for specialization are often in the
captured variables rather than the argument list.

Proteus therefore requires lambda functions to be **registered** with the
runtime using `proteus::register_lambda`.
To mark captured variables for specialization, they must be explicitly wrapped
with `proteus::jit_variable`.

Here is a simple example:

```cpp title="Host"
auto DaxpyLambda = proteus::register_lambda(
    [=, A = proteus::jit_variable(A), N = proteus::jit_variable(N)]() {
      for (size_t I = 0; I < N; ++I)
        Y[I] = A * X[I] + Y[I];
    });
DaxpyLambda();
```

```cuda title="Device"
template <typename Lambda>
__global__
void kernel(Lambda &&Func) {
  Func();
}

auto DaxpyLambda = proteus::register_lambda(
    [=, A = proteus::jit_variable(A), N = proteus::jit_variable(N)] __device__() {
      for (size_t I = 0; I < N; ++I)
        Y[I] = A * X[I] + Y[I];
    });
kernel<<<blocks, threads>>>(DaxpyLambda);
```

Proteus automatically JIT-compiles a kernel that calls a registered device
lambda. Explicit kernel annotations remain available for specializing kernel
arguments or kernels without registered lambdas.

Registered lambdas must be callable as `const`; mutable lambdas are unsupported.
Captures marked with `jit_variable` must remain read-only. Attempting to mutate
a variable captured by `jit_variable` will create undefined behavior. A const
lambda may still write through ordinary pointer captures or explicit arguments,
and those writes can prevent specialization of another closure.

Keep registered lambdas in automatic storage and move them as complete
objects. Whole-object copies, including copies inside containing structs or
arrays, are supported. Partial byte copies, writes through type-erased mutable
pointers, union storage, global-lifetime wrappers, and construction in storage
whose automatic lifetime cannot be established are rejected by the frontend.
Publishing wrapper pointers into global storage or passing them to an opaque
function whose effects cannot be checked is also rejected. Normal GPU kernel
launches and their argument marshalling are supported.

Registered lambdas must also not be copied into global memory using GPU memory
operations such as `hipMemcpy`, `cudaMemcpy`, or their asynchronous variants.
Other forbidden memory-traffic patterns include:

- **Partial or variable-length closure copies.** A `memcpy` or `memmove` must
  completely cover every registered wrapper it overlaps. Copying all of one
  wrapper and only part of the next wrapper in a struct or array is forbidden.
  A runtime length that cannot be proven to satisfy this rule is also rejected.
- **Clearing or patching closure bytes.** `memset` must not overlap a registered
  wrapper, even when it clears the entire object. Writes through a cast such as
  `reinterpret_cast<unsigned char *>(&Body)` are also forbidden, including
  writes performed by a helper receiving that pointer.
- **Publishing closure addresses through memory copies.** Copying a pointer to a
  registered wrapper into a device symbol with `hipMemcpyToSymbol`,
  `cudaMemcpyToSymbol`, or their asynchronous variants is forbidden. The same
  restriction applies to copying pointer bytes into global storage with
  `memcpy`, or into device-accessible storage with GPU copy operations.
  Encoding the address as an integer or relaying it through a byte buffer does
  not make publication legal.
- **Publishing mapped closure addresses.** Writing a mapped address obtained
  through `hipHostGetDevicePointer` or `cudaHostGetDevicePointer` into global
  storage is forbidden. Obtaining an address in a local variable alone is not
  publication.
- **Untrackable updates to closure-pointer slots.** A slot is a variable or
  field holding a pointer to a registered wrapper. Overwriting the same slot
  through multiple helper calls, accessing it through type-erased byte offsets,
  or publishing its address globally is forbidden. Helpers that return the
  address of different such fields depending on a runtime condition are also
  rejected.

Within this source contract, specialization is an optional optimization. If the
compiler cannot prove where a closure's bytes came from, cannot exclude a
clobber, or reaches an analysis work limit, it retains the unspecialized JIT
path. Such an analysis decline is different from a frontend contract error.

## C++ Annotations API

Beyond attribute-based annotations, Proteus also provides a C++ API for
specialization through annotation functions.
This API supports specialization of **scalars**, **arrays**, and **objects**.

When using these APIs, the contract is that annotated arrays and objects are
treated as **read-only** within the specialized code.
Specialized contents may be folded into constants, so these helpers are for
inputs that should not be mutated by the specialized region.

The C++ annotations API includes:

- `template<typename T> proteus::jit_arg(T Scalar)` for specializing a scalar
  value
- `template<typename T> proteus::jit_array(T *Arr, size_t NumElts)` for
  specializing array contents
- `template<typename T> proteus::jit_object(T *Obj or T &Obj)` for specializing
  a trivially copyable object (copyable via `std::memcpy`)

When you annotate a function or kernel with these APIs, Proteus will JIT-compile
it automatically.
There is no need to also use the `annotate` attribute.

Here is the same DAXPY example written with annotation functions:

```cpp title="Host"
void daxpy(double A, size_t N, double *X, double *Y) {
  proteus::jit_arg(A);
  proteus::jit_arg(N);
  for (std::size_t I = 0; I < N; ++I)
    Y[I] += X[I] * A;
}
```

```cuda title="Device"
__global__
void daxpy(double A, size_t N, double *X, double *Y) {
  proteus::jit_arg(A);
  proteus::jit_arg(N);
  int Tid = threadIdx.x + (blockIdx.x * blockDim.x);
  int Stride = blockDim.x * gridDim.x;
  for (int I = Tid; I < N; I += Stride)
    X[I] = A * X[I] + Y[I];
}
```

`jit_array()` and `jit_object()` are used similarly:

```cpp title="Array Specialization"
void sum_prefix(const double *A, double *Out, size_t N) {
  proteus::jit_array(A, N);
  Out[0] = A[0];
  for (size_t I = 1; I < N; ++I)
    Out[I] = Out[I - 1] + A[I];
}
```

```cpp title="Object Specialization"
struct Params {
  int Tile;
  double Scale;
};

void saxpy(const Params &P, double *X, double *Y, size_t N) {
  proteus::jit_object(P);
  for (size_t I = 0; I < N; ++I)
    Y[I] += X[I] * P.Scale;
}
```
