# boys: the Boys function for quantum chemistry

[![CI](https://github.com/myamlak/boys/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/myamlak/boys/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-BSD--3--Clause-blue)](LICENSE)
[![version](https://img.shields.io/github/v/tag/myamlak/boys?label=version)](https://github.com/myamlak/boys/tags)

Every integral over Gaussian functions with a Coulomb potential in it needs the Boys function

F_n(x) = ∫₀¹ t²ⁿ exp(−x t²) dt.

This C++20 library computes it for the orders n = 0 to 32 and every x ≥ 0, in double and single
precision, on the CPU and inside CUDA kernels.

- **Accurate, and proved to be.** Every value is within 10⁻¹⁴ F_n(x) in double and 3·10⁻⁷ F_n(x) in
  single precision. The error is relative to the value itself, also for high orders and large x where
  F_n(x) is tiny. A program in `tools/` proves the bound for each option from its tables.
- **Nothing between your loop and the arithmetic.** The library is a set of headers. A call is compiled
  into your own loop for the instructions your program is compiled for: AVX-512, AVX2, NEON or none.
- **Tunable.** There are several ways to compute F_n, and which is fastest depends on the processor and
  on the program. All of them are options with the same guarantee. Use the default, or measure.

## Start in one minute

Copy `include/boys` into your project, or let CMake fetch it:

```cmake
include(FetchContent)
FetchContent_Declare(boys GIT_REPOSITORY https://github.com/myamlak/boys.git GIT_TAG v6.0.0)
FetchContent_MakeAvailable(boys)
target_link_libraries(my_program PRIVATE boys::boys)
```

```cpp
#include <boys/boys.hpp>

double x = 1.5;
double f[5];
boys::AllOrders<4>(x, f);   // f[n] = F_n(x) for n = 0, 1, 2, 3, 4
```

Compile for the processor you run on: `-O3 -march=native`, or `/O2 /arch:AVX2` with Visual Studio. It
matters: without such an option the compiler may use only the instructions every 64-bit processor has.

## The calls

| You need | Call | Result |
| --- | --- | --- |
| one order, one x | `boys::Single<n>(x)` | the value |
| all orders, one x | `boys::AllOrders<nmax>(x, out)` | `out[n]` |
| one order, many x | `boys::FixedN<n>(x, out, count)` | `out[i]` |
| all orders, many x | `boys::AllN<nmax>(x, out, count, boys::ByOrder{})` | `out[n * count + i]` |
| the same, other layout | `boys::AllN<nmax>(x, out, count, boys::ByArgument{})` | `out[i * (nmax + 1) + n]` |
| an order for each x | `boys::AllNAtOrders(n, x, out, count, boys::ByOrder{})` | `out[k * count + i]`, k ≤ n[i] |

Give the order in angle brackets where your program knows it when it is compiled. Where it does not,
write it as the first argument: `boys::AllOrders(nmax, x, out)`. With `float` arrays the same calls
compute in single precision.

If you have many x at hand, hand them over together: the calls for many arguments are the fastest.

## Another option

```cpp
#include <boys/boys.hpp>
#include <boys/fit_tables/fp64_narrow_powers.hpp>   // the coefficients of this option

using Mine = boys::Option<boys::Route::kChebyshev, boys::Partition::kNarrow,
                          boys::Scheme::kHorner, boys::Pack::kArguments>;

double x[100] = {};
double out[9 * 100];
boys::AllN<8, Mine>(x, out, 100, boys::ByOrder{});
```

The option is part of the call's type, so choosing one costs nothing at run time.
`boys/options.hpp` lists the settings.

## In a CUDA kernel

```cpp
#include <boys/cuda.hpp>

boys::cuda::Memory<double> memory;            // on the host: the tables, once for each device
kernel<<<blocks, 256>>>(memory.Tables(), x, out);

// in the kernel, with boys::device::Tables<double, boys::FunctionTable> tables:
double f[5];
boys::device::AllOrders<4>(tables, x[i], f);
```

`examples/in_a_kernel.cu` is a complete program. For an array of arguments,
`boys::cuda::AllN<8>(memory, x, out, count, boys::ByOrder{})` starts a kernel of the library.

## Also there

- `boys/checked.hpp`: the same calls that check their arguments and return a status.
- `boys/compiled.hpp` and `boys/boys.h`: a compiled library for one program that has to run on any
  processor, and for C. Link `boys::compiled`; set `BOYS_BUILD_COMPILED=ON` where your project adds
  this one.
- `examples/`: small complete programs.

## Requirements

C++20: GCC 12, Clang 16, Visual Studio 2022 or newer. CMake 3.25 if you use CMake. CUDA 12 or newer for
the GPU part. The library itself has no dependencies.

## Citing

`CITATION.bib` has the entry for the library. The licence is BSD-3-Clause.
