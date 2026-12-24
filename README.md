# boys

[![CI](https://github.com/myamlak/boys/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/myamlak/boys/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-BSD--3--Clause-blue)](LICENSE)
[![version](https://img.shields.io/github/v/tag/myamlak/boys?label=version)](https://github.com/myamlak/boys/tags)

`boys` is a header-only C++20 and CUDA library for the Boys function

F_n(x) = ∫₀¹ t²ⁿ exp(−x t²) dt, n = 0, …, 32, x ≥ 0,

on which the molecular integrals over Gaussian basis functions are built.

- **Guaranteed accuracy.** The relative error of every value is at most 10⁻¹⁴ in double and 3·10⁻⁷ in single precision,
  for all orders and arguments where F_n(x) is a normal number. The bounds are [proved](docs/accuracy.md) and tested.
- **Performance.** The functions are inlined into the calling loop and vectorized with SSE2, AVX2, AVX-512 or NEON.
  The algorithm is chosen at compile time. An order known when compiling becomes a constant, without run-time overhead.
- **Selectable algorithms.** A table with a short Taylor sum around the nearest point, Chebyshev and rational
  approximations with different table sizes. All meet the same guarantee. Their proved bounds differ and are listed
  below. A [benchmark program](docs/measuring.md) determines the fastest for a given processor or GPU and workload and
  generates the corresponding configuration.
- **Extensible.** [User-defined methods and kernels](docs/your-own-method.md) work with the interface, the error analysis and
  the benchmarks of the library.

## Example

```cpp
#include <boys/boys.hpp>

double f[5];
boys::AllOrders<4>(1.5, f);                               // f[n] = F_n(1.5), n = 0, …, 4

double x[256] = {}, out[5 * 256];
boys::AllN<4>(x, out, 256, boys::ByOrder{});              // out[n * 256 + i] = F_n(x[i])
```

| Function | Result |
| --- | --- |
| `Single<n>(x)` | F_n(x) |
| `AllOrders<n>(x, out)` | F_0(x), …, F_n(x) |
| `FixedN<n>(x, out, count)` | F_n for an array of arguments |
| `AllN<n>(x, out, count, layout)` | F_0, …, F_n for an array of arguments |
| `AllNAtOrders(n, x, out, count, layout)` | F_0, …, F_n[i] for arguments with individual orders |

The precision is the type of `x` and of the output array, `double` or `float`, which have the same type. `Single` returns
the type of `x`. `AllOrders` takes its precision from `out`, so a `double` x with a `float` array is rounded to `float`
first. Orders passed as the first argument, as in `boys::Single(n, x)`, are known only at run time. The same computations
are available [in CUDA kernels and for device arrays](docs/gpu.md). In kernels there are `Single` and `AllOrders`. The
arrays on a device have `FixedN`, `AllN` and `AllNAtOrders`.

## Accuracy

<!-- bounds: written by tools/published_bounds.py -->

| Proved bound, relative to F_n(x) | double | float, CPU | float, CUDA |
| --- | --- | --- | --- |
| function table (default), x < 106 | 3.6·10⁻¹⁶ | 6.9·10⁻⁸ | 1.4·10⁻⁷ |
| every option, x ≥ 106 | 7.5·10⁻¹⁵ | 6.0·10⁻⁸ | 6.0·10⁻⁸ |
| fits, each order from its own (`Pack::kOrders`), x < 32 | 1.9·10⁻¹⁵ | 2.1·10⁻⁷ | 2.5·10⁻⁷ |
| fits, `Pack::kArguments` (recursion for `kNarrow` and `kCoarsest`), x < 32 | 7.6·10⁻¹⁵ | 2.1·10⁻⁷ | 2.5·10⁻⁷ |
| `boys::MostDigits`, every x | 3.6·10⁻¹⁶ | 6.0·10⁻⁸ | 1.4·10⁻⁷ |

<!-- end of bounds -->

The bounds are proved for all orders from 0 to 32. CI proves them again on every change and fails if this table is out of
date. The page [Accuracy](docs/accuracy.md) gives the bound of every single option, explains
[how the accuracy is determined](docs/accuracy.md#how-the-accuracy-is-determined), and lists the largest errors found in tests.

## Installation

With CMake and FetchContent:

```cmake
include(FetchContent)
FetchContent_Declare(boys GIT_REPOSITORY https://github.com/myamlak/boys.git GIT_SHALLOW ON GIT_TAG v6.0.0)
FetchContent_MakeAvailable(boys)
target_link_libraries(my_program PRIVATE boys::boys)
```

As a git submodule:

```
git submodule add https://github.com/myamlak/boys.git external/boys
git -C external/boys checkout v6.0.0
```

```cmake
add_subdirectory(external/boys)
target_link_libraries(my_program PRIVATE boys::boys)
```

The library can also be [installed](docs/getting-started.md#installation) and found with `find_package`. Without CMake, add
the directory `include` to the include path.

Compile with `-O3 -march=native` (GCC, Clang) or `/O2 /arch:AVX2` (Visual C++). For binaries that run on different
x86-64 processors, and for C, Fortran and Python, there is an optional [compiled library](docs/compiled.md),
`boys::compiled`, which selects the instruction set at run time.

**Requirements:** GCC 12, Clang 16 or Visual Studio 2022, or later; CMake 3.25 for the CMake build; CUDA 12 or later for GPUs.
There are no other dependencies.

## Documentation

The **[API reference](https://myamlak.github.io/boys/namespaceboys.html)** describes every function, option and type.

| Usage | |
| --- | --- |
| [Getting started](docs/getting-started.md) | installation, compiler options, a first program |
| [Functions](docs/calls.md) | interface, array layouts, preconditions |
| [Molecular integrals](docs/integrals.md) | nuclear attraction, electron repulsion, potentials and range separation, with code |
| [CUDA](docs/gpu.md) | use in kernels and for device arrays |
| [Compiled library](docs/compiled.md) | selection of the instruction set at run time; C, Fortran and Python |
| [Examples](docs/examples.md) | complete programs |
| [Headers and settings](docs/overview.md) | headers, CMake variables, macros and limits |
| [Troubleshooting](docs/problems.md) | error messages and their causes |

| Accuracy and performance | |
| --- | --- |
| [Accuracy](docs/accuracy.md) | error bounds and their proof |
| [Measuring](docs/measuring.md) | benchmarks and error measurements, and their interpretation |
| [Options](docs/choosing-an-option.md) | the available algorithms and their selection |
| [Performance guide](docs/speed.md) | factors that determine the speed of an application |
| [Comparison with other libraries](docs/comparing.md) | FABO, Libint, libcint and others |

| Development | |
| --- | --- |
| [Algorithms](docs/how-it-works.md) | the numerical methods |
| [User-defined methods](docs/your-own-method.md) | adding a method or kernel in an application |
| [Contributing](CONTRIBUTING.md) | building, testing and extending the library |
| [Changes](CHANGELOG.md) | release notes |

## Citation and license

Please cite the library with [CITATION.bib](CITATION.bib). It is distributed under the [BSD 3-Clause License](LICENSE).

The repository contains no third-party code. The scripts that generate the tables and prove the bounds use python-flint.
The comparison downloads the other libraries, each under its own license.
