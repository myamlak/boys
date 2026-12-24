# boys

[![CI](https://github.com/myamlak/boys/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/myamlak/boys/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-BSD--3--Clause-blue)](LICENSE)
[![version](https://img.shields.io/github/v/tag/myamlak/boys?label=version)](https://github.com/myamlak/boys/tags)

**The Boys function for quantum chemistry**, for C++20 and CUDA:

F_n(x) = ∫₀¹ t²ⁿ exp(−x t²) dt, for n = 0 to 32 and every x ≥ 0.

```cpp
#include <boys/boys.hpp>

double f[5];
boys::AllOrders<4>(1.5, f);   // f[n] = F_n(1.5) for n = 0, 1, 2, 3, 4
```

- **Accurate, with a proof.** Every value is within 10⁻¹⁴ F_n(x) in double and 3·10⁻⁷ F_n(x) in single
  precision, on the CPU and on the GPU.
- **No overhead.** Headers only. The compiler puts the arithmetic into your own loop, with SSE2, AVX2, AVX-512, NEON
  or CUDA.
- **Yours to tune.** There are many ways to compute F_n, all with the same accuracy. Take the default, let the library
  [measure](docs/measuring.md) which one is fastest for your program, or add [your own](docs/your-own-method.md).
- **One program for every processor,** if you need it: the optional [compiled library](docs/compiled.md) chooses the
  instructions at run time. It also serves C, Fortran and Python.

## Start

Copy the folder `include/boys` into your project, or let CMake fetch it:

```cmake
include(FetchContent)
FetchContent_Declare(boys GIT_REPOSITORY https://github.com/myamlak/boys.git GIT_SHALLOW ON GIT_TAG v6.0.0)
FetchContent_MakeAvailable(boys)
target_link_libraries(my_program PRIVATE boys::boys)
```

Compile with `-O3 -march=native`, or with `/O2 /arch:AVX2` in Visual Studio.

| You have | and want | Call |
| --- | --- | --- |
| one x | F_n | `boys::Single<n>(x)` |
| one x | F_0 to F_n | `boys::AllOrders<n>(x, out)` |
| many x | F_n | `boys::FixedN<n>(x, out, count)` |
| many x | F_0 to F_n | `boys::AllN<n>(x, out, count, boys::ByOrder{})` |

`float` arrays give single precision. If n is known only at run time, it is the first argument: `boys::Single(n, x)`.

## Documentation

### Use it

| Page | |
| --- | --- |
| [Getting started](docs/getting-started.md) | installing, compiler options, a first program |
| [The calls](docs/calls.md) | which call fits, and how the results lie in memory |
| [Integrals](docs/integrals.md) | from F_n to potentials, fields and repulsion integrals, with code |
| [On a GPU](docs/gpu.md) | in your own CUDA kernel, and for whole arrays |
| [The compiled library](docs/compiled.md) | `boys::compiled`: one program for every processor; C, Fortran and Python |
| [Examples](docs/examples.md) | complete programs, from the first call to a Hartree-Fock energy |
| [Everything at a glance](docs/overview.md) | all headers, settings and limits on one page |
| [Messages and what they mean](docs/problems.md) | when something does not work |

### Make it fast

| Page | |
| --- | --- |
| [Measuring](docs/measuring.md) | **every way to measure speed and errors, and how to read the numbers** |
| [Choosing an option](docs/choosing-an-option.md) | what the options are, and how to name one |
| [My program is slower than I expected](docs/speed.md) | a list to go through |
| [Comparing with other libraries](docs/comparing.md) | FABO, Libint, libcint and others, on your machine |

### Understand and extend it

| Page | |
| --- | --- |
| [Accuracy](docs/accuracy.md) | the bounds, and how they are proved |
| [How it works](docs/how-it-works.md) | the methods inside |
| [Your own method](docs/your-own-method.md) | your formula or kernel in all calls of the library |
| [Working on boys](CONTRIBUTING.md) | building, testing, and adding to the library |
| [Changes](CHANGELOG.md) | what is new in each version |

## Requirements

GCC 12, Clang 16 or Visual Studio 2022, or newer. CMake 3.25 if you use CMake. CUDA 12 or newer for the GPU
part. There are no other dependencies.

The repository contains no code of other projects. Its programs in `tools/` use python-flint to prove the bounds, and
the [comparison](docs/comparing.md) downloads the other libraries, each under its own licence, to a folder of yours.

To cite the library, use [CITATION.bib](CITATION.bib). The licence is BSD-3-Clause.
