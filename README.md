# boys

[![CI](https://github.com/myamlak/boys/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/myamlak/boys/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-BSD--3--Clause-blue)](LICENSE)
[![version](https://img.shields.io/github/v/tag/myamlak/boys?label=version)](https://github.com/myamlak/boys/tags)

`boys` computes the Boys function

F_n(x) = ∫₀¹ t²ⁿ exp(−x t²) dt, n = 0, …, 32, x ≥ 0,

for programs that need integrals over Gaussian basis functions ([Boys, 1950](https://doi.org/10.1098/rspa.1950.0036)). It is a header-only library for C++20 and CUDA: add it to
the include path and call it. It has no dependencies.

- **Accurate.** Every value where F_n(x) is a normal number has a relative error of at most 10⁻¹⁴ in double and
  3·10⁻⁷ in single precision. This is [proved](docs/accuracy.md) for all orders and arguments, and tested in CI on
  x86-64 and 64-bit ARM, and on a GPU before a release.
- **Fast.** The code is compiled into the calling loop and uses the vector registers where the processor has them.
  An order known at compile time is a constant in it.
- **Adjustable.** There are 55 methods with the same guarantee, and `boys::MostDigits` gives more digits where it can.
  A [program](docs/measuring.md) finds the fastest method for your machine and your calls, and makes it the default.
  Your code stays the same.
- **Extensible.** [Your own method](docs/your-own-method.md) can be called, tested and timed like those of the library.

**Contents:** [Quick start](#quick-start) · [Supported platforms](#supported-platforms) · [How to](#how-to) ·
[Accuracy](#accuracy) · [Questions and answers](#questions-and-answers) · [Documentation](#documentation)

## Quick start

Add the library to a CMake project:

```cmake
include(FetchContent)
FetchContent_Declare(boys GIT_REPOSITORY https://github.com/myamlak/boys.git GIT_SHALLOW ON GIT_TAG v6.0.1)
FetchContent_MakeAvailable(boys)
target_link_libraries(my_program PRIVATE boys::boys)
```

Call it:

```cpp
#include <boys/boys.hpp>
#include <cstdio>

int main() {
    double f[5];
    boys::AllOrders<4>(1.5, f);                   // f[n] = F_n(1.5) for n = 0, …, 4
    std::printf("F_4(1.5) = %.15f\n", f[4]);
}
```

Compile with `-std=c++20` and `-O3` plus the instructions of your processor: `-march=native` with GCC and Clang on
x86-64, `-mcpu=native` with GCC and Clang on ARM, and `/std:c++20 /O2 /arch:AVX2` with Visual C++ on x86-64.

The library also works [as a git submodule, installed, or as a copy of its headers](docs/getting-started.md#installation).

## Supported platforms

| | Vector instructions | Tested in CI with |
| --- | --- | --- |
| **x86-64** (Intel, AMD) | SSE2, AVX2, AVX-512 | Linux (GCC, Clang), Windows (Visual C++), macOS (Apple Clang) |
| **64-bit ARM** (Graviton, Ampere, Grace, Snapdragon, Apple silicon) | NEON | Linux (GCC), Windows (Visual C++) |
| **NVIDIA GPUs** | CUDA 12 or later | compilation only; the tests run on a device before a release |
| **other processors** | none, plain C++ | not tested in CI |

The guarantee is the same everywhere. Apple silicon uses the same NEON code as the other ARM processors, but no Mac with it
takes part in the tests.

**Compilers:** GCC 12, Clang 16, Visual Studio 2022, or later. **CMake** 3.25 or later, if you use it.

## How to

### Compute many values at once

Pass arrays. For many arguments this is faster than a loop over calls, because every vector register is filled. For
short calls, such as one argument, a loop of `AllOrders` can be faster ([Measuring](docs/measuring.md#calls-of-a-molecule)).

```cpp
#include <boys/boys.hpp>

double x[256] = {};                                        // your arguments
double f[5 * 256];
boys::AllN<4>(x, f, 256, boys::ByOrder{});                 // f[n * 256 + i] = F_n(x[i])
```

| Call | Result |
| --- | --- |
| `Single<n>(x)` | F_n(x) |
| `AllOrders<n>(x, out)` | F_0(x), …, F_n(x) |
| `FixedN<n>(x, out, count)` | F_n for an array of arguments |
| `AllN<n>(x, out, count, layout)` | F_0, …, F_n for an array of arguments |
| `AllNAtOrders(n, x, out, count, layout)` | F_0, …, F_n[i] for arguments with an order each |

If the order is known only at run time, pass it as the first argument: `boys::AllOrders(n, x, out)`. For single precision,
use `float` arrays. Details: [Functions](docs/calls.md).

### Compute a molecular integral

The electron repulsion of four s functions with the exponents p and q of the two products and the distance R of their
centres:

```cpp
#include <boys/boys.hpp>
#include <cmath>
#include <cstdio>

const double p = 1.9, q = 0.7, R = 1.2;
const double x = p * q / (p + q) * R * R;
const double value = 2.0 * std::pow(3.14159265358979323846, 2.5) / (p * q * std::sqrt(p + q)) * boys::Single<0>(x);
std::printf("%.12f\n", value);
```

[Molecular integrals](docs/integrals.md) has recipes for nuclear attraction, higher angular momenta, potentials and range
separation. [hydrogen_molecule.cpp](examples/hydrogen_molecule.cpp) computes a complete Hartree-Fock energy.

### Find the fastest method for your machine

```
cmake -S boys -B build -DCMAKE_BUILD_TYPE=Release -DBOYS_BUILD_TESTS=OFF -DBOYS_BUILD_EXAMPLES=OFF
cmake --build build --parallel --target boys_probe
build/probe/boys_probe --write boys_own_defaults.hpp
```

With the Visual Studio generator, add `--config Release` to the build and run
`build/probe/Release/boys_probe.exe`.

This takes half a minute after the build. Configure your program with `-DBOYS_OWN_DEFAULTS=/path/to/boys_own_defaults.hpp`,
and it uses what was the fastest. The measurement can use [the calls of your program](docs/measuring.md#calls-of-an-application)
or [those of a molecule](docs/measuring.md#calls-of-a-molecule).

### Do more

| Task | Page |
| --- | --- |
| Compute on a GPU, in your own kernel or for whole arrays | [CUDA](docs/gpu.md) |
| Use C, Fortran or Python | [Compiled library](docs/compiled.md) |
| Ship one binary for different processors | [Compiled library](docs/compiled.md) |
| Choose a method by hand | [Options](docs/choosing-an-option.md) |
| Add your own method or kernel | [User-defined methods](docs/your-own-method.md) |
| Measure errors, also of other libraries | [Measuring](docs/measuring.md#errors) |

## Accuracy

<!-- bounds: written by tools/published_bounds.py -->

| Proved bound, relative to F_n(x) | double | float, CPU | float, CUDA |
| --- | --- | --- | --- |
| function table, x < 106 | 3.6·10⁻¹⁶ | 6.9·10⁻⁸ | 1.4·10⁻⁷ |
| every option, x ≥ 106 | 7.5·10⁻¹⁵ | 6.0·10⁻⁸ | 6.0·10⁻⁸ |
| fits, each order from its own (`Pack::kOrders`), x < 32 | 1.9·10⁻¹⁵ | 2.1·10⁻⁷ | 2.5·10⁻⁷ |
| fits, `Pack::kArguments` (recursion for `kNarrow` and `kCoarsest`), x < 32 | 7.6·10⁻¹⁵ | 2.1·10⁻⁷ | 2.5·10⁻⁷ |
| `boys::MostDigits`, every x | 3.6·10⁻¹⁶ | 6.0·10⁻⁸ | 1.4·10⁻⁷ |

<!-- end of bounds -->

The default is the function table, except on a CUDA device in single precision for `Call::kAllN` and `Call::kFixedN`,
which use fits with a bound of at most 2.5·10⁻⁷ in the fit rows above.

The bounds hold for all orders from 0 to 32. CI proves them again on every change and fails if this table is out of date.
[Accuracy](docs/accuracy.md) gives the bound of every method, explains
[how it is determined](docs/accuracy.md#how-the-accuracy-is-determined), and shows
[what the errors do in integrals](docs/accuracy.md#accuracy-of-integrals).

## Questions and answers

**Do I have to choose a method?**
No. The default is the function table, which is the fastest or close to it on the CPUs and in double precision on GPUs
measured so far. On a GPU in single precision, `Call::kAllN` and `Call::kFixedN` default to fits that the option probe
found faster. Other GPU calls are worth measuring as fits are often faster there in single precision.

**Can I use the results in integrals of high angular momentum?**
In double precision, yes. Such integrals add and subtract large terms, which amplifies any error, even that of rounding.
With the default the largest errors are about three times those of exact values rounded to double, and with any other method
at most six times. In single precision rounding itself is the limit. Use double precision if four digits are not enough, or
from a total angular momentum of about 8 on. [More](docs/accuracy.md#accuracy-of-integrals)

**Is there anything to initialize, allocate or free?**
No. The tables are constants in the headers, and any number of threads can call the functions at the same time. Only a GPU needs
one object that [copies the tables](docs/gpu.md) to the device.

**What does the choice between methods cost at run time?**
Nothing. The compiler makes it, and a program contains only the methods that it uses.

**What happens with a wrong argument?**
The fast calls do not check in a release build. The same calls in [`boys/checked.hpp`](docs/calls.md#preconditions-and-special-values)
return a status.

**What about orders above 32?**
They are not supported. Order 32 is enough for the repulsion integrals of four shells with l = 8, or for the second
derivatives of those with l = 7.

**Why do two machines differ in the last digit?**
They round in different places, for example with and without a fused multiply-add. The bounds hold in all cases.

**Something does not compile or is slow. Where do I look?**
In [Troubleshooting](docs/problems.md) and in the [performance guide](docs/speed.md). For anything else open an
[issue](https://github.com/myamlak/boys/issues).

## Documentation

The **[API reference](https://myamlak.github.io/boys/namespaceboys.html)** describes every function, option and type.

| | |
| --- | --- |
| **Use** | [Getting started](docs/getting-started.md) · [Functions](docs/calls.md) · [Molecular integrals](docs/integrals.md) · [CUDA](docs/gpu.md) · [Compiled library](docs/compiled.md) · [Examples](docs/examples.md) · [Headers and settings](docs/overview.md) · [Troubleshooting](docs/problems.md) |
| **Accuracy and speed** | [Accuracy](docs/accuracy.md) · [Measuring](docs/measuring.md) · [Options](docs/choosing-an-option.md) · [Performance guide](docs/speed.md) |
| **Development** | [Algorithms](docs/how-it-works.md) · [References](docs/references.md) · [User-defined methods](docs/your-own-method.md) · [Contributing](CONTRIBUTING.md) · [Changes](CHANGELOG.md) |

## Citation and license

Please cite the library with the first entry of [CITATION.bib](CITATION.bib). The other entries are the works its methods
rest on, other methods for the same function, and the data and accuracy studies it uses, listed by subject in
[References](docs/references.md). The library is distributed under the [BSD 3-Clause License](LICENSE).

The repository contains no third-party code. The scripts that generate the tables and prove the bounds use python-flint.
