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

Every integral over Gaussian functions with a Coulomb potential in it is built from these numbers.

- **Accurate, with a proof.** Every value is within 10⁻¹⁴ F_n(x) in double and 3·10⁻⁷ F_n(x) in single
  precision, on the CPU and on the GPU, also where F_n(x) itself is tiny, as long as it
  is a normal number.
- **No cost in between.** Headers only. The compiler puts the arithmetic into your own loop.
- **Yours to tune.** Many ways to compute F_n, all with the same accuracy. Take the default, let the
  library measure which one is fastest for your program, or plug in a method of your own.

## What would you like to know?

### How do I get it into my project?

Copy the folder `include/boys`, or let CMake fetch it:

```cmake
include(FetchContent)
FetchContent_Declare(boys GIT_REPOSITORY https://github.com/myamlak/boys.git GIT_TAG v6.0.0)
FetchContent_MakeAvailable(boys)
target_link_libraries(my_program PRIVATE boys::boys)
```

Then tell your compiler which processor you have: `-O3 -march=native`, or `/O2 /arch:AVX2` with Visual
Studio. Without that it uses only what every 64-bit processor can do. → [Getting started](docs/getting-started.md)

### Which call do I need?

| You have | and want | Call |
| --- | --- | --- |
| one x | one order | `boys::Single<n>(x)` |
| one x | all orders up to n | `boys::AllOrders<n>(x, out)` |
| many x | one order | `boys::FixedN<n>(x, out, count)` |
| many x | all orders up to n | `boys::AllN<n>(x, out, count, boys::ByOrder{})` |
| many x, each with its own n | all orders up to it | `boys::AllNAtOrders(n, x, out, count, boys::ByOrder{})` |

If n is known only at run time, it is the first argument: `boys::AllOrders(n, x, out)`. With `float` arrays
the same calls compute in single precision. → [The calls](docs/calls.md)

### How do I make an integral out of it?

For the attraction of an s function's density to a nucleus it takes one line. Longer recipes, all of them
tested, are for potentials, fields, repulsion integrals and long-range Coulomb.
→ [Integrals, recipe by recipe](docs/integrals.md)

### Can I trust the numbers?

Yes: the bound is proved for every option, from its tables and every rounding, by programs in this
repository, and tested on every platform. → [Accuracy](docs/accuracy.md)

### Is it as fast as it can be on my machine?

Run the option probe. It measures all options for the kind of calls your program makes, in half a minute,
and writes the best ones into a file that makes them your defaults:

```
boys_probe --orders 0-8 --x 0-40 --write boys_own_defaults.hpp
```

→ [Choosing an option](docs/choosing-an-option.md) · [My program is slower than I expected](docs/speed.md)

### How does it compare with other libraries?

One script downloads them, measures all of them in the same loops on your machine, and writes tables of their
times and errors: `python3 tools/compare_libraries.py --into ../boys-comparison`.
It needs Linux or WSL on x86-64. → [Comparing with other libraries](docs/comparing.md)

### Does it run on a GPU?

Yes, inside your own CUDA kernels and for whole arrays, with the same options and the same accuracy.
→ [On a GPU](docs/gpu.md)

### Can I use my own method and keep the rest?

Yes. Write one function, and the library makes all calls from it, measures its errors against 28-digit
values, and compares its speed with every option. → [Your own method](docs/your-own-method.md)

### I don't write C++. Or I ship one program for every processor.

There is a compiled library that finds out what the processor can do, with a C interface. Examples show
Fortran and Python. → [C, Fortran, Python and one program for all](docs/other-languages.md)

### Something doesn't work.

→ [Messages and what they mean](docs/problems.md)

### How does it work inside?

→ [How it works](docs/how-it-works.md) · [Working on the library](CONTRIBUTING.md) · [Changes](CHANGELOG.md)

## Programs to start from

| Program | shows |
| --- | --- |
| [first_call.cpp](examples/first_call.cpp) | the first call |
| [many_arguments.cpp](examples/many_arguments.cpp) | the two layouts of the results |
| [hydrogen_molecule.cpp](examples/hydrogen_molecule.cpp) | the Hartree-Fock energy of H₂, with all its integrals |
| [electron_repulsion.cpp](examples/electron_repulsion.cpp) | a contracted shell quartet of any angular momenta |
| [potential_and_field.cpp](examples/potential_and_field.cpp) | the electrostatic potential and field on a grid |
| [potential_on_a_device.cu](examples/potential_on_a_device.cu) | the potential on a grid in a CUDA kernel |
| [in_a_kernel.cu](examples/in_a_kernel.cu) | the smallest CUDA kernel |
| [another_option.cpp](examples/another_option.cpp) | naming an option |
| [measure_my_loop.cpp](examples/measure_my_loop.cpp) | the time of a loop of your own with every option |
| [my_method.cpp](examples/my_method.cpp) | a method of your own in the library's calls |
| [from_c.c](examples/from_c.c), [from_fortran.f90](examples/from_fortran.f90), [from_python.py](examples/from_python.py) | other languages |

## Requirements

GCC 12, Clang 16 or Visual Studio 2022, or newer. CMake 3.25 if you use CMake. CUDA 12 or newer for the GPU
part. There are no other dependencies.

## Citing

[CITATION.bib](CITATION.bib) has the entry for the library. The licence is BSD-3-Clause.
