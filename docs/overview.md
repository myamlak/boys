# Everything at a glance

All headers, settings and limits on one page.

## Limits

| | |
| --- | --- |
| orders | 0 to 32 (`boys::kMaxOrder`) |
| x | from 0 to infinity |
| precisions | `double` and `float` |
| relative error | at most 10⁻¹⁴ in `double` and 3·10⁻⁷ in `float` ([Accuracy](accuracy.md)) |
| processors | x86-64 with SSE2, AVX2 or AVX-512, and ARM with NEON |
| GPUs | NVIDIA, through CUDA 12 or newer |
| threads | every call can be used by any number of threads at the same time |
| memory | no call allocates any |
| size of the tables | 543 kB for the function table, of which x below 32 reads 164 kB; the coefficients of the other options from 55 kB to 1 MB |

## Headers

| `#include <boys/...>` | What it is for | Page |
| --- | --- | --- |
| `boys.hpp` | all calls on the processor | [The calls](calls.md) |
| `checked.hpp` | the same calls with a check of the arguments | [The calls](calls.md#rules) |
| `cuda.hpp` | the tables on a CUDA device, and calls for whole arrays | [On a GPU](gpu.md) |
| `device.hpp` | the calls inside your CUDA kernel | [On a GPU](gpu.md) |
| `compiled.hpp`, `boys.h` | the compiled library in C++ and in C | [The compiled library](compiled.md) |
| `options.hpp` | the options and the guaranteed bounds | [Choosing an option](choosing-an-option.md) |
| `fit_tables/*.hpp`, `all_options.hpp` | the coefficients of one option, and of all | [Choosing an option](choosing-an-option.md#name-an-option-yourself) |
| `every_option.hpp` | a loop over all options | [Measuring](measuring.md#your-own-loop) |
| `accuracy.hpp` | measuring errors | [Measuring](measuring.md#errors) |
| `reference.hpp` | values of 28 digits | [Your own method](your-own-method.md) |
| `own_method.hpp` | your own method in the calls of the library | [Your own method](your-own-method.md) |
| `version.hpp` | `boys::kVersion` | |

The other headers belong to the inside of the library.

## Settings for CMake

What another project gets with `add_subdirectory` or `FetchContent` is only the headers. Everything else is off there and
on when the library is built by itself.

| Variable | What it does |
| --- | --- |
| `BOYS_OWN_DEFAULTS=<file>` | takes the default options from this file, which the [option probe](measuring.md) writes |
| `BOYS_BUILD_COMPILED` | builds [the compiled library](compiled.md), `boys::compiled` |
| `BOYS_BUILD_PROBE` | builds the [option probe](measuring.md) |
| `BOYS_BUILD_TESTS`, `BOYS_BUILD_EXAMPLES` | builds the tests and the examples |
| `BOYS_BUILD_CUDA` | adds the tests, the examples and the probe for CUDA (off everywhere) |
| `BOYS_BUILD_FORTRAN_EXAMPLE` | adds the example in Fortran (off everywhere) |
| `BOYS_WARNINGS_AS_ERRORS` | stops at a compiler warning (off everywhere) |
| `BOYS_PROBE_ORDER`, `BOYS_PROBE_FLAGS`, `BOYS_PROBE_METHODS` | what the probe measures: an order known when compiling, your compiler options, your own methods |

Targets: `boys::boys` (headers) and `boys::compiled`.

## Settings for the compiler

| | |
| --- | --- |
| `-march=native`, `-march=x86-64-v3`, `/arch:AVX2`, `/arch:AVX512` | choose the instruction set ([Getting started](getting-started.md)) |
| `BOYS_NO_AVX512` | a macro: a program compiled for AVX-512 uses AVX2 inside the library, which is faster on some processors |
| `BOYS_OWN_DEFAULTS=1` | a macro: includes `boys_own_defaults.hpp` from the include path. CMake sets it for you |

Give both macros to every source file of a program, or to none.

## Programs and scripts

| | |
| --- | --- |
| `boys_probe`, `boys_probe_cuda` | measure every option and write the defaults ([Measuring](measuring.md)) |
| `tools/compare_libraries.py` | compares with other libraries ([Comparing](comparing.md)) |
| `examples/` | [complete programs](examples.md) |
