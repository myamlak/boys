# Options

The library contains several algorithms for the Boys function, called options. They share the same guarantee. Their
proved [error bounds](accuracy.md) differ, as do their speed and the size of their tables.

The default is the **function table**, which is the fastest or nearly the fastest option for most calls on the processors
tested so far. On a CUDA device in single precision, `Call::kAllN` and `Call::kFixedN` default to fits that the option
probe found faster. A different choice can be worthwhile if the Boys function takes a considerable part of the run time,
and on GPUs.

## Automatic selection

```
boys_probe --write boys_own_defaults.hpp
cmake ... -DBOYS_OWN_DEFAULTS=/path/to/boys_own_defaults.hpp
```

The first command measures all options and writes the fastest ones to a file. It names every call whose fastest option
differs from the default of the library, including the function table where the library default is a fit. The second
makes them the defaults of the program. [Measuring](measuring.md) describes the procedure in detail.

## Manual selection

An option is a type. Name it in the call, and include its coefficients:

```cpp
#include <boys/boys.hpp>
#include <boys/fit_tables/fp64_narrow_powers.hpp>

using Mine = boys::Option<boys::Route::kChebyshev, boys::Partition::kNarrow,
                          boys::Scheme::kHorner, boys::Pack::kArguments>;

double x[100] = {};
double out[9 * 100];
boys::AllN<8, Mine>(x, out, 100, boys::ByOrder{});
```

A missing header is reported by the compiler. `boys/all_options.hpp` includes all of them.

`boys::WithPack`, `boys::WithPartition` and so on change one setting of an option:
`boys::WithPack<boys::Pack::kOrders, Mine>`.

The file of defaults can also be written by hand. It contains one specialization for each kind of call to be changed:

```c++
// boys_own_defaults.hpp
#pragma once
#include <boys/fit_tables/fp64_narrow_powers.hpp>
#include <boys/options.hpp>

template <> struct boys::DefaultOption<boys::Target::kCpu, double, boys::Call::kAllN> {
    using Type = boys::Option<boys::Route::kChebyshev, boys::Partition::kNarrow,
                              boys::Scheme::kHorner, boys::Pack::kArguments>;
};
```

## Settings

| Setting | Choices | What it changes |
| --- | --- | --- |
| `Route` | `kFunctionTable` | a table of values and a short sum around the nearest one; only `Digits` applies |
| | `kChebyshev` | polynomials fitted to F_n |
| | `kRational` | quotients of two shorter polynomials |
| `Partition` | `kUniform` | intervals of 1/16: short polynomials, no exponential and no recursion, tables of about 1 MB in double precision |
| | `kNarrow` | intervals of 1/2: about 180 kB in double precision |
| | `kCoarsest` | intervals of 2: about 60 kB in double precision, long polynomials |
| `Scheme` | `kHorner`, `kSplitClenshaw` | how a polynomial is computed |
| `Pack` | `kOrders` | a vector register holds several orders of one x; each comes from its own fit |
| | `kArguments` | it holds several x. With `kNarrow` and `kCoarsest` the highest order of each block comes from its fit and the others from the recursion. A new block starts after 16 steps in double precision and on the CPU. With `kUniform` each order comes from its own fit |
| `Division` | `kExact`, `kReciprocal`, `kRefinedReciprocal` | how the recursion divides |
| `Exponential` | `kFast`, `kLibrary` | how exp(−x) is computed |
| `Digits` | `kGuaranteed` | no more work than the guarantee needs |
| | `kMost` | almost every digit the type has. In double precision it changes x ≥ 106. On the CPU in single precision it changes every x. On a CUDA device single precision has one way. It is never faster |

`boys::MostDigits` is short for the function table with `Digits::kMost`. The probe measures it too on the CPU and for
double precision on a CUDA device, so you see what the last digits cost.

**Guidelines.** Small tables are preferable when the application fills the caches with other data. `kArguments` suits
high orders. On GPUs in single precision the fits with a recursion are often much faster than the function
table. A [measurement](measuring.md) is more reliable than any guideline.
