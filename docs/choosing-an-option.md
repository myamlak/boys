# Choosing an option

## Do I have to?

No. The default is the **function table**. On the processors we know it is the fastest or nearly the fastest for most
calls. Go on reading if the Boys function takes a visible part of your program's time, or if you use a GPU.

All options are equally safe: they have the same [guarantee](accuracy.md). Only the time decides.

## Let the library choose

```
boys_probe --write boys_own_defaults.hpp
cmake ... -DBOYS_OWN_DEFAULTS=/path/to/boys_own_defaults.hpp
```

measures all options and makes the fastest ones the defaults of your program. [Measuring](measuring.md) shows it step by
step.

## Name an option yourself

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

If you forget the header, the compiler tells you. `boys/all_options.hpp` includes all of them.

`boys::WithPack`, `boys::WithPartition` and so on change one setting of an option:
`boys::WithPack<boys::Pack::kOrders, Mine>`.

To make an option your default without the probe, write the file of defaults yourself. It needs one line for each kind of
call that you want to change:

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

## What the settings mean

| Setting | Choices | What it changes |
| --- | --- | --- |
| `Route` | `kFunctionTable` | a table of values and a short sum around the nearest one; only `Digits` applies |
| | `kChebyshev` | polynomials fitted to F_n |
| | `kRational` | quotients of two shorter polynomials |
| `Partition` | `kUniform` | narrow intervals (1/16): short polynomials, no exponential, tables of 1 MB (double) |
| | `kNarrow` | intervals of 1/2: about 180 kB |
| | `kCoarsest` | intervals of 2: about 60 kB, long polynomials |
| `Scheme` | `kHorner`, `kSplitClenshaw` | how a polynomial is computed |
| `Pack` | `kOrders` | a vector register holds several orders of one x; each comes from its own fit |
| | `kArguments` | it holds several x. With `kNarrow` and `kCoarsest` the highest order comes from its fit and the others from the recursion; with `kUniform` each order comes from its own fit |
| `Division` | `kExact`, `kReciprocal`, `kRefinedReciprocal` | how the recursion divides |
| `Exponential` | `kFast`, `kLibrary` | how exp(−x) is computed |
| `Digits` | `kGuaranteed` | no more work than the guarantee needs |
| | `kMost` | almost every digit the type has, for x ≥ 32 and with the function table for every x. It is never faster |

`boys::MostDigits` is short for the function table with `Digits::kMost`. The probe measures it, too, so you see what the
last digits cost.

**Rules of thumb.** Small tables are good when your program fills the caches itself. `kArguments` is good for
high orders. On GPUs in single precision the fits with a recursion are often much faster than the function
table. [Measuring](measuring.md) beats every rule of thumb.
