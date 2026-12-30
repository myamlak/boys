# Options

The library contains several algorithms for the Boys function, called options. They share the same guarantee. Their
proved [error bounds](accuracy.md) differ, as do their speed and the size of their tables.

The default is the **function table**, which is the fastest or nearly the fastest option for most calls on the processors
tested so far. A different choice can be worthwhile if the Boys function takes a considerable part of the run time, and on
GPUs.

## Automatic selection

```
boys_probe --write boys_own_defaults.hpp
cmake ... -DBOYS_OWN_DEFAULTS=/path/to/boys_own_defaults.hpp
```

The first command measures all options and writes the fastest ones to a file. The second makes them the defaults of the
program. [Measuring](measuring.md) describes the procedure in detail.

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
| `Route` | `kFunctionTable` | a table of values and a short sum around the nearest one. Of the other settings only `Digits` applies and, on a CUDA device, `Grid` and `LargeArguments` |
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
| `Grid` (CUDA, double) | `kEven` | the points of the function table are 1/16 apart, and a value takes six corrections. For all orders |
| | `kFine` | they are 1/256 to 1/32 apart, and a value takes four corrections. For calls up to order 8; higher ones use `kEven` |
| `LargeArguments` (CUDA, double) | `kFormula` | a formula from x = 106 on, or from x = 60 on with `kFine`, in a branch of its own |
| | `kTable` | the same sum as for small x with more rows of the table, and no branch. For calls up to order 24, or 8 with `kFine`; higher ones use the formula |

`boys::MostDigits` is short for the function table with `Digits::kMost`. The probe measures it too on the CPU and for
double precision on a CUDA device, so you see what the last digits cost.

### Settings of the function table on a GPU

`Grid` and `LargeArguments` belong to the function table in double precision on a CUDA device. Everywhere else they are
ignored. The two are independent:

```c++
#include <boys/cuda.hpp>
#include <boys/device_tables/fp64_fine_large.hpp>

using Fine = boys::WithGrid<boys::Grid::kFine>;
using Both = boys::WithLargeArguments<boys::LargeArguments::kTable, Fine>;

const boys::cuda::Memory<double, Both> memory;
```

| `Grid` | `LargeArguments` | Header in `boys/device_tables/` | Tables on the device, with the function table |
| --- | --- | --- | --- |
| `kEven` | `kFormula` | none, the default | 543 kB |
| `kEven` | `kTable` | `fp64_even_large.hpp` | 869 kB |
| `kFine` | `kFormula` | `fp64_fine.hpp` | 1196 kB, of which calls up to order 8 read 652 kB |
| `kFine` | `kTable` | `fp64_fine_large.hpp` | 1559 kB, of which calls up to order 8 read 1015 kB |

For the orders 0 to 4 the fine grid takes 28 operations in double precision at small x instead of 42. It
matters most on devices with slow double precision. On a device with fast double precision reading the table can
decide, and the smaller table may be faster.

The formula for large x has fewer operations than the sum. But the threads of a CUDA device compute in groups of 32, and a group with both
small and large x computes both branches. So `kTable` can be faster if the calls mix them, and `kFormula` if most
groups have one kind.

What was found on an NVIDIA Quadro T1000, which has slow double precision and 1 MB of second-level cache, with the order
known at compile time and the calls of two molecules:

| Calls | Fastest |
| --- | --- |
| small and large x mixed, little other data | both settings together: 36 and 48 percent less time than the default |
| small x before large x | `kFine`, alone or with `kTable`: about a quarter less time |
| the kernel also reads 1 MB of other data or more | the default; both settings together take up to 1.9 times as long |

The larger tables need the cache for themselves, so other data can reverse the result.
[Measure](measuring.md#on-a-gpu) with the x of your program and with the amount of other data that it reads.

**Guidelines.** Small tables are preferable when the application fills the caches with other data. `kArguments` suits
high orders. On a GPU the fits with a recursion (`kArguments`) can be faster than the function table for x below 32 if the
order is known at compile time: in double precision at high orders, and in single precision already at low ones. If many x
are larger, or if the order is known only at run time, the gain is small or absent. A [measurement](measuring.md) is more reliable than any guideline.
