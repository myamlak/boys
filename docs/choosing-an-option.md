# Choosing an option

## Do I have to?

No. The default is the **function table**. Its errors are small, and on the processors we know it is
the fastest or nearly the fastest for most calls. Go on reading if the Boys function takes a visible part
of your program's time, or if you use a GPU.

## Let the library measure

```
cmake -S boys -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target boys_probe
build/probe/boys_probe
```

After half a minute you get a line for each kind of call: the best option, its time, and the time of the
function table. All options are equally safe, so the time is all there is to decide.

**Make the winners your defaults:**

```
boys_probe --write boys_own_defaults.hpp
cmake ... -DBOYS_OWN_DEFAULTS=/path/to/boys_own_defaults.hpp
```

Your program does not change. Without CMake, define the macro `BOYS_OWN_DEFAULTS=1` and put the file on the
include path, the same for every source file. `boys_probe_cuda` writes the defaults for a GPU into the same
file.

An option replaces the function table only if it is faster by more than 5 percent and by more than the times
change while measuring.

## Measure what your program does

The best option depends on the orders, on x, on how many x come together, and on what else is in the
caches. Best of all, let your program write down its own calls, one `order x` on each line and an empty line
after each call:

```cpp
std::fprintf(file, "%d %.17g\n", n, x);
```

```
boys_probe --calls-file calls.txt
```

A file without empty lines counts as one call. With `--count 64` it is divided into calls of 64.

Or describe them. What you do not say stays at the default, which covers the whole library: orders 0 to 32, and x
evenly spread between 0 and 60.

| What your program does | Setting |
| --- | --- |
| orders 0 to 4, mostly 2 | `--orders 0:1,1:3,2:6,3:3,4:1` |
| x between 0 and 40, evenly spread | `--x 0-40` |
| many small x: the logarithm of x evenly spread | `--x-log 0.001-40` |
| 256 arguments in one call | `--count 256` |
| 512 KiB of other data between two calls | `--other-data 512` |
| values of one argument together | `--layout argument` |
| only these calls | `--calls all-n,single` |
| only double precision | `--precision fp64` |

Two things are set when the probe is built, because they change its code:

| | CMake variable |
| --- | --- |
| your program knows the order when it is compiled | `-DBOYS_PROBE_ORDER=4` |
| your program's compiler options on the CPU | `-DBOYS_PROBE_FLAGS="-O3;-march=x86-64-v3"` |
| your program's compiler options for CUDA | `-DCMAKE_CUDA_FLAGS="..."` |

The call `all-n-at-orders` gets an order for each x at run time, also with `BOYS_PROBE_ORDER`.

If your project adds the library with `add_subdirectory` or `FetchContent`, set `BOYS_BUILD_PROBE=ON` there:
the probe then gets your project's own options.

## What the times contain

On the CPU a time is that of the library's call, with the results written to memory.

On a CUDA device it is that of complete kernels: their start, reading x, the library, and writing the results. A
program pays all of this, too. For `single` and `all-orders` the kernel belongs to the probe. With `all-orders` it
adds up the orders and writes one number, as a kernel does that goes on computing with them. Only these two kernels
read the data of `--other-data`; the time for reading it is measured alone and subtracted. The calls for many x start a
kernel of the library, which reads nothing else.

## Measure your own loop

Sometimes only the time of the complete integral counts.
[measure_my_loop.cpp](../examples/measure_my_loop.cpp) runs a function of yours with every option and sorts
the times. Replace the function and keep the rest.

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

If you forget the header, the compiler says which one is missing.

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
table. Measuring beats every rule of thumb.
