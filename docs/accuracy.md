# Accuracy

**Every value is within 10⁻¹⁴ F_n(x) in double and 3·10⁻⁷ F_n(x) in single precision.** This holds

- for every order from 0 to 32 and every x at which F_n(x) is a normal number,
- for every [option](choosing-an-option.md),
- on the CPU with every instruction set, and in CUDA kernels.

The error is relative to F_n(x) itself and not to F_0(x) or 1. For example, F_16(30) is about 10⁻¹² and still has
fourteen correct digits.

In the program the two numbers are `boys::kRelativeBound` and `boys::kRelativeBoundF32`.

## Bounds of the individual options

The default option, the function table, is accurate to 3.6·10⁻¹⁶ F_n(x) in double for x below 106. That is at most
about 3.2 units in the last place. The bounds in the tables are rounded up to two digits. All options use the table from
x = 32 on, and one formula from x = 106 on.

<!-- bounds: written by tools/published_bounds.py -->

| Proved bound, relative to F_n(x) | double | float, CPU | float, CUDA |
| --- | --- | --- | --- |
| function table (default), x < 106 | 3.6·10⁻¹⁶ | 6.9·10⁻⁸ | 1.4·10⁻⁷ |
| every option, x ≥ 106 | 7.5·10⁻¹⁵ | 6.0·10⁻⁸ | 6.0·10⁻⁸ |
| fits, each order from its own (`Pack::kOrders`), x < 32 | 1.9·10⁻¹⁵ | 2.1·10⁻⁷ | 2.5·10⁻⁷ |
| fits, `Pack::kArguments` (recursion for `kNarrow` and `kCoarsest`), x < 32 | 7.6·10⁻¹⁵ | 2.1·10⁻⁷ | 2.5·10⁻⁷ |
| `boys::MostDigits`, every x | 3.6·10⁻¹⁶ | 6.0·10⁻⁸ | 1.4·10⁻⁷ |

<!-- end of bounds -->

The highest orders decide here. For the orders 0 to 8 the bound for x ≥ 106 is 2.1·10⁻¹⁵.

Two settings of the function table exist only in double precision on a CUDA device
([Options](choosing-an-option.md#settings-of-the-function-table-on-a-gpu)):

<!-- bounds of the device tables: written by tools/published_bounds.py -->

| Proved bound, relative to F_n(x) | orders | double, CUDA |
| --- | --- | --- |
| `Grid::kFine`, x < 60 | 0 to 8 | 1.1·10⁻¹⁵ |
| `Grid::kFine`, x ≥ 60 | 0 to 8 | 2.2·10⁻¹⁵ |
| `Grid::kFine` with `LargeArguments::kTable`, x ≥ 60 | 0 to 8 | 8.3·10⁻¹⁶ |
| `Grid::kEven` with `LargeArguments::kTable`, x ≥ 106 | 0 to 24 | 1.6·10⁻¹⁵ |

<!-- end of bounds of the device tables -->

### Every fitted option

The proved bounds for x < 32, the range in which the fitted options have methods of their own. They hold for all orders from
0 to 32. The columns and names are the [settings](choosing-an-option.md#settings) of an option. From x = 32 on every option
has the bounds of the function table and of the line x ≥ 106 above.

<!-- bounds of every fit: written by tools/published_bounds.py -->

Double precision:

| `Partition` | `Route`, `Scheme` | `Exponential` | `kOrders` | `kArguments`, `kExact` | `kArguments`, `kReciprocal` | `kArguments`, `kRefinedReciprocal` |
| --- | --- | --- | --- | --- | --- | --- |
| `kUniform` | `kChebyshev`, `kHorner` | not used | 9.2·10⁻¹⁶ | 9.2·10⁻¹⁶ | 9.2·10⁻¹⁶ | 9.2·10⁻¹⁶ |
| `kUniform` | `kChebyshev`, `kSplitClenshaw` | not used | 1.1·10⁻¹⁵ | 1.1·10⁻¹⁵ | 1.1·10⁻¹⁵ | 1.1·10⁻¹⁵ |
| `kUniform` | `kRational` | not used | 7.8·10⁻¹⁶ | 7.8·10⁻¹⁶ | 7.8·10⁻¹⁶ | 7.8·10⁻¹⁶ |
| `kNarrow` | `kChebyshev`, `kHorner` | `kFast` | 1.2·10⁻¹⁵ | 6.5·10⁻¹⁵ | 7.1·10⁻¹⁵ | 6.5·10⁻¹⁵ |
| `kNarrow` | `kChebyshev`, `kHorner` | `kLibrary` | 8.6·10⁻¹⁶ | 6.2·10⁻¹⁵ | 6.7·10⁻¹⁵ | 6.2·10⁻¹⁵ |
| `kNarrow` | `kChebyshev`, `kSplitClenshaw` | `kFast` | 1.4·10⁻¹⁵ | 6.6·10⁻¹⁵ | 7.2·10⁻¹⁵ | 6.6·10⁻¹⁵ |
| `kNarrow` | `kChebyshev`, `kSplitClenshaw` | `kLibrary` | 1.1·10⁻¹⁵ | 6.3·10⁻¹⁵ | 6.9·10⁻¹⁵ | 6.3·10⁻¹⁵ |
| `kNarrow` | `kRational` | `kFast` | 1.5·10⁻¹⁵ | 6.7·10⁻¹⁵ | 7.3·10⁻¹⁵ | 6.7·10⁻¹⁵ |
| `kNarrow` | `kRational` | `kLibrary` | 1.1·10⁻¹⁵ | 6.4·10⁻¹⁵ | 7.0·10⁻¹⁵ | 6.4·10⁻¹⁵ |
| `kCoarsest` | `kChebyshev`, `kHorner` | `kFast` | 1.4·10⁻¹⁵ | 6.5·10⁻¹⁵ | 7.1·10⁻¹⁵ | 6.5·10⁻¹⁵ |
| `kCoarsest` | `kChebyshev`, `kHorner` | `kLibrary` | 1.1·10⁻¹⁵ | 6.2·10⁻¹⁵ | 6.8·10⁻¹⁵ | 6.2·10⁻¹⁵ |
| `kCoarsest` | `kChebyshev`, `kSplitClenshaw` | `kFast` | 1.9·10⁻¹⁵ | 7.0·10⁻¹⁵ | 7.6·10⁻¹⁵ | 7.0·10⁻¹⁵ |
| `kCoarsest` | `kChebyshev`, `kSplitClenshaw` | `kLibrary` | 1.6·10⁻¹⁵ | 6.7·10⁻¹⁵ | 7.3·10⁻¹⁵ | 6.7·10⁻¹⁵ |
| `kCoarsest` | `kRational` | `kFast` | 1.5·10⁻¹⁵ | 6.7·10⁻¹⁵ | 7.3·10⁻¹⁵ | 6.7·10⁻¹⁵ |
| `kCoarsest` | `kRational` | `kLibrary` | 1.2·10⁻¹⁵ | 6.4·10⁻¹⁵ | 7.0·10⁻¹⁵ | 6.4·10⁻¹⁵ |

Single precision. These are the largest bounds over `Pack`, `Division` and `Exponential`.

| `Partition` | `Route`, `Scheme` | CPU | CUDA |
| --- | --- | --- | --- |
| `kUniform` | `kChebyshev`, `kHorner` | 1.4·10⁻⁷ | 1.4·10⁻⁷ |
| `kUniform` | `kChebyshev`, `kSplitClenshaw` | 1.4·10⁻⁷ | 1.4·10⁻⁷ |
| `kUniform` | `kRational` | 1.3·10⁻⁷ | 1.3·10⁻⁷ |
| `kNarrow` | `kChebyshev`, `kHorner` | 1.8·10⁻⁷ | 2.4·10⁻⁷ |
| `kNarrow` | `kChebyshev`, `kSplitClenshaw` | 2.1·10⁻⁷ | 2.2·10⁻⁷ |
| `kNarrow` | `kRational` | 1.3·10⁻⁷ | 1.8·10⁻⁷ |
| `kCoarsest` | `kChebyshev`, `kHorner` | 1.6·10⁻⁷ | 2.5·10⁻⁷ |
| `kCoarsest` | `kChebyshev`, `kSplitClenshaw` | 1.8·10⁻⁷ | 2.5·10⁻⁷ |
| `kCoarsest` | `kRational` | 1.4·10⁻⁷ | 2.0·10⁻⁷ |

<!-- end of bounds of every fit -->

## Maximum accuracy

The option `boys::MostDigits` computes almost every digit of the type:

```cpp
double f[9];
boys::AllOrders<8, boys::MostDigits>(250.0, f);
```

In double precision it is the same as the default below 106. From 106 on it carries every rounding error along, and it
takes several times as long. On the CPU in single precision it uses all six corrections for every x below 106, about
twice as long as the default there, and carries the roundings along from 106 on. On a CUDA device single precision has
one way, and `MostDigits` is the same as the default. Its bounds are in the last line of the first table above.

## How the accuracy is determined

Two numbers belong to every option, and they come from independent sources:

| | Proved bound | Largest error found |
| --- | --- | --- |
| Source | a calculation from the coefficients in the headers | calls of the library in a program |
| Covers | every x and every order | the arguments that were tried |
| Meaning | no error can be larger | shows that the program does what the proof assumes |
| Depends on the machine | no | slightly |

**Proof.** `tools/function_table.py`, `tools/device_tables.py` and `tools/fit_bounds.py` go through every interval and every order. They read the
coefficients from the headers and add up the error of the approximation, of the stored numbers and of every rounding, in
interval arithmetic of 60 digits with [Arb](https://doi.org/10.1109/TC.2017.2690633). The result holds for every x and not only for samples.

**Published bounds.** `tools/published_bounds.py --write` proves all bounds and writes them into the tables of this page
and of the README and into `tests/option_bounds.hpp`. CI proves them again on every pull request and fails if a published
number differs. A change that makes an option less accurate is therefore visible in the pull request, even if the option
still satisfies the guarantee.

**Tests.** `tests/accuracy.cpp` calls every option in every kind of call and layout and compares the results with values of
28 digits. The arguments are the ends of the intervals with their neighbouring numbers below 106, powers of two above
106, and random numbers. Each build uses 8192 arguments in each of six ranges of x, or 1024 in a debug build. Every
option is held to its proved bound in double precision, and in single precision to the largest bound with its
partition, family and target. CI runs the tests on x86-64 with GCC, Clang and Visual C++, and on ARM with GCC and
Visual C++. `tests/accuracy_cuda.cu` does the same on a CUDA device.

**Largest errors found.** For x < 32, from a separate run with 20000 arguments on an Intel Xeon processor with GCC 13
and AVX2:

| `Partition` | `Route`, `Scheme` | double, `kOrders` | double, `kArguments` | float |
| --- | --- | --- | --- | --- |
| function table | | 2.9·10⁻¹⁶ | 2.9·10⁻¹⁶ | 6.5·10⁻⁸ |
| `kUniform` | `kChebyshev`, `kHorner` | 2.8·10⁻¹⁶ | 2.8·10⁻¹⁶ | 1.2·10⁻⁷ |
| `kUniform` | `kChebyshev`, `kSplitClenshaw` | 3.7·10⁻¹⁶ | 3.7·10⁻¹⁶ | 1.2·10⁻⁷ |
| `kUniform` | `kRational` | 4.2·10⁻¹⁶ | 4.2·10⁻¹⁶ | 1.2·10⁻⁷ |
| `kNarrow` | `kChebyshev`, `kHorner` | 7.4·10⁻¹⁶ | 1.6·10⁻¹⁵ | 1.4·10⁻⁷ |
| `kNarrow` | `kChebyshev`, `kSplitClenshaw` | 8.1·10⁻¹⁶ | 1.6·10⁻¹⁵ | 1.6·10⁻⁷ |
| `kNarrow` | `kRational` | 8.9·10⁻¹⁶ | 1.6·10⁻¹⁵ | 1.1·10⁻⁷ |
| `kCoarsest` | `kChebyshev`, `kHorner` | 7.4·10⁻¹⁶ | 1.6·10⁻¹⁵ | 1.4·10⁻⁷ |
| `kCoarsest` | `kChebyshev`, `kSplitClenshaw` | 8.4·10⁻¹⁶ | 1.6·10⁻¹⁵ | 1.5·10⁻⁷ |
| `kCoarsest` | `kRational` | 8.9·10⁻¹⁶ | 1.6·10⁻¹⁵ | 1.3·10⁻⁷ |

For x ≥ 106 the largest error found is 5.7·10⁻¹⁵ in double and 5.9·10⁻⁸ in single precision. These numbers can differ a little
on other processors and with other compilers. They are examples, and the proved bounds are the guarantee.

The same measurement can be made on any machine: [Measuring errors](measuring.md#errors).

## Conditions of the proof

The proof is about the formulas that the library evaluates. It holds under these conditions:

- The arithmetic follows the IEEE standard and rounds to nearest, with or without fused multiply-add.
- The compiler does not change the calculation (see [Compiler options](#compiler-options)).
- The exponential function of the system has an error of at most two units in the last place. This concerns only fitted
  options with `kNarrow` or `kCoarsest`: on the CPU those with `Exponential::kLibrary`, and on a CUDA device all of them. The
  default needs no exponential.

The tests check the compiled program.

## Compiler options

`-ffast-math` and `/fp:fast` are tested, too, and the errors stay below 10⁻¹⁴ in double and 3·10⁻⁷ in single
precision. The proof does not cover them, because the compiler may then change the arithmetic. In CUDA kernels do not
use `-use_fast_math`, `-ftz=true`, `-prec-div=false` or `-prec-sqrt=false`.

## Reproducibility

The last digit can differ between platforms and calls. A processor with a fused multiply-add rounds once where another one rounds twice, and calls for many
x add up in another sequence than calls for one x. The bound always holds.

## Accuracy of integrals

A Coulomb integral adds up several orders with large factors of both signs. The terms can be much larger than their sum, and
their errors grow by the same factor. With L derivatives of the Coulomb potential in one term (four d functions reach L = 8,
four f functions L = 12), the factor is at most

| L | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| largest amplification | 3 | 16 | 76 | 380 | 1900 | 9800 | 5.2·10⁴ | 2.8·10⁵ |

**This is a property of the integral and not of a method.** Exact values, rounded to double precision, are amplified, too.
A method is good enough if it does not add much to that. The relative guarantee of this library makes sure of it: an error
relative to F_0(x) or to 1 can be larger than the whole value at high orders, and the integral is then lost.

The largest errors of such terms, relative to the largest one at the same x, for x from 0 to 1000 (the last column in single precision, where rounding alone gives the same):

| L | exact values, rounded | function table (default) | `MostDigits` | the other options | default, `float` |
| --- | --- | --- | --- | --- | --- |
| 2 | 2.7·10⁻¹⁶ | 7.1·10⁻¹⁶ | 4.6·10⁻¹⁶ | up to 1.5·10⁻¹⁵ | 1.3·10⁻⁷ |
| 4 | 1.3·10⁻¹⁵ | 3.2·10⁻¹⁵ | 2.1·10⁻¹⁵ | up to 5.1·10⁻¹⁵ | 6.5·10⁻⁷ |
| 8 | 2.7·10⁻¹⁴ | 5.4·10⁻¹⁴ | 4.6·10⁻¹⁴ | up to 8.2·10⁻¹⁴ | 1.6·10⁻⁵ |
| 12 | 6.8·10⁻¹³ | 1.3·10⁻¹² | 1.0·10⁻¹² | up to 2.0·10⁻¹² | 3.6·10⁻⁴ |
| 16 | 1.7·10⁻¹¹ | 4.2·10⁻¹¹ | 2.3·10⁻¹¹ | up to 4.5·10⁻¹¹ | 1.0·10⁻² |

They come from 20000 arguments in each of three ranges, on an Intel Xeon processor with GCC 13.

- **In double precision the default stays within about three times the error of rounding, and every option within six
  times.** Integrals are no reason to avoid an option.
- **The recursion of the fits does no harm.** Its proved bounds are the largest in the table above, but the errors it passes on have the same
  ratio in neighbouring orders and cancel in the integral.
- **The formula without the exponential is safe from x = 106 on,** where all options use it. At small x it would not be:
  at x = 31 it changes no order by more than 10⁻¹⁵ (absolute), and yet the term with L = 12 is wrong by one percent.
- **`boys::MostDigits` reaches the limit of double precision for x ≥ 106.** Below that the default is the same.
- **In single precision rounding is the limit.** No library that returns `float` can avoid it. Compute F_n in double precision
  if L is 8 or more, or if you need more than about four digits.

In complete integrals over basis functions the factor is usually much smaller, because the terms with many derivatives have small weights.
For electron repulsion integrals over f functions it is typically below 2. Other studies of rounding errors in integrals are those
of [Knizia and co-workers (2011)](https://doi.org/10.1021/ct200239p) and of Janes and Rendell ([2008](https://doi.org/10.1109/CSE.2008.14),
[2011](https://doi.org/10.1021/ct200026t)).

The numbers can be measured for any option or method, also your own:

```cpp
#include <boys/accuracy.hpp>
#include <cstdio>

const auto report = boys::accuracy::OfIntegrals<boys::FunctionTable, double>();
std::printf("%s", report.Text().c_str());
if (report.Worst() > 8.0) return 1;                // compared with exact values, rounded
```

The tests do this for every option.
