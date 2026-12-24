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
takes several times as long. On the CPU in single precision it uses all six corrections for every x, about twice as
long as the default. On a CUDA device single precision has one way, and `MostDigits` is the same as the default. Its
bounds are in the last line of the first table and in the single-precision table above.

## How the accuracy is determined

Two numbers belong to every option, and they come from independent sources:

| | Proved bound | Largest error found |
| --- | --- | --- |
| Source | a calculation from the coefficients in the headers | calls of the library in a program |
| Covers | every x and every order | the arguments that were tried |
| Meaning | no error can be larger | shows that the program does what the proof assumes |
| Depends on the machine | no | slightly |

**Proof.** `tools/function_table.py` and `tools/fit_bounds.py` go through every interval and every order. They read the
coefficients from the headers and add up the error of the approximation, of the stored numbers and of every rounding, in
interval arithmetic of 60 digits. The result holds for every x and not only for samples.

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

## Compiler options

`-ffast-math` and `/fp:fast` are tested, too, and the errors stay below 10⁻¹⁴ in double and 3·10⁻⁷ in single
precision. The proof does not cover them, because the compiler may then change the arithmetic. In CUDA kernels do not
use `-use_fast_math`, `-ftz=true`, `-prec-div=false` or `-prec-sqrt=false`.

## Reproducibility

The last digit can differ between platforms and functions. A processor with a fused multiply-add rounds once where another one rounds twice, and calls for many
x add up in another sequence than calls for one x. The bound always holds.

## Accuracy of integrals

The error of an integral also depends on the steps that follow. In recursions such as the one of McMurchie and Davidson the
errors of neighbouring orders can partly cancel or add up. If your integrals need many digits at high angular momenta,
take `boys::MostDigits` in double precision, or on the CPU in single precision.
