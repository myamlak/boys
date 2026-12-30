# Algorithms

The works named on this page are listed in [References](references.md).

## Function table (default)

F_n(x) falls smoothly, and its derivative is the next order with the other sign: F_n′(x) = −F_(n+1)(x). So the Taylor
series around a point c needs nothing but the values of higher orders there:

F_n(c + t) = F_n(c) − t F_(n+1)(c) + t²/2 · F_(n+2)(c) − …

This series with a table goes back to Shavitt (1963) and [McMurchie and Davidson (1978)](https://doi.org/10.1016/0021-9991%2878%2990092-X).

The library keeps F_0 to F_39 in the middle of each of 1696 intervals of width 1/16, from 0 to 106. The nearest middle
is never farther away than 1/32, so seven terms are enough: the value itself and six corrections. The factors 1, 1/2,
1/6, … are changed a little, so that they also carry most of the next term. One set of factors serves all orders
and all intervals.

The sum is well conditioned: the first term is almost the whole value, and what follows is small. No
order is computed from another one, and there is no exponential. A processor can compute four or eight orders at the
same time, because they do the same steps with neighbouring numbers of the table.

## Large arguments

From x = 106 on, exp(−x) is so small that

F_n(x) = Γ(n + ½) / (2 x^(n+½))

is right to more digits than a double has. So this is a root, a division and a few multiplications: the library makes
the powers of 1/x four orders at a time. Their roundings add up to less than 7.5·10⁻¹⁵ at order 32 and 2.1·10⁻¹⁵ at
order 8. All options do this.

With `Digits::kMost` it carries along what each rounding leaves out, with the exact products and sums of
[Dekker (1971)](https://doi.org/10.1007/BF01397083). In double precision that keeps every x within
3.6·10⁻¹⁶ and takes several times as long. In single precision on a CUDA device there is one way, and `Digits` changes
nothing. On the CPU in single precision `kMost` uses all six corrections for every x below 106, and carries the
roundings along from 106 on.

## Settings for GPUs

In double precision a CUDA device has two further ways to use the table ([Options](choosing-an-option.md#settings-of-the-function-table-on-a-gpu)).

**`Grid::kFine`.** The points are closer together, so four corrections are enough. They are at c = z − 8, where z is a double of which only
the 11 bits behind the leading one are used. The distance of such points doubles at every power of two: it is 1/256 at x = 0 and
1/32 at x = 60. That suits F_n, which changes more slowly at large x. To find the nearest point the library rounds
x + 8 to these bits with integer operations. Grids of this kind, for this function on GPUs, are the subject of
[Yan and co-workers (2026)](https://arxiv.org/abs/2611.32943).

**`LargeArguments::kTable`.** The function without its exponential part, G_n(u) = Γ(n + ½) / (2 u^(n+½)), obeys G_n(4^k u) =
G_n(u) / 2^(k(2n+1)), and G_n' = −G_(n+1) as for F_n. So rows of G_n(u) for u from 26.5 to 106 and the same sum give every
larger x = 4^k u, and the factor is a power of two, which changes only the exponent of the result. There is no
branch. Yan and co-workers use the same relation.

## Vectorization over arguments

With the function table and the fits that use `Pack::kOrders`, a call for all orders at one x puts neighbouring orders
into a vector register. The calls `FixedN` and `AllN` with `ByOrder` put neighbouring arguments there instead, so that
every register is full at any order. The fits with `Pack::kOrders` go through the x one by one in `AllN`. So do `AllN` with `ByArgument` and `AllNAtOrders` with
every option.

Arguments of one kind, for the table or for the formula for large x, are computed as they stand. Where the kinds are
mixed, the library takes 64 arguments, sorts them by kind, and writes each value to its place.

## Fitted options

The other options replace the table for x < 32 by polynomials, or quotients of polynomials, that are fitted to F_n in
intervals. They agree with the function at the Chebyshev points of the interval, which is close to the best possible fit
([Trefethen, 2019](https://doi.org/10.1137/1.9781611975949)). `Scheme::kSplitClenshaw` adds up a Chebyshev series by the rule of
[Clenshaw (1955)](https://doi.org/10.1090/s0025-5718-1955-0071856-0), for the even and the odd terms apart. Quotients for F_n were used by
[Schaad and Morrell (1971)](https://doi.org/10.1063/1.1675126), and minimax quotients by [Vikhamar-Sandberg and Repisky (2026)](https://doi.org/10.1063/5.0316073).

For high orders the fit is made for exp(x) F_n(x), which changes much less within an interval. So the error
is small relative to F_n(x) even where that value is tiny.

With `Pack::kArguments` and `kNarrow` or `kCoarsest` the highest order of each block comes from its fit. The others
follow from

F_(n−1)(x) = (2x F_n(x) + exp(−x)) / (2n − 1).

Both terms are positive, so errors do not grow. Upwards they would grow for small x ([Gautschi, 1967](https://doi.org/10.1137/1009002)). A block has at most 17 orders. In double precision and on the CPU the
library starts again from a fit after 16 steps. In single precision on a CUDA device it carries the roundings along to
order 32.

The options differ in where the time goes: long polynomials with small tables, or short ones with large tables; a
recursion with an exponential, or a fit for each order.

## Single precision

On a CPU the calls for `float` compute in `double` and round once at the end. In the default, three corrections are
enough for the function table instead of six. In a CUDA kernel they compute in single precision only and carry along
what the last roundings leave out. The table and the fits for single precision are shorter. The function table has
three corrections there too. The Chebyshev polynomials have 4, 5 or 9 coefficients for intervals of 1/16, 1/2 and 2
instead of 7, 10 or 14. The quotients have 4, 5 or 8 in single precision and 7, 9 or 12 in double precision.

## Source files

| File in `include/boys` | |
| --- | --- |
| `boys.hpp` | the calls |
| `function_table.hpp`, `function_table_data.hpp` | the function table and the formula for large x |
| `fits.hpp`, `fit_tables/` | the fits |
| `vector.hpp` | vector registers of every kind under one set of names |
| `device.hpp`, `cuda.hpp` | the same for CUDA |
| `device_tables.hpp`, `device_tables/` | further tables for CUDA |

The numbers in the tables come from `tools/function_table.py`, `tools/device_tables.py` and `tools/fits.py`, and the proofs
of the error bounds from `tools/function_table.py`, `tools/device_tables.py` and `tools/fit_bounds.py`.
