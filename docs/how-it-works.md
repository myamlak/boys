# How it works

## The function table, the default

F_n(x) falls smoothly, and its derivative is the next order with the other sign: F_n′(x) = −F_(n+1)(x). So the Taylor
series around a point c needs nothing but the values of higher orders there:

F_n(c + t) = F_n(c) − t F_(n+1)(c) + t²/2 · F_(n+2)(c) − …

The library keeps F_0 to F_39 in the middle of each of 1696 intervals of width 1/16, from 0 to 106. The nearest middle
is never farther away than 1/32, so seven terms are enough: the value itself and six corrections. The factors 1, 1/2,
1/6, … are changed a little, so that they also carry most of the next two terms. One set of factors serves all orders
and all intervals.

This is accurate because nothing is large: the first term is almost the whole value, and what follows is small. No
order is computed from another one, and there is no exponential. A processor can compute four or eight orders at the
same time, because they do the same steps with neighbouring numbers of the table.

## Large x

From x = 106 on, exp(−x) is so small that

F_n(x) = Γ(n + ½) / (2 x^(n+½))

is right to more digits than a double has. So this is a root, a division and a few multiplications: the library makes
the powers of 1/x four orders at a time. Their roundings add up to less than 7.6·10⁻¹⁵ at order 32 and 2.2·10⁻¹⁵ at
order 8. All options do this.

With `Digits::kMost` it carries along what each rounding leaves out. That keeps every x within 3.7·10⁻¹⁶ and takes
several times as long.

## Many x together

A call for one x puts neighbouring orders into a vector register. The calls `FixedN` and `AllN` with `ByOrder` put
neighbouring arguments there instead, so that every register is full at any order. The fits with `Pack::kOrders` are
the exception: for all orders they go through the x one by one. So do `AllN` with `ByArgument` and `AllNAtOrders` with
every option.

Arguments of one kind, for the table or for the formula for large x, are computed as they stand. Where the kinds are
mixed, the library takes 64 arguments, sorts them by kind, and writes each value to its place.

## The fits

The other options replace the table for x < 32 by polynomials, or quotients of polynomials, that are fitted to F_n in
intervals. For high orders the fit is made for exp(x) F_n(x), which changes much less within an interval. So the error
is small relative to F_n(x) even where that value is tiny.

With `Pack::kArguments` only the highest order comes from its fit. The others follow from

F_(n−1)(x) = (2x F_n(x) + exp(−x)) / (2n − 1).

Both terms are positive, so errors do not grow. After 16 steps the library starts again from a fit.

The options differ in where the time goes: long polynomials with small tables, or short ones with large tables; a
recursion with an exponential, or a fit for each order.

## Single precision

On a CPU the calls for `float` compute in `double` and round once at the end. Three corrections are enough for the
function table then, instead of six. In a CUDA kernel they compute in single precision only and carry along what the
last roundings leave out. The table and the fits for single precision are shorter. The function table has three
corrections there, too, and the polynomials have 4, 5 or 9 coefficients for the three widths of the intervals instead
of 7, 10 or 14.

## Where the code is

| File in `include/boys` | |
| --- | --- |
| `boys.hpp` | the calls |
| `function_table.hpp`, `function_table_data.hpp` | the function table and the formula for large x |
| `fits.hpp`, `fit_tables/` | the fits |
| `vector.hpp` | vector registers of every kind under one set of names |
| `device.hpp`, `cuda.hpp` | the same for CUDA |

The numbers in the tables come from `tools/function_table.py` and `tools/fits.py`, and the proofs of the error bounds
from `tools/function_table.py` and `tools/fit_bounds.py`.
