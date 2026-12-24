# Accuracy

**Every value is within 10⁻¹⁴ F_n(x) in double and 3·10⁻⁷ F_n(x) in single precision.** This holds

- for every order from 0 to 32 and every x at which F_n(x) is a normal number,
- for every [option](choosing-an-option.md),
- on the CPU with every instruction set, and in CUDA kernels.

The error is relative to F_n(x) itself and not to F_0(x) or 1. For example, F_16(30) is about 10⁻¹² and still has
fourteen correct digits.

In the program the two numbers are `boys::kRelativeBound` and `boys::kRelativeBoundF32`.

## Bounds of the individual options

The default option, the function table, is accurate to 3.7·10⁻¹⁶ F_n(x) in double for x below 106. That is at most
3.4 units in the last place. All options use it from x = 32 on, and one formula from x = 106 on.

| proved bound, relative to F_n(x) | double | float, CPU | float, GPU |
| --- | --- | --- | --- |
| function table, x < 106 | 3.7·10⁻¹⁶ | 7·10⁻⁸ | 1.4·10⁻⁷ |
| every option, x ≥ 106 | 7.6·10⁻¹⁵ | 6·10⁻⁸ | 6·10⁻⁸ |
| fits, every order from its own (`Pack::kOrders`), x < 32 | 1.9·10⁻¹⁵ | 2.1·10⁻⁷ | 2.5·10⁻⁷ |
| fits, highest order and recursion (`Pack::kArguments`), x < 32 | 7.6·10⁻¹⁵ | 2.1·10⁻⁷ | 2.5·10⁻⁷ |

The highest orders decide here. For the orders 0 to 8 the bound for x ≥ 106 is 2.2·10⁻¹⁵.

## Maximum accuracy

The option `boys::MostDigits` computes almost every digit of the type. It is the function table with all its corrections in single precision, too, and
with a formula for x ≥ 106 that carries every rounding error along:

```cpp
double f[9];
boys::AllOrders<8, boys::MostDigits>(250.0, f);
```

| proved bound for every x, relative to F_n(x) | double | float, CPU |
| --- | --- | --- |
| `boys::MostDigits` | 3.7·10⁻¹⁶ | 6·10⁻⁸ |

It takes several times as long for x ≥ 106, and in single precision about twice as long for smaller x. In double
precision it is the same as the default below 106.

## Proof and tests

**Proof.** `tools/function_table.py` and `tools/fit_bounds.py` go through every interval and every order.
They bound the error of the method and of each rounding with interval arithmetic of 60 digits, from
the tables as they are in the headers.

**Tests.** `tests/accuracy.cpp` compares every option in every call and layout with values of 28 digits, on
every platform on every change. The largest errors it meets are well below the bounds.

The same measurement can be made on any machine: [Measuring errors](measuring.md#errors).

## Compiler options

`-ffast-math` and `/fp:fast` are tested, too, and the errors stay below 10⁻¹⁴. The proof does not cover
them, because the compiler may then change the arithmetic. In CUDA kernels do not use `-use_fast_math`,
`-ftz=true`, `-prec-div=false` or `-prec-sqrt=false`.

## Reproducibility

The last digit can differ between platforms and functions. A processor with a fused multiply-add rounds once where another one rounds twice, and calls for many
x add up in another sequence than calls for one x. The bound always holds.

## Accuracy of integrals

The error of an integral also depends on the steps that follow. In recursions such as the one of McMurchie and Davidson the
errors of neighbouring orders can partly cancel or add up. If your integrals need many digits at high angular
momenta, take `boys::MostDigits`, whose errors are the smallest.
