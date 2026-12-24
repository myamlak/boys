# Accuracy

**Every value is within 10⁻¹⁴ F_n(x) in double and 3·10⁻⁷ F_n(x) in single precision.** This holds

- for every order from 0 to 32 and every x at which F_n(x) is a normal number,
- for every [option](choosing-an-option.md),
- on the CPU with every instruction set, and in CUDA kernels.

The error is relative to F_n(x) itself. That is more than it sounds: F_16(30) is about 10⁻¹², and it still
has its fourteen digits.

In the program the two numbers are `boys::kRelativeBound` and `boys::kRelativeBoundF32`.

## The function table is better than that

The default option, the function table, stays within 3.7·10⁻¹⁶ F_n(x) in double. That is at most
3.4 units in the last place. In single precision on a GPU it stays within 1.4·10⁻⁷. All options use it for x ≥ 32.

| proved bound for x < 32, relative to F_n(x) | double | float, CPU | float, GPU |
| --- | --- | --- | --- |
| function table | 3.7·10⁻¹⁶ | 1.4·10⁻⁷ | 1.4·10⁻⁷ |
| fits, every order from its own (`Pack::kOrders`) | 1.9·10⁻¹⁵ | 2.1·10⁻⁷ | 2.5·10⁻⁷ |
| fits, highest order and recursion (`Pack::kArguments`) | 7.6·10⁻¹⁵ | 2.1·10⁻⁷ | 2.5·10⁻⁷ |

## How do you know?

**By a proof.** `tools/function_table.py` and `tools/fit_bounds.py` go through every interval and every order.
They bound the error of the method and of each rounding with interval arithmetic of 60 digits, from
the tables as they are in the headers.

**By tests.** `tests/accuracy.cpp` compares every option in every call and layout with values of 28 digits, on
every platform on every change. The largest errors it meets are well below the bounds.

You can do the same with any option, or with [a method of your own](your-own-method.md):

```cpp
#include <boys/accuracy.hpp>

const boys::accuracy::Report report = boys::accuracy::Of<boys::FunctionTable, double>();
std::printf("%s", report.Text().c_str());
if (report.Worst() > boys::kFunctionTableBound) return 1;
```

## What about compiler options?

`-ffast-math` and `/fp:fast` are tested, too, and the errors stay below 10⁻¹⁴. The proof does not cover
them, because the compiler may then change the arithmetic. In CUDA kernels do not use `-use_fast_math`,
`-ftz=true`, `-prec-div=false` or `-prec-sqrt=false`.

## Will I get the same digits everywhere?

Not the last one. A processor with a fused multiply-add rounds once where another one rounds twice. The bound
holds in both cases.

## How accurate is my integral?

That depends on what happens after the call. In recursions such as the one of McMurchie and Davidson the
errors of neighbouring orders can partly cancel or add up. If your integrals need many digits at high angular
momenta, take the function table, whose errors are the smallest.
