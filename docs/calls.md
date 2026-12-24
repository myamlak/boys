# Functions

All functions are in `boys/boys.hpp`, in the namespace `boys`. The
[API reference](https://myamlak.github.io/boys/namespaceboys.html) lists their parameters.

| Call | writes |
| --- | --- |
| `Single<n>(x)` | returns F_n(x) |
| `AllOrders<n>(x, out)` | `out[k]` = F_k(x) for k = 0 to n |
| `FixedN<n>(x, out, count)` | `out[i]` = F_n(x[i]) |
| `AllN<n>(x, out, count, ByOrder{})` | `out[k * count + i]` = F_k(x[i]) |
| `AllN<n>(x, out, count, ByArgument{})` | `out[i * (n + 1) + k]` = F_k(x[i]) |
| `AllNAtOrders(n, x, out, count, ByOrder{})` | `out[k * count + i]` = F_k(x[i]) for k = 0 to n[i] |
| `AllNAtOrders(n, x, out, count, ByArgument{stride})` | `out[i * stride + k]` = F_k(x[i]) for k = 0 to n[i] |

## Orders at compile time and at run time

An order known at compile time is a template argument, and the compiler generates code for it alone. An integral
program with one function for each class of integrals usually knows it.

An order known only at run time is the first argument. Everything else is the same:

```cpp
#include <boys/boys.hpp>

int n = 4;
double x = 1.5;
double f[boys::kMaxOrder + 1];
boys::AllOrders(n, x, f);
double one = boys::Single(n, x);
if (one != f[4] && (one - f[4]) * (one - f[4]) > 1e-28 * one * one) return 1;
```

## Arrays of arguments

Pass as many arguments in one call as are available. For four or eight arguments at once the library can fill a whole
vector register. Between 50 and a few hundred arguments in one call is a good size: larger arrays leave the
fastest cache.

## Layouts

For three arguments and orders 0 to 2:

```
ByOrder       F0(x0) F0(x1) F0(x2) | F1(x0) F1(x1) F1(x2) | F2(x0) F2(x1) F2(x2)
ByArgument    F0(x0) F1(x0) F2(x0) | F0(x1) F1(x1) F2(x1) | F0(x2) F1(x2) F2(x2)
```

Use `ByOrder` if the next loop runs over the arguments, which compilers can put into vector registers.
Use `ByArgument` if the arguments are processed one after the other. `ByArgument{stride}` leaves a gap after each
argument, so that every row can start on a cache line. With `ByArgument`, `AllNAtOrders` needs the stride, at least the
largest order plus one, because its orders stand in an array.

## Preconditions and special values

- n is from 0 to 32, and x is not negative and not NaN. The calls do not check this in a release build. In a debug build,
  `Single` and `AllOrders` assert the order and x, and the per-argument loops of `AllN` and `AllNAtOrders` do the same.
  The vectorised paths of `FixedN` and `AllN` with `ByOrder`, and user-defined methods, do not check. `boys/checked.hpp`
  has checked versions of every call, also for an order known when compiling. They return a status:

```cpp
#include <boys/checked.hpp>

double value = 0.0;
if (boys::checked::Single(40, 1.0, &value) != boys::checked::Status::kBadOrder) return 1;
```

- x = 0 gives 1 / (2n + 1), and an infinite x gives 0.
- Where F_n(x) is smaller than the smallest normal number, the result is about zero, and the
  [accuracy](accuracy.md) is not stated.
- The precision is the type of x and of the output array. `Single` returns the type of x. `AllOrders` takes its
  precision from `out`, so a `double` x with a `float` array is rounded to `float` first.
- The last digit of a value can depend on the call and on how many x come together. The [bound](accuracy.md) holds
  always.
- The arrays must not overlap. They need no alignment.
- The calls keep nothing between them, so any number of threads can use them at the same time.
