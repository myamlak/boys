# User-defined methods

An application can add its own method for the Boys function, for example a kernel specialized for its problem. It provides
one function. The library supplies the rest: the other calls, the formula for large arguments, the measurement of errors,
and the comparison with all options.

## Defining a method

```cpp
#include <boys/accuracy.hpp>
#include <boys/boys.hpp>
#include <boys/own_method.hpp>
#include <cmath>

struct Series {
    static constexpr const char* kName = "Series";   // the type's name in C++
    static constexpr double kEnd = 32.0;             // from here on the library computes

    // out[n] = F_n(x) for n from 0 to nmax
    static void AllOrders(int nmax, double x, double* out) noexcept {
        double term = 1.0 / (2 * nmax + 1);
        double sum = term;

        for (int k = 1; k < 200; ++k)
        {
            term *= x / (nmax + 0.5 + k);
            sum += term;
        }

        const double e = std::exp(-x);
        out[nmax] = sum * e;
        boys::parts::Downwards(nmax, x, e, out);     // the lower orders from the highest one
    }
};

int main() {
    // It is an option like any other, in every call.
    const double x[4] = {0.1, 3.0, 25.0, 400.0};
    double f[4 * 3];
    boys::AllN<2, Series>(x, f, 4, boys::ByOrder{});

    // How accurate is it?
    const auto report = boys::accuracy::Of<Series, double>();
    std::fputs(report.Text().c_str(), stdout);
    return report.Worst() < 1e-13 ? 0 : 1;
}
```

The library makes `Single`, `FixedN`, `AllN` and `AllNAtOrders` from this function. If you have a faster way for one
of them, for example with vector registers, add it to the type. The library then calls yours. The list of all
members is at the top of `boys/own_method.hpp`.

There is no overhead at run time, because the function is selected at compile time. Mark a short function
`BOYS_FORCE_INLINE`, so that the order becomes a constant in it.

## Measuring the errors

`boys::accuracy::Of<Series, double>()` makes every kind of call, in both layouts, with several thousand x in each range,
compares with values of 28 digits, and says where the largest error was:

```
         x from          to   largest error   at n and x
              0           2        6.98e-16   30  1.3355528181172684  (AllN, by order)
              2          12        1.24e-15    1  11.84055609710607  (AllN, by order)
```

For a function that is not a type of this kind, such as one of another library, there is
`boys::accuracy::OfFunction<double>([](int nmax, double x, double* out) { ... })`. `Settings` changes the
ranges of x, the highest order and the number of arguments.

**Measure the errors in integrals, too.** An integral adds up neighbouring orders with factors of both signs, so errors that look small
can grow ([Accuracy of integrals](accuracy.md#accuracy-of-integrals)). `boys::accuracy::OfIntegrals<Series, double>()` shows
how much, beside the error that rounding alone causes. A small *absolute* error of every order is not enough. For another function there is
`boys::accuracy::OfIntegralsWith<double>(...)`.

**The guarantee of the library does not cover your method.** What you get here is the largest error met, and not a
proof.

## Measuring the speed

Put the type into a header, and name it there for the probe:

```cpp
using BoysProbeMethods = boys::Methods<Series>;      // or several: boys::Methods<Series, Other>
```

```
cmake -S boys -B build -DCMAKE_BUILD_TYPE=Release -DBOYS_PROBE_METHODS=/path/to/series.hpp
cmake --build build --target boys_probe
build/probe/boys_probe --all
```

With the Visual Studio generator add `--config Release` to `cmake --build` and run
`build/probe/Release/boys_probe.exe --all`.

The probe measures it beside all options, with all the settings of [Measuring](measuring.md). If it
wins, `--write` makes it the default. For that the header has to include `boys/own_method.hpp` and not
`boys/boys.hpp`, and has to be on your include path.

[my_method.hpp](../examples/my_method.hpp) is a complete one, with a table.

## CUDA

Add a function for the device, and the values it reads if it has any:

```cpp
struct OnDevice {
    static constexpr const char* kName = "OnDevice";
    static constexpr double kEnd = 32.0;

    template <typename T> static std::vector<T> DeviceValues();          // boys::cuda::Memory copies them

    template <typename T>
    static __device__ void DeviceAllOrders(const T* values, int nmax, T x, T* out, std::size_t stride);
};

const boys::cuda::Memory<double, OnDevice> memory;
```

Mark the function `__device__`, as here, or `__host__ __device__` if you want to test it on the processor, too.
`values` is null if there is no `DeviceValues`.

After that `boys::device` and `boys::cuda` use it like an option, and `boys_probe_cuda` measures it. For its errors
compute an array with `boys::cuda::AllN`, copy it back and compare with `boys::reference::AllOrders`, as
`boys::accuracy::Make` does for `tests/accuracy_cuda.cu`.

## Building blocks

These are for the processor and not for a CUDA kernel. A kernel can read the function table as `tables.function`.

| | |
| --- | --- |
| `boys::parts::LargeArgument(nmax, x, out)` | all orders for x ≥ 106, without an exponential; `LargeArgument<boys::Digits::kMost>` gives the last digits, too |
| `boys::parts::ExpMinus(x)` | exp(−x) for x from 0 to 32, inlined |
| `boys::parts::Downwards(nmax, x, e, out)` | the lower orders from the highest one |
| `boys::parts::Wide` | vector registers under one set of names for AVX-512, AVX2, SSE2 and NEON |
| `boys::reference::AllOrders(x, f)` | 28 digits, slowly. `f` is a `boys::reference::Pair[kTop + 1]` |
| `boys::kSeriesTable` | the function table: F_0 to F_39 at the middle of each interval of 1/16 up to 106 |
