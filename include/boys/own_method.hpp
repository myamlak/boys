#pragma once

/// \file
/// Your own method instead of an option. Write a type with one function,
/// \code
/// struct Mine {
///     static constexpr const char* kName = "Mine";  // the type's name in C++, for the reports
///     static constexpr double kEnd = 32.0;          // from this x on the library computes
///
///     static void AllOrders(int nmax, double x, double* out) noexcept;  // out[n] = F_n(x)
/// };
/// \endcode
/// and use it as any option: `boys::AllN<8, Mine>(x, out, count, boys::ByOrder{})`. The library
/// makes the other calls from this function. boys/accuracy.hpp measures its errors and the option
/// probe its time. docs/your-own-method.md has the details and a complete example.
///
/// The library's guarantee covers its own options and not a method like this one.
///
/// What a method may also have:
///
/// - `AllOrders(int, float, float*)`: the method in single precision.
/// - `kEnd`: the method gets only x below it. Without it, it gets every x.
/// - `Single(int n, T x)`: one order; returns the value.
/// - `FixedN(int n, const T* x, T* out, std::size_t count, std::size_t stride)`: many x, also those
///   from \c kEnd on.
/// - `AllN(int nmax, const T* x, T* out, std::size_t count, ByOrder)`: the same, and
///   `AllN(..., ByArgument)`, whose layout names its stride.
/// - `AllNAtOrders(const int* n, const T* x, T* out, std::size_t count, ByOrder)`: an order for
/// each
///   x, also those from \c kEnd on, and `AllNAtOrders(..., ByArgument)`.
/// - `DeviceAllOrders(const T* values, int nmax, T x, T* out, std::size_t stride)`: the method in a
///   CUDA kernel, a `__device__` function.
/// - `DeviceSingle(const T* values, int n, T x)`: one order there.
/// - `DeviceValues<T>()`: a `std::vector<T>` that \c boys::cuda::Memory copies to the device as
///   \p values. Without it \p values is null.
/// - `kTableBytes`: the size of its tables, which the probe prints.
///
/// This header does not include boys/boys.hpp, so a method that includes only this one can also
/// stand in a file of default options.

#include "boys/fits.hpp"
#include "boys/function_table.hpp"
#include "boys/options.hpp"
#include "boys/platform.hpp"
#include "boys/vector.hpp"

#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace boys {

/// A type that brings a method for the CPU in the precision \p T.
template <typename Method, typename T>
concept OwnMethod = !OptionLike<Method> && requires(T x, T* out) { Method::AllOrders(0, x, out); };

/// A type that brings a method for a CUDA device in the precision \p T.
template <typename Method, typename T>
concept OwnDeviceMethod = !OptionLike<Method> && requires(const T* values, T x, T* out) {
    Method::DeviceAllOrders(values, 0, x, out, std::size_t{1});
};

/// \cond
// The first value of a precision that is not below a method's kEnd, so that a float and a double of
// the same size meet the same decision.
template <typename Method, typename Real> consteval Real FirstNotTaken() {
    constexpr double kEnd = Method::kEnd;
    static_assert(kEnd >= 0.0, "kEnd is not negative");

    if (kEnd > static_cast<double>((std::numeric_limits<Real>::max)()))
    {
        return std::numeric_limits<Real>::infinity();
    }

    const Real nearest = static_cast<Real>(kEnd);

    if constexpr (sizeof(Real) == sizeof(float))
    {
        return static_cast<double>(nearest) < kEnd
                   ? std::bit_cast<float>(std::bit_cast<std::uint32_t>(nearest) + 1)
                   : nearest;
    } else
    {
        return nearest;
    }
}

// Whether a method takes this argument.
template <typename Method, typename Real> BOYS_BOTH_SIDES bool ComputesItself(Real x) noexcept {
    if constexpr (requires { Method::kEnd; })
    {
        constexpr Real kFirst = FirstNotTaken<Method, Real>();
        return x < kFirst;
    } else
    {
        return true;
    }
}

/// \endcond

/// A list of methods, for the option probe and for programs that compare.
template <typename... Method> struct Methods {
    /// Calls `visit.template operator()<Method>()` for each.
    template <typename Visit> static void ForEach(Visit&& visit) {
        (visit.template operator()<Method>(), ...);
    }
};

inline namespace BOYS_ISA {

/// Parts of the library that your method can use.
namespace parts {

/// The registers with the most values this program is compiled for: eight doubles with AVX-512 and
/// four elsewhere. `Wide::Value` is the type and `Wide::kWidth` the number. The functions are
/// `Set(a)`, `Load(p)`, `Store(p, a)`, `Add(a, b)`, `Sub(a, b)`, `Mul(a, b)`, `Div(a, b)` and
/// `MulAdd(a, b, c)` = a b + c. `StoreFirst(p, count, a)` stores the first \p count values, from 1
/// to \c kWidth. Loading and storing also take floats and convert.
using Wide = vec::Wide;

/// exp(-x) for x from 0 to 32, within 8e-16 of itself, without a call the compiler cannot inline.
BOYS_FORCE_INLINE double ExpMinus(double x) noexcept {
    return fits::ExpMinus<Exponential::kFast>(x);
}

/// F_0(x) to F_nmax(x) for x from \c kSeriesEnd = 106 on, where no exponential is left:
/// Gamma(n + 1/2) / (2 x^(n + 1/2)), within \c kLargeArgumentBound or, with \c Digits::kMost,
/// \c kFunctionTableBound.
template <Digits kDigits = Digits::kGuaranteed>
BOYS_FORCE_INLINE void LargeArgument(int nmax, double x, double* out) noexcept {
    if (x >= table::kSeriesScaled)
    {
        table::AllOrdersScaled(nmax, x, out);
    } else
    {
        table::AllOrdersFar<kDigits>(nmax, x, out);
    }
}

/// The orders below \p nmax from the highest one, which is in `out[nmax]`; \p e is exp(-x).
/// Both terms of a step are positive, so a relative error does not grow, and each step adds its own
/// roundings.
BOYS_FORCE_INLINE void Downwards(int nmax, double x, double e, double* out) noexcept {
    const double half = 0.5 * e;

    for (int n = nmax - 1; n >= 0; --n)
    {
        out[n] = fits::Divide<fits::One<double>, Division::kReciprocal>(
            fits::One<double>::MulAdd(x, out[n + 1], half), n);
    }
}

} // namespace parts
} // namespace BOYS_ISA
} // namespace boys
