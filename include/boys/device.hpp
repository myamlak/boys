#pragma once

/// \file
/// The calls of the library inside a CUDA kernel:
/// \code
/// // on the host, once:
/// boys::cuda::Memory<double> memory;         // the tables, copied to the current device
/// const auto tables = memory.Tables();       // pass this to the kernel by value
///
/// // in the kernel:
/// double f[5];
/// boys::device::AllOrders<4>(tables, x, f);  // f[n] = F_n(x)
/// \endcode
/// The type of \c tables carries the precision and the option, so the calls cannot use the wrong
/// ones. Everything is compiled into the kernel. Single precision uses single-precision arithmetic
/// only, so it does not depend on how fast a device's double precision is; what its roundings leave
/// out is carried along where it would add up.
///
/// The bounds hold with nvcc's default arithmetic, so not with -use_fast_math, -prec-div=false,
/// -prec-sqrt=false or -ftz=true. boys/cuda.hpp has \c Memory and calls that start a kernel for an
/// array.

#include "boys/defaults.hpp"
#include "boys/device_tables.hpp"
#include "boys/fits.hpp"
#include "boys/function_table.hpp"
#include "boys/options.hpp"
#include "boys/own_method.hpp"
#include "boys/platform.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

/// The functions for a CUDA kernel.
namespace boys::device {

/// Where one option's tables are on a device. \c boys::cuda::Memory makes it.
///
/// \tparam Real_   \c double or \c float
/// \tparam Option_ the option the calls use with these tables
template <typename Real_, typename Option_> struct Tables {
    static_assert(OptionLike<Option_> || OwnDeviceMethod<Option_, Real_>,
                  "name a boys::Option, or a type with a function DeviceAllOrders(const T*, int, "
                  "T, T*, std::size_t) for this precision (boys/own_method.hpp)");
    using Real = Real_; ///< the precision
    using Option = Option_; ///< the option
    const Real* function = nullptr; ///< the function table, which every option needs for large x
    const Real* fits = nullptr; ///< the coefficients of a fitted option, the tables of
                                ///< boys/device_tables/, or the values of your own method
    const int* firstScaled = nullptr; ///< kFirstScaled of the same coefficients
};

/// \cond
namespace detail {

using fits::One;

// A loop over a number of orders known when compiling is written out in full.
#if defined(__CUDA_ARCH__)
#define BOYS_UNROLL _Pragma("unroll")
#else
#define BOYS_UNROLL
#endif

// The function table.

// The steps of the sum: t c_1, t c_2, ...
template <typename Real>
inline constexpr int kSteps = std::is_same_v<Real, double> ? kSeriesSteps : kSeriesStepsF32;

template <typename Real> struct TablePlace {
    const Real* row;
    Real by[kSteps<Real>];
};

template <typename Real> BOYS_BOTH_SIDES constexpr Real StepOf(int k) noexcept {
    if constexpr (std::is_same_v<Real, double>)
    {
        return kSeriesStep[k];
    } else
    {
        return kSeriesStepF32[k];
    }
}

template <typename Real, int... kIndex>
BOYS_BOTH_SIDES TablePlace<Real> TablePlaceAt(const Real* values,
                                              Real x,
                                              std::integer_sequence<int, kIndex...>) noexcept {
    const Real y = x * Real(16);
    const int i = static_cast<int>(y);
    const Real t = (static_cast<Real>(i) + Real(0.5)) - y;
    return {values + static_cast<std::size_t>(i) * kSeriesRow, {t * StepOf<Real>(kIndex)...}};
}

// One order's sum; f[0] to f[kSteps] are the table's values of the orders n to n + kSteps.
template <typename Real> BOYS_BOTH_SIDES Real TableSum(const Real* f, const Real* by) noexcept {
    Real a = f[kSteps<Real>];

    BOYS_UNROLL
    for (int k = kSteps<Real> - 1; k >= 0; --k)
    {
        a = std::fma(a, by[k], f[k]);
    }

    return a;
}

// F_0(x)..F_nmax(x) from the closed form, for x >= kSeriesEnd, each handed to \p sink(n, value).
template <Digits kDigits, typename Sink>
BOYS_BOTH_SIDES void TableFar(const double* values, int nmax, double x, const Sink& sink) {
    if (x >= table::kSeriesScaled)
    {
        for (int n = 0; n <= nmax; ++n)
        {
            sink(n, table::SingleFar<Digits::kMost>(values, n, x));
        }
    } else if constexpr (kDigits == Digits::kGuaranteed)
    {
        const table::ShortPowers powers = table::ShortPowersAt(x);
        double a = powers.root;
        sink(0, a * values[kSeriesGamma]);

        for (int n = 1; n <= nmax; ++n)
        {
            a *= powers.by;
            sink(n, a * values[kSeriesGamma + n]);
        }
    } else
    {
        const table::Powers w = table::PowersAt(x);
        const table::Fourth by = nmax < 4 ? table::Fourth{} : table::FourthAt(w);
        table::Factor f[4];

        for (int n = 0; n <= nmax; ++n)
        {
            const int j = n % 4;

            if (n < 4)
            {
                const double first = j + 0.5;
                const double beyond = table::Beyond(w.e, first, 0.5 * first * (first + 1.0));
                const double p = j == 0 ? 1.0 : j == 1 ? w.z : j == 2 ? w.z2 : w.z3;
                const double rest = j == 2 ? w.rest2 : j == 3 ? w.rest3 : 0.0;
                f[j] = table::FactorAt(w.y, p, rest, beyond);
            } else
            {
                f[j] = table::Advance(f[j], by);
            }

            sink(n, table::Product(values, f[j], n));
        }
    }
}

// The closed form for fp32, which has one choice of digits, for x >= kSeriesEnd: F_0(x) = sqrt(pi)
// / (2 sqrt(x)) and F_(n+1)(x) = F_n(x) (n + 1/2) / x. Every factor is kept as a rounded value and
// what the rounding left out, so the errors of the steps do not add up. The values carry a factor
// 2^60 until the end, which keeps the second parts normal numbers.
template <Digits, typename Sink>
BOYS_BOTH_SIDES void TableFar(const float*, int nmax, float x, const Sink& sink) {
    if (x > (std::numeric_limits<float>::max)())
    {
        // An infinite argument: every order is zero.
        for (int n = 0; n <= nmax; ++n)
        {
            sink(n, 0.0f);
        }

        return;
    }

    constexpr float kDown = 0x1p-60f;
    const float xs = x * 0x1p-32f;
    const float y = 1.0f / std::sqrt(xs);
    const float square = y * y;
    const float squareRest = std::fma(y, y, -square);
    // e = 1 - xs y^2, at most 4e-7 in size, and 1/sqrt(xs) = y + y e / 2 to within its square.
    const float e = std::fma(-xs, square, 1.0f) - xs * squareRest;
    const float scaled = y * 0x1p44f;
    const float yRest = 0.5f * e * scaled;

    // sqrt(pi) / 2 and what its float leaves out.
    constexpr float kRoot = 0.886226925452758014f;
    constexpr float kRootRest =
        static_cast<float>(0.886226925452758014 - static_cast<double>(kRoot));
    float p = scaled * kRoot;
    float rest = std::fma(scaled, kRoot, -p) + std::fma(scaled, kRootRest, yRest * kRoot);

    const float inverse = 1.0f / x;
    const float inverseRest = std::fma(-inverse, x, 1.0f) * inverse;

    sink(0, (p + rest) * kDown);

    for (int n = 1; n <= nmax; ++n)
    {
        const float half = static_cast<float>(n) - 0.5f;
        const float s = half * inverse;
        const float sRest = std::fma(half, inverse, -s) + half * inverseRest;
        const float next = p * s;
        rest = std::fma(p, s, -next) + std::fma(p, sRest, rest * s);
        p = next;
        sink(n, (p + rest) * kDown);
    }
}

// F_0(x) to F_nmax(x) from the function table, each handed to sink(n, value). kOrder is nmax where
// it is known when compiling, and -1 elsewhere. Two neighbouring orders share all table values but
// one, so every value is read once.
template <int kOrder, Digits kDigits, typename Real, typename Sink>
BOYS_BOTH_SIDES void TableOrders(const Real* values, int known, Real x, const Sink& sink) noexcept {
    const int nmax = kOrder >= 0 ? kOrder : known;

    if (!(x < static_cast<Real>(kSeriesEnd)))
    {
        TableFar<kDigits>(values, nmax, x, sink);
        return;
    }

    const TablePlace<Real> at =
        TablePlaceAt(values, x, std::make_integer_sequence<int, kSteps<Real>>{});

    if constexpr (kOrder >= 0)
    {
        Real f[kOrder + kSteps<Real> + 1];

        BOYS_UNROLL
        for (int k = 0; k <= kOrder + kSteps<Real>; ++k)
        {
            f[k] = at.row[k];
        }

        BOYS_UNROLL
        for (int n = 0; n <= kOrder; ++n)
        {
            sink(n, TableSum(f + n, at.by));
        }
    } else
    {
        Real f[kSteps<Real> + 1];

        BOYS_UNROLL
        for (int k = 0; k <= kSteps<Real>; ++k)
        {
            f[k] = at.row[k];
        }

        sink(0, TableSum(f, at.by));

        for (int n = 1; n <= nmax; ++n)
        {
            BOYS_UNROLL
            for (int k = 0; k < kSteps<Real>; ++k)
            {
                f[k] = f[k + 1];
            }

            f[kSteps<Real>] = at.row[n + kSteps<Real>];
            sink(n, TableSum(f, at.by));
        }
    }
}

template <Digits kDigits, typename Real>
BOYS_BOTH_SIDES Real TableSingle(const Real* values, int n, Real x) noexcept {
    if (x < static_cast<Real>(kSeriesEnd))
    {
        const TablePlace<Real> at =
            TablePlaceAt(values, x, std::make_integer_sequence<int, kSteps<Real>>{});
        return TableSum(at.row + n, at.by);
    }

    if constexpr (std::is_same_v<Real, double>)
    {
        return table::SingleFar<kDigits>(values, n, x);
    } else
    {
        Real value = Real(0);
        TableFar<kDigits>(values, n, x, [&](int, Real v) { value = v; });
        return value;
    }
}

// The tables of Grid::kFine and LargeArguments::kTable, in double precision.

// The upper 32 bits of a double: sign, exponent and the first 20 bits behind the leading one.
BOYS_BOTH_SIDES int UpperHalf(double x) noexcept {
#if defined(__CUDA_ARCH__)
    return __double2hiint(x);
#else
    return static_cast<int>(std::bit_cast<std::uint64_t>(x) >> 32);
#endif
}

BOYS_BOTH_SIDES double WithUpperHalf(double x, int upper) noexcept {
#if defined(__CUDA_ARCH__)
    return __hiloint2double(upper, __double2loint(x));
#else
    return std::bit_cast<double>((std::uint64_t{static_cast<std::uint32_t>(upper)} << 32) |
                                 (std::bit_cast<std::uint64_t>(x) & 0xffffffffu));
#endif
}

// x = 4^k u, where u is at least kLargeStart and below four times that; for small x k is 0 and u is
// x. An infinite x gets a k with which every order becomes zero.
struct Shifted {
    double u;
    int k;
    bool large;
};

template <LargeArguments kLarge> BOYS_BOTH_SIDES Shifted ShiftedAt(double x, int end) noexcept {
    if constexpr (kLarge == LargeArguments::kFormula)
    {
        return {x, 0, false};
    } else
    {
        constexpr int kStart = 0x403a8000; // the upper half of kLargeStart
        constexpr int kInfinite = 0x7ff00000;
        const int upper = UpperHalf(x);
        const bool large = upper >= end;
        const int k = large ? (upper - kStart) >> 21 : 0;
        return {WithUpperHalf(x, upper - (k << 21)), upper >= kInfinite ? 4096 : k, large};
    }
}

// value / 2^(k (2 n + 1)), or zero where that is not a normal number. The mask is there because a
// compiler makes a branch for each order out of a condition.
template <LargeArguments kLarge>
BOYS_BOTH_SIDES double ShiftedBack(double value, int n, int k) noexcept {
    if constexpr (kLarge == LargeArguments::kFormula)
    {
        return value;
    } else
    {
        const int upper = UpperHalf(value);
        const int by = (2 * n + 1) * k;
        const int mask = (by - (upper >> 20)) >> 31; // all bits, or none
        const unsigned shifted = static_cast<unsigned>(upper) - (static_cast<unsigned>(by) << 20);
#if defined(__CUDA_ARCH__)
        return __hiloint2double(static_cast<int>(shifted) & mask, __double2loint(value) & mask);
#else
        const auto lower = static_cast<unsigned>(std::bit_cast<std::uint64_t>(value));
        const auto bits = static_cast<unsigned>(mask);
        return std::bit_cast<double>((std::uint64_t{shifted & bits} << 32) | (lower & bits));
#endif
    }
}

struct GridPlace {
    const double* row;
    double by[kSeriesSteps];
    int k;
};

// For Grid::kFine: the nearest point is x + 8 rounded to a few bits, minus 8.
template <typename Table, LargeArguments kLarge>
BOYS_BOTH_SIDES GridPlace FinePlaceAt(const double* fine, double x) noexcept {
    using namespace device_tables;
    constexpr int kEnd = 0x404e0000; // the upper half of kFineEnd
    constexpr int kUnused = 20 - kFineBits;
    const Shifted at = ShiftedAt<kLarge>(x, kEnd);
    const double z = at.u + kFineOffset;
    const int key = (UpperHalf(z) + (1 << (kUnused - 1))) >> kUnused;
    const double t = (WithUpperHalf(0.0, key << kUnused) - kFineOffset) - at.u;
    const int first = at.large ? kFineLargeKey - kFineRows : kFineFirstKey;
    constexpr double kStep1 = Table::kStep[0];
    constexpr double kStep2 = Table::kStep[1];
    constexpr double kStep3 = Table::kStep[2];
    constexpr double kStep4 = Table::kStep[3];
    return {fine + static_cast<std::ptrdiff_t>(key - first) * kFineRow,
            {t * kStep1, t * kStep2, t * kStep3, t * kStep4},
            at.k};
}

// For LargeArguments::kTable with Grid::kEven.
BOYS_BOTH_SIDES GridPlace EvenPlaceAt(const double* function,
                                      const double* large,
                                      double x) noexcept {
    using namespace device_tables;
    constexpr int kEnd = 0x405a8000; // the upper half of kSeriesEnd
    const Shifted at = ShiftedAt<LargeArguments::kTable>(x, kEnd);
    const double y = at.u * 16.0;
    const int i = static_cast<int>(y);
    const double t = (static_cast<double>(i) + 0.5) - y;
    const double* const row =
        at.large ? large + static_cast<std::ptrdiff_t>(i - kEvenLargeFirst) * kEvenLargeRow
                 : function + static_cast<std::ptrdiff_t>(i) * static_cast<int>(kSeriesRow);
    return {row,
            {t * StepOf<double>(0),
             t * StepOf<double>(1),
             t * StepOf<double>(2),
             t * StepOf<double>(3),
             t * StepOf<double>(4),
             t * StepOf<double>(5)},
            at.k};
}

template <int kCount> BOYS_BOTH_SIDES double GridSum(const double* f, const double* by) noexcept {
    double a = f[kCount];

    BOYS_UNROLL
    for (int k = kCount - 1; k >= 0; --k)
    {
        a = std::fma(a, by[k], f[k]);
    }

    return a;
}

template <int kOrder, int kCount, LargeArguments kLarge, typename Sink>
BOYS_BOTH_SIDES void GridSums(const GridPlace& at, int nmax, const Sink& sink) noexcept {
    const auto one = [&](int n, const double* f) {
        sink(n, ShiftedBack<kLarge>(GridSum<kCount>(f, at.by), n, at.k));
    };

    if constexpr (kOrder >= 0)
    {
        double f[kOrder + kCount + 1];

        BOYS_UNROLL
        for (int k = 0; k <= kOrder + kCount; ++k)
        {
            f[k] = at.row[k];
        }

        BOYS_UNROLL
        for (int n = 0; n <= kOrder; ++n)
        {
            one(n, f + n);
        }
    } else
    {
        double f[kCount + 1];

        BOYS_UNROLL
        for (int k = 0; k <= kCount; ++k)
        {
            f[k] = at.row[k];
        }

        one(0, f);

        for (int n = 1; n <= nmax; ++n)
        {
            BOYS_UNROLL
            for (int k = 0; k < kCount; ++k)
            {
                f[k] = f[k + 1];
            }

            f[kCount] = at.row[n + kCount];
            one(n, f);
        }
    }
}

// The highest order that an option's own tables serve.
template <typename Option>
inline constexpr int kGridOrder =
    GridOf<Option>() == Grid::kFine ? kFineTableOrder : kLargeTableOrder;

template <typename Option>
inline constexpr int kGridSteps =
    GridOf<Option>() == Grid::kFine ? device_tables::kFineSteps : kSeriesSteps;

// Whether the formula computes x.
template <typename Option> BOYS_BOTH_SIDES bool ByFormula(double x) noexcept {
    if constexpr (LargeArgumentsOf<Option>() == LargeArguments::kFormula)
    {
        return !(x < device_tables::kFineEnd); // no other grid has tables and the formula
    } else
    {
        return false;
    }
}

template <typename Option>
BOYS_BOTH_SIDES GridPlace PlaceIn(const Tables<double, Option>& tables, double x) noexcept {
    if constexpr (GridOf<Option>() == Grid::kFine)
    {
        return FinePlaceAt<device_tables::For<Option>, LargeArgumentsOf<Option>()>(tables.fits, x);
    } else
    {
        return EvenPlaceAt(tables.function, tables.fits, x);
    }
}

template <int kOrder, typename Option, typename Sink>
BOYS_BOTH_SIDES void GridOrders(const Tables<double, Option>& tables,
                                int nmax,
                                double x,
                                const Sink& sink) noexcept {
    if (ByFormula<Option>(x))
    {
        TableFar<Option::kDigits>(tables.function, nmax, x, sink);
        return;
    }

    GridSums<kOrder, kGridSteps<Option>, LargeArgumentsOf<Option>()>(
        PlaceIn(tables, x), nmax, sink);
}

template <typename Option>
BOYS_BOTH_SIDES double GridSingle(const Tables<double, Option>& tables, int n, double x) noexcept {
    if (ByFormula<Option>(x))
    {
        return table::SingleFar<Option::kDigits>(tables.function, n, x);
    }

    const GridPlace at = PlaceIn(tables, x);
    return ShiftedBack<LargeArgumentsOf<Option>()>(
        GridSum<kGridSteps<Option>>(at.row + n, at.by), n, at.k);
}

// The fits. A result is kept as a value and what its last roundings left out, which matters in
// single precision only; in double precision the second part is not computed.
template <typename Real> struct Two {
    Real value;
    Real rest;
};

template <typename Real> inline constexpr bool kCarry = std::is_same_v<Real, float>;

// a b + c.
template <typename Real> BOYS_BOTH_SIDES Two<Real> SumOf(Real a, Real b, Real c) noexcept {
    if constexpr (kCarry<Real>)
    {
        const Real p = a * b;
        const Real s = p + c;
        const Real back = s - p;
        return {s, std::fma(a, b, -p) + ((p - (s - back)) + (c - back))};
    } else
    {
        return {std::fma(a, b, c), Real(0)};
    }
}

template <typename Real> BOYS_BOTH_SIDES Two<Real> ProductOf(Two<Real> a, Two<Real> b) noexcept {
    const Real p = a.value * b.value;

    if constexpr (kCarry<Real>)
    {
        return {p, std::fma(a.value, b.value, -p) + std::fma(a.value, b.rest, a.rest * b.value)};
    } else
    {
        return {p, Real(0)};
    }
}

template <typename Option, typename Table, typename At, typename Real>
BOYS_BOTH_SIDES Two<Real> Fit(const At& at, Real t) noexcept {
    using V = One<Real>;

    if constexpr (Option::kRoute == Route::kRational)
    {
        constexpr int kEnd = Table::kTop + Table::kBottom;
        const Two<Real> top = SumOf(fits::Horner<V, 1, Table::kTop>(at, t), t, at(0));
        const Two<Real> bottom = SumOf(fits::Horner<V, Table::kTop + 1, kEnd>(at, t), t, Real(1));
        const Real q = top.value / bottom.value;

        if constexpr (kCarry<Real>)
        {
            const Real left = std::fma(-q, bottom.value, top.value);
            return {q, (left + (top.rest - q * bottom.rest)) / bottom.value};
        } else
        {
            return {q, Real(0)};
        }
    } else if constexpr (Option::kScheme == Scheme::kSplitClenshaw)
    {
        if constexpr (kCarry<Real>)
        {
            // fits::SplitClenshaw with c_0 + c_1 t apart, which is most of the value and kept in
            // two parts; T_(2k + 1)(t) = t V_k(u) with V_0 = 1 and V_1 = 2 u - 1.
            const Real u = std::fma(t + t, t, Real(-1));
            const Real u2 = u + u;
            const auto odd = fits::Clenshaw<V, 3, Table::kDegree>(at, u2);
            const auto even = fits::Clenshaw<V, 2, Table::kDegree>(at, u2);
            const Real others = std::fma(
                std::fma(u2 - Real(1), odd.now, -odd.next), t, std::fma(even.now, u, -even.next));
            const Two<Real> left = SumOf(at(1), t, at(0));
            const Two<Real> all = SumOf(others, Real(1), left.value);
            return {all.value, all.rest + left.rest};
        } else
        {
            return {fits::SplitClenshaw<V, Table::kDegree>(at, t), Real(0)};
        }
    } else
    {
        return SumOf(fits::Horner<V, 1, Table::kDegree>(at, t), t, at(0));
    }
}

// exp(-x) for x in [0, 32].
BOYS_BOTH_SIDES Two<double> ExpMinus(double x) noexcept {
    return {std::exp(-x), 0.0};
}

BOYS_BOTH_SIDES Two<float> ExpMinus(float x) noexcept {
    // exp(-x) = 2^-k (1 + r + r^2 (1/2 + ...)) with r = k ln 2 - x.
    const float k = std::floor(std::fma(x, 1.44269504f, 0.5f));
    const float r = std::fma(k, -1.90465421e-09f, std::fma(k, 0.693147182f, -x));
    float p = 0.000198412701f;
    p = std::fma(p, r, 0.00138888892f);
    p = std::fma(p, r, 0.00833333377f);
    p = std::fma(p, r, 0.0416666679f);
    p = std::fma(p, r, 0.166666672f);
    p = std::fma(p, r, 0.5f);
    const float beyond = std::fma(p * r, r, r);
    const float one = 1.0f + beyond;
    const float scale = std::ldexp(1.0f, -static_cast<int>(k));
    return {one * scale, (beyond - (one - 1.0f)) * scale};
}

// ((x f) + exp(-x) / 2) / (l + 1/2). In single precision what the step leaves out goes into the
// next one, so that the error does not grow with the number of steps.
template <Division kDivision, typename Real>
BOYS_BOTH_SIDES Two<Real> StepDown(Real x, Two<Real> f, Real half, Real halfRest, int l) noexcept {
    const Two<Real> s = SumOf(x, f.value, half);
    const Real q = fits::Divide<One<Real>, kDivision>(s.value, l);

    if constexpr (kCarry<Real>)
    {
        const Real by = static_cast<Real>(l) + Real(0.5);
        const Real left = std::fma(-q, by, s.value) + std::fma(x, f.rest, s.rest + halfRest);
        return {q, left * fits::Reciprocal<Real>(l)};
    } else
    {
        return {q, Real(0)};
    }
}

template <typename T, typename Table>
BOYS_BOTH_SIDES bool Scaled(const T& tables, int interval, int n) noexcept {
    if constexpr (Table::kSomeScaled)
    {
        return n >= tables.firstScaled[interval];
    } else
    {
        return false;
    }
}

template <int kOrder, typename T, typename Sink>
BOYS_BOTH_SIDES void FitOrders(const T& tables,
                               int known,
                               typename T::Real x,
                               const Sink& sink) noexcept {
    using Real = typename T::Real;
    using Option = typename T::Option;
    using Table = fit_tables::For<Real, Option>;
    const int nmax = kOrder >= 0 ? kOrder : known;
    const auto place = fits::PlaceOf<Table, Real>(x);
    const Real* const c =
        tables.fits + static_cast<std::size_t>(place.interval) * (Table::kTerms * Table::kRow);
    const auto fit = [&](int n) {
        return Fit<Option, Table>([&](int k) { return c[k * Table::kRow + n]; }, place.t);
    };

    if constexpr (fits::kDownwards<Option, Table>)
    {
        const Two<Real> e = ExpMinus(x);
        const Real half = Real(0.5) * e.value;
        const Real halfRest = Real(0.5) * e.rest;
        // Single precision carries its roundings along and needs no second start.
        constexpr int kWay = kCarry<Real> ? kMaxOrder : fits::kLongestWay;

        BOYS_UNROLL
        for (int start = 0; start <= (kOrder >= 0 ? kOrder : kMaxOrder); start += kWay + 1)
        {
            const int top = nmax - start;

            if (top < 0)
            {
                break;
            }

            Two<Real> f = fit(top);
            f = Scaled<T, Table>(tables, place.interval, top) ? ProductOf(f, e) : f;
            sink(top, f.value + f.rest);

            if constexpr (kOrder >= 0)
            {
                BOYS_UNROLL
                for (int j = 1; j <= kWay; ++j)
                {
                    if (top - j >= 0)
                    {
                        f = StepDown<Option::kDivision>(x, f, half, halfRest, top - j);
                        sink(top - j, f.value + f.rest);
                    }
                }
            } else
            {
                for (int l = top - 1; l >= 0 && l >= top - kWay; --l)
                {
                    f = StepDown<Option::kDivision>(x, f, half, halfRest, l);
                    sink(l, f.value + f.rest);
                }
            }
        }
    } else
    {
        Two<Real> e{Real(1), Real(0)};

        if constexpr (Table::kSomeScaled)
        {
            if (Scaled<T, Table>(tables, place.interval, nmax))
            {
                e = ExpMinus(x);
            }
        }

        const auto one = [&](int n) {
            Two<Real> f = fit(n);
            f = Scaled<T, Table>(tables, place.interval, n) ? ProductOf(f, e) : f;
            sink(n, f.value + f.rest);
        };

        if constexpr (kOrder >= 0)
        {
            BOYS_UNROLL
            for (int n = 0; n <= kOrder; ++n)
            {
                one(n);
            }
        } else
        {
            for (int n = 0; n <= nmax; ++n)
            {
                one(n);
            }
        }
    }
}

template <typename T>
BOYS_BOTH_SIDES typename T::Real FitSingle(const T& tables, int n, typename T::Real x) noexcept {
    using Real = typename T::Real;
    using Option = typename T::Option;
    using Table = fit_tables::For<Real, Option>;
    const auto place = fits::PlaceOf<Table, Real>(x);
    const Real* const c =
        tables.fits + static_cast<std::size_t>(place.interval) * (Table::kTerms * Table::kRow) + n;
    Two<Real> f = Fit<Option, Table>([&](int k) { return c[k * Table::kRow]; }, place.t);

    if (Scaled<T, Table>(tables, place.interval, n))
    {
        f = ProductOf(f, ExpMinus(x));
    }

    return f.value + f.rest;
}

template <typename Option> consteval bool IsFitted() {
    if constexpr (OptionLike<Option>)
    {
        return Option::kRoute != Route::kFunctionTable;
    } else
    {
        return false; // a user-defined method
    }
}

// The digits the function table gives with an option or for a user-defined method.
template <typename Option> consteval Digits DigitsOf() {
    if constexpr (OptionLike<Option>)
    {
        return Option::kDigits;
    } else
    {
        return Digits::kGuaranteed;
    }
}

// Hands F_0(x) to F_nmax(x) to sink(n, value), in no particular order.
template <int kOrder, typename T, typename Sink>
BOYS_BOTH_SIDES void Orders(const T& tables,
                            int nmax,
                            typename T::Real x,
                            const Sink& sink) noexcept {
    if constexpr (IsFitted<typename T::Option>())
    {
        if (x < static_cast<typename T::Real>(fits::kFitEnd))
        {
            FitOrders<kOrder>(tables, nmax, x, sink);
            return;
        }
    } else if constexpr (device_tables::Needed<typename T::Real, typename T::Option>())
    {
        if constexpr (kOrder <= kGridOrder<typename T::Option>)
        {
            if (kOrder >= 0 || nmax <= kGridOrder<typename T::Option>)
            {
                GridOrders<kOrder>(tables, nmax, x, sink);
                return;
            }
        }
    }

    TableOrders<kOrder, DigitsOf<typename T::Option>()>(tables.function, nmax, x, sink);
}

#undef BOYS_UNROLL

} // namespace detail

/// \endcond

/// F_n(x) at an order known only at run time.
BOYS_CALLS_A_USER
template <typename Real, typename Option>
BOYS_BOTH_SIDES Real Single(const Tables<Real, Option>& tables,
                            int n,
                            std::type_identity_t<Real> x) noexcept {
    if constexpr (OwnDeviceMethod<Option, Real>)
    {
        if (ComputesItself<Option>(x))
        {
            if constexpr (requires { Option::DeviceSingle(tables.fits, n, x); })
            {
                return Option::DeviceSingle(tables.fits, n, x);
            } else
            {
                Real all[kMaxOrder + 1];
                Option::DeviceAllOrders(tables.fits, n, x, all, std::size_t{1});
                return all[n];
            }
        }
    } else if constexpr (detail::IsFitted<Option>())
    {
        if (x < static_cast<Real>(fits::kFitEnd))
        {
            return detail::FitSingle(tables, n, x);
        }
    } else if constexpr (device_tables::Needed<Real, Option>())
    {
        if (n <= detail::kGridOrder<Option>)
        {
            return detail::GridSingle(tables, n, x);
        }
    }

    return detail::TableSingle<detail::DigitsOf<Option>()>(tables.function, n, x);
}

/// F_n(x) at an order known when compiling.
BOYS_CALLS_A_USER
template <int kOrder, typename Real, typename Option>
BOYS_BOTH_SIDES Real Single(const Tables<Real, Option>& tables,
                            std::type_identity_t<Real> x) noexcept {
    static_assert(kOrder >= 0 && kOrder <= kMaxOrder, "the order is from 0 to kMaxOrder");
    return Single(tables, kOrder, x);
}

/// All orders at one argument, `out[n * stride] = F_n(x)` for n from 0 to an order known when
/// compiling. The loops over the orders are written out in full.
///
/// \tparam kOrder the highest order, from 0 to \c kMaxOrder
/// \param tables the option's tables on the device
/// \param x      the argument
/// \param out    receives `kOrder + 1` values
/// \param stride the distance between two orders in \p out
BOYS_CALLS_A_USER
template <int kOrder, typename Real, typename Option>
BOYS_BOTH_SIDES void AllOrders(const Tables<Real, Option>& tables,
                               std::type_identity_t<Real> x,
                               Real* out,
                               std::size_t stride = 1) noexcept {
    static_assert(kOrder >= 0 && kOrder <= kMaxOrder, "the order is from 0 to kMaxOrder");

    if constexpr (OwnDeviceMethod<Option, Real>)
    {
        if (ComputesItself<Option>(x))
        {
            Option::DeviceAllOrders(tables.fits, kOrder, x, out, stride);
            return;
        }
    }

    detail::Orders<kOrder>(
        tables, kOrder, x, [&](int n, Real v) { out[static_cast<std::size_t>(n) * stride] = v; });
}

/// The same at an order known only at run time.
BOYS_CALLS_A_USER
template <typename Real, typename Option>
BOYS_BOTH_SIDES void AllOrders(const Tables<Real, Option>& tables,
                               int nmax,
                               std::type_identity_t<Real> x,
                               Real* out,
                               std::size_t stride = 1) noexcept {
    if constexpr (OwnDeviceMethod<Option, Real>)
    {
        if (ComputesItself<Option>(x))
        {
            Option::DeviceAllOrders(tables.fits, nmax, x, out, stride);
            return;
        }
    }

    detail::Orders<-1>(
        tables, nmax, x, [&](int n, Real v) { out[static_cast<std::size_t>(n) * stride] = v; });
}

} // namespace boys::device
