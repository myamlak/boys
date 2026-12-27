#pragma once

/// \file
/// The arithmetic of the fitted options, \c Route::kChebyshev and \c Route::kRational.
///
/// Below \c kFitEnd the argument lies in an interval of the option's partition, and each order has
/// a fit there (tools/fits.py). The fits of low orders give F_n(x), and those of high orders give
/// exp(x) F_n(x), which changes far less along an interval; so every fit is accurate relative to
/// its own value. With \c Pack::kOrders every order comes from its own fit. With \c
/// Pack::kArguments only the highest one does, and the others follow from F_(n-1) = (2 x F_n +
/// exp(-x)) / (2 n - 1), whose terms are positive, so that a relative error never grows. The
/// uniform partition always reads one fit for each order. From \c kFitEnd on, the closed form and
/// the table of function_table.hpp take over.
///
/// A program includes the coefficients of the options it names: boys/fit_tables/, or all of them
/// with boys/all_options.hpp.

#include "boys/function_table.hpp"
#include "boys/options.hpp"
#include "boys/platform.hpp"
#include "boys/vector.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

/// \cond
namespace boys {

namespace fit_tables {

// The coefficients of an option, which the headers in boys/fit_tables/ define.
template <typename Real, Route kRoute, Partition kPartition, Scheme kScheme> struct Of;

template <typename Real, typename Option>
using For =
    typename Of<Real,
                Option::kRoute,
                Option::kPartition,
                Option::kRoute == Route::kRational ? Scheme::kHorner : Option::kScheme>::Type;

template <typename Real, typename Option>
concept Included = requires { typename For<Real, Option>; };

} // namespace fit_tables

inline namespace BOYS_ISA {
namespace fits {

inline constexpr double kFitEnd = 32.0;

// The same few operations on one value and on a vector register.
template <typename T> struct One {
    using Value = T;
    using Real = T;
    static constexpr int kWidth = 1;

    static BOYS_BOTH_SIDES Value Set(T v) noexcept {
        return v;
    }

    static BOYS_BOTH_SIDES Value MulAdd(Value a, Value b, Value c) noexcept {
#if BOYS_FUSED
        return std::fma(a, b, c);
#else
        return a * b + c;
#endif
    }

    static BOYS_BOTH_SIDES Value Add(Value a, Value b) noexcept {
        return a + b;
    }

    static BOYS_BOTH_SIDES Value Sub(Value a, Value b) noexcept {
        return a - b;
    }

    static BOYS_BOTH_SIDES Value Mul(Value a, Value b) noexcept {
        return a * b;
    }

    static BOYS_BOTH_SIDES Value Div(Value a, Value b) noexcept {
        return a / b;
    }
};

// c_first + t (c_(first + 1) + t (... + t c_last)) with c_k = at(k).
template <typename V, int kFirst, int kLast, typename At>
BOYS_BOTH_SIDES typename V::Value Horner(const At& at, typename V::Value t) noexcept {
    if constexpr (kFirst == kLast)
    {
        return at(kFirst);
    } else
    {
        return V::MulAdd(Horner<V, kFirst + 1, kLast>(at, t), t, at(kFirst));
    }
}

// The pair b_k, b_(k + 1) of Clenshaw's rule b_k = c_k + u2 b_(k + 1) - b_(k + 2) over every second
// coefficient, kFrom, kFrom + 2, ..., up to kDegree.
template <typename V> struct Pair {
    typename V::Value now, next;
};

template <typename V, int kFrom, int kDegree, typename At>
BOYS_BOTH_SIDES Pair<V> Clenshaw(const At& at, typename V::Value u2) noexcept {
    if constexpr (kFrom + 2 > kDegree)
    {
        return {at(kFrom), V::Set(0)};
    } else
    {
        const Pair<V> above = Clenshaw<V, kFrom + 2, kDegree>(at, u2);
        return {V::MulAdd(above.now, u2, V::Sub(at(kFrom), above.next)), above.now};
    }
}

// The even and the odd Chebyshev polynomials apart, both in u = 2 t^2 - 1: T_2k(t) = T_k(u), and
// T_(2k + 1)(t) = t V_k(u) with V_0 = 1 and V_1 = 2 u - 1.
template <typename V, int kDegree, typename At>
BOYS_BOTH_SIDES typename V::Value SplitClenshaw(const At& at, typename V::Value t) noexcept {
    const typename V::Value u = V::MulAdd(V::Add(t, t), t, V::Set(-1));
    const typename V::Value u2 = V::Add(u, u);
    const Pair<V> odd = Clenshaw<V, 1, kDegree>(at, u2);
    const Pair<V> even = Clenshaw<V, 2, kDegree>(at, u2);
    const typename V::Value rest = V::MulAdd(V::Sub(odd.now, odd.next), t, at(0));
    return V::Add(rest, V::MulAdd(even.now, u, V::Sub(V::Set(0), even.next)));
}

// One fit; at(k) is its coefficient k.
template <typename V, typename Option, typename Table, typename At>
BOYS_BOTH_SIDES typename V::Value Fit(const At& at, typename V::Value t) noexcept {
    if constexpr (Option::kRoute == Route::kRational)
    {
        constexpr int kEnd = Table::kTop + Table::kBottom;
        const typename V::Value top = Horner<V, 0, Table::kTop>(at, t);
        const typename V::Value bottom =
            V::MulAdd(Horner<V, Table::kTop + 1, kEnd>(at, t), t, V::Set(1));
        return V::Div(top, bottom);
    } else if constexpr (Option::kScheme == Scheme::kSplitClenshaw)
    {
        return SplitClenshaw<V, Table::kDegree>(at, t);
    } else
    {
        return Horner<V, 0, Table::kDegree>(at, t);
    }
}

// The interval of an argument and t, from -1 to 1 along it.
template <typename Real> struct Place {
    int interval;
    Real t;
};

template <typename Table, typename Real> BOYS_BOTH_SIDES Place<Real> PlaceOf(Real x) noexcept {
    const Real y = x * static_cast<Real>(Table::kPerUnit);
    const int i = static_cast<int>(y);
    const Real within = y - static_cast<Real>(i);
    return {i, (within + within) - Real(1)};
}

// exp(-x) = 2^-k exp(-r) with r = x - k ln 2, for x in [0, 700]. ln 2 is taken in two parts, of
// which the first times k is exact. The largest relative error is 5.5e-16.
inline constexpr double kLog2e = 1.4426950408889634;
inline constexpr double kLn2Head = 0.6931471787393093;
inline constexpr double kLn2Tail = 1.8206359985041462e-09;
inline constexpr double kRoundMagic = 6755399441055744.0; // 1.5 * 2^52

// 2^-k for the k of an argument up to 32.
inline constexpr double kPowersOfTwo[48] = {
    0x1p-0,  0x1p-1,  0x1p-2,  0x1p-3,  0x1p-4,  0x1p-5,  0x1p-6,  0x1p-7,  0x1p-8,  0x1p-9,
    0x1p-10, 0x1p-11, 0x1p-12, 0x1p-13, 0x1p-14, 0x1p-15, 0x1p-16, 0x1p-17, 0x1p-18, 0x1p-19,
    0x1p-20, 0x1p-21, 0x1p-22, 0x1p-23, 0x1p-24, 0x1p-25, 0x1p-26, 0x1p-27, 0x1p-28, 0x1p-29,
    0x1p-30, 0x1p-31, 0x1p-32, 0x1p-33, 0x1p-34, 0x1p-35, 0x1p-36, 0x1p-37, 0x1p-38, 0x1p-39,
    0x1p-40, 0x1p-41, 0x1p-42, 0x1p-43, 0x1p-44, 0x1p-45, 0x1p-46, 0x1p-47};

BOYS_BOTH_SIDES constexpr double ExpTerm(int k) noexcept {
    constexpr double kTerms[11] = {1.0,
                                   -1.0000000000000122,
                                   0.500000000000001,
                                   -0.16666666666493138,
                                   0.041666666666522106,
                                   -0.008333333404031027,
                                   0.0013888888947785523,
                                   -0.00019841149885492404,
                                   2.4801487366025675e-05,
                                   -2.764772381929414e-06,
                                   2.7632640675430235e-07};
    return kTerms[k];
}

template <Exponential kExponential> BOYS_BOTH_SIDES double ExpMinus(double x) noexcept {
#if defined(__CUDA_ARCH__)
    return std::exp(-x);
#else
    if constexpr (kExponential == Exponential::kLibrary)
    {
        return std::exp(-x);
    } else
    {
        // k is read from the low bits of the sum, which works even where a compiler may reorder
        // additions.
        const double shifted = x * kLog2e + kRoundMagic;
        const auto k =
            static_cast<int>(static_cast<std::uint32_t>(std::bit_cast<std::uint64_t>(shifted)));
        const double r =
            One<double>::MulAdd(-static_cast<double>(k),
                                kLn2Tail,
                                One<double>::MulAdd(-static_cast<double>(k), kLn2Head, x));
        const double p = Horner<One<double>, 0, 10>([](int j) { return ExpTerm(j); }, r);
        return p * std::bit_cast<double>(static_cast<std::uint64_t>(1023 - k) << 52);
    }
#endif
}

// The same at V::kWidth arguments.
template <typename V, Exponential kExponential>
BOYS_FORCE_INLINE typename V::Value ExpMinusAll(typename V::Value x) noexcept {
    if constexpr (kExponential == Exponential::kFast)
    {
        const typename V::Index k = V::Truncate(V::MulAdd(x, V::Set(kLog2e), V::Set(0.5)));
        const typename V::Value minus = V::Sub(V::Set(0.0), V::ToReal(k));
        const typename V::Value r =
            V::MulAdd(minus, V::Set(kLn2Tail), V::MulAdd(minus, V::Set(kLn2Head), x));
        const typename V::Value p = Horner<V, 0, 10>([](int j) { return V::Set(ExpTerm(j)); }, r);
        return V::Mul(p, V::Gather(kPowersOfTwo, V::TakeApart(k)));
    } else
    {
        double v[V::kWidth];
        V::Store(v, x);

        for (double& each : v)
        {
            each = std::exp(-each);
        }

        return V::Load(v);
    }
}

// 1 / (l + 1/2), rounded.
#define BOYS_RECIPROCALS                                                                           \
    Real(2.0 / 1.0), Real(2.0 / 3.0), Real(2.0 / 5.0), Real(2.0 / 7.0), Real(2.0 / 9.0),           \
        Real(2.0 / 11.0), Real(2.0 / 13.0), Real(2.0 / 15.0), Real(2.0 / 17.0), Real(2.0 / 19.0),  \
        Real(2.0 / 21.0), Real(2.0 / 23.0), Real(2.0 / 25.0), Real(2.0 / 27.0), Real(2.0 / 29.0),  \
        Real(2.0 / 31.0), Real(2.0 / 33.0), Real(2.0 / 35.0), Real(2.0 / 37.0), Real(2.0 / 39.0),  \
        Real(2.0 / 41.0), Real(2.0 / 43.0), Real(2.0 / 45.0), Real(2.0 / 47.0), Real(2.0 / 49.0),  \
        Real(2.0 / 51.0), Real(2.0 / 53.0), Real(2.0 / 55.0), Real(2.0 / 57.0), Real(2.0 / 59.0),  \
        Real(2.0 / 61.0), Real(2.0 / 63.0)

template <typename Real> inline constexpr Real kReciprocals[kMaxOrder] = {BOYS_RECIPROCALS};

template <typename Real> BOYS_BOTH_SIDES constexpr Real Reciprocal(int l) noexcept {
#if defined(__CUDA_ARCH__)
    // Device code cannot read a host array at a place known only at run time.
    constexpr Real kValues[kMaxOrder] = {BOYS_RECIPROCALS};
    return kValues[l];
#else
    return kReciprocals<Real>[l];
#endif
}

#undef BOYS_RECIPROCALS

// a / (l + 1/2).
template <typename V, Division kDivision>
BOYS_BOTH_SIDES typename V::Value Divide(typename V::Value a, int l) noexcept {
    using Scalar = typename V::Real; // a global Real is common in programs
    const Scalar half = static_cast<Scalar>(l) + Scalar(0.5);

    if constexpr (kDivision == Division::kExact)
    {
        return V::Div(a, V::Set(half));
    } else
    {
        const typename V::Value inverse = V::Set(Reciprocal<Scalar>(l));
        const typename V::Value q = V::Mul(a, inverse);

        if constexpr (kDivision == Division::kReciprocal)
        {
            return q;
        } else
        {
#if BOYS_FUSED
            const typename V::Value rest = V::MulAdd(V::Sub(V::Set(0), q), V::Set(half), a);
#else
            // q in two parts, so that both products with half are exact.
            constexpr Scalar split =
                std::is_same_v<Scalar, float> ? Scalar(4097.0) : Scalar(134217729.0);
            const typename V::Value s = V::Mul(V::Set(split), q);
            const typename V::Value high = V::Sub(s, V::Sub(s, q));
            const typename V::Value low = V::Sub(q, high);
            const typename V::Value rest =
                V::Sub(V::Sub(a, V::Mul(high, V::Set(half))), V::Mul(low, V::Set(half)));
#endif
            return V::MulAdd(rest, inverse, q);
        }
    }
}

// F_n(x) from its own fit, below kFitEnd. The float version computes in double from the float
// coefficients.
template <typename Option, typename Table>
BOYS_FORCE_INLINE double SingleNear(const typename Table::Real* values, int n, double x) noexcept {
    using V = One<double>;
    const Place<double> at = PlaceOf<Table, double>(x);
    const typename Table::Real* const c =
        values + static_cast<std::size_t>(at.interval) * (Table::kTerms * Table::kRow) + n;
    const double f = Fit<V, Option, Table>(
        [&](int k) BOYS_INLINE_LAMBDA { return static_cast<double>(c[k * Table::kRow]); }, at.t);

    if constexpr (Table::kSomeScaled)
    {
        if (n >= Table::kFirstScaled[at.interval])
        {
            return f * ExpMinus<Option::kExponential>(x);
        }
    }

    return f;
}

template <typename Option, typename Table>
inline constexpr bool kDownwards = Option::kPack == Pack::kArguments && Table::kSomeScaled;

// After this many steps downwards the next order comes from its fit again, which keeps the sum of
// the steps' roundings below the library's bound on every processor.
inline constexpr int kLongestWay = 16;

// Calls start(top) for an order that comes from its fit and step(l) for one that comes from l + 1,
// from nmax down to 0.
template <typename Start, typename Step>
BOYS_FORCE_INLINE void GoDown(int nmax, const Start& start, const Step& step) noexcept {
    for (int top = nmax; top >= 0; top -= kLongestWay + 1)
    {
        start(top);

        for (int l = top - 1; l >= 0 && l >= top - kLongestWay; --l)
        {
            step(l);
        }
    }
}

// The highest order from its fit, and the others from it.
template <typename Option, typename Table, typename Out>
BOYS_FORCE_INLINE void Downwards(int nmax, double x, Out* out) noexcept {
    using V = One<double>;
    const Place<double> at = PlaceOf<Table, double>(x);
    const auto* const c =
        Table::kValues + static_cast<std::size_t>(at.interval) * (Table::kTerms * Table::kRow);
    const double e = ExpMinus<Option::kExponential>(x);
    const double half = 0.5 * e;
    double f = 0.0;
    GoDown(
        nmax,
        [&](int n) BOYS_INLINE_LAMBDA {
            f = Fit<V, Option, Table>(
                [&](int k)
                    BOYS_INLINE_LAMBDA { return static_cast<double>(c[k * Table::kRow + n]); },
                at.t);
            f = n >= Table::kFirstScaled[at.interval] ? f * e : f;
            out[n] = static_cast<Out>(f);
        },
        [&](int l) BOYS_INLINE_LAMBDA {
            f = Divide<V, Option::kDivision>(V::MulAdd(x, f, half), l);
            out[l] = static_cast<Out>(f);
        });
}

// Every order from its own fit, several orders at a time.
template <typename Option, typename Table, typename Out>
BOYS_FORCE_INLINE void EachOrder(int nmax, double x, Out* out) noexcept {
    using V = vec::Wide;
    const Place<double> at = PlaceOf<Table, double>(x);
    const auto* const c =
        Table::kValues + static_cast<std::size_t>(at.interval) * (Table::kTerms * Table::kRow);
    const typename V::Value t = V::Set(at.t);
    const auto fit = [&](int n) BOYS_INLINE_LAMBDA {
        return Fit<V, Option, Table>(
            [&](int k) BOYS_INLINE_LAMBDA { return V::Load(c + k * Table::kRow + n); }, t);
    };

    if constexpr (Table::kSomeScaled)
    {
        const int first = Table::kFirstScaled[at.interval];

        if (nmax >= first)
        {
            const double e = ExpMinus<Option::kExponential>(x);
            vec::StoreOrders<V>(nmax, out, [&](int n) BOYS_INLINE_LAMBDA {
                return V::Mul(fit(n), V::ChooseFrom(n, first, 1.0, e));
            });
            return;
        }
    }

    vec::StoreOrders<V>(nmax, out, fit);
}

// The places in their intervals of V::kWidth arguments. The intervals go to interval.
template <typename Table, typename V>
BOYS_FORCE_INLINE typename V::Value PlacesOf(typename V::Value x,
                                             typename V::Index& interval) noexcept {
    const typename V::Value y = V::Mul(x, V::Set(Table::kPerUnit));
    interval = V::Truncate(y);
    const typename V::Value within = V::Sub(y, V::ToReal(interval));
    return V::Sub(V::Add(within, within), V::Set(1.0));
}

// Where the coefficients of V::kWidth intervals start.
template <typename Table, typename V>
BOYS_FORCE_INLINE typename V::Apart RowsOf(typename V::Index interval) noexcept {
    return V::TakeApart(V::Times(interval, Table::kTerms * Table::kRow));
}

// The fits of order n at V::kWidth arguments.
template <typename Option, typename Table, typename V>
BOYS_FORCE_INLINE typename V::Value FitsAt(int n,
                                           const typename V::Apart& row,
                                           typename V::Value t) noexcept {
    return Fit<V, Option, Table>(
        [&](int k)
            BOYS_INLINE_LAMBDA { return V::Gather(Table::kValues + n + k * Table::kRow, row); },
        t);
}

template <typename Option, typename Table, typename V>
BOYS_FORCE_INLINE typename V::Value SinglesNear(int n, typename V::Value x) noexcept {
    typename V::Index interval;
    const typename V::Value t = PlacesOf<Table, V>(x, interval);
    const typename V::Value f = FitsAt<Option, Table, V>(n, RowsOf<Table, V>(interval), t);

    if constexpr (Table::kSomeScaled)
    {
        return V::Mul(f,
                      V::Choose(n,
                                Table::kFirstScaled,
                                V::TakeApart(interval),
                                V::Set(1.0),
                                ExpMinusAll<V, Option::kExponential>(x)));
    } else
    {
        return f;
    }
}

// All orders at V::kWidth arguments, each order handed to store(n, values).
template <typename Option, typename Table, typename V, typename Store>
BOYS_FORCE_INLINE void Arguments(int nmax, typename V::Value x, const Store& store) noexcept {
    typename V::Index interval;
    const typename V::Value t = PlacesOf<Table, V>(x, interval);
    const typename V::Apart row = RowsOf<Table, V>(interval);

    if constexpr (kDownwards<Option, Table>)
    {
        const typename V::Apart places = V::TakeApart(interval);
        const typename V::Value e = ExpMinusAll<V, Option::kExponential>(x);
        const typename V::Value half = V::Mul(e, V::Set(0.5));
        typename V::Value f = e;
        GoDown(
            nmax,
            [&](int n) BOYS_INLINE_LAMBDA {
                f = V::Mul(FitsAt<Option, Table, V>(n, row, t),
                           V::Choose(n, Table::kFirstScaled, places, V::Set(1.0), e));
                store(n, f);
            },
            [&](int l) BOYS_INLINE_LAMBDA {
                f = Divide<V, Option::kDivision>(V::MulAdd(x, f, half), l);
                store(l, f);
            });
    } else
    {
        // The coefficients of neighbouring orders stand together, so they are read V::kWidth at a
        // time. The last group reaches back where the row ends.
        typename V::Value c[Table::kTerms][V::kWidth];

        for (int first = 0; first <= nmax; first += V::kWidth)
        {
            const int from = first + V::kWidth <= Table::kRow ? first : Table::kRow - V::kWidth;

            for (int k = 0; k < Table::kTerms; ++k)
            {
                V::LoadColumns(Table::kValues + k * Table::kRow + from, row, c[k]);
            }

            for (int n = first; n <= nmax && n < first + V::kWidth; ++n)
            {
                store(n,
                      Fit<V, Option, Table>(
                          [&](int k) BOYS_INLINE_LAMBDA { return c[k][n - from]; }, t));
            }
        }
    }
}

template <typename Option, typename Table, typename Out>
BOYS_FORCE_INLINE void AllOrdersNear(int nmax, double x, Out* out) noexcept {
    if constexpr (kDownwards<Option, Table>)
    {
        Downwards<Option, Table>(nmax, x, out);
    } else
    {
        EachOrder<Option, Table>(nmax, x, out);
    }
}

} // namespace fits
} // namespace BOYS_ISA
} // namespace boys

/// \endcond
