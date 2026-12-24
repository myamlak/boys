#pragma once

/// \file
/// The arithmetic of \c Route::kFunctionTable: F_0(x)..F_nmax(x) in double precision, every
/// order within \c kFunctionTableBound of its own value.
///
/// Below \c kSeriesEnd the argument lies in an interval of width 1/16 with centre c, and each order
/// is a sum of its first seven Taylor terms there, F_n(c) and six corrections. Because F_n' =
/// -F_(n+1), the derivatives of every order are the values of the orders above it, so one table row
/// of F_0(c)..F_39(c) serves all of them. The constants of the sum are not exactly those of the
/// Taylor series: they also carry almost all of the next two terms, and one set of constants serves
/// every order and every interval. From \c kSeriesEnd on, F_n(x) is Gamma(n + 1/2) / (2 x^(n +
/// 1/2)) to within 2^-55. There the kernel starts from 1/sqrt(x) in single precision, whose square
/// is exact in double precision, and carries what that value and every later product leave out into
/// the last addition.
///
/// No order is computed from another one, so no error grows with the order, and neither part calls
/// an exponential. tools/function_table.py writes the table and proves the bound.

#include "boys/function_table_data.hpp"
#include "boys/platform.hpp"
#include "boys/vector.hpp"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>

/// \cond
namespace boys {
inline namespace BOYS_ISA {
namespace table {

// a b + c, with one rounding where the processor can.
BOYS_BOTH_SIDES double MulAdd(double a, double b, double c) noexcept {
#if BOYS_FUSED
    return std::fma(a, b, c);
#else
    return a * b + c;
#endif
}

// a b - p for p within a few roundings of a b: what p leaves out.
BOYS_BOTH_SIDES double ProductRest(double a, double b, double p) noexcept {
#if BOYS_FUSED
    return std::fma(a, b, -p);
#else
    constexpr double kSplit = 134217729.0; // 2^27 + 1 (Veltkamp, Dekker)
    const double as = kSplit * a;
    const double bs = kSplit * b;
    const double ah = as - (as - a);
    const double bh = bs - (bs - b);
    const double al = a - ah;
    const double bl = b - bh;
    return ((ah * bh - p) + ah * bl + al * bh) + al * bl;
#endif
}

// One argument's table row and its offset from the interval's centre c, t = 16 (c - x): at most
// 1/2 in size, exact from 1/16 on, and rounded once below.
struct Cell {
    const double* row;
    double t;
};

BOYS_BOTH_SIDES Cell CellAt(const double* table, double x) noexcept {
    const double y = x * 16.0;
    const int i = static_cast<int>(y);
    return {table + static_cast<std::size_t>(i) * kSeriesRow, (i + 0.5) - y};
}

// The sum is F_n + s_1 (F_(n+1) + s_2 (F_(n+2) + ... + s_6 F_(n+6))) with s_k = t Step(k), where
// Step(k) is 1 / (16 k) but for a small correction.
BOYS_BOTH_SIDES constexpr double Step(int k) noexcept {
    return kSeriesStep[k - 1];
}

// One order's series; f points at F_n(c).
BOYS_BOTH_SIDES double Sum(const double* f, double t) noexcept {
    double a = MulAdd(t * Step(6), f[6], f[5]);
    a = MulAdd(a, t * Step(5), f[4]);
    a = MulAdd(a, t * Step(4), f[3]);
    a = MulAdd(a, t * Step(3), f[2]);
    a = MulAdd(a, t * Step(2), f[1]);
    return MulAdd(a, t * Step(1), f[0]);
}

// The large-argument factors. y is 1/sqrt(x) in single precision and z = y^2 exactly, so that
// 1/x^(j + 1/2) = y z^j (1 - e)^-(j + 1/2) with e = 1 - x z, at most 3e-7 in size.
struct Powers {
    double y;
    double z, z2, z3; // z^2 and z^3 are rounded
    double rest2, rest3; // what z2 and z3 leave out of z^2 and z^3
    double e;
};

// No product is added outside MulAdd, so that a compiler which fuses on its own finds nothing to
// fuse and every build returns the same bits.
BOYS_BOTH_SIDES Powers PowersAt(double x) noexcept {
    const double y = static_cast<double>(1.0f / std::sqrt(static_cast<float>(x)));
    const double z = y * y;
    const double one = x * z;
    const double e = (1.0 - one) - ProductRest(x, z, one);
    const double z2 = z * z;
    const double z3 = z2 * z;
    const double rest2 = ProductRest(z, z, z2);
    const double rest3 = MulAdd(rest2, z, ProductRest(z2, z, z3));
    return {y, z, z2, z3, rest2, rest3, e};
}

// What advances a factor by four orders: 1/x^4 is p, rounded, and what p leaves out.
struct Fourth {
    double p;
    double left;
};

BOYS_BOTH_SIDES Fourth FourthAt(const Powers& w) noexcept {
    const double p = w.z2 * w.z2;
    const double rest = MulAdd(2.0 * w.rest2, w.z2, ProductRest(w.z2, w.z2, p));
    return {p, MulAdd(p, w.e * MulAdd(w.e, 10.0, 4.0), rest)};
}

// (1 - e)^-(j + 1/2) - 1 to second order in e, for j = 0..3.
inline constexpr double kSeriesFirst[4] = {0.5, 1.5, 2.5, 3.5};
inline constexpr double kSeriesSecond[4] = {0.375, 1.875, 4.375, 7.875};

BOYS_BOTH_SIDES double Beyond(double e, double first, double second) noexcept {
    return e * MulAdd(e, second, first);
}

// 1/x^(n + 1/2) is a, rounded, and what a leaves out.
struct Factor {
    double a;
    double left;
};

// The factor for order j, below 4; p is z^j, and rest what p leaves out of it.
BOYS_BOTH_SIDES Factor FactorAt(double y, double p, double rest, double beyond) noexcept {
    const double a = y * p;
    return {a, MulAdd(y, MulAdd(p, beyond, rest), ProductRest(y, p, a))};
}

// The factor four orders up.
BOYS_BOTH_SIDES Factor Advance(const Factor& f, const Fourth& by) noexcept {
    const double a = f.a * by.p;
    return {a, MulAdd(f.left, by.p + by.left, MulAdd(f.a, by.left, ProductRest(f.a, by.p, a)))};
}

// F_n(x) from the factor and Gamma(n + 1/2) / 2.
BOYS_BOTH_SIDES double Product(const double* table, const Factor& f, int n) noexcept {
    const double gamma = table[kSeriesGamma + n];
    const double rest = gamma * MulAdd(f.a, table[kSeriesGammaRest + n], f.left);
#if BOYS_FUSED
    return std::fma(f.a, gamma, rest);
#else
    const double value = f.a * gamma;
    return value + (ProductRest(f.a, gamma, value) + rest);
#endif
}

BOYS_BOTH_SIDES double ProductAt(const double* table, int n, double x) noexcept {
    const Powers w = PowersAt(x);

    if (n == 0)
    {
        return Product(table, {w.y, w.y * Beyond(w.e, 0.5, 0.375)}, 0);
    }

    const int j = n % 4;
    const double first = j + 0.5;
    const double beyond = Beyond(w.e, first, 0.5 * first * (first + 1.0));
    Factor f = j == 0   ? FactorAt(w.y, 1.0, 0.0, beyond)
               : j == 1 ? FactorAt(w.y, w.z, 0.0, beyond)
               : j == 2 ? FactorAt(w.y, w.z2, w.rest2, beyond)
                        : FactorAt(w.y, w.z3, w.rest3, beyond);

    if (n >= 4)
    {
        const Fourth by = FourthAt(w);

        for (int k = 4; k <= n; k += 4)
        {
            f = Advance(f, by);
        }
    }

    return Product(table, f, n);
}

// Above this the powers of 1/x would leave the normal range while F_32 is still inside it, so the
// argument is scaled down by a power of four and the values by the matching powers of two.
inline constexpr double kSeriesScaled = 2147483648.0; // 2^31

/// The largest finite double; only infinity is above it.
inline constexpr double kSeriesLargest = 0x1.fffffffffffffp1023;

BOYS_BOTH_SIDES int ScaleOf(double x) noexcept {
    return (std::ilogb(x) - 20) / 2;
}

BOYS_BOTH_SIDES double Scaled(double value, int n, int scale) noexcept {
    return std::ldexp(value, -scale * (2 * n + 1));
}

BOYS_BOTH_SIDES double SingleFar(const double* table, int n, double x) noexcept {
    if (x >= kSeriesScaled)
    {
        if (x > kSeriesLargest)
        {
            return 0.0;
        }

        const int scale = ScaleOf(x);
        return Scaled(ProductAt(table, n, std::ldexp(x, -2 * scale)), n, scale);
    }

    return ProductAt(table, n, x);
}

BOYS_BOTH_SIDES double Single(const double* table, int n, double x) noexcept {
    assert(n >= 0 && n < static_cast<int>(kSeriesOrders));
    assert(x >= 0.0);

    if (x < kSeriesEnd)
    {
        const Cell cell = CellAt(table, x);
        return Sum(cell.row + n, cell.t);
    }

    return SingleFar(table, n, x);
}

// The sum at V::kWidth neighbouring orders.
template <typename V> struct Steps {
    typename V::Value by[kSeriesSteps];
};

template <typename V, int... kIndex>
BOYS_FORCE_INLINE Steps<V> StepsAt(typename V::Value t,
                                   std::integer_sequence<int, kIndex...>) noexcept {
    return {{V::Mul(t, V::Set(Step(kIndex + 1)))...}};
}

template <typename V, int kTerm, typename At>
BOYS_FORCE_INLINE typename V::Value Sums(const At& at, const Steps<V>& s) noexcept {
    if constexpr (kTerm == kSeriesSteps)
    {
        return at(kTerm);
    } else
    {
        return V::MulAdd(Sums<V, kTerm + 1>(at, s), s.by[kTerm], at(kTerm));
    }
}

BOYS_FORCE_INLINE void AllOrdersNear(int nmax, double x, double* out) noexcept {
    using V = vec::Wide;
    const Cell cell = CellAt(kSeriesTable, x);

    if (nmax == 0)
    {
        out[0] = Sum(cell.row, cell.t);
        return;
    }

    const Steps<V> s = StepsAt<V>(V::Set(cell.t), std::make_integer_sequence<int, kSeriesSteps>{});
    vec::StoreOrders<V>(nmax, out, [&](int n) {
        return Sums<V, 0>([&](int k) { return V::Load(cell.row + n + k); }, s);
    });
}

// One order at V::kWidth arguments below kSeriesEnd.
template <typename V>
BOYS_FORCE_INLINE typename V::Value SingleNear(int n, typename V::Value x) noexcept {
    const typename V::Value y = V::Mul(x, V::Set(16.0));
    const typename V::Index i = V::Truncate(y);
    const typename V::Value t = V::Sub(V::Add(V::ToReal(i), V::Set(0.5)), y);
    const typename V::Index row = V::Times(i, static_cast<int>(kSeriesRow));
    return Sums<V, 0>([&](int k) { return V::Gather(kSeriesTable + n + k, row); },
                      StepsAt<V>(t, std::make_integer_sequence<int, kSeriesSteps>{}));
}

// F_0 to F_nmax at V::kWidth arguments below kSeriesEnd; sink(n, values) gets them one order after
// the other.
template <typename V, typename Sink>
BOYS_FORCE_INLINE void ArgumentsNear(int nmax, typename V::Value x, const Sink& sink) noexcept {
    const typename V::Value y = V::Mul(x, V::Set(16.0));
    const typename V::Index i = V::Truncate(y);
    const typename V::Value t = V::Sub(V::Add(V::ToReal(i), V::Set(0.5)), y);
    const typename V::Index row = V::Times(i, static_cast<int>(kSeriesRow));
    static_assert(kSeriesRow % V::kWidth == 0, "whole registers stay inside a row");
    typename V::Value f[kSeriesRow];

    for (int k = 0; k <= nmax + kSeriesSteps; k += V::kWidth)
    {
        V::LoadColumns(kSeriesTable + k, row, f + k);
    }

    const Steps<V> s = StepsAt<V>(t, std::make_integer_sequence<int, kSeriesSteps>{});

    for (int n = 0; n <= nmax; ++n)
    {
        sink(n, Sums<V, 0>([&](int k) { return f[n + k]; }, s));
    }
}

// What p, the rounded a b, leaves out.
template <typename V>
BOYS_FORCE_INLINE typename V::Value ProductRests(typename V::Value a,
                                                 typename V::Value b,
                                                 typename V::Value p) noexcept {
#if BOYS_FUSED
    return V::MulAdd(a, b, V::Sub(V::Set(0.0), p));
#else
    using Value = typename V::Value;
    const Value split = V::Set(134217729.0);
    const Value as = V::Mul(split, a);
    const Value bs = V::Mul(split, b);
    const Value ah = V::Sub(as, V::Sub(as, a));
    const Value bh = V::Sub(bs, V::Sub(bs, b));
    const Value al = V::Sub(a, ah);
    const Value bl = V::Sub(b, bh);
    return V::Add(V::Add(V::Add(V::Sub(V::Mul(ah, bh), p), V::Mul(ah, bl)), V::Mul(al, bh)),
                  V::Mul(al, bl));
#endif
}

// ProductAt's own steps, four orders at a time.
BOYS_FORCE_INLINE void AllOrdersFar(int nmax, double x, double* out) noexcept {
    using V = vec::Four;

    if (nmax == 0)
    {
        out[0] = ProductAt(kSeriesTable, 0, x);
        return;
    }

    const Powers w = PowersAt(x);
    const V::Value y = V::Set(w.y);
    const V::Value e = V::Set(w.e);
    const V::Value p = V::Of(1.0, w.z, w.z2, w.z3);
    const V::Value beyond = V::Mul(e, V::MulAdd(e, V::Load(kSeriesSecond), V::Load(kSeriesFirst)));
    V::Value a = V::Mul(y, p);
    V::Value left = V::MulAdd(
        y, V::MulAdd(p, beyond, V::Of(0.0, 0.0, w.rest2, w.rest3)), ProductRests<V>(y, p, a));

    const auto products = [&](int k) {
        const V::Value gamma = V::Load(kSeriesTable + kSeriesGamma + k);
        const V::Value rest =
            V::Mul(gamma, V::MulAdd(a, V::Load(kSeriesTable + kSeriesGammaRest + k), left));
#if BOYS_FUSED
        return V::MulAdd(a, gamma, rest);
#else
        const V::Value value = V::Mul(a, gamma);
        return V::Add(value, V::Add(ProductRests<V>(a, gamma, value), rest));
#endif
    };
    const int last = nmax / 4 * 4;

    if (last > 0)
    {
        const Fourth by = FourthAt(w);
        const V::Value p4 = V::Set(by.p);
        const V::Value left4 = V::Set(by.left);
        const V::Value both = V::Set(by.p + by.left);

        for (int k = 0; k < last; k += 4)
        {
            V::Store(out + k, products(k));
            const V::Value next = V::Mul(a, p4);
            left = V::MulAdd(left, both, V::MulAdd(a, left4, ProductRests<V>(a, p4, next)));
            a = next;
        }
    }

    V::StoreFirst(out + last, nmax + 1 - last, products(last));
}

// The factors of ProductAt at V::kWidth arguments from kSeriesEnd to kSeriesScaled, with its own
// steps.
template <typename V> class FactorsFar {
public:
    using Value = typename V::Value;

    BOYS_FORCE_INLINE explicit FactorsFar(Value x) noexcept : y_(V::InverseRoot(x)) {
        z_ = V::Mul(y_, y_);
        const Value one = V::Mul(x, z_);
        // 1 - one, written so that no compiler fuses it with the product above.
        const Value left = V::MulAdd(one, V::Set(-1.0), V::Set(1.0));
        e_ = V::Sub(left, ProductRests<V>(x, z_, one));
        z2_ = V::Mul(z_, z_);
        rest2_ = ProductRests<V>(z_, z_, z2_);
    }

    // The factor for the order j, below 4.
    BOYS_FORCE_INLINE void Start(int j) noexcept {
        const Value beyond =
            V::Mul(e_, V::MulAdd(e_, V::Set(kSeriesSecond[j]), V::Set(kSeriesFirst[j])));

        if (j == 0)
        {
            a_[0] = y_;
            left_[0] = V::Mul(y_, beyond);
        } else if (j == 1)
        {
            From(1, z_, V::Mul(z_, beyond));
        } else if (j == 2)
        {
            From(2, z2_, V::MulAdd(z2_, beyond, rest2_));
        } else
        {
            const Value z3 = V::Mul(z2_, z_);
            const Value rest3 = V::MulAdd(rest2_, z_, ProductRests<V>(z2_, z_, z3));
            From(3, z3, V::MulAdd(z3, beyond, rest3));
        }
    }

    // What advances a factor by four orders.
    BOYS_FORCE_INLINE void Prepare() noexcept {
        p_ = V::Mul(z2_, z2_);
        const Value rest =
            V::MulAdd(V::Mul(V::Set(2.0), rest2_), z2_, ProductRests<V>(z2_, z2_, p_));
        by_ = V::MulAdd(p_, V::Mul(e_, V::MulAdd(e_, V::Set(10.0), V::Set(4.0))), rest);
        both_ = V::Add(p_, by_);
    }

    BOYS_FORCE_INLINE void Advance(int j) noexcept {
        const Value next = V::Mul(a_[j], p_);
        left_[j] =
            V::MulAdd(left_[j], both_, V::MulAdd(a_[j], by_, ProductRests<V>(a_[j], p_, next)));
        a_[j] = next;
    }

    // F_n, where n % 4 is j and the factor has come that far.
    BOYS_FORCE_INLINE Value Product(int j, int n) const noexcept {
        const Value gamma = V::Set(kSeriesTable[static_cast<int>(kSeriesGamma) + n]);
        const Value gammaRest = V::Set(kSeriesTable[static_cast<int>(kSeriesGammaRest) + n]);
        const Value rest = V::Mul(gamma, V::MulAdd(a_[j], gammaRest, left_[j]));
#if BOYS_FUSED
        return V::MulAdd(a_[j], gamma, rest);
#else
        const Value value = V::Mul(a_[j], gamma);
        return V::Add(value, V::Add(ProductRests<V>(a_[j], gamma, value), rest));
#endif
    }

private:
    BOYS_FORCE_INLINE void From(int j, Value p, Value rest) noexcept {
        a_[j] = V::Mul(y_, p);
        left_[j] = V::MulAdd(y_, rest, ProductRests<V>(y_, p, a_[j]));
    }

    Value y_, z_, e_, z2_, rest2_;
    Value p_, by_, both_;
    Value a_[4], left_[4];
};

// F_0 to F_nmax at such arguments.
template <typename V, typename Sink>
BOYS_FORCE_INLINE void ArgumentsFar(int nmax, typename V::Value x, const Sink& sink) noexcept {
    FactorsFar<V> factors(x);

    for (int j = 0; j < 4 && j <= nmax; ++j)
    {
        factors.Start(j);
        sink(j, factors.Product(j, j));
    }

    if (nmax < 4)
    {
        return;
    }

    factors.Prepare();

    for (int n = 4; n <= nmax; ++n)
    {
        factors.Advance(n % 4);
        sink(n, factors.Product(n % 4, n));
    }
}

// F_n at such arguments.
template <typename V>
BOYS_FORCE_INLINE typename V::Value SinglesFar(int n, typename V::Value x) noexcept {
    FactorsFar<V> factors(x);
    factors.Start(n % 4);

    if (n >= 4)
    {
        factors.Prepare();

        for (int k = 4; k <= n; k += 4)
        {
            factors.Advance(n % 4);
        }
    }

    return factors.Product(n % 4, n);
}

// Beyond 2^31 the powers of 1/x can leave the range of a double, so each order is scaled.
template <typename = void>
BOYS_NOINLINE void AllOrdersScaled(int nmax, double x, double* out) noexcept {
    for (int n = 0; n <= nmax; ++n)
    {
        out[n] = SingleFar(kSeriesTable, n, x);
    }
}

// F_0(x) to F_nmax(x).
BOYS_FORCE_INLINE void AllOrders(int nmax, double x, double* out) noexcept {
    if (x < kSeriesEnd)
    {
        AllOrdersNear(nmax, x, out);
    } else if (!(x >= kSeriesScaled))
    {
        AllOrdersFar(nmax, x, out);
    } else
    {
        AllOrdersScaled(nmax, x, out);
    }
}

// Four rows of values, one for each argument, written so that the values of one order stand
// together: out[n * stride + i] = rows[i][n].
template <typename Out>
BOYS_FORCE_INLINE void StoreColumns(int nmax,
                                    const double (&rows)[4][kSeriesRow],
                                    std::size_t stride,
                                    Out* out) noexcept {
    using V = vec::Four;
    int n = 0;

    for (; n + 4 <= nmax + 1; n += 4)
    {
        V::Value a = V::Load(rows[0] + n);
        V::Value b = V::Load(rows[1] + n);
        V::Value c = V::Load(rows[2] + n);
        V::Value d = V::Load(rows[3] + n);
        V::Transpose(a, b, c, d);
        Out* const to = out + static_cast<std::size_t>(n) * stride;
        V::Store(to, a);
        V::Store(to + stride, b);
        V::Store(to + 2 * stride, c);
        V::Store(to + 3 * stride, d);
    }

    for (; n <= nmax; ++n)
    {
        for (std::size_t i = 0; i < 4; ++i)
        {
            out[static_cast<std::size_t>(n) * stride + i] = static_cast<Out>(rows[i][n]);
        }
    }
}

} // namespace table
} // namespace BOYS_ISA
} // namespace boys

/// \endcond
