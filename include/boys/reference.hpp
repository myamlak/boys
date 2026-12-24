#pragma once

/// \file
/// F_n(x) to about 28 digits, slowly, to compare with. It uses nothing else of the library: a sum
/// of positive terms for the highest order and the downward recursion for the others, in pairs of
/// doubles. boys/accuracy.hpp uses it.

#include <cmath>
#include <limits>

/// Values of 28 digits to compare with.
namespace boys::reference {

/// The highest order it computes.
inline constexpr int kTop = 32;

/// The value is high + low.
struct Pair {
    double high; ///< the value rounded to a double
    double low; ///< what the rounding left out
};

/// \cond
inline Pair Quick(double a, double b) {
    const double s = a + b;
    return {s, b - (s - a)};
}

inline Pair Add(Pair a, Pair b) {
    const double s = a.high + b.high;
    const double back = s - a.high;
    const double rest = (a.high - (s - back)) + (b.high - back);
    return Quick(s, rest + a.low + b.low);
}

inline Pair Mul(Pair a, Pair b) {
    const double p = a.high * b.high;
    return Quick(p, std::fma(a.high, b.high, -p) + (a.high * b.low + a.low * b.high));
}

inline Pair Div(Pair a, Pair b) {
    const double q = a.high / b.high;
    const Pair back = Mul({q, 0.0}, b);
    const Pair left = Add(a, {-back.high, -back.low});
    return Quick(q, (left.high + left.low) / b.high);
}

/// exp(-x) for 0 <= x <= 700.
inline Pair ExpMinus(double x) {
    const Pair ln2{0x1.62e42fefa39efp-1, 0x1.abc9e3b39803fp-56};
    const double k = std::floor(x / ln2.high + 0.5);
    const Pair whole = Mul({k, 0.0}, ln2);
    Pair r = Add(whole, {-x, 0.0});
    r = {r.high / 256.0, r.low / 256.0};
    // exp(r) - 1, whose square and double give exp(2r) - 1 without a loss.
    Pair sum{0.0, 0.0};

    for (int j = 12; j >= 1; --j)
    {
        sum = Div(Mul(r, Add({1.0, 0.0}, sum)), {static_cast<double>(j), 0.0});
    }

    for (int j = 0; j < 8; ++j)
    {
        sum = Add(Mul(sum, sum), {2.0 * sum.high, 2.0 * sum.low});
    }

    const Pair e = Add({1.0, 0.0}, sum);
    const int shift = -static_cast<int>(k);
    return {std::ldexp(e.high, shift), std::ldexp(e.low, shift)};
}

/// \endcond

/// f[n] = F_n(x) for n from 0 to kTop and every x from 0 to infinity.
inline void AllOrders(double x, Pair (&f)[kTop + 1]) {
    if (x > 200.0)
    {
        // F_0 = sqrt(pi / x) / 2 and F_(n+1) = F_n (n + 1/2) / x; what is left out is below 1e-40.
        // x = 4^k m keeps every step a normal number.
        if (x == std::numeric_limits<double>::infinity())
        {
            for (Pair& each : f)
            {
                each = {0.0, 0.0};
            }

            return;
        }

        const Pair half{0x1.c5bf891b4ef6bp-1, -0x1.618f13eb7ca89p-55}; // sqrt(pi) / 2
        const int k = std::ilogb(x) / 2;
        const double m = std::ldexp(x, -2 * k);
        const double root = std::sqrt(m);
        const double rest = std::fma(-root, root, m) / (2.0 * root);
        const Pair first = Div(half, Quick(root, rest));
        f[0] = {std::ldexp(first.high, -k), std::ldexp(first.low, -k)};

        for (int n = 0; n < kTop; ++n)
        {
            f[n + 1] = Div(Mul(f[n], {n + 0.5, 0.0}), {x, 0.0});
        }

        return;
    }

    // F_n(x) = exp(-x) (1/2) sum_k x^k / ((n + 1/2) (n + 3/2) ... (n + 1/2 + k)).
    const Pair e = ExpMinus(x);
    Pair term = Div({0.5, 0.0}, {kTop + 0.5, 0.0});
    Pair sum = term;

    for (int k = 1; k < 2000 && (term.high > 1e-34 * sum.high || k < x); ++k)
    {
        term = Div(Mul(term, {x, 0.0}), {kTop + 0.5 + k, 0.0});
        sum = Add(sum, term);
    }

    f[kTop] = Mul(sum, e);
    const Pair halfE{0.5 * e.high, 0.5 * e.low};

    for (int n = kTop - 1; n >= 0; --n)
    {
        f[n] = Div(Add(Mul({x, 0.0}, f[n + 1]), halfE), {n + 0.5, 0.0});
    }
}

/// |value / reference - 1|.
inline double Error(double value, Pair f) {
    return std::fabs(((value - f.high) - f.low) / f.high);
}

} // namespace boys::reference
