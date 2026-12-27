/// \file
/// The refined reciprocal division without a fused multiply-add.
///
/// Divide splits the quotient so that the remainder is accurate with separate roundings, so the
/// bound of kRefinedReciprocal holds without a fused multiply-add as well.

#include "support.hpp"

#include <algorithm>
#include <boys/fits.hpp>
#include <boys/reference.hpp>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>

static_assert(!BOYS_FUSED, "this test must be compiled without a fused multiply-add");

namespace {

double UnitsOfRounding(double value, double a, int l) {
    const boys::reference::Pair exact =
        boys::reference::Div({a, 0.0}, {static_cast<double>(l) + 0.5, 0.0});
    return boys::reference::Error(value, exact) / 0x1p-53;
}

} // namespace

int main() {
    using V = boys::fits::One<double>;
    support::Checks checks;

    const double a = 0x1.000bea84d597dp+0;
    const double q = boys::fits::Divide<V, boys::Division::kRefinedReciprocal>(a, 10);
    const double example = UnitsOfRounding(q, a, 10);
    std::printf("example: %.3f units of 2^-53\n", example);
    checks.That(example <= 1.0, "the example stays within one unit of 2^-53");

    using F = boys::fits::One<float>;
    const float af = 0x1.000beap+0f;
    const float qf = boys::fits::Divide<F, boys::Division::kRefinedReciprocal>(af, 10);
    const boys::reference::Pair exactF =
        boys::reference::Div({static_cast<double>(af), 0.0}, {10.5, 0.0});
    const double exampleF = boys::reference::Error(static_cast<double>(qf), exactF) / 0x1p-24;
    std::printf("float example: %.3f units of 2^-24\n", exampleF);
    checks.That(exampleF <= 1.0, "the float example stays within one unit of 2^-24");

    std::mt19937_64 random(0x5eed);
    std::uniform_real_distribution<double> mantissa(1.0, 2.0);
    double worst = 0.0;

    for (int l = 0; l < boys::kMaxOrder; ++l)
    {
        for (int i = 0; i < 2000; ++i)
        {
            const double value = std::ldexp(mantissa(random), (i * 7919) % 121 - 60);
            const double result =
                boys::fits::Divide<V, boys::Division::kRefinedReciprocal>(value, l);
            const double units = UnitsOfRounding(result, value, l);
            worst = std::max(worst, units);
            checks.That(units <= 1.000001, "the division stays within one unit of 2^-53");
        }
    }

    std::printf("worst: %.3f units of 2^-53\n", worst);
    return checks.Report();
}
