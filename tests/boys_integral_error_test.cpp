// The error of a sum over orders, against the committed 45-digit grid: a Hermite
// Coulomb integral of total order L is an L-th derivative of F_0, whose alternating
// terms amplify order errors by kappa_L(x). Each test holds the sum error E_L(x) to
// a small multiple of kappa_L(x) 2^-53, the cost of exactly rounded orders.

#include "boys/boys.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <gtest/gtest.h>
#include <map>
#include <numbers>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int kTopTotalOrder = 16;
constexpr int kAngles = 91;
constexpr double kUnitRoundoff = 0x1p-53;

// The multiple of kappa_L 2^-53 a double lane may reach. The largest measured over the grid is
// 209, at small arguments; a far region that drops the exp(-x) term reads above 4000 at L = 2
// and above 1e10 at L = 16.
constexpr double kLaneLimit = 500.0;

// A value to about 30 digits, as an unevaluated sum. The error of a lane is a difference in the
// 16th digit, so a reference rounded to double would hide it.
struct Pair {
    double hi = 0.0;
    double lo = 0.0;
};

Pair Normalised(double a, double b) {
    const double s = a + b;
    return {s, b - (s - a)};
}

Pair Times(Pair a, Pair b) {
    const double p = a.hi * b.hi;
    const double e = std::fma(a.hi, b.hi, -p);
    return Normalised(p, e + (a.hi * b.lo + a.lo * b.hi));
}

Pair Plus(Pair a, double b) {
    const double s = a.hi + b;
    const double v = s - a.hi;
    const double e = (a.hi - (s - v)) + (b - v);
    return Normalised(s, e + a.lo);
}

Pair Over(Pair a, Pair b) {
    const double q = a.hi / b.hi;
    const Pair back = Times({q, 0.0}, b);
    const double r = ((a.hi - back.hi) - back.lo) + a.lo;
    return Normalised(q, r / b.hi);
}

Pair ParseDecimal(const std::string& text) {
    Pair digits;
    int scale = 0;
    bool fraction = false;
    std::size_t i = 0;

    for (; i < text.size() && text[i] != 'e' && text[i] != 'E'; ++i)
    {
        if (text[i] == '.')
        {
            fraction = true;
        } else if (text[i] >= '0' && text[i] <= '9')
        {
            digits = Plus(Times(digits, {10.0, 0.0}), text[i] - '0');
            scale -= fraction ? 1 : 0;
        }
    }

    if (i < text.size())
    {
        scale += std::stoi(text.substr(i + 1));
    }

    Pair power{1.0, 0.0};

    for (int k = 0; k < std::abs(scale); ++k)
    {
        power = Times(power, {10.0, 0.0});
    }

    return scale < 0 ? Over(digits, power) : Times(digits, power);
}

using Ladder = std::array<Pair, kTopTotalOrder + 1>;

std::map<double, Ladder> LoadLadders() {
    std::ifstream file(std::string(BoysDataDir) + "/boys_reference.csv");
    std::map<double, Ladder> ladders;
    std::string line;
    std::getline(file, line); // header

    while (std::getline(file, line))
    {
        std::stringstream ss(line);
        std::string n;
        std::string x;
        std::string value;
        std::getline(ss, n, ',');
        std::getline(ss, x, ',');
        std::getline(ss, value, ',');

        if (const int order = std::stoi(n); order <= kTopTotalOrder)
        {
            ladders[std::strtod(x.c_str(), nullptr)][static_cast<std::size_t>(order)] =
                ParseDecimal(value);
        }
    }

    return ladders;
}

struct SumError {
    double error = 0.0; // E_L(x)
    double kappa = 0.0; // kappa_L(x)
};

SumError Measure(int total, double x, const Ladder& exact, const double* values) {
    double largestError = 0.0;
    double largestSum = 0.0;
    double largestTerms = 0.0;

    for (int a = 0; a < kAngles; ++a)
    {
        const double z = std::sqrt(x) * std::cos(0.5 * std::numbers::pi * a / (kAngles - 1));
        double error = 0.0;
        double sum = 0.0;
        double terms = 0.0;

        for (int k = 0; 2 * k <= total; ++k)
        {
            double c = std::pow(-2.0, total - k) * std::pow(z, total - 2 * k) * std::pow(0.5, k);
            c *= std::tgamma(total + 1.0) /
                 (std::tgamma(k + 1.0) * std::tgamma(total - 2 * k + 1.0));
            const Pair f = exact[static_cast<std::size_t>(total - k)];
            error += c * ((values[total - k] - f.hi) - f.lo);
            sum += c * f.hi;
            terms += std::fabs(c) * f.hi;
        }

        largestError = std::max(largestError, std::fabs(error));
        largestSum = std::max(largestSum, std::fabs(sum));
        largestTerms = std::max(largestTerms, terms);
    }

    return {largestError / largestSum, largestTerms / largestSum};
}

// The largest E_L / (kappa_L 2^-53) over the grid's arguments below `limit`, printed per L.
template <class Fill> double WorstRatio(const char* lane, double limit, Fill fill) {
    const std::map<double, Ladder> ladders = LoadLadders();
    EXPECT_FALSE(ladders.empty()) << "missing reference data";
    double worst = 0.0;

    for (int total = 2; total <= kTopTotalOrder; total += 2)
    {
        double error = 0.0;
        double ratio = 0.0;

        for (const auto& [x, exact] : ladders)
        {
            if (x >= limit)
            {
                continue;
            }

            std::array<double, kTopTotalOrder + 1> values{};
            fill(total, x, values.data());
            const SumError e = Measure(total, x, exact, values.data());
            error = std::max(error, e.error);
            ratio = std::max(ratio, e.error / (e.kappa * kUnitRoundoff));
        }

        std::printf("%-12s L = %2d  largest E_L %.2e  largest E_L / (kappa_L 2^-53) %.2f\n",
                    lane,
                    total,
                    error,
                    ratio);
        worst = std::max(worst, ratio);
    }

    return worst;
}

TEST(BoysIntegralError, ExactValuesRoundedCostAtMostOneUnitTimesKappa) {
    const std::map<double, Ladder> ladders = LoadLadders();
    const double worst = WorstRatio("rounded", 1e300, [&](int total, double x, double* out) {
        for (int n = 0; n <= total; ++n)
        {
            out[n] = ladders.at(x)[static_cast<std::size_t>(n)].hi;
        }
    });
    EXPECT_LE(worst, 1.0 + 1e-6);
    EXPECT_GT(worst, 0.05);
}

TEST(BoysIntegralError, AllOrdersLadder) {
    const double worst = WorstRatio("all orders", 1e300, [](int total, double x, double* out) {
        boys::BoysAllOrders(total, x, out);
    });
    EXPECT_LE(worst, kLaneLimit);
}

TEST(BoysIntegralError, OrderByOrder) {
    const double worst = WorstRatio("one by one", 1e300, [](int total, double x, double* out) {
        for (int n = 0; n <= total; ++n)
        {
            out[n] = boys::BoysSingle(n, x);
        }
    });
    EXPECT_LE(worst, kLaneLimit);
}

} // namespace
