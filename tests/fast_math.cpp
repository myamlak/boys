/// \file
/// The library in a program compiled with -ffast-math or /fp:fast, which lets the compiler reorder
/// arithmetic. The guarantee is for programs compiled without it; this test holds the bound for
/// them, so that such a program does not get silently worse values.

#include "support.hpp"

#include <algorithm>
#include <boys/options.hpp>
#include <boys/reference.hpp>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

void FastMath(int option, const double* x, double* out, std::size_t count, bool many) noexcept;
void FastMath(int option, const float* x, float* out, std::size_t count, bool many) noexcept;

namespace {

namespace reference = boys::reference;

template <typename T> void Precision(support::Checks& checks) {
    constexpr std::size_t kCount = 8000;
    constexpr std::size_t kRow = boys::kMaxOrder + 1;
    constexpr double kBound = sizeof(T) == 8 ? boys::kRelativeBound : boys::kRelativeBoundF32;
    std::mt19937_64 random(11);
    std::vector<T> x(kCount);
    std::vector<reference::Pair> f(kCount * kRow);

    for (std::size_t i = 0; i < kCount; ++i)
    {
        const double to = i % 4 == 0 ? 1000.0 : i % 4 == 1 ? 120.0 : 32.0;
        x[i] = static_cast<T>(std::uniform_real_distribution<double>(0.0, to)(random));
        reference::Pair all[kRow];
        reference::AllOrders(static_cast<double>(x[i]), all);
        std::copy(all, all + kRow, f.begin() + static_cast<std::ptrdiff_t>(i * kRow));
    }

    for (int option = 0; option < 8; ++option)
    {
        for (const bool many : {false, true})
        {
            std::vector<T> out(kCount * kRow);
            FastMath(option, x.data(), out.data(), kCount, many);
            double worst = 0.0;

            for (std::size_t i = 0; i < kCount; ++i)
            {
                for (std::size_t n = 0; n < kRow; ++n)
                {
                    const reference::Pair is = f[i * kRow + n];

                    if (sizeof(T) == 8 || is.high > 1.2e-38)
                    {
                        const double value = static_cast<double>(out[n * kCount + i]);
                        // std::max would drop a NaN, and this file is compiled without fast math.
                        checks.That(std::isfinite(value), "a finite value");
                        worst = std::max(worst, reference::Error(value, is));
                    }
                }
            }

            std::printf("%s option %d %s %.1e\n",
                        sizeof(T) == 8 ? "fp64" : "fp32",
                        option,
                        many ? "AllN     " : "AllOrders",
                        worst);
            checks.That(worst <= kBound, "the bound");
        }
    }
}

} // namespace

int main() {
    if (!support::CanRun())
    {
        return support::kSkipped;
    }

    support::Checks checks;
    Precision<double>(checks);
    Precision<float>(checks);
    return checks.Report();
}
