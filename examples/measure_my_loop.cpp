// Your own loop with every option of the library, and the time of each. The option probe measures
// single calls. This is for the case where only the time of the whole loop counts.
//
// Replace PotentialOfCharges by your loop and keep what is in main().

#include <algorithm>
#include <boys/all_options.hpp>
#include <boys/boys.hpp>
#include <boys/every_option.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

struct Charge {
    double q, x, y, z;
};

// The loop. Its template parameter goes into the library's call.
//
// Here: the electrostatic potential of an s-type Gaussian charge distribution and its derivatives
// along the distance, summed over point charges: sum_q q (-2p)^n F_n(p r^2) for n = 0 to 4.
template <typename Option>
double PotentialOfCharges(const std::vector<Charge>& charges,
                          const std::vector<double>& exponents) {
    constexpr int kOrder = 4;
    constexpr std::size_t kTogether = 64;
    double x[kTogether];
    double f[(kOrder + 1) * kTogether];
    double sum = 0.0;

    for (const double p : exponents)
    {
        for (std::size_t first = 0; first < charges.size(); first += kTogether)
        {
            const std::size_t count = std::min(kTogether, charges.size() - first);

            for (std::size_t i = 0; i < count; ++i)
            {
                const Charge& c = charges[first + i];
                x[i] = p * (c.x * c.x + c.y * c.y + c.z * c.z);
            }

            boys::AllN<kOrder, Option>(x, f, count, boys::ByOrder{});
            double power = 1.0;

            for (std::size_t n = 0; n <= kOrder; ++n)
            {
                for (std::size_t i = 0; i < count; ++i)
                {
                    sum += charges[first + i].q * power * f[n * count + i];
                }

                power *= -2.0 * p;
            }
        }
    }

    return sum;
}

} // namespace

int main() {
    std::vector<Charge> charges;
    std::vector<double> exponents;

    for (int i = 0; i < 2000; ++i)
    {
        charges.push_back({1.0 + i % 8, std::sin(i) * 6.0, std::cos(1.7 * i) * 6.0, 0.003 * i});
    }

    for (int i = 0; i < 20; ++i)
    {
        exponents.push_back(0.05 * std::pow(1.5, i));
    }

    struct Time {
        double ms;
        std::string name;
        double result;
    };

    std::vector<Time> times;
    boys::ForEachOption<double, boys::Target::kCpu>([&]<typename Option>() {
        using Clock = std::chrono::steady_clock;
        Time time{1e300, boys::NameOf<Option>(), 0.0};

        for (int repeat = 0; repeat < 5; ++repeat)
        {
            const auto start = Clock::now();
            time.result = PotentialOfCharges<Option>(charges, exponents);
            const std::chrono::duration<double, std::milli> took = Clock::now() - start;
            time.ms = std::min(time.ms, took.count());
        }

        times.push_back(time);
    });
    std::sort(times.begin(), times.end(), [](const Time& a, const Time& b) { return a.ms < b.ms; });

    for (const Time& time : times)
    {
        std::printf("%8.3f ms  %-52s %.12e\n", time.ms, time.name.c_str(), time.result);
    }

    return 0;
}
