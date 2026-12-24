/// \file
/// Measures the error of every option in every call against tests/reference.hpp and fails if one is
/// above the bound the library states.

#include "options.hpp"
#include "samples.hpp"
#include "support.hpp"

#include <boys/boys.hpp>
#include <cstddef>
#include <cstdio>
#include <initializer_list>
#include <vector>

namespace {

using samples::kRow;

#if defined(NDEBUG)
constexpr std::size_t kPerRange = 8192;
#else
constexpr std::size_t kPerRange = 1024;
#endif

template <typename T> bool Run() {
    std::vector<samples::Samples<T>> ranges;

    for (const samples::Range& range : samples::kRanges)
    {
        ranges.push_back(samples::Make<T>(range, kPerRange));
    }

    std::printf("%s, largest relative error for x in\n%-52s %s\n",
                sizeof(T) == sizeof(double) ? "fp64" : "fp32",
                "option",
                samples::kHeadings);
    bool good = true;

    const auto one = [&]<typename Option>() {
        std::printf("%-52s", boys::NameOf<Option>().c_str());

        for (std::size_t r = 0; r < ranges.size(); ++r)
        {
            const samples::Samples<T>& s = ranges[r];
            const std::size_t count = s.x.size();
            std::vector<T> out(count * kRow);
            samples::Worst<T> worst(options::Bound<Option, T>(samples::kRanges[r].from));
            const auto check = [&](T value, std::size_t i, int n) {
                worst.See(value, s.f[i * kRow + static_cast<std::size_t>(n)]);
            };

            for (std::size_t i = 0; i < count; ++i)
            {
                const int n = static_cast<int>(i % kRow);
                check(boys::Single<Option>(n, s.x[i]), i, n);
                T f[kRow];
                boys::AllOrders<Option>(n, s.x[i], f);

                for (int m = 0; m <= n; ++m)
                {
                    check(f[m], i, m);
                }
            }

            for (const int n : {0, 1, 5, 8, 17, 32})
            {
                boys::FixedN<Option>(n, s.x.data(), out.data(), count);

                for (std::size_t i = 0; i < count; ++i)
                {
                    check(out[i], i, n);
                }

                boys::AllN<Option>(n, s.x.data(), out.data(), count, boys::ByOrder{});

                for (std::size_t i = 0; i < count; ++i)
                {
                    for (int m = 0; m <= n; ++m)
                    {
                        check(out[static_cast<std::size_t>(m) * count + i], i, m);
                    }
                }
            }

            std::printf(" %8.1e", worst.Largest());
            good = good && worst.Good();
        }

        std::printf("\n");
        std::fflush(stdout);
    };
    boys::ForEachOption<T, boys::Target::kCpu>(one);
    return good;
}

} // namespace

int main() {
    if (!support::CanRun())
    {
        return support::kSkipped;
    }

    const bool fp64 = Run<double>();
    const bool fp32 = Run<float>();
    std::puts(fp64 && fp32 ? "PASS" : "FAIL");
    return fp64 && fp32 ? 0 : 1;
}
