/// \file
/// The code of boys/device.hpp compiled for the processor, which has the same arithmetic as a CUDA
/// device: the errors of every option. tests/accuracy_cuda.cu does the same on a device.

#include "options.hpp"
#include "samples.hpp"
#include "support.hpp"

#include <boys/device.hpp>
#include <cstddef>
#include <cstdio>
#include <iterator>
#include <limits>
#include <vector>

namespace {

using samples::kRow;

#if defined(NDEBUG)
constexpr std::size_t kPerRange = 20000;
#else
constexpr std::size_t kPerRange = 1000;
#endif

template <typename T> bool Run() {
    const std::vector<T> function(std::begin(boys::kSeriesTable), std::end(boys::kSeriesTable));
    std::vector<samples::Samples<T>> ranges;

    for (const samples::Range& range : samples::kRanges)
    {
        ranges.push_back(samples::Make<T>(range, kPerRange));
    }

    bool good = true;
    std::printf("%s, largest relative error for x in\n%-52s %s\n",
                sizeof(T) == sizeof(double) ? "fp64" : "fp32",
                "option",
                samples::kHeadings);

    const auto one = [&]<typename Option>() {
        boys::device::Tables<T, Option> tables;
        tables.function = function.data();

        if constexpr (Option::kRoute != boys::Route::kFunctionTable)
        {
            using Table = boys::fit_tables::For<T, Option>;
            tables.fits = Table::kValues;
            tables.firstScaled = Table::kFirstScaled;
        }

        std::printf("%-52s", options::Name<Option>().c_str());

        for (std::size_t r = 0; r < ranges.size(); ++r)
        {
            const samples::Samples<T>& s = ranges[r];
            samples::Worst<T> worst(options::Bound<Option, T>(samples::kRanges[r].from));

            for (std::size_t i = 0; i < kPerRange; ++i)
            {
                const T x = s.x[i];
                const reference::Pair* const f = s.f.data() + i * kRow;
                const int nmax = static_cast<int>(i % kRow);
                T known[kRow];
                T unknown[kRow];
                boys::device::AllOrders<boys::kMaxOrder>(tables, x, known);
                boys::device::AllOrders(tables, nmax, x, unknown);

                for (int n = 0; n < kRow; ++n)
                {
                    worst.See(known[n], f[n]);

                    if (n <= nmax)
                    {
                        worst.See(unknown[n], f[n]);
                    }
                }

                worst.See(boys::device::Single(tables, nmax, x), f[nmax]);
                worst.See(boys::device::Single<0>(tables, x), f[0]);
                worst.See(boys::device::Single<9>(tables, x), f[9]);
            }

            std::printf(" %8.1e", worst.Largest());
            good = good && worst.Good();
        }

        // At infinity every order is zero.
        T end[kRow];
        boys::device::AllOrders<boys::kMaxOrder>(tables, std::numeric_limits<T>::infinity(), end);

        for (const T each : end)
        {
            good = good && each == T(0);
        }

        std::printf("\n");
    };
    options::EachOption<BOYS_TEST_FAMILY>(one, true);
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
