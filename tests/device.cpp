/// \file
/// The code of boys/device.hpp compiled for the processor, which has the same arithmetic as a CUDA
/// device: the errors of every option. tests/accuracy_cuda.cu does the same on a device.

#include "options.hpp"
#include "support.hpp"

#include <boys/accuracy.hpp>
#include <boys/device.hpp>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <iterator>
#include <limits>
#include <vector>

namespace {

namespace accuracy = boys::accuracy;
namespace reference = boys::reference;

using accuracy::kRow;

#if defined(NDEBUG)
constexpr std::size_t kPerRange = 20000;
#else
constexpr std::size_t kPerRange = 1000;
#endif

template <typename T> bool Run() {
    std::vector<T> function;

    for (const double value : boys::kSeriesTable)
    {
        function.push_back(static_cast<T>(value));
    }

    std::vector<accuracy::Samples<T>> ranges;

    for (const accuracy::Range& range : accuracy::kRanges)
    {
        ranges.push_back(accuracy::Make<T>(range, kPerRange));
    }

    bool good = true;
    std::printf("%s, largest relative error for x in\n%-52s %s\n",
                sizeof(T) == sizeof(double) ? "fp64" : "fp32",
                "option",
                accuracy::kHeadings);

    const auto one = [&]<typename Option>() {
        boys::device::Tables<T, Option> tables;
        tables.function = function.data();

        if constexpr (Option::kRoute != boys::Route::kFunctionTable)
        {
            using Table = boys::fit_tables::For<T, Option>;
            tables.fits = Table::kValues;
            tables.firstScaled = Table::kFirstScaled;
        }

        // The tables of Grid::kFine and LargeArguments::kTable.
        std::vector<T> own;

        if constexpr (boys::device_tables::Needed<T, Option>())
        {
            own = boys::device_tables::Values<Option>();
            tables.fits = own.data();
        }

        std::printf("%-52s", boys::NameOf<Option>().c_str());

        for (std::size_t r = 0; r < ranges.size(); ++r)
        {
            const accuracy::Samples<T>& s = ranges[r];
            accuracy::Worst<T> worst(options::Bound<Option, T, true>(accuracy::kRanges[r].from));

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
    boys::ForEachOption<T, boys::Target::kCuda>(one);
    return good;
}

// Calls that the tables of Grid::kFine and LargeArguments::kTable serve, against the bounds of
// these tables, which are smaller than those of the higher orders.
bool DeviceTables() {
    bool good = true;
    std::printf("tables for a device, orders they serve\n");
    boys::ForEachOption<double, boys::Target::kCuda>([&]<typename Option>() {
        if constexpr (boys::device_tables::Needed<double, Option>())
        {
            constexpr bool kFine = boys::GridOf<Option>() == boys::Grid::kFine;
            constexpr bool kTable =
                boys::LargeArgumentsOf<Option>() == boys::LargeArguments::kTable;
            constexpr int kHighest = kFine ? boys::kFineTableOrder : boys::kLargeTableOrder;
            const std::vector<double> own = boys::device_tables::Values<Option>();
            boys::device::Tables<double, Option> tables;
            tables.function = boys::kSeriesTable;
            tables.fits = own.data();
            const double small = kFine ? boys::kFineTableBound : boys::kFunctionTableBound;
            const double large = kTable ? boys::kLargeTableBound : boys::kLargeArgumentBound;
            const double from = kFine ? 60.0 : 106.0;
            accuracy::Worst<double> near(small);
            accuracy::Worst<double> far(large);
            const auto one = [&](double x, const reference::Pair* f) {
                double known[kHighest + 1];
                double unknown[kHighest + 1];
                boys::device::AllOrders<kHighest>(tables, x, known);
                boys::device::AllOrders(tables, kHighest, x, unknown);

                for (int n = 0; n <= kHighest; ++n)
                {
                    accuracy::Worst<double>& worst = x < from ? near : far;
                    worst.See(known[n], f[n]);
                    worst.See(unknown[n], f[n]);
                    worst.See(boys::device::Single(tables, n, x), f[n]);
                }
            };

            for (const accuracy::Range& range : accuracy::kRanges)
            {
                const accuracy::Samples<double> s = accuracy::Make<double>(range, kPerRange);

                for (std::size_t i = 0; i < kPerRange; ++i)
                {
                    one(s.x[i], s.f.data() + i * kRow);
                }
            }

            // Where large x begin, and where they get another power of four.
            for (double end = 26.5; end < 1e300; end *= 4.0)
            {
                for (const double at : {60.0, end})
                {
                    for (const double x : {std::nextafter(at, 0.0), at, std::nextafter(at, 1e301)})
                    {
                        reference::Pair f[reference::kTop + 1];
                        reference::AllOrders(x, f);
                        one(x, f);
                    }
                }
            }

            std::printf("%-52s %8.1e %8.1e\n",
                        boys::NameOf<Option>().c_str(),
                        near.Largest(),
                        far.Largest());
            good = good && near.Good() && far.Good();
        }
    });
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
    const bool own = DeviceTables();
    std::puts(fp64 && fp32 && own ? "PASS" : "FAIL");
    return fp64 && fp32 && own ? 0 : 1;
}
