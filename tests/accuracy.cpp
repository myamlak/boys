/// \file
/// Measures the error of every option in every call against boys/reference.hpp and fails if one is
/// above the bound the library states, or if the errors of an option add up in integrals.

#include "options.hpp"
#include "support.hpp"

#include <boys/accuracy.hpp>
#include <boys/boys.hpp>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <vector>

static_assert(std::same_as<boys::DefaultOption<boys::Target::kCpu, float, boys::Call::kAllN>::Type,
                           boys::FunctionTable>);
static_assert(
    std::same_as<boys::DefaultOption<boys::Target::kCuda, double, boys::Call::kAllN>::Type,
                 boys::FunctionTable>);
using CudaFloatAllN = boys::DefaultOption<boys::Target::kCuda, float, boys::Call::kAllN>::Type;
static_assert(CudaFloatAllN::kRoute == boys::Route::kChebyshev &&
              CudaFloatAllN::kPartition == boys::Partition::kCoarsest &&
              CudaFloatAllN::kScheme == boys::Scheme::kHorner &&
              CudaFloatAllN::kPack == boys::Pack::kArguments &&
              CudaFloatAllN::kDivision == boys::Division::kExact &&
              CudaFloatAllN::kExponential == boys::Exponential::kFast);
using CudaFloatFixedN = boys::DefaultOption<boys::Target::kCuda, float, boys::Call::kFixedN>::Type;
static_assert(CudaFloatFixedN::kRoute == boys::Route::kChebyshev &&
              CudaFloatFixedN::kPartition == boys::Partition::kNarrow &&
              CudaFloatFixedN::kScheme == boys::Scheme::kHorner &&
              CudaFloatFixedN::kPack == boys::Pack::kOrders &&
              CudaFloatFixedN::kDivision == boys::Division::kReciprocal &&
              CudaFloatFixedN::kExponential == boys::Exponential::kFast);

namespace {

namespace accuracy = boys::accuracy;
namespace reference = boys::reference;

using accuracy::kRow;

#if defined(NDEBUG)
constexpr std::size_t kPerRange = 8192;
constexpr std::size_t kIntegrals = 1024;
#else
constexpr std::size_t kPerRange = 1024;
constexpr std::size_t kIntegrals = 256;
#endif

// The error of an integral is at most the error of the F_n times the amplification. For that it
// takes errors that differ from order to order in the worst way. No option comes near it: the
// integrals are almost as accurate as with exact values rounded to the type.
template <typename Option, typename T> bool Integrals() {
    accuracy::IntegralSettings settings;
    settings.count = kIntegrals;
    const accuracy::IntegralReport report = accuracy::OfIntegrals<Option, T>(settings);
    bool good = report.Worst() <= 8.0;

    for (const auto& part : report.parts)
    {
        good =
            good && part.error <= part.amplification * options::Bound<Option, T>(part.range.from);
    }

    std::printf(" %8.1f%s", report.Worst(), good ? "" : " FAIL");

    if (!good)
    {
        std::printf("\n%s", report.Text().c_str());
    }

    return good;
}

bool IntegralChecks() {
    bool good = true;
    accuracy::IntegralSettings odd;
    odd.count = 16;
    odd.derivatives = {1, 3, 5, 32};
    const accuracy::IntegralReport report = accuracy::OfIntegrals<boys::FunctionTable, double>(odd);

    for (const auto& part : report.parts)
    {
        good = good && std::isfinite(part.error) && std::isfinite(part.rounded) &&
               std::isfinite(part.amplification);
    }

    good = good && std::isfinite(report.Worst());
    accuracy::IntegralSettings bad;
    bad.count = 16;
    bad.derivatives = {4};
    const auto nonfinite = [&](double value) {
        return accuracy::OfIntegralsWith<double>(
            [value](int nmax, double, double* out) {
                for (int n = 0; n <= nmax; ++n)
                {
                    out[n] = value;
                }
            },
            bad);
    };
    good = good && std::isinf(nonfinite(std::numeric_limits<double>::quiet_NaN()).Worst()) &&
           std::isinf(nonfinite(std::numeric_limits<double>::infinity()).Worst());
    return good;
}

template <typename T> bool Run() {
    std::vector<accuracy::Samples<T>> ranges;

    for (const accuracy::Range& range : accuracy::kRanges)
    {
        ranges.push_back(accuracy::Make<T>(range, kPerRange));
    }

    std::printf(
        "%s, largest relative error for x in, and errors of integrals relative to rounding\n"
        "%-52s %s\n",
        sizeof(T) == sizeof(double) ? "fp64" : "fp32",
        "option",
        accuracy::kHeadings);
    bool good = true;

    const auto one = [&]<typename Option>() {
        std::printf("%-52s", boys::NameOf<Option>().c_str());

        for (std::size_t r = 0; r < ranges.size(); ++r)
        {
            const accuracy::Samples<T>& s = ranges[r];
            const std::size_t count = s.x.size();
            std::vector<T> out(count * kRow);
            accuracy::Worst<T> worst(options::Bound<Option, T>(accuracy::kRanges[r].from));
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

                boys::AllN<Option>(n, s.x.data(), out.data(), count, boys::ByArgument{});

                for (std::size_t i = 0; i < count; ++i)
                {
                    for (int m = 0; m <= n; ++m)
                    {
                        const std::size_t row = static_cast<std::size_t>(n) + 1;
                        check(out[i * row + static_cast<std::size_t>(m)], i, m);
                    }
                }
            }

            // An order for each argument.
            std::vector<int> orders(count);

            for (std::size_t i = 0; i < count; ++i)
            {
                orders[i] = static_cast<int>(i * 5 % kRow);
            }

            for (const bool byOrder : {true, false})
            {
                byOrder ? boys::AllNAtOrders<Option>(
                              orders.data(), s.x.data(), out.data(), count, boys::ByOrder{})
                        : boys::AllNAtOrders<Option>(
                              orders.data(), s.x.data(), out.data(), count, boys::ByArgument{kRow});

                for (std::size_t i = 0; i < count; ++i)
                {
                    for (int m = 0; m <= orders[i]; ++m)
                    {
                        const std::size_t k = static_cast<std::size_t>(m);
                        check(out[byOrder ? k * count + i : i * kRow + k], i, m);
                    }
                }
            }

            // An order known when compiling, which the compiler turns into other code, and a
            // stride.
            constexpr int kOrder = 6;
            boys::FixedN<kOrder, Option>(s.x.data(), out.data(), count, 3);

            for (std::size_t i = 0; i < count; ++i)
            {
                check(out[i * 3], i, kOrder);
                check(boys::Single<kOrder, Option>(s.x[i]), i, kOrder);
            }

            boys::AllN<kOrder, Option>(s.x.data(), out.data(), count, boys::ByArgument{kOrder + 3});

            for (std::size_t i = 0; i < count; ++i)
            {
                for (int m = 0; m <= kOrder; ++m)
                {
                    check(out[i * (kOrder + 3) + static_cast<std::size_t>(m)], i, m);
                }
            }

            boys::AllN<kOrder, Option>(s.x.data(), out.data(), count, boys::ByOrder{});

            for (std::size_t i = 0; i < count; ++i)
            {
                T f[kOrder + 1];
                boys::AllOrders<kOrder, Option>(s.x[i], f);

                for (int m = 0; m <= kOrder; ++m)
                {
                    check(f[m], i, m);
                    check(out[static_cast<std::size_t>(m) * count + i], i, m);
                }
            }

            std::printf(" %8.1e", worst.Largest());
            good = good && worst.Good();
        }

        good = Integrals<Option, T>() && good;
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

    const bool checks = IntegralChecks();

    if (!checks)
    {
        std::puts("integral reporting: FAIL");
    }

    const bool fp64 = Run<double>();
    const bool fp32 = Run<float>();
    std::puts(checks && fp64 && fp32 ? "PASS" : "FAIL");
    return checks && fp64 && fp32 ? 0 : 1;
}
