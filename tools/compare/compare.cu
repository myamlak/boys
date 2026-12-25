/// \file
/// Measures this library and others in the same kernels on a CUDA device, as compare.cpp does on
/// the CPU. Every method is a type with a function DeviceAllOrders as in boys/own_method.hpp.

#include <algorithm>
#include <boys/cuda.hpp>
#include <boys/every_option.hpp>
#include <boys/fit_tables/fp64_narrow_powers.hpp>
#include <boys/fit_tables/fp64_uniform_powers.hpp>
#include <boys/own_method.hpp>
#include <boys/reference.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

// As for compare.cpp.
#include "compared.hpp"

/// Writes all orders, as a program that stores them for later.
template <int kOrder, typename Method>
__global__ void StoreKernel(boys::device::Tables<double, Method> tables,
                            const double* x,
                            double* out,
                            std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (i < count)
    {
        boys::device::AllOrders<kOrder>(tables, x[i], out + i, count);
    }
}

/// Uses all orders in the kernel and writes one number, as a kernel for integrals.
template <int kOrder, typename Method>
__global__ void UseKernel(boys::device::Tables<double, Method> tables,
                          const double* x,
                          double* out,
                          std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (i < count)
    {
        double f[kOrder + 1];
        boys::device::AllOrders<kOrder>(tables, x[i], f);
        double sum = 0.0;

#pragma unroll
        for (int n = 0; n <= kOrder; ++n)
        {
            sum += f[n];
        }

        out[i] = sum;
    }
}

namespace {

using Clock = std::chrono::steady_clock;
using Own = boys::Methods<boys::FunctionTable,
                          boys::Option<boys::Route::kChebyshev>,
                          boys::Option<boys::Route::kChebyshev,
                                       boys::Partition::kNarrow,
                                       boys::Scheme::kHorner,
                                       boys::Pack::kArguments>>;

constexpr std::size_t kCount = std::size_t{1} << 20;
constexpr std::size_t kSeen = 16384; // whose errors are measured
constexpr unsigned kBlock = 256;

void Require(cudaError_t error) {
    boys::cuda::detail::Require(error, "the comparison");
}

struct Array {
    double* data = nullptr;

    explicit Array(std::size_t count) {
        Require(cudaMalloc(&data, count * sizeof(double)));
    }

    Array(const Array&) = delete;
    Array& operator=(const Array&) = delete;

    ~Array() {
        cudaFree(data);
    }
};

template <typename Method> std::string Name() {
    return boys::OptionLike<Method> ? "boys, " + boys::NameOf<Method>() : boys::NameOf<Method>();
}

template <typename Method> constexpr int HighestOrder() {
    if constexpr (requires { Method::kHighestOrder; })
    {
        return Method::kHighestOrder;
    } else
    {
        return boys::kMaxOrder;
    }
}

// The shortest of the times of launches, in ns for each argument, and how far the first and the
// second half of them are apart in percent.
template <typename Launch> void Time(const char* what, const Launch& launch, double seconds) {
    launch();
    Require(cudaDeviceSynchronize());
    const auto once = Clock::now();
    launch();
    Require(cudaDeviceSynchronize());
    const double took = std::chrono::duration<double>(Clock::now() - once).count();
    const int together = std::max(1, static_cast<int>(2e-3 / took));
    const int rounds = std::max(10, static_cast<int>(seconds / (took * together)));
    double best[2] = {1e300, 1e300};

    for (int round = 0; round < rounds; ++round)
    {
        const auto start = Clock::now();

        for (int i = 0; i < together; ++i)
        {
            launch();
        }

        Require(cudaDeviceSynchronize());
        const double ns = std::chrono::duration<double, std::nano>(Clock::now() - start).count();
        double& half = best[2 * round / rounds];
        half = std::min(half, ns / together / static_cast<double>(kCount));
    }

    const double ns = std::min(best[0], best[1]);
    std::printf("time;%s;%.4f;%.1f\n", what, ns, 100.0 * std::fabs(best[0] - best[1]) / ns);
    std::fflush(stdout);
}

/// F_n(x) of all orders with 28 digits.
struct Exact {
    boys::reference::Pair f[boys::reference::kTop + 1];
};

struct Expected {
    std::vector<double> x;
    std::vector<Exact> exact; // of the first kSeen
};

template <int kOrder, typename Method>
void One(const std::string& range,
         const Expected& expected,
         const Array& x,
         const Array& out,
         double seconds) {
    const boys::cuda::Memory<double, Method> memory;
    const auto tables = memory.Tables();
    const unsigned blocks = static_cast<unsigned>((kCount + kBlock - 1) / kBlock);
    const std::string where = std::to_string(kOrder) + ";" + range + ";" + Name<Method>();
    Time(("all orders, stored;" + where).c_str(),
         [&] { StoreKernel<kOrder, Method><<<blocks, kBlock>>>(tables, x.data, out.data, kCount); },
         seconds);

    // The kernel has just written its results.
    std::vector<double> host(kSeen);
    double relative = 0.0;
    double absolute = 0.0;
    int order = 0;
    double at = 0.0;

    for (std::size_t n = 0; n <= kOrder; ++n)
    {
        Require(cudaMemcpy(
            host.data(), out.data + n * kCount, kSeen * sizeof(double), cudaMemcpyDeviceToHost));

        for (std::size_t i = 0; i < kSeen; ++i)
        {
            const boys::reference::Pair f = expected.exact[i].f[n];
            double error = boys::reference::Error(host[i], f);
            error = error >= 0.0 ? error : INFINITY;

            if (f.high > 0.0)
            {
                absolute = std::max(absolute, error * f.high);
            }

            if (f.high >= (std::numeric_limits<double>::min)() && error > relative)
            {
                relative = error;
                order = static_cast<int>(n);
                at = expected.x[i];
            }
        }
    }

    std::printf("error;%s;%.3e;%.3e;%d;%.17g\n", where.c_str(), relative, absolute, order, at);
    Time(("all orders, used in the kernel;" + where).c_str(),
         [&] { UseKernel<kOrder, Method><<<blocks, kBlock>>>(tables, x.data, out.data, kCount); },
         seconds);
}

template <int kOrder>
void AtOrder(const std::string& range,
             const Expected& expected,
             const Array& x,
             const Array& out,
             double seconds) {
    Own::ForEach([&]<typename Method>() { One<kOrder, Method>(range, expected, x, out, seconds); });
    compare::Others<kOrder>::ForEach([&]<typename Method>() {
        if constexpr (HighestOrder<Method>() >= kOrder)
        {
            One<kOrder, Method>(range, expected, x, out, seconds);
        }
    });
}

// The arguments of one order in the calls of a program, repeated until there are kCount.
template <int kOrder>
void OfProgram(const std::string& name,
               const std::vector<double>& given,
               const Array& x,
               const Array& out,
               double seconds) {
    std::vector<double> all(kCount);

    for (std::size_t i = 0; i < kCount; ++i)
    {
        all[i] = given[i % given.size()];
    }

    Require(cudaMemcpy(x.data, all.data(), kCount * sizeof(double), cudaMemcpyHostToDevice));
    const auto add = [&]<typename Method>() {
        if constexpr (HighestOrder<Method>() >= kOrder)
        {
            const boys::cuda::Memory<double, Method> memory;
            const auto tables = memory.Tables();
            const unsigned blocks = static_cast<unsigned>((kCount + kBlock - 1) / kBlock);
            Time(("all orders, used in the kernel;" + std::to_string(kOrder) + ";" + name + ";" +
                  Name<Method>())
                     .c_str(),
                 [&] {
                     UseKernel<kOrder, Method>
                         <<<blocks, kBlock>>>(tables, x.data, out.data, kCount);
                 },
                 seconds);
        }
    };
    Own::ForEach(add);
    compare::Others<kOrder>::ForEach(add);
}

template <int... kOrders, typename Visit>
void ForEachOrder(std::integer_sequence<int, kOrders...>, const Visit& visit) {
    (visit.template operator()<kOrders>(), ...);
}

} // namespace

// compare_cuda SECONDS RANGES [NAME FILE]: how long for each kernel, the ranges as 0-32,32-106, and
// a file of calls, whose orders are compare::FileOrders.
int main(int count, char** values) {
    if (count != 3 && count != 5)
    {
        std::fputs("tools/compare_libraries.py runs this program\n", stderr);
        return 2;
    }

    int device = 0;
    cudaDeviceProp properties{};
    Require(cudaGetDevice(&device));
    Require(cudaGetDeviceProperties(&properties, device));
    std::printf("machine;%s\n", properties.name);
    const Array x(kCount);
    const Array out(kCount * (boys::kMaxOrder + 1));
    std::istringstream ranges(values[2]);

    for (std::string range; std::getline(ranges, range, ',');)
    {
        double from = 0.0;
        double to = 0.0;

        if (std::sscanf(range.c_str(), "%lf-%lf", &from, &to) != 2 || !(from >= 0.0 && from < to))
        {
            std::fprintf(stderr, "\"%s\" is not a range such as 0-32\n", range.c_str());
            return 2;
        }

        std::mt19937_64 random(20261224);
        std::uniform_real_distribution<double> any(from, to);
        Expected expected{std::vector<double>(kCount), std::vector<Exact>(kSeen)};

        for (double& each : expected.x)
        {
            each = any(random);
        }

        for (std::size_t i = 0; i < kSeen; ++i)
        {
            boys::reference::AllOrders(expected.x[i], expected.exact[i].f);
        }

        Require(
            cudaMemcpy(x.data, expected.x.data(), kCount * sizeof(double), cudaMemcpyHostToDevice));
        ForEachOrder(compare::Orders{}, [&]<int kOrder>() {
            AtOrder<kOrder>(range, expected, x, out, std::atof(values[1]));
        });
    }

    if (count == 5)
    {
        std::map<int, std::vector<double>> calls;
        std::ifstream in(values[4]);

        if (!in)
        {
            std::fprintf(stderr, "there is no file %s\n", values[4]);
            return 2;
        }

        int order = 0;
        double value = 0.0;

        while (in >> order >> value)
        {
            if (order < 0 || order > boys::kMaxOrder || !std::isfinite(value) || value < 0.0)
            {
                std::fprintf(
                    stderr,
                    "%s has a call that is not \"order x\" with an order from 0 to %d and x >= 0\n",
                    values[4],
                    boys::kMaxOrder);
                return 2;
            }

            calls[order].push_back(value);
        }

        if (!in.eof() || calls.empty())
        {
            std::fprintf(
                stderr, "%s has a line that is not \"order x\" or has no calls\n", values[4]);
            return 2;
        }

        ForEachOrder(compare::FileOrders{}, [&]<int kOrder>() {
            const auto found = calls.find(kOrder);

            if (found == calls.end())
            {
                std::fprintf(stderr, "%s has no calls of order %d\n", values[4], kOrder);
                std::exit(2);
            }

            OfProgram<kOrder>(values[3], found->second, x, out, std::atof(values[1]));
        });
    }

    return 0;
}
