/// \file
/// Measures on a CUDA device the error of every option against boys/reference.hpp and the time of
/// a kernel. The exit code is 1 if an error is above the bound the library states. The times do not
/// decide anything. Without a device the exit code is 77.

#include "options.hpp"
#include "own_method.hpp"

#include <algorithm>
#include <boys/accuracy.hpp>
#include <boys/cuda.hpp>
#include <chrono>
#include <cstdio>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <vector>

namespace own {

/// The same method for the device alone, as most users write theirs.
struct OnlyThere {
    static constexpr const char* kName = "own::OnlyThere";
    static constexpr double kEnd = Least::kEnd;

    static __device__ void DeviceAllOrders(
        const double* values, int nmax, double x, double* out, std::size_t stride) {
        Taylor(values, nmax, x, out, stride);
    }

    template <typename T> static std::vector<T> DeviceValues() {
        return Least::DeviceValues<T>();
    }
};

} // namespace own

namespace {

namespace accuracy = boys::accuracy;
namespace reference = boys::reference;

using accuracy::kRow;

constexpr std::size_t kPerRange = 16384;
constexpr std::size_t kTimed = std::size_t{1} << 20;

void Require(cudaError_t error) {
    boys::cuda::detail::Require(error, "the test");
}

template <typename T> struct OnDevice {
    T* data = nullptr;

    explicit OnDevice(std::size_t count) {
        Require(cudaMalloc(&data, count * sizeof(T)));
    }

    explicit OnDevice(const std::vector<T>& from) : OnDevice(from.size()) {
        Require(cudaMemcpy(data, from.data(), from.size() * sizeof(T), cudaMemcpyHostToDevice));
    }

    OnDevice(const OnDevice&) = delete;

    ~OnDevice() {
        cudaFree(data);
    }

    void To(std::vector<T>& host) const {
        Require(cudaMemcpy(host.data(), data, host.size() * sizeof(T), cudaMemcpyDeviceToHost));
    }
};

// Adds all orders up, so that writing the results takes no part in the time.
template <int kOrder, typename Real, typename Option>
__global__ void SumKernel(boys::device::Tables<Real, Option> tables, const Real* x, Real* out) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    Real f[kOrder + 1];
    boys::device::AllOrders<kOrder>(tables, x[i], f);
    Real sum = 0;

#pragma unroll
    for (int n = 0; n <= kOrder; ++n)
    {
        sum += f[n];
    }

    out[i] = sum;
}

template <int kOrder, typename T, typename Option>
double NsPerArgument(const boys::cuda::Memory<T, Option>& memory,
                     const OnDevice<T>& x,
                     OnDevice<T>& out) {
    using Clock = std::chrono::steady_clock;
    double best = 1e300;

    for (int repeat = 0; repeat < 12; ++repeat)
    {
        constexpr int kLaunches = 8;
        const auto start = Clock::now();

        for (int launch = 0; launch < kLaunches; ++launch)
        {
            SumKernel<kOrder, T, Option>
                <<<static_cast<unsigned>(kTimed / 256), 256>>>(memory.Tables(), x.data, out.data);
        }

        Require(cudaDeviceSynchronize());
        const std::chrono::duration<double, std::nano> took = Clock::now() - start;
        best = std::min(best, took.count() / (kLaunches * static_cast<double>(kTimed)));
    }

    return best;
}

// What every option is compared on: the arguments of all ranges one after the other.
template <typename T> struct Expected {
    std::vector<T> x;
    std::vector<int> n; // an order for each argument
    std::vector<reference::Pair> f; // f[i * kRow + n]
};

template <typename T> Expected<T> Make() {
    Expected<T> e;

    for (const accuracy::Range& range : accuracy::kRanges)
    {
        const accuracy::Samples<T> s = accuracy::Make<T>(range, kPerRange);
        e.x.insert(e.x.end(), s.x.begin(), s.x.end());
        e.f.insert(e.f.end(), s.f.begin(), s.f.end());
    }

    for (std::size_t i = 0; i < e.x.size(); ++i)
    {
        e.n.push_back(static_cast<int>(i % kRow));
    }

    return e;
}

// The errors of one option, and whether the calls write only where they should.
template <typename T, typename Memory> class Check {
public:
    Check(const Expected<T>& expected,
          const OnDevice<T>& x,
          const OnDevice<int>& n,
          OnDevice<T>& values,
          std::vector<accuracy::Worst<T>>& worst) :
        expected_(expected), x_(x), n_(n), values_(values), worst_(worst),
        count_(expected.x.size()) {}

    // Every call. False if one wrote where it should not or is wrong at infinity.
    bool All() {
        using namespace boys;
        const T* const x = x_.data;
        T* const out = values_.data;

        Launch([&] { cuda::AllN<kMaxOrder>(memory_, x, out, count_, ByArgument{}); });
        See([&](std::size_t i, int n) { return i * kRow + n; },
            [](std::size_t, int) { return true; });

        for (const int nmax : {0, 5, 17})
        {
            Launch([&] { cuda::AllN(memory_, nmax, x, out, count_, ByOrder{}); });
            See([&](std::size_t i, int n) { return n * count_ + i; },
                [&](std::size_t, int n) { return n <= nmax; });
            Launch([&] { cuda::FixedN(memory_, nmax, x, out, count_); });
            See([](std::size_t i, int) { return i; },
                [&](std::size_t, int n) { return n == nmax; });
        }

        Launch([&] { cuda::AllN<9>(memory_, x, out, count_, ByOrder{}); });
        See([&](std::size_t i, int n) { return n * count_ + i; },
            [](std::size_t, int n) { return n <= 9; });
        Launch([&] { cuda::AllN<9>(memory_, x, out, count_, ByArgument{12}); });
        See([](std::size_t i, int n) { return i * 12 + n; },
            [](std::size_t, int n) { return n <= 9; });
        Launch([&] { cuda::AllN(memory_, 6, x, out, count_, ByArgument{12}); });
        See([](std::size_t i, int n) { return i * 12 + n; },
            [](std::size_t, int n) { return n <= 6; });
        Launch([&] { cuda::FixedN<7>(memory_, x, out, count_, 3); });
        See([](std::size_t i, int) { return i * 3; }, [](std::size_t, int n) { return n == 7; });
        const auto needed = [&](std::size_t i, int n) { return n <= expected_.n[i]; };
        Launch([&] { cuda::AllNAtOrders(memory_, n_.data, x, out, count_, ByOrder{}); });
        See([&](std::size_t i, int n) { return n * count_ + i; }, needed);
        Launch([&] { cuda::AllNAtOrders(memory_, n_.data, x, out, count_, ByArgument{kRow}); });
        See([](std::size_t i, int n) { return i * kRow + n; }, needed);

        const T infinity = std::numeric_limits<T>::infinity();
        const OnDevice<T> end(std::vector<T>{infinity});
        Launch([&] { cuda::AllN<kMaxOrder>(memory_, end.data, out, 1, ByArgument{}); });

        for (int n = 0; n < kRow; ++n)
        {
            clean_ = clean_ && host_[n] == T(0);
        }

        return clean_;
    }

    const Memory& Tables() const {
        return memory_;
    }

private:
    template <typename Call> void Launch(const Call& call) {
        host_.assign(count_ * kRow, kUntouched);
        Require(cudaMemcpy(
            values_.data, host_.data(), host_.size() * sizeof(T), cudaMemcpyHostToDevice));
        call();
        values_.To(host_);
    }

    // at(i, n) is the place of F_n(x[i]), and written(i, n) says whether the call computes it.
    template <typename At, typename Written> void See(const At& at, const Written& written) {
        std::size_t seen = 0;

        for (std::size_t i = 0; i < count_; ++i)
        {
            for (int n = 0; n < kRow; ++n)
            {
                if (written(i, n))
                {
                    worst_[i / kPerRange].See(host_[at(i, n)], expected_.f[i * kRow + n]);
                    ++seen;
                }
            }
        }

        const auto untouched = std::count(host_.begin(), host_.end(), kUntouched);
        clean_ = clean_ && static_cast<std::size_t>(untouched) == host_.size() - seen;
    }

    static constexpr T kUntouched = T(-7);
    const Expected<T>& expected_;
    const OnDevice<T>& x_;
    const OnDevice<int>& n_;
    OnDevice<T>& values_;
    std::vector<accuracy::Worst<T>>& worst_;
    std::size_t count_;
    Memory memory_;
    std::vector<T> host_;
    bool clean_ = true;
};

// Whether a call throws the exception for wrong parameters.
template <typename Call> bool Refuses(const Call& call) {
    try
    { call(); } catch (const std::invalid_argument&)
    { return true; }

    return false;
}

// What the array calls do with parameters that do not fit, and with no arguments at all.
template <typename T> bool Parameters(int devices) {
    using namespace boys;
    int current = 0;
    Require(cudaGetDevice(&current));
    const cuda::Memory<T> memory;
    const OnDevice<T> x(std::vector<T>{T(1), T(2)});
    const OnDevice<int> n(std::vector<int>{3, 5});
    const std::vector<T> before(2 * kRow, T(-7));
    const OnDevice<T> out(before);
    bool good = memory.Device() == current && memory.Bytes() > 0;
    const auto refused = [&](const char* what, const auto& call) {
        if (!Refuses(call))
        {
            std::printf("not refused: %s\n", what);
            good = false;
        }
    };

    // With and without arguments.
    for (const std::size_t count : {2, 0})
    {
        refused("order 33 in AllN",
                [&] { cuda::AllN(memory, 33, x.data, out.data, count, ByOrder{}); });
        refused("order -1 in AllN",
                [&] { cuda::AllN(memory, -1, x.data, out.data, count, ByArgument{}); });
        refused("a small stride in AllN",
                [&] { cuda::AllN<5>(memory, x.data, out.data, count, ByArgument{5}); });
        refused("order 33 in FixedN", [&] { cuda::FixedN(memory, 33, x.data, out.data, count); });
        refused("stride 0 in FixedN", [&] { cuda::FixedN<5>(memory, x.data, out.data, count, 0); });
        refused("no stride in AllNAtOrders",
                [&] { cuda::AllNAtOrders(memory, n.data, x.data, out.data, count, ByArgument{}); });
    }

    cuda::AllN<5>(memory, x.data, out.data, 0, ByOrder{});
    cuda::AllN(memory, 5, x.data, out.data, 0, ByArgument{});
    cuda::FixedN<5>(memory, x.data, out.data, 0);
    cuda::AllNAtOrders(memory, n.data, x.data, out.data, 0, ByOrder{});
    cuda::AllNAtOrders(memory, n.data, x.data, out.data, 0, ByArgument{kRow});
    Require(cudaDeviceSynchronize());
    std::vector<T> after(before.size());
    out.To(after);

    if (after != before)
    {
        std::puts("a call without arguments has written something");
        good = false;
    }

    if (devices > 1)
    {
        Require(cudaSetDevice((current + 1) % devices));
        refused("another device", [&] { cuda::AllN<5>(memory, x.data, out.data, 2, ByOrder{}); });
        Require(cudaSetDevice(current));
    }

    std::printf("parameters that do not fit, and no arguments: %s\n", good ? "right" : "WRONG");
    return good;
}

template <typename T> bool Run() {
    const Expected<T> expected = Make<T>();
    const OnDevice<T> x(expected.x);
    const OnDevice<int> n(expected.n);
    OnDevice<T> values(expected.x.size() * kRow);
    const OnDevice<T> near(accuracy::Arguments<T>({0.0, 31.0}, kTimed));
    const OnDevice<T> far(accuracy::Arguments<T>({32.0, 106.0}, kTimed));
    const OnDevice<T> any(accuracy::Arguments<T>({0.0, 200.0}, kTimed));
    OnDevice<T> sums(kTimed);
    std::printf(
        "%s, largest relative error for x in, and ns per argument for all orders to 4, 8 and "
        "16 with x in 0-31, and to 8 with x in 32-106 and in 0-200\n%-44s %s |\n",
        sizeof(T) == sizeof(double) ? "fp64" : "fp32",
        "option",
        accuracy::kHeadings);
    bool good = true;

    const auto check = [&]<typename Memory, typename Option>(const char* name) {
        std::vector<accuracy::Worst<T>> worst;

        for (const accuracy::Range& range : accuracy::kRanges)
        {
            worst.emplace_back(options::Bound<Option, T, true>(range.from));
        }

        Check<T, Memory> calls(expected, x, n, values, worst);
        const bool clean = calls.All();
        good = good && clean;
        std::printf("%-44s", name);

        for (const accuracy::Worst<T>& each : worst)
        {
            std::printf(" %8.1e", each.Largest());
            good = good && each.Good();
        }

        const Memory& memory = calls.Tables();
        std::printf(" | %7.3f %7.3f %7.3f %7.3f %7.3f%s\n",
                    NsPerArgument<4>(memory, near, sums),
                    NsPerArgument<8>(memory, near, sums),
                    NsPerArgument<16>(memory, near, sums),
                    NsPerArgument<8>(memory, far, sums),
                    NsPerArgument<8>(memory, any, sums),
                    clean ? "" : "  WRONG PLACE");
        std::fflush(stdout);
    };

    if (BOYS_TEST_FAMILY == 0)
    {
        using Option =
            typename boys::DefaultOption<boys::Target::kCuda, T, boys::Call::kAllN>::Type;
        check.template operator()<boys::cuda::Memory<T>, Option>("the default");
    }

    if constexpr (BOYS_TEST_FAMILY == 0 && boys::OwnDeviceMethod<own::OnlyThere, T>)
    {
        check.template operator()<boys::cuda::Memory<T, own::OnlyThere>, own::OnlyThere>(
            own::OnlyThere::kName);
    }

    boys::ForEachOption<T, boys::Target::kCuda>([&]<typename Option>() {
        check.template operator()<boys::cuda::Memory<T, Option>, Option>(
            boys::NameOf<Option>().c_str());
    });
    return good;
}

} // namespace

int main() {
    int devices = 0;

    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
    {
        std::puts("skipped: no CUDA device");
        return 77;
    }

    try
    {
        cudaDeviceProp device{};
        Require(cudaGetDeviceProperties(&device, 0));
        std::printf("%s\n", device.name);
        const bool parameters = Parameters<double>(devices) && Parameters<float>(devices);
        const bool fp64 = Run<double>();
        const bool fp32 = Run<float>();
        std::puts(parameters && fp64 && fp32 ? "PASS" : "FAIL");
        return parameters && fp64 && fp32 ? 0 : 1;
    } catch (const std::exception& error)
    {
        std::printf("%s\nFAIL\n", error.what());
        return 1;
    }
}
