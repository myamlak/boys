/// \file
/// The kernels that the probe measures on a CUDA device. The build compiles this file once for each
/// precision and family of options.

#include "cuda.hpp"

#if BOYS_PROBE_FAMILY == 0
#include <boys/device_tables/fp64_even_large.hpp>
#include <boys/device_tables/fp64_fine.hpp>
#include <boys/device_tables/fp64_fine_large.hpp>
#include <boys/fit_tables/fp32_coarsest_powers.hpp>
#include <boys/fit_tables/fp32_narrow_powers.hpp>
#include <boys/fit_tables/fp32_uniform_powers.hpp>
#include <boys/fit_tables/fp64_coarsest_powers.hpp>
#include <boys/fit_tables/fp64_narrow_powers.hpp>
#include <boys/fit_tables/fp64_uniform_powers.hpp>
#elif BOYS_PROBE_FAMILY == 1
#include <boys/fit_tables/fp32_coarsest_chebyshev.hpp>
#include <boys/fit_tables/fp32_narrow_chebyshev.hpp>
#include <boys/fit_tables/fp32_uniform_chebyshev.hpp>
#include <boys/fit_tables/fp64_coarsest_chebyshev.hpp>
#include <boys/fit_tables/fp64_narrow_chebyshev.hpp>
#include <boys/fit_tables/fp64_uniform_chebyshev.hpp>
#else
#include <boys/fit_tables/fp32_coarsest_quotient.hpp>
#include <boys/fit_tables/fp32_narrow_quotient.hpp>
#include <boys/fit_tables/fp32_uniform_quotient.hpp>
#include <boys/fit_tables/fp64_coarsest_quotient.hpp>
#include <boys/fit_tables/fp64_narrow_quotient.hpp>
#include <boys/fit_tables/fp64_uniform_quotient.hpp>
#endif

#include <boys/every_option.hpp>
#include <chrono>
#include <memory>

namespace {

using boys::Call;
using probe::Block;
using probe::kKnownOrder;
using probe::OtherData;
using probe::Work;
using Real = BOYS_PROBE_REAL;
using Arrays = probe::Arrays<Real>;

// A kernel that needs one order for each of its threads.
template <typename Option>
__global__ void SingleKernel(boys::device::Tables<Real, Option> tables,
                             OtherData other,
                             [[maybe_unused]] int n,
                             const Real* x,
                             Real* out,
                             std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (i < count)
    {
        const Real before = static_cast<Real>(probe::ReadOtherData(other, i));

        if constexpr (kKnownOrder >= 0)
        {
            out[i] = before + boys::device::Single<kKnownOrder>(tables, x[i]);
        } else
        {
            out[i] = before + boys::device::Single(tables, n, x[i]);
        }
    }
}

// A kernel that needs all orders and goes on computing with them: it adds them up.
template <typename Option>
__global__ void AllOrdersKernel(boys::device::Tables<Real, Option> tables,
                                OtherData other,
                                [[maybe_unused]] int nmax,
                                const Real* x,
                                Real* out,
                                std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (i < count)
    {
        Real sum = static_cast<Real>(probe::ReadOtherData(other, i));

        if constexpr (kKnownOrder >= 0)
        {
            Real f[kKnownOrder + 1];
            boys::device::AllOrders<kKnownOrder>(tables, x[i], f);

#pragma unroll
            for (int n = 0; n <= kKnownOrder; ++n)
            {
                sum += f[n];
            }
        } else
        {
            Real f[boys::kMaxOrder + 1];
            boys::device::AllOrders(tables, nmax, x[i], f);

            for (int n = 0; n <= nmax; ++n)
            {
                sum += f[n];
            }
        }

        out[i] = sum;
    }
}

template <Call kCall, typename Option>
void Start(const Work& work,
           const Block& block,
           const boys::cuda::Memory<Real, Option>& memory,
           const Arrays& arrays) {
    const std::size_t count = block.count;
    const Real* const x = arrays.x.Data() + block.begin;
    Real* const out = arrays.out.Data();
    const dim3 blocks = boys::cuda::detail::BlocksFor(count);
    constexpr int kThreads = boys::cuda::detail::kBlock;

    if constexpr (kCall == Call::kSingle)
    {
        SingleKernel<Option>
            <<<blocks, kThreads>>>(memory.Tables(), arrays.Other(), block.order, x, out, count);
    } else if constexpr (kCall == Call::kAllOrders)
    {
        AllOrdersKernel<Option>
            <<<blocks, kThreads>>>(memory.Tables(), arrays.Other(), block.order, x, out, count);
    } else if constexpr (kCall == Call::kFixedN)
    {
        if constexpr (kKnownOrder >= 0)
        {
            boys::cuda::FixedN<kKnownOrder>(memory, x, out, count);
        } else
        {
            boys::cuda::FixedN(memory, block.order, x, out, count);
        }
    } else if constexpr (kCall == Call::kAllN)
    {
        const auto in = [&](auto layout) {
            if constexpr (kKnownOrder >= 0)
            {
                boys::cuda::AllN<kKnownOrder>(memory, x, out, count, layout);
            } else
            {
                boys::cuda::AllN(memory, block.order, x, out, count, layout);
            }
        };

        if (work.byArgument)
        {
            in(boys::ByArgument{});
        } else
        {
            in(boys::ByOrder{});
        }
    } else
    {
        const int* const n = arrays.mixedOrders.Data() + block.begin;

        if (work.byArgument)
        {
            const std::size_t row = static_cast<std::size_t>(block.order) + 1;
            boys::cuda::AllNAtOrders(memory, n, x, out, count, boys::ByArgument{row});
        } else
        {
            boys::cuda::AllNAtOrders(memory, n, x, out, count, boys::ByOrder{});
        }
    }
}

template <Call kCall, typename Option>
double Run(const Work& work, const boys::cuda::Memory<Real, Option>& memory, const Arrays& arrays) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();

    for (const Block& block : work.blocks)
    {
        Start<kCall, Option>(work, block, memory, arrays);
    }

    probe::Require(cudaDeviceSynchronize());
    const std::chrono::duration<double, std::nano> took = Clock::now() - start;
    return took.count() / static_cast<double>(work.x.size());
}

// The tables of an option on the device, once for all calls.
template <typename Option> std::shared_ptr<const boys::cuda::Memory<Real, Option>> SharedMemory() {
    static std::weak_ptr<const boys::cuda::Memory<Real, Option>> known;
    auto memory = known.lock();

    if (!memory)
    {
        memory = std::make_shared<const boys::cuda::Memory<Real, Option>>();
        known = memory;
    }

    return memory;
}

template <Call kCall, typename Option>
void AddOne(const Work& work,
            const std::shared_ptr<const Arrays>& arrays,
            std::vector<probe::Candidate>& candidates,
            const std::string& name,
            const std::string& code,
            const std::string& header,
            std::size_t tableBytes) {
    const auto memory = SharedMemory<Option>();
    candidates.push_back(
        {kCall,
         sizeof(Real) == sizeof(double),
         name,
         code,
         header,
         tableBytes,
         [&work, memory, arrays] { return Run<kCall, Option>(work, *memory, *arrays); }});
}

template <Call kCall>
void Add(const Work& work,
         const std::shared_ptr<const Arrays>& arrays,
         std::vector<probe::Candidate>& candidates) {
    boys::ForEachOption<Real, boys::Target::kCuda, kCall>([&]<typename Option>() {
        constexpr bool kTable = Option::kRoute == boys::Route::kFunctionTable;

        // Every file sees the function table. The first one measures it.
        if constexpr (!kTable || BOYS_PROBE_FAMILY == 0)
        {
            std::size_t bytes = probe::kFunctionTableBytes<Real>;

            if constexpr (!kTable)
            {
                bytes = sizeof(boys::fit_tables::For<Real, Option>::kValues);
            } else if constexpr (boys::device_tables::Needed<Real, Option>())
            {
                // The rows for large x of the even grid come in addition to the function table.
                bytes = (boys::GridOf<Option>() == boys::Grid::kEven ? bytes : 0) +
                        boys::device_tables::Values<Option>().size() * sizeof(double);
            }

            AddOne<kCall, Option>(work,
                                  arrays,
                                  candidates,
                                  boys::NameOf<Option>(),
                                  boys::CodeOf<Option>(),
                                  boys::HeaderOf<Real, Option>(),
                                  bytes);
        }
    });

#if defined(BOYS_PROBE_METHODS) && BOYS_PROBE_FAMILY == 0
    BoysProbeMethods::ForEach([&]<typename Method>() {
        if constexpr (boys::OwnDeviceMethod<Method, Real>)
        {
            AddOne<kCall, Method>(work,
                                  arrays,
                                  candidates,
                                  Method::kName,
                                  Method::kName,
                                  probe::kMethodsHeader,
                                  probe::TableBytesOf<Method>());
        }
    });
#endif
}

} // namespace

void BOYS_PROBE_REGISTER(const Work& work, std::vector<probe::Candidate>& candidates) {
    const auto arrays = std::make_shared<const Arrays>(work);
    Add<Call::kSingle>(work, arrays, candidates);
    Add<Call::kAllOrders>(work, arrays, candidates);
    Add<Call::kFixedN>(work, arrays, candidates);
    Add<Call::kAllN>(work, arrays, candidates);
    Add<Call::kAllNAtOrders>(work, arrays, candidates);
}
