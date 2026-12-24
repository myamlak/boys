/// \file
/// The loops that the probe measures on the CPU. The build compiles this file once for each
/// precision and family of options, with the program's own compiler options.

#include "cpu.hpp"

#if BOYS_PROBE_FAMILY == 0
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
using probe::Work;
using Real = BOYS_PROBE_REAL;

// The arguments in this precision and room for the results, which all options share.
struct Arrays {
    std::vector<Real> x;
    std::vector<Real> out;
};

template <Call kCall, typename Option>
void Compute(const Work& work, const Block& block, const Real* x, Real* out) {
    const std::size_t count = block.count;
    [[maybe_unused]] const std::size_t row = static_cast<std::size_t>(block.order) + 1;

    if constexpr (kCall == Call::kSingle)
    {
        for (std::size_t i = 0; i < count; ++i)
        {
            if constexpr (kKnownOrder >= 0)
            {
                out[i] = boys::Single<kKnownOrder, Option>(x[i]);
            } else
            {
                out[i] = boys::Single<Option>(block.order, x[i]);
            }
        }
    } else if constexpr (kCall == Call::kAllOrders)
    {
        for (std::size_t i = 0; i < count; ++i)
        {
            if constexpr (kKnownOrder >= 0)
            {
                boys::AllOrders<kKnownOrder, Option>(x[i], out + i * row);
            } else
            {
                boys::AllOrders<Option>(block.order, x[i], out + i * row);
            }
        }
    } else if constexpr (kCall == Call::kFixedN)
    {
        if constexpr (kKnownOrder >= 0)
        {
            boys::FixedN<kKnownOrder, Option>(x, out, count);
        } else
        {
            boys::FixedN<Option>(block.order, x, out, count);
        }
    } else if constexpr (kCall == Call::kAllN)
    {
        const auto in = [&](auto layout) {
            if constexpr (kKnownOrder >= 0)
            {
                boys::AllN<kKnownOrder, Option>(x, out, count, layout);
            } else
            {
                boys::AllN<Option>(block.order, x, out, count, layout);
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
        const int* const n = work.mixedOrders.data() + block.begin;

        if (work.byArgument)
        {
            boys::AllNAtOrders<Option>(n, x, out, count, boys::ByArgument{row});
        } else
        {
            boys::AllNAtOrders<Option>(n, x, out, count, boys::ByOrder{});
        }
    }
}

template <Call kCall, typename Option> double Run(const Work& work, Arrays& arrays) {
    using Clock = std::chrono::steady_clock;
    const auto compute = [&](const Block& block) {
        Compute<kCall, Option>(work, block, arrays.x.data() + block.begin, arrays.out.data());
    };
    std::chrono::duration<double, std::nano> took{};

    if (work.otherData == 0)
    {
        const auto start = Clock::now();

        for (const Block& block : work.blocks)
        {
            compute(block);
        }

        took = Clock::now() - start;
    } else
    {
        for (const Block& block : work.blocks)
        {
            probe::ReadOtherData(work.otherData);
            const auto start = Clock::now();
            compute(block);
            took += Clock::now() - start;
        }
    }

    return took.count() / static_cast<double>(work.x.size());
}

template <Call kCall, typename Option>
void AddOne(const Work& work,
            const std::shared_ptr<Arrays>& arrays,
            std::vector<probe::Candidate>& candidates,
            const std::string& name,
            const std::string& code,
            const std::string& header,
            std::size_t tableBytes) {
    candidates.push_back(
        {kCall, sizeof(Real) == sizeof(double), name, code, header, tableBytes, [&work, arrays] {
             return Run<kCall, Option>(work, *arrays);
         }});
}

template <Call kCall>
void Add(const Work& work,
         const std::shared_ptr<Arrays>& arrays,
         std::vector<probe::Candidate>& candidates) {
    boys::ForEachOption<Real, boys::Target::kCpu, kCall>([&]<typename Option>() {
        constexpr bool kTable = Option::kRoute == boys::Route::kFunctionTable;

        // Every file sees the function table. The first one measures it.
        if constexpr (!kTable || BOYS_PROBE_FAMILY == 0)
        {
            std::size_t bytes = probe::kFunctionTableBytes<double>;

            if constexpr (!kTable)
            {
                bytes = sizeof(boys::fit_tables::For<Real, Option>::kValues);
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
        if constexpr (boys::OwnMethod<Method, Real>)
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
    std::size_t largest = 0;

    for (const Block& block : work.blocks)
    {
        largest = block.count > largest ? block.count : largest;
    }

    const auto arrays = std::make_shared<Arrays>(
        Arrays{work.Arguments<Real>(), std::vector<Real>(largest * probe::kOrders)});
    Add<Call::kSingle>(work, arrays, candidates);
    Add<Call::kAllOrders>(work, arrays, candidates);
    Add<Call::kFixedN>(work, arrays, candidates);
    Add<Call::kAllN>(work, arrays, candidates);
    Add<Call::kAllNAtOrders>(work, arrays, candidates);
}

#if BOYS_PROBE_FAMILY == 0 && defined(BOYS_PROBE_NAMES_THE_SET)
const char* probe::CompiledFor() {
    return BOYS_AVX512  ? "AVX-512"
           : BOYS_AVX2  ? "AVX2"
           : BOYS_NEON  ? "NEON"
           : BOYS_FUSED ? "the baseline with fused multiply-add"
                        : "the baseline only";
}
#endif
