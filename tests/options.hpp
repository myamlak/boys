#pragma once

/// \file
/// Goes through every option, for the tests and the probes. The file that includes it defines
/// BOYS_TEST_FAMILY, 0 to 2, so that one program does not have to compile them all:
/// 0 the function table and the fits by Horner's rule, 1 split Clenshaw, 2 quotients.

#include <boys/options.hpp>

#if BOYS_TEST_FAMILY == 0
#include <boys/fit_tables/fp32_coarsest_powers.hpp>
#include <boys/fit_tables/fp32_narrow_powers.hpp>
#include <boys/fit_tables/fp32_uniform_powers.hpp>
#include <boys/fit_tables/fp64_coarsest_powers.hpp>
#include <boys/fit_tables/fp64_narrow_powers.hpp>
#include <boys/fit_tables/fp64_uniform_powers.hpp>
#elif BOYS_TEST_FAMILY == 1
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

#include <string>

namespace options {

template <typename Option> std::string Name() {
    using namespace boys;

    if (Option::kRoute == Route::kFunctionTable)
    {
        return "function table";
    }

    std::string s = Option::kPartition == Partition::kUniform  ? "uniform "
                    : Option::kPartition == Partition::kNarrow ? "narrow "
                                                               : "coarsest ";
    s += Option::kRoute == Route::kRational          ? "rational"
         : Option::kScheme == Scheme::kSplitClenshaw ? "split-clenshaw"
                                                     : "horner";
    s += Option::kPack == Pack::kOrders ? " orders" : " arguments";

    if (Option::kPartition != Partition::kUniform)
    {
        if (Option::kPack == Pack::kArguments)
        {
            s += Option::kDivision == Division::kExact        ? " exact"
                 : Option::kDivision == Division::kReciprocal ? " reciprocal"
                                                              : " refined";
        }

        s += Option::kExponential == Exponential::kLibrary ? " library-exp" : " fast-exp";
    }

    return s;
}

/// The bound the library states for an option at arguments from \p from on. The function table has
/// a smaller one, and from 32 on every option uses it.
template <typename Option, typename T> double Bound(double from) {
    const bool table = Option::kRoute == boys::Route::kFunctionTable || from >= 32.0;

    if constexpr (sizeof(T) == sizeof(double))
    {
        return table ? boys::kFunctionTableBound : boys::kRelativeBound;
    } else
    {
        return table ? boys::kFunctionTableBoundF32 : boys::kRelativeBoundF32;
    }
}

/// Calls run.template operator()<Option>() for each option of one partition that differs from the
/// others: settings that change nothing for an option are left at their defaults.
template <boys::Route kRoute, boys::Partition kPartition, boys::Scheme kScheme, typename Run>
void EachOfPartition(const Run& run, bool device) {
    using namespace boys;
    using Orders = Option<kRoute, kPartition, kScheme, Pack::kOrders>;
    using Arguments = WithPack<Pack::kArguments, Orders>;
    run.template operator()<Orders>();
    run.template operator()<Arguments>();

    if constexpr (kPartition != Partition::kUniform)
    {
        run.template operator()<WithDivision<Division::kExact, Arguments>>();
        run.template operator()<WithDivision<Division::kRefinedReciprocal, Arguments>>();

        // A device has one exponential.
        if (!device)
        {
            using Library = WithExponential<Exponential::kLibrary, Arguments>;
            run.template operator()<WithExponential<Exponential::kLibrary, Orders>>();
            run.template operator()<Library>();
            run.template operator()<WithDivision<Division::kExact, Library>>();
            run.template operator()<WithDivision<Division::kRefinedReciprocal, Library>>();
        }
    }
}

template <boys::Route kRoute, boys::Scheme kScheme, typename Run>
void EachOfRoute(const Run& run, bool device) {
    using boys::Partition;
    EachOfPartition<kRoute, Partition::kUniform, kScheme>(run, device);
    EachOfPartition<kRoute, Partition::kNarrow, kScheme>(run, device);
    EachOfPartition<kRoute, Partition::kCoarsest, kScheme>(run, device);
}

template <int kFamily, typename Run> void EachOption(const Run& run, bool device = false) {
    using namespace boys;

    if constexpr (kFamily == 0)
    {
        run.template operator()<FunctionTable>();
        EachOfRoute<Route::kChebyshev, Scheme::kHorner>(run, device);
    } else if constexpr (kFamily == 1)
    {
        EachOfRoute<Route::kChebyshev, Scheme::kSplitClenshaw>(run, device);
    } else
    {
        EachOfRoute<Route::kRational, Scheme::kHorner>(run, device);
    }
}

} // namespace options
