#pragma once

/// \file
/// Goes through the options, for a program that compares them, such as the option probe. It visits
/// the function table and every option whose coefficients the file has included, so
/// boys/all_options.hpp together with this header visits them all:
/// \code
/// boys::ForEachOption<double, boys::Target::kCpu>([&]<typename Option>() {
///     std::printf("%s: %f ns\n", boys::NameOf<Option>().c_str(), TimeOfMyLoop<Option>());
/// });
/// \endcode

#include "boys/device_tables.hpp"
#include "boys/fits.hpp"
#include "boys/options.hpp"

#include <concepts>
#include <string>

namespace boys {

/// An option in a few words, without the settings that mean nothing for it.
template <OptionLike Option> std::string NameOf() {
    if constexpr (Option::kRoute == Route::kFunctionTable)
    {
        std::string s = "function table";
        s += GridOf<Option>() == Grid::kFine ? ", fine grid" : "";
        s += LargeArgumentsOf<Option>() == LargeArguments::kTable ? ", table for large x" : "";
        s += Option::kDigits == Digits::kMost ? ", most digits" : "";
        return s;
    } else
    {
        std::string s = Option::kPartition == Partition::kUniform  ? "uniform"
                        : Option::kPartition == Partition::kNarrow ? "narrow"
                                                                   : "coarsest";
        s += Option::kRoute == Route::kRational          ? " rational"
             : Option::kScheme == Scheme::kSplitClenshaw ? " split-clenshaw"
                                                         : " horner";
        s += Option::kPack == Pack::kOrders ? " orders" : " arguments";

        if constexpr (Option::kPartition != Partition::kUniform)
        {
            if constexpr (Option::kPack == Pack::kArguments)
            {
                s += Option::kDivision == Division::kExact        ? " exact"
                     : Option::kDivision == Division::kReciprocal ? " reciprocal"
                                                                  : " refined";
            }

            s += Option::kExponential == Exponential::kLibrary ? " library-exp" : " fast-exp";
        }

        if constexpr (Option::kDigits == Digits::kMost)
        {
            s += " most-digits";
        }

        return s;
    }
}

/// The name of your own method (boys/own_method.hpp).
template <typename Method>
    requires(!OptionLike<Method>)
std::string NameOf() {
    return Method::kName;
}

/// An option as C++ code.
template <OptionLike Option> std::string CodeOf() {
    if constexpr (Option::kRoute == Route::kFunctionTable)
    {
        std::string s =
            Option::kDigits == Digits::kMost ? "boys::MostDigits" : "boys::FunctionTable";

        if constexpr (GridOf<Option>() == Grid::kFine)
        {
            s = "boys::WithGrid<boys::Grid::kFine, " + s + ">";
        }

        if constexpr (LargeArgumentsOf<Option>() == LargeArguments::kTable)
        {
            s = "boys::WithLargeArguments<boys::LargeArguments::kTable, " + s + ">";
        }

        return s;
    } else
    {
        std::string s = "boys::Option<boys::Route::";
        s += Option::kRoute == Route::kRational ? "kRational" : "kChebyshev";
        s += ", boys::Partition::";
        s += Option::kPartition == Partition::kUniform  ? "kUniform"
             : Option::kPartition == Partition::kNarrow ? "kNarrow"
                                                        : "kCoarsest";
        s += ", boys::Scheme::";
        s += Option::kScheme == Scheme::kSplitClenshaw ? "kSplitClenshaw" : "kHorner";
        s += ", boys::Pack::";
        s += Option::kPack == Pack::kOrders ? "kOrders" : "kArguments";
        s += ", boys::Division::";
        s += Option::kDivision == Division::kExact        ? "kExact"
             : Option::kDivision == Division::kReciprocal ? "kReciprocal"
                                                          : "kRefinedReciprocal";
        s += ", boys::Exponential::";
        s += Option::kExponential == Exponential::kLibrary ? "kLibrary" : "kFast";
        s += Option::kDigits == Digits::kMost ? ", boys::Digits::kMost>" : ">";
        return s;
    }
}

/// The header with an option's coefficients, such as "boys/fit_tables/fp64_narrow_powers.hpp". It
/// is empty for the function table, which needs none unless it has a grid or a way for large x of
/// its own.
template <Value Real, OptionLike Option> std::string HeaderOf() {
    if constexpr (device_tables::Needed<Real, Option>())
    {
        constexpr bool kLarge = LargeArgumentsOf<Option>() == LargeArguments::kTable;
        return GridOf<Option>() == Grid::kEven ? "boys/device_tables/fp64_even_large.hpp"
               : kLarge                        ? "boys/device_tables/fp64_fine_large.hpp"
                                               : "boys/device_tables/fp64_fine.hpp";
    } else if constexpr (Option::kRoute == Route::kFunctionTable)
    {
        return "";
    } else
    {
        std::string s = "boys/fit_tables/";
        s += std::same_as<Real, double> ? "fp64_" : "fp32_";
        s += Option::kPartition == Partition::kUniform  ? "uniform_"
             : Option::kPartition == Partition::kNarrow ? "narrow_"
                                                        : "coarsest_";
        s += Option::kRoute == Route::kRational          ? "quotient.hpp"
             : Option::kScheme == Scheme::kSplitClenshaw ? "chebyshev.hpp"
                                                         : "powers.hpp";
        return s;
    }
}

/// \cond
namespace detail {

template <Value Real, Target kTarget, Call kCall, OptionLike Orders, typename Visit>
void ForEachAround(Visit&& visit) {
    if constexpr (fit_tables::Included<Real, Orders>)
    {
        // A call for one order has no recursion, and its vectors always hold arguments.
        constexpr bool kOneOrder = kCall == Call::kSingle || kCall == Call::kFixedN;
        constexpr bool kExponentialToo = Orders::kPartition != Partition::kUniform;
        constexpr bool kLibraryToo = kExponentialToo && kTarget == Target::kCpu;
        using Arguments = WithPack<Pack::kArguments, Orders>;
        visit.template operator()<Orders>();

        if constexpr (kLibraryToo)
        {
            visit.template operator()<WithExponential<Exponential::kLibrary, Orders>>();
        }

        if constexpr (!kOneOrder)
        {
            visit.template operator()<Arguments>();

            if constexpr (kExponentialToo)
            {
                visit.template operator()<WithDivision<Division::kExact, Arguments>>();
                visit.template operator()<WithDivision<Division::kRefinedReciprocal, Arguments>>();
            }

            if constexpr (kLibraryToo)
            {
                using Library = WithExponential<Exponential::kLibrary, Arguments>;
                visit.template operator()<Library>();
                visit.template operator()<WithDivision<Division::kExact, Library>>();
                visit.template operator()<WithDivision<Division::kRefinedReciprocal, Library>>();
            }
        }
    }
}

template <Value Real, Target kTarget, Call kCall, Route kRoute, Scheme kScheme, typename Visit>
void ForEachPartition(Visit&& visit) {
    ForEachAround<Real, kTarget, kCall, Option<kRoute, Partition::kUniform, kScheme>>(visit);
    ForEachAround<Real, kTarget, kCall, Option<kRoute, Partition::kNarrow, kScheme>>(visit);
    ForEachAround<Real, kTarget, kCall, Option<kRoute, Partition::kCoarsest, kScheme>>(visit);
}

template <OptionLike Option, typename Visit> void ForDeviceTables(Visit&& visit) {
    if constexpr (device_tables::Included<Option>)
    {
        visit.template operator()<Option>();
    }
}

} // namespace detail

/// \endcond

/// Calls `visit.template operator()<Option>()` for each option that is computed in a way of its
/// own. Settings that change nothing are left at their defaults, and \c Digits::kMost is visited
/// with the function table alone.
///
/// \tparam Real    \c double or \c float
/// \tparam kTarget where the calls run
/// \tparam kCall   the kind of call. For \c kSingle and \c kFixedN fewer options differ
/// \param visit    usually a lambda, `[&]<typename Option>() { ... }`
template <Value Real, Target kTarget, Call kCall = Call::kAllN, typename Visit>
void ForEachOption(Visit&& visit) {
    visit.template operator()<FunctionTable>();

    if constexpr (std::same_as<Real, double> || kTarget == Target::kCpu)
    {
        visit.template operator()<MostDigits>();
    }

    if constexpr (std::same_as<Real, double> && kTarget == Target::kCuda)
    {
        using Fine = WithGrid<Grid::kFine>;
        detail::ForDeviceTables<Fine>(visit);
        detail::ForDeviceTables<WithLargeArguments<LargeArguments::kTable>>(visit);
        detail::ForDeviceTables<WithLargeArguments<LargeArguments::kTable, Fine>>(visit);
    }

    detail::ForEachPartition<Real, kTarget, kCall, Route::kChebyshev, Scheme::kHorner>(visit);
    detail::ForEachPartition<Real, kTarget, kCall, Route::kChebyshev, Scheme::kSplitClenshaw>(
        visit);
    detail::ForEachPartition<Real, kTarget, kCall, Route::kRational, Scheme::kHorner>(visit);
}

} // namespace boys
