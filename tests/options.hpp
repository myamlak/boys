#pragma once

/// \file
/// The options one test program goes through with boys::ForEachOption. The file that includes this
/// one defines BOYS_TEST_FAMILY, so that no program has to compile them all: 0 the fits by Horner's
/// rule, 1 split Clenshaw, 2 quotients. The function table is in each.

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

#include <boys/every_option.hpp>

namespace options {

/// The bound the library states for an option at arguments from \p from on. The function table has
/// a smaller one, and from 32 on every option uses it, or the formula for x >= 106. A method of a
/// test's own is held to the bound of an option.
template <typename Option, typename T> double Bound(double from) {
    bool table = from >= 106.0;
    bool most = false;

    if constexpr (boys::OptionLike<Option>)
    {
        table = Option::kRoute == boys::Route::kFunctionTable || from >= 32.0;
        most = Option::kDigits == boys::Digits::kMost;
    }

    if constexpr (sizeof(T) == sizeof(double))
    {
        return !table                   ? boys::kRelativeBound
               : from >= 106.0 && !most ? boys::kLargeArgumentBound
                                        : boys::kFunctionTableBound;
    } else
    {
        return table ? boys::kFunctionTableBoundF32 : boys::kRelativeBoundF32;
    }
}

} // namespace options
