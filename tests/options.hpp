#pragma once

/// \file
/// The options one test program goes through with boys::ForEachOption. The file that includes this
/// one defines BOYS_TEST_FAMILY, so that no program has to compile them all: 0 the fits by Horner's
/// rule, 1 split Clenshaw, 2 quotients. The function table is in each.

#include <boys/options.hpp>

#if BOYS_TEST_FAMILY == 0
#include <boys/device_tables/fp64_even_large.hpp>
#include <boys/device_tables/fp64_fine.hpp>
#include <boys/device_tables/fp64_fine_large.hpp>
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

#include "option_bounds.hpp"

#include <algorithm>
#include <boys/every_option.hpp>
#include <cstddef>

namespace options {

/// The proved bound of a fitted option for x < 32, on the CPU and on a CUDA device.
template <typename Option, typename T, bool kDevice> constexpr double FitBound() {
    const auto partition = static_cast<std::size_t>(Option::kPartition);
    const std::size_t family = Option::kRoute == boys::Route::kRational          ? 2
                               : Option::kScheme == boys::Scheme::kSplitClenshaw ? 1
                                                                                 : 0;

    if constexpr (sizeof(T) == sizeof(double))
    {
        const std::size_t way = Option::kPack == boys::Pack::kOrders
                                    ? 0
                                    : 1 + static_cast<std::size_t>(Option::kDivision);
        return kFitBounds[partition][family]
                         [2 * way + static_cast<std::size_t>(Option::kExponential)];
    } else if constexpr (kDevice)
    {
        return kFitBoundsDevice[partition][family];
    } else
    {
        return kFitBoundsF32[partition][family];
    }
}

/// The bound of an option at arguments from \p from on, for the arithmetic of the CPU or of a CUDA
/// device. The function table has one of its own, and from 32 on every option uses it, or the
/// formula for x >= 106. A method of a test's own is held to the guarantee of the library.
template <typename Option, typename T, bool kDevice = false> double Bound(double from) {
    if constexpr (boys::OptionLike<Option>)
    {
        const bool table = Option::kRoute == boys::Route::kFunctionTable || from >= 32.0;
        const bool most = Option::kDigits == boys::Digits::kMost;

        if (!table)
        {
            return FitBound<Option, T, kDevice>();
        }

        if constexpr (kDevice && boys::device_tables::Needed<T, Option>())
        {
            // Orders above the tables are those of the default.
            const bool fine = boys::GridOf<Option>() == boys::Grid::kFine;
            const bool formula =
                fine ? from >= 32.0 : from >= 106.0; // from 60 on with the fine grid
            return formula ? boys::kLargeArgumentBound
                   : fine  ? boys::kFineTableBound
                           : boys::kFunctionTableBound;
        } else if constexpr (sizeof(T) == sizeof(double))
        {
            return from >= 106.0 && !most ? boys::kLargeArgumentBound : boys::kFunctionTableBound;
        } else if constexpr (kDevice)
        {
            return most || from < 106.0 ? boys::kFunctionTableBoundF32 : 6.0e-8;
        } else
        {
            return most || from >= 106.0 ? 6.0e-8 : 6.9e-8;
        }
    } else
    {
        return sizeof(T) == sizeof(double) ? boys::kRelativeBound : boys::kRelativeBoundF32;
    }
}

} // namespace options
