#pragma once

/// \file
/// The tables of \c Grid::kFine and \c LargeArguments::kTable, for double precision on a CUDA
/// device. The headers in boys/device_tables/ define them, and a program includes the one its
/// option needs.

#include "boys/options.hpp"

#include <concepts>
#include <cstddef>
#include <iterator>
#include <vector>

/// \cond
namespace boys::device_tables {

// The tables of a grid and a way for large x, which the headers define.
template <Grid kGrid, LargeArguments kLargeArguments> struct Of;

// Whether an option has tables of its own in this precision.
template <typename Real, typename Option> consteval bool Needed() {
    if constexpr (OptionLike<Option> && std::same_as<Real, double>)
    {
        return Option::kRoute == Route::kFunctionTable &&
               (GridOf<Option>() != Grid::kEven ||
                LargeArgumentsOf<Option>() != LargeArguments::kFormula);
    } else
    {
        return false;
    }
}

template <typename Option>
using For = typename Of<GridOf<Option>(), LargeArgumentsOf<Option>()>::Type;

template <typename Option>
concept Included = requires { typename For<Option>; };

// The points of the fine grid are c = z - kOffset, where z is a double with kBits bits behind the
// leading one. The upper half of z, without the bits that are zero, is its key.
inline constexpr int kFineRow = 13;
inline constexpr int kFineSteps = 4;
inline constexpr int kFineBits = 11;
inline constexpr double kFineOffset = 8.0;
inline constexpr double kFineEnd = 60.0;

// Rows for large x are for u from 106 / 4 on, and x = 4^k u.
inline constexpr double kLargeStart = 26.5;
inline constexpr int kEvenLargeRow = 32;
inline constexpr int kEvenLargeFirst = 424; // the interval of kLargeStart

// The key of a point.
consteval int KeyOf(double point) {
    double z = point + kFineOffset;
    int exponent = 0;

    for (; z >= 2.0; z /= 2.0)
    {
        ++exponent;
    }

    return ((1023 + exponent) << kFineBits) + static_cast<int>((z - 1.0) * (1 << kFineBits));
}

inline constexpr int kFineFirstKey = KeyOf(0.0);
inline constexpr int kFineLargeKey = KeyOf(kLargeStart);
// How many rows stand before those for large x.
inline constexpr int kFineRows = KeyOf(kFineEnd) - kFineFirstKey + 1;

/// What goes to the device: the rows for small x of a grid that is not the function table's, and
/// then the rows for large x.
template <typename Option> std::vector<double> Values() {
    using Table = For<Option>;
    std::vector<double> values;

    if constexpr (GridOf<Option>() == Grid::kFine)
    {
        static_assert(std::size(Table::kValues) == std::size_t{kFineRows} * kFineRow);
        values.assign(std::begin(Table::kValues), std::end(Table::kValues));
    }

    if constexpr (LargeArgumentsOf<Option>() == LargeArguments::kTable)
    {
        values.insert(values.end(), std::begin(Table::kLargeValues), std::end(Table::kLargeValues));
    }

    return values;
}

} // namespace boys::device_tables

/// \endcond
