#pragma once

/// \file
/// Methods of a user's own, for the tests: the plain Taylor sum in the library's function table.

#include <boys/own_method.hpp>
#include <iterator>
#include <type_traits>
#include <vector>

namespace own {

/// F_n(c + t) = sum_k (-t)^k / k! F_(n+k)(c) in an interval of width 1/16 with centre c.
template <typename T>
BOYS_BOTH_SIDES void Taylor(const T* values, int nmax, T x, T* out, std::size_t stride) {
    const int i = static_cast<int>(x * T(16));
    const T* const f = values + static_cast<std::size_t>(i) * boys::kSeriesRow;
    const T minus = (static_cast<T>(i) + T(0.5)) / T(16) - x;

    for (int n = 0; n <= nmax; ++n)
    {
        T sum = f[n + 7];

        for (int k = 7; k > 0; --k)
        {
            sum = sum * minus / static_cast<T>(k) + f[n + k - 1];
        }

        out[static_cast<std::size_t>(n) * stride] = sum;
    }
}

/// Only what a method must have, for the CPU and a device.
struct Least {
    static constexpr const char* kName = "own::Least";
    static constexpr double kEnd = 106.0;

    static void AllOrders(int nmax, double x, double* out) noexcept {
        Taylor(boys::kSeriesTable, nmax, x, out, 1);
    }

    static BOYS_BOTH_SIDES void DeviceAllOrders(
        const double* values, int nmax, double x, double* out, std::size_t stride) {
        Taylor(values, nmax, x, out, stride);
    }

    template <typename T> static std::vector<T> DeviceValues() {
        std::vector<T> values;
        values.reserve(std::size(boys::kSeriesTable));

        for (const double value : boys::kSeriesTable)
        {
            values.push_back(static_cast<T>(value));
        }

        return values;
    }
};

} // namespace own
