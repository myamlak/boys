#pragma once

/// \file
/// The arguments of the accuracy tests, and F_n at each of them.

#include "reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <vector>

namespace samples {

inline constexpr int kRow = reference::kTop + 1;

/// The ranges of x that a test reports on. The code has limits at 32, 106 and 2^31.
struct Range {
    double from;
    double to;
};

inline constexpr Range kRanges[] = {
    {0.0, 2.0}, {2.0, 12.0}, {12.0, 32.0}, {32.0, 106.0}, {106.0, 1e4}, {1e4, 1e30}};

/// The headings of a report's columns, eight characters for each range.
inline constexpr const char* kHeadings = "     0-2     2-12    12-32   32-106  106-1e4 1e4-1e30";

/// Arguments and what the library should return for them.
template <typename T> struct Samples {
    std::vector<T> x;
    std::vector<reference::Pair> f; ///< f[i * kRow + n] = F_n(x[i])
};

/// \p count arguments: random ones, and in the first half the ends of the intervals of every
/// option, each with its neighbours in
/// the range.
template <typename T> std::vector<T> Arguments(Range range, std::size_t count) {
    std::mt19937_64 random(20261224);
    const bool far = range.from >= 106.0;
    std::uniform_real_distribution<double> any(far ? std::log(range.from) : range.from,
                                               far ? std::log(range.to) : range.to);
    std::vector<T> x(count);

    for (T& each : x)
    {
        each = static_cast<T>(far ? std::exp(any(random)) : any(random));
    }

    std::size_t at = 0;
    double edge = range.from;

    while (edge <= range.to && at + 3 <= count / 2)
    {
        const T e = static_cast<T>(edge);
        x[at++] = e;
        x[at++] = e > T(0) ? std::nextafter(e, std::numeric_limits<T>::max())
                           : std::numeric_limits<T>::denorm_min();
        x[at++] = edge > range.from ? std::nextafter(e, T(0)) : e;
        // Every sixteenth where there are intervals, and every power of two beyond.
        edge = far ? std::exp2(std::floor(std::log2(edge)) + 1.0) : edge + 1.0 / 16.0;
    }

    return x;
}

/// The same with F_n of each.
template <typename T> Samples<T> Make(Range range, std::size_t count) {
    Samples<T> s{Arguments<T>(range, count), std::vector<reference::Pair>(count * kRow)};

    for (std::size_t i = 0; i < count; ++i)
    {
        reference::Pair f[kRow];
        reference::AllOrders(static_cast<double>(s.x[i]), f);
        std::copy(f, f + kRow, s.f.begin() + static_cast<std::ptrdiff_t>(i * kRow));
    }

    return s;
}

/// The largest error met and whether all are allowed. Values below the normal numbers are left out,
/// where no relative bound holds.
template <typename T> class Worst {
public:
    explicit Worst(double bound) : bound_(bound) {}

    void See(T value, reference::Pair f) {
        if (f.high >= static_cast<double>(std::numeric_limits<T>::min()))
        {
            const double error = reference::Error(static_cast<double>(value), f);
            worst_ = std::max(worst_, error);
            good_ = good_ && error <= bound_; // false for a NaN, too
        }
    }

    double Largest() const {
        return worst_;
    }

    bool Good() const {
        return good_;
    }

private:
    double bound_;
    double worst_ = 0.0;
    bool good_ = true;
};

} // namespace samples
