#pragma once

/// \file
/// Measures how accurate a method is, one of the library's options or your own:
/// \code
/// const auto report = boys::accuracy::Of<Mine, double>();
/// std::fputs(report.Text().c_str(), stdout);   // the largest error for each range of x
/// return report.Worst() <= 1e-13 ? 0 : 1;
/// \endcode
/// Any other function, such as one of another library, goes through \c OfFunction. The errors are
/// relative to F_n(x) itself and come from comparing with boys/reference.hpp. A measured error is
/// not a proof: it is the largest of those met.

#include "boys/boys.hpp"
#include "boys/reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <iterator>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

/// Measuring the errors of an option, a user-defined method or any other function.
namespace boys::accuracy {

/// Orders in a row of \c Samples::f.
inline constexpr int kRow = reference::kTop + 1;

/// The ranges of x that a report distinguishes. The code has limits at 32, 106 and 2^31.
struct Range {
    double from; ///< the smallest x
    double to; ///< the end, which is not in the range unless it equals \c from
};

/// The ranges a report has if none are given.
inline constexpr Range kRanges[] = {
    {0.0, 2.0}, {2.0, 12.0}, {12.0, 32.0}, {32.0, 106.0}, {106.0, 1e4}, {1e4, 1e30}};

/// The headings of a report's columns, eight characters for each range.
inline constexpr const char* kHeadings = "     0-2     2-12    12-32   32-106  106-1e4 1e4-1e30";

/// Arguments and what the library should return for them.
template <typename T> struct Samples {
    std::vector<T> x; ///< the arguments
    std::vector<reference::Pair> f; ///< f[i * kRow + n] = F_n(x[i])
};

/// \p count arguments. In the first half are the ends of the intervals of every option, each with
/// its two neighbours in the range, as far as they fit; the others are random.
template <typename T> std::vector<T> Arguments(Range range, std::size_t count) {
    std::mt19937_64 random(20261224);
    const bool decades = range.from >= 106.0;
    std::uniform_real_distribution<double> any(decades ? std::log(range.from) : range.from,
                                               decades ? std::log(range.to) : range.to);
    std::vector<T> x(count);

    for (T& each : x)
    {
        each = static_cast<T>(decades ? std::exp(any(random)) : any(random));

        if (static_cast<double>(each) >= range.to && range.from < range.to)
        {
            each = std::nextafter(static_cast<T>(range.to), T(0));
        }
    }

    std::size_t at = 0;
    double edge = range.from;

    while (edge <= range.to && at + 3 <= count / 2)
    {
        const T e = static_cast<T>(edge);
        const T below = edge > range.from ? std::nextafter(e, T(0)) : e;
        const T above = e > T(0) ? std::nextafter(e, (std::numeric_limits<T>::max)())
                                 : std::numeric_limits<T>::denorm_min();
        const bool last = edge >= range.to && range.from < range.to;
        x[at++] = below;
        x[at++] = last ? below : e;
        x[at++] = last ? below : above;
        // Every sixteenth where there are intervals, and every power of two beyond.
        edge = decades ? std::exp2(std::floor(std::log2(edge)) + 1.0) : edge + 1.0 / 16.0;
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
    /// \p bound is the largest error allowed.
    explicit Worst(double bound) : bound_(bound) {}

    /// Looks at one value.
    void See(T value, reference::Pair f) {
        if (f.high >= static_cast<double>((std::numeric_limits<T>::min)()))
        {
            const double error = reference::Error(static_cast<double>(value), f);
            worst_ = (std::max)(worst_, error);
            good_ = good_ && error <= bound_; // false for a NaN, too
        }
    }

    /// The largest error so far.
    double Largest() const {
        return worst_;
    }

    /// Whether all were allowed.
    bool Good() const {
        return good_;
    }

private:
    double bound_;
    double worst_ = 0.0;
    bool good_ = true;
};

/// What a measurement found.
struct Report {
    /// The largest error in one range.
    struct Part {
        Range range; ///< of x
        double error; ///< |value / F_n(x) - 1|
        int order; ///< where it was: n
        double x; ///< and x
        const char* call; ///< and the call, such as "AllOrders"
    };

    std::vector<Part> parts; ///< one for each range

    /// The largest error of all. Infinite if a value was not a number.
    double Worst() const {
        double worst = 0.0;

        for (const Part& part : parts)
        {
            worst = (std::max)(worst, part.error);
        }

        return worst;
    }

    /// A line for each range.
    std::string Text() const {
        std::string text = "         x from          to   largest error   at n and x\n";

        for (const Part& part : parts)
        {
            char line[160];
            std::snprintf(line,
                          sizeof(line),
                          "%15.6g %11.6g %15.2e   %2d  %.17g  (%s)\n",
                          part.range.from,
                          part.range.to,
                          part.error,
                          part.order,
                          part.x,
                          part.call);
            text += line;
        }

        return text;
    }
};

/// How much to measure.
struct Settings {
    int highest = kMaxOrder; ///< the highest order, from 0 to \c kMaxOrder
    std::size_t count = 4096; ///< arguments in each range, at least 1
    std::vector<Range> ranges{std::begin(kRanges),
                              std::end(kRanges)}; ///< of x, from 0 on; at least one
};

/// \cond
namespace detail {

template <typename T> void Require(const Settings& settings) {
    bool good = settings.highest >= 0 && settings.highest <= kMaxOrder && settings.count > 0 &&
                !settings.ranges.empty();

    for (const Range& range : settings.ranges)
    {
        good = good && range.from >= 0.0 && range.from <= range.to &&
               range.to <= static_cast<double>((std::numeric_limits<T>::max)());
    }

    if (!good)
    {
        throw std::invalid_argument(
            "boys::accuracy: the order is from 0 to 32, the count at least "
            "1, there is at least one range, and a range goes from a number "
            ">= 0 to another not below it and not above the largest value of the type");
    }
}

template <typename T>
void Note(
    Report::Part& part, T value, const Samples<T>& s, std::size_t i, int n, const char* call) {
    const reference::Pair f = s.f[i * kRow + static_cast<std::size_t>(n)];

    if (f.high < static_cast<double>((std::numeric_limits<T>::min)()))
    {
        return;
    }

    double error = reference::Error(static_cast<double>(value), f);
    error = error >= 0.0 ? error : std::numeric_limits<double>::infinity(); // not a number

    if (error > part.error)
    {
        part.error = error;
        part.order = n;
        part.x = static_cast<double>(s.x[i]);
        part.call = call;
    }
}

} // namespace detail

/// \endcond

/// The errors of any function that is called as `function(nmax, x, out)` and writes F_0(x) to
/// F_nmax(x) into \p out. Every highest order from 0 to `settings.highest` takes part. Throws
/// \c std::invalid_argument if the settings make no sense.
template <Value T, typename Function>
Report OfFunction(const Function& function, const Settings& settings = {}) {
    detail::Require<T>(settings);
    const std::size_t orders = static_cast<std::size_t>(settings.highest) + 1;
    Report report;

    for (const Range& range : settings.ranges)
    {
        const Samples<T> s = Make<T>(range, settings.count);
        Report::Part part{range, 0.0, 0, range.from, ""};

        for (std::size_t call = 0; call < (std::max)(s.x.size(), orders); ++call)
        {
            const std::size_t i = call % s.x.size();
            const int nmax = static_cast<int>(call % orders);
            T out[kRow];
            function(nmax, s.x[i], out);

            for (int n = 0; n <= nmax; ++n)
            {
                detail::Note(part, out[n], s, i, n, "AllOrders");
            }
        }

        report.parts.push_back(part);
    }

    return report;
}

/// The errors of every kind of call of boys/boys.hpp, in both layouts, with an option or your
/// own method. The orders are given at run time. For a method in a CUDA kernel see
/// docs/your-own-method.md.
template <typename Choice, Value T> Report Of(const Settings& settings = {}) {
    Report report = OfFunction<T>(
        [](int nmax, T x, T* out) { boys::AllOrders<Choice>(nmax, x, out); }, settings);

    for (std::size_t r = 0; r < settings.ranges.size(); ++r)
    {
        const Samples<T> s = Make<T>(settings.ranges[r], settings.count);
        const std::size_t count = s.x.size();
        Report::Part& part = report.parts[r];
        std::vector<T> byOrder(count * kRow);
        std::vector<T> byArgument(count * kRow);

        for (int n = 0; n <= settings.highest; ++n)
        {
            boys::FixedN<Choice>(n, s.x.data(), byOrder.data(), count);

            for (std::size_t i = 0; i < count; ++i)
            {
                detail::Note(part, byOrder[i], s, i, n, "FixedN");
                detail::Note(part, boys::Single<Choice>(n, s.x[i]), s, i, n, "Single");
            }
        }

        const std::size_t row = static_cast<std::size_t>(settings.highest) + 1;

        for (const int nmax : {settings.highest, settings.highest / 2, 0})
        {
            boys::AllN<Choice>(nmax, s.x.data(), byOrder.data(), count, ByOrder{});
            boys::AllN<Choice>(nmax, s.x.data(), byArgument.data(), count, ByArgument{row});

            for (std::size_t i = 0; i < count; ++i)
            {
                for (int n = 0; n <= nmax; ++n)
                {
                    const std::size_t k = static_cast<std::size_t>(n);
                    detail::Note(part, byOrder[k * count + i], s, i, n, "AllN, by order");
                    detail::Note(part, byArgument[i * row + k], s, i, n, "AllN, by argument");
                }
            }
        }

        std::vector<int> each(count);

        for (std::size_t i = 0; i < count; ++i)
        {
            each[i] = static_cast<int>((7 * i + i / row) % row);
        }

        boys::AllNAtOrders<Choice>(each.data(), s.x.data(), byOrder.data(), count, ByOrder{});
        boys::AllNAtOrders<Choice>(
            each.data(), s.x.data(), byArgument.data(), count, ByArgument{row});

        for (std::size_t i = 0; i < count; ++i)
        {
            for (int n = 0; n <= each[i]; ++n)
            {
                const std::size_t k = static_cast<std::size_t>(n);
                detail::Note(part, byOrder[k * count + i], s, i, n, "AllNAtOrders, by order");
                detail::Note(part, byArgument[i * row + k], s, i, n, "AllNAtOrders, by argument");
            }
        }
    }

    return report;
}

} // namespace boys::accuracy
