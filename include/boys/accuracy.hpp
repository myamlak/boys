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
/// not a proof: it is the largest of those met. \c OfIntegrals and \c OfIntegralsWith measure how
/// the errors act in Hermite integrals.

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

/// How the errors of a method act in integrals.
///
/// Coulomb integrals are sums of Hermite integrals, the derivatives of F_0(|r|^2) with respect to
/// the three components of r. One with L derivatives combines F_n with n from (L + 1) / 2 to L,
/// and its terms can be much larger than their sum. Small errors of the F_n are then amplified.
/// This happens with exact values, too, once they are rounded to the type, so both errors are
/// given.
struct IntegralReport {
    /// The largest errors for one number of derivatives in one range.
    struct Part {
        Range range; ///< of x
        int derivatives; ///< L
        double error; ///< with the values of the method, relative to the largest integral at this x
        double rounded; ///< the same with exact values rounded to the type: what is unavoidable
        double amplification; ///< by how much at most a relative error of the F_n can grow
        double x; ///< where \c error was
    };

    std::vector<Part> parts; ///< one for each range and number of derivatives

    /// The largest ratio of the largest error in a part to the largest rounding error there.
    double Worst() const {
        double worst = 0.0;

        for (const Part& part : parts)
        {
            const double ratio =
                part.rounded > 0.0
                    ? part.error / part.rounded
                    : (part.error > 0.0 ? std::numeric_limits<double>::infinity() : 0.0);
            worst = (std::max)(worst,
                               std::isnan(ratio) ? std::numeric_limits<double>::infinity() : ratio);
        }

        return worst;
    }

    /// A line for each part.
    std::string Text() const {
        std::string text =
            "         x from          to    L          error        rounded  amplification\n";

        for (const Part& part : parts)
        {
            char line[160];
            std::snprintf(line,
                          sizeof(line),
                          "%15.6g %11.6g %4d %14.1e %14.1e %14.2g\n",
                          part.range.from,
                          part.range.to,
                          part.derivatives,
                          part.error,
                          part.rounded,
                          part.amplification);
            text += line;
        }

        return text;
    }
};

/// The ranges for \c OfIntegrals if none are given.
inline constexpr Range kIntegralRanges[] = {{0.0, 32.0}, {32.0, 106.0}, {106.0, 1000.0}};

/// How much \c OfIntegrals measures.
struct IntegralSettings {
    std::vector<int> derivatives{4, 8, 12, 16}; ///< L, each from 1 to \c kMaxOrder
    std::size_t count = 4096; ///< arguments in each range, at least 1
    std::vector<Range> ranges{std::begin(kIntegralRanges),
                              std::end(kIntegralRanges)}; ///< of x, up to 1e4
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

/// The derivatives of F_0(|r|^2) of order L along a direction at the angle theta to r, for some
/// angles from 0 to 90 degrees. The largest of them is the largest Hermite integral.
class Hermite {
public:
    explicit Hermite(int L) : L_(L) {
        double factor = std::ldexp(L % 2 == 0 ? 1.0 : -1.0, L); // (-2)^(L-k) L! / (k! (L-2k)! 2^k)

        for (int k = 0; 2 * k <= L; ++k)
        {
            factor_[k] = factor;
            factor *= -static_cast<double>((L - 2 * k) * (L - 2 * k - 1)) / (4.0 * (k + 1));
        }
    }

    /// The largest size of the sum over the angles, and of the sum of the sizes of its terms.
    /// `f(n)` is F_n or its error. Both are infinite if a term is not finite.
    template <typename Values> void Largest(double x, const Values& f, double& sum, double& sizes) {
        const double root = std::sqrt(x);
        sum = 0.0;
        sizes = 0.0;

        for (int angle = 0; angle <= kAngles; ++angle)
        {
            const double r = root * angle / kAngles; // sqrt(x) cos(theta)
            double all = 0.0;
            double size = 0.0;
            double power = L_ % 2 == 0 ? 1.0 : r;

            for (int k = L_ / 2; k >= 0; --k)
            {
                const double value = f(L_ - k);
                const double term = factor_[k] * power * value;

                if (!std::isfinite(term))
                {
                    sum = std::numeric_limits<double>::infinity();
                    sizes = sum;
                    return;
                }

                all += term;
                size += std::fabs(term);

                if (!std::isfinite(all) || !std::isfinite(size))
                {
                    sum = std::numeric_limits<double>::infinity();
                    sizes = sum;
                    return;
                }

                power *= r * r;
            }

            sum = (std::max)(sum, std::fabs(all));
            sizes = (std::max)(sizes, size);
        }
    }

private:
    static constexpr int kAngles = 60;
    int L_;
    double factor_[kMaxOrder / 2 + 1] = {};
};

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

/// The errors that the values of a method cause in Hermite integrals, for a function as in
/// \c OfFunction. The sums themselves are taken as exact. Arguments at which an F_n is not a normal
/// number, or the largest integral is zero, are left out.
///
/// Compare \c error with \c rounded: if they are alike, a more accurate method gains nothing.
template <Value T, typename Function>
IntegralReport OfIntegralsWith(const Function& function, const IntegralSettings& settings = {}) {
    Settings same;
    same.count = settings.count;
    same.ranges = settings.ranges;
    detail::Require<T>(same);

    for (const int L : settings.derivatives)
    {
        if (L < 1 || L > kMaxOrder)
        {
            throw std::invalid_argument("boys::accuracy: 1 to 32 derivatives");
        }
    }

    IntegralReport report;

    for (const Range& range : settings.ranges)
    {
        if (range.to > 1e4)
        {
            throw std::invalid_argument("boys::accuracy: integrals for x up to 1e4");
        }

        const Samples<T> s = Make<T>(range, settings.count);

        for (const int L : settings.derivatives)
        {
            detail::Hermite hermite(L);
            IntegralReport::Part part{range, L, 0.0, 0.0, 0.0, range.from};

            for (std::size_t i = 0; i < s.x.size(); ++i)
            {
                const reference::Pair* const f = &s.f[i * kRow];

                if (f[L].high < static_cast<double>((std::numeric_limits<T>::min)()))
                {
                    continue;
                }

                const double x = static_cast<double>(s.x[i]);
                double largest = 0.0;
                double sizes = 0.0;
                hermite.Largest(x, [&](int n) { return f[n].high; }, largest, sizes);

                if (!(largest > 0.0) || !std::isfinite(largest))
                {
                    continue; // an odd derivative at x = 0 is zero
                }

                T out[kRow];
                function(L, s.x[i], out);
                const auto error = [&](T value, int n) {
                    return (static_cast<double>(value) - f[n].high) - f[n].low;
                };
                bool finite = true;

                for (int n = 0; n <= L; ++n)
                {
                    finite = finite && std::isfinite(static_cast<double>(out[n]));
                }

                double wrong = std::numeric_limits<double>::infinity();
                double rounded = 0.0;
                double unused = 0.0;

                if (finite)
                {
                    hermite.Largest(x, [&](int n) { return error(out[n], n); }, wrong, unused);
                }

                hermite.Largest(
                    x, [&](int n) { return error(static_cast<T>(f[n].high), n); }, rounded, unused);
                wrong /= largest;
                rounded /= largest;
                sizes /= largest;

                if (!(wrong <= part.error)) // also if a value was not a number
                {
                    part.error =
                        std::isnan(wrong) ? std::numeric_limits<double>::infinity() : wrong;
                    part.x = x;
                }

                part.rounded = (std::max)(
                    part.rounded,
                    std::isnan(rounded) ? std::numeric_limits<double>::infinity() : rounded);
                part.amplification =
                    (std::max)(part.amplification,
                               std::isnan(sizes) ? std::numeric_limits<double>::infinity() : sizes);
            }

            report.parts.push_back(part);
        }
    }

    return report;
}

/// The same for an option or your own method.
/// \code
/// const auto report = boys::accuracy::OfIntegrals<Mine, double>();
/// std::fputs(report.Text().c_str(), stdout);
/// \endcode
template <typename Choice, Value T>
IntegralReport OfIntegrals(const IntegralSettings& settings = {}) {
    return OfIntegralsWith<T>([](int nmax, T x, T* out) { boys::AllOrders<Choice>(nmax, x, out); },
                              settings);
}

} // namespace boys::accuracy
