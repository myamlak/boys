/// \file
/// What a call writes and where: layouts, strides, orders known when compiling and at run time,
/// special arguments, and the checked calls. The accuracy is tests/accuracy.cpp's subject.

#include "support.hpp"

#include <boys/boys.hpp>
#include <boys/checked.hpp>
#include <boys/fit_tables/fp32_narrow_powers.hpp>
#include <boys/fit_tables/fp32_uniform_powers.hpp>
#include <boys/fit_tables/fp64_narrow_powers.hpp>
#include <boys/fit_tables/fp64_uniform_powers.hpp>
#include <boys/own_method.hpp>
#include <boys/reference.hpp>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <utility>
#include <vector>

namespace {

using namespace boys;

support::Checks g_checks;

template <typename T> constexpr double kBound = sizeof(T) == 8 ? kRelativeBound : kRelativeBoundF32;
template <typename T> constexpr T kUntouched = T(-7);

// Whether a value is F_n(x) to within the library's bound.
template <typename T> bool Good(T value, int n, T x) {
    reference::Pair f[reference::kTop + 1];
    reference::AllOrders(static_cast<double>(x), f);
    const double exact = f[n].high;

    if (exact < static_cast<double>(std::numeric_limits<T>::min()))
    {
        return value >= T(0) && static_cast<double>(value) <= std::numeric_limits<T>::min() * 1.001;
    }

    return reference::Error(static_cast<double>(value), f[n]) <= kBound<T>;
}

// Arguments on both sides of every limit in the code, in an order that mixes them.
template <typename T> std::vector<T> Arguments(std::size_t count) {
    const T some[] = {T(0),     T(0.03),  T(31.999), T(32),   T(5.5),  T(105.99), T(106),
                      T(1e-30), T(12.25), T(700),    T(1.0),  T(2.0),  T(17.3),   T(1e10),
                      T(29.9),  T(0.5),   T(40),     T(8.75), T(3.25), T(22.125), T(1e30)};
    std::vector<T> x(count);

    for (std::size_t i = 0; i < count; ++i)
    {
        x[i] = some[i % std::size(some)];
    }

    return x;
}

template <typename T, typename Option, int kOrder> void OneOrder() {
    for (const std::size_t count : {0, 1, 2, 3, 4, 5, 7, 8, 9, 16, 23, 64})
    {
        const std::vector<T> x = Arguments<T>(count);
        const std::size_t row = kOrder + 1;

        // Known and unknown orders, both layouts, with a gap and without.
        for (const std::size_t gap : {0, 3})
        {
            const std::size_t stride = row + gap;
            std::vector<T> known(count * stride + 1, kUntouched<T>);
            std::vector<T> unknown = known;
            AllN<kOrder, Option>(x.data(), known.data(), count, ByArgument{gap == 0 ? 0 : stride});
            AllN<Option>(
                kOrder, x.data(), unknown.data(), count, ByArgument{gap == 0 ? 0 : stride});
            g_checks.That(known.back() == kUntouched<T> && unknown.back() == kUntouched<T>,
                          "AllN by argument writes past its end");

            for (std::size_t i = 0; i < count; ++i)
            {
                for (std::size_t n = 0; n < stride; ++n)
                {
                    const T value = known[i * stride + n];
                    const T other = unknown[i * stride + n];

                    if (n < row)
                    {
                        g_checks.That(Good(value, static_cast<int>(n), x[i]), "AllN by argument");
                        g_checks.That(Good(other, static_cast<int>(n), x[i]),
                                      "AllN by argument, order at run time");
                    } else
                    {
                        g_checks.That(value == kUntouched<T> && other == kUntouched<T>,
                                      "AllN by argument writes into the gap");
                    }
                }
            }
        }

        std::vector<T> known(count * row + 1, kUntouched<T>);
        std::vector<T> unknown = known;
        AllN<kOrder, Option>(x.data(), known.data(), count, ByOrder{});
        AllN<Option>(kOrder, x.data(), unknown.data(), count, ByOrder{});
        g_checks.That(known.back() == kUntouched<T> && unknown.back() == kUntouched<T>,
                      "AllN by order writes past its end");

        for (std::size_t n = 0; n < row; ++n)
        {
            for (std::size_t i = 0; i < count; ++i)
            {
                g_checks.That(Good(known[n * count + i], static_cast<int>(n), x[i]),
                              "AllN by order");
                g_checks.That(Good(unknown[n * count + i], static_cast<int>(n), x[i]),
                              "AllN by order, order at run time");
            }
        }

        for (const std::size_t stride : {1, 3})
        {
            std::vector<T> one(count * stride + 1, kUntouched<T>);
            std::vector<T> two = one;
            FixedN<kOrder, Option>(x.data(), one.data(), count, stride);
            FixedN<Option>(kOrder, x.data(), two.data(), count, stride);

            for (std::size_t i = 0; i < one.size(); ++i)
            {
                if (i % stride == 0 && i / stride < count)
                {
                    g_checks.That(Good(one[i], kOrder, x[i / stride]), "FixedN");
                    g_checks.That(Good(two[i], kOrder, x[i / stride]), "FixedN, order at run time");
                } else
                {
                    g_checks.That(one[i] == kUntouched<T> && two[i] == kUntouched<T>,
                                  "FixedN writes elsewhere");
                }
            }
        }

        for (const T each : x)
        {
            g_checks.That(Good(Single<kOrder, Option>(each), kOrder, each), "Single");
            g_checks.That(Good(Single<Option>(kOrder, each), kOrder, each), "Single at run time");
            T known1[kMaxOrder + 2];
            T unknown1[kMaxOrder + 2];
            known1[row] = unknown1[row] = kUntouched<T>;
            AllOrders<kOrder, Option>(each, known1);
            AllOrders<Option>(kOrder, each, unknown1);
            g_checks.That(known1[row] == kUntouched<T> && unknown1[row] == kUntouched<T>,
                          "AllOrders writes past its end");

            for (std::size_t n = 0; n < row; ++n)
            {
                g_checks.That(Good(known1[n], static_cast<int>(n), each), "AllOrders");
                g_checks.That(Good(unknown1[n], static_cast<int>(n), each),
                              "AllOrders at run time");
            }
        }
    }
}

template <typename T, typename Option> void OwnOrders() {
    constexpr std::size_t kCount = 37;
    constexpr std::size_t kStride = kMaxOrder + 1;
    const std::vector<T> x = Arguments<T>(kCount);
    std::vector<int> n(kCount);

    for (std::size_t i = 0; i < kCount; ++i)
    {
        n[i] = static_cast<int>(i * 7 % kStride);
    }

    std::vector<T> byOrder(kCount * kStride, kUntouched<T>);
    std::vector<T> byArgument = byOrder;
    AllNAtOrders<Option>(n.data(), x.data(), byOrder.data(), kCount, ByOrder{});
    AllNAtOrders<Option>(n.data(), x.data(), byArgument.data(), kCount, ByArgument{kStride});

    for (std::size_t i = 0; i < kCount; ++i)
    {
        for (int k = 0; k <= kMaxOrder; ++k)
        {
            const T a = byOrder[static_cast<std::size_t>(k) * kCount + i];
            const T b = byArgument[i * kStride + static_cast<std::size_t>(k)];
            const bool inside = k <= n[i];
            g_checks.That(inside ? Good(a, k, x[i]) && Good(b, k, x[i])
                                 : a == kUntouched<T> && b == kUntouched<T>,
                          "AllNAtOrders");
        }
    }
}

template <typename T, typename Option> void SpecialArguments() {
    constexpr T kInfinity = std::numeric_limits<T>::infinity();

    for (int n = 0; n <= kMaxOrder; ++n)
    {
        g_checks.That(Good(Single<Option>(n, T(0)), n, T(0)), "x = 0");
        g_checks.That(Good(Single<Option>(n, std::numeric_limits<T>::denorm_min()), n, T(0)),
                      "the smallest x");
        g_checks.That(Good(Single<Option>(n, std::numeric_limits<T>::max()),
                           n,
                           std::numeric_limits<T>::max()),
                      "the largest x");
        g_checks.That(Single<Option>(n, kInfinity) == T(0), "x = infinity");
    }
}

template <typename T> void Checked() {
    using checked::Status;
    const T x[2] = {T(1), T(2)};
    const T bad[2] = {T(1), T(-2)};
    const T notANumber[2] = {T(1), std::numeric_limits<T>::quiet_NaN()};
    const int n[2] = {3, 5};
    const int badOrder[2] = {3, 33};
    T out[2 * (kMaxOrder + 1)];

    for (T& each : out)
    {
        each = kUntouched<T>;
    }

    g_checks.That(checked::Single(33, T(1), out) == Status::kBadOrder, "an order above 32");
    g_checks.That(checked::AllOrders(-1, T(1), out) == Status::kBadOrder, "an order below 0");
    g_checks.That(checked::Single(3, T(-1), out) == Status::kBadArgument, "a negative argument");
    g_checks.That(checked::FixedN(3, notANumber, out, 2) == Status::kBadArgument, "a NaN");
    g_checks.That(checked::FixedN(3, x, out, 2, 0) == Status::kBadStride, "a stride of 0");
    g_checks.That(checked::AllN(3, bad, out, 2, ByOrder{}) == Status::kBadArgument, "a bad array");
    g_checks.That(checked::AllN(3, x, out, 2, ByArgument{3}) == Status::kBadStride,
                  "a short stride");
    g_checks.That(checked::AllNAtOrders(badOrder, x, out, 2, ByOrder{}) == Status::kBadOrder,
                  "an order above 32 in an array");
    g_checks.That(checked::AllNAtOrders(n, x, out, 2, ByArgument{5}) == Status::kBadStride,
                  "a stride below the largest order");
    g_checks.That(checked::AllN(3, static_cast<const T*>(nullptr), out, 2, ByOrder{}) ==
                      Status::kBadArray,
                  "a missing array");

    for (const T each : out)
    {
        g_checks.That(each == kUntouched<T>, "a refused call writes nothing");
    }

    g_checks.That(checked::AllN(3, static_cast<const T*>(nullptr), out, 0, ByOrder{}) ==
                      Status::kOk,
                  "no arguments need no array");
    g_checks.That(checked::AllNAtOrders(n, x, out, 2, ByArgument{6}) == Status::kOk &&
                      Good(out[6 + 5], 5, x[1]),
                  "AllNAtOrders, checked");
    g_checks.That(checked::AllN(5, x, out, 2, ByOrder{}) == Status::kOk &&
                      Good(out[5 * 2 + 1], 5, x[1]),
                  "AllN, checked");
    g_checks.That(checked::Single(7, T(3), out) == Status::kOk && Good(out[0], 7, T(3)),
                  "Single, checked");
}

template <typename T, typename Option> void Everything() {
    OneOrder<T, Option, 0>();
    OneOrder<T, Option, 1>();
    OneOrder<T, Option, 4>();
    OneOrder<T, Option, 8>();
    OneOrder<T, Option, 19>();
    OneOrder<T, Option, 32>();
    OwnOrders<T, Option>();
    SpecialArguments<T, Option>();
}

template <typename T> void Precision() {
    using Narrow = Option<Route::kChebyshev, Partition::kNarrow, Scheme::kHorner, Pack::kArguments>;
    Everything<T, Default>();
    Everything<T, FunctionTable>();
    Everything<T, Option<Route::kChebyshev>>();
    Everything<T, Narrow>();
    Checked<T>();
}

} // namespace

int main() {
    if (!support::CanRun())
    {
        return support::kSkipped;
    }

    Precision<double>();
    Precision<float>();
    return g_checks.Report();
}
