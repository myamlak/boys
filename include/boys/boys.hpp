#pragma once

/// \file
/// The Boys function F_n(x), the integral of t^(2 n) exp(-x t^2) over t from 0 to 1.
///
/// \code
/// #include <boys/boys.hpp>
///
/// double f[5];
/// boys::AllOrders<4>(x, f);           // f[n] = F_n(x), the highest order known when compiling
/// boys::AllOrders(nmax, x, f);        // the same with an order known only at run time
/// boys::AllOrders<4, MyOption>(x, f); // with another option (boys/options.hpp)
/// boys::AllOrders<4, MyMethod>(x, f); // with your own method (boys/own_method.hpp)
/// \endcode
///
/// Write the order in the angle brackets wherever your program knows it. The call is then compiled
/// into your loop, and nothing is left of it at run time but the arithmetic. An option is chosen by
/// the compiler, so choosing one costs nothing at run time.
///
/// The type of the results sets the precision, \c double or \c float. A call that names no option
/// uses the default this build has for the precision and the kind of call (boys/defaults.hpp).
///
/// **Rules for every call.** An order is from 0 to \c kMaxOrder and an argument is not negative and
/// not NaN; the calls do not check this, and boys/checked.hpp has versions that do. The arrays do
/// not overlap. The calls keep no state, so threads can use them at the same time, and they neither
/// allocate memory nor throw.

#include "boys/defaults.hpp"
#include "boys/fits.hpp"
#include "boys/function_table.hpp"
#include "boys/options.hpp"
#include "boys/own_method.hpp"
#include "boys/platform.hpp"

#include <algorithm>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <type_traits>

/// The Boys function on the processor, and the options for all targets.
namespace boys {

/// Names the default option of this build. A call that is given no option uses it.
struct Default {};

/// \cond
inline namespace BOYS_ISA {
namespace calls {

template <typename Choice, typename T, Call kCall> struct Resolve {
    using Type = Choice;
};

template <typename T, Call kCall> struct Resolve<Default, T, kCall> {
    using Type = typename DefaultOption<Target::kCpu, T, kCall>::Type;
};

template <typename Option> consteval bool IsTableRoute() {
    if constexpr (OptionLike<Option>)
    {
        return Option::kRoute == Route::kFunctionTable;
    } else
    {
        return false;
    }
}

template <typename Option> inline constexpr bool kTableRoute = IsTableRoute<Option>();

template <typename Option> consteval bool IsVectorOfArguments() {
    if constexpr (OptionLike<Option>)
    {
        return !kTableRoute<Option> && Option::kPack == Pack::kArguments;
    } else
    {
        return false;
    }
}

template <typename Option, typename T> consteval void Check() noexcept {
    static_assert(OptionLike<Option> || OwnMethod<Option, T>,
                  "name boys::Default, a boys::Option, or a type with a function AllOrders(int, T, "
                  "T*) for this precision (boys/own_method.hpp)");

    if constexpr (OptionLike<Option> && !kTableRoute<Option>)
    {
        static_assert(fit_tables::Included<T, Option>,
                      "include the coefficients of this option: its header in boys/fit_tables/, or "
                      "boys/all_options.hpp");
    }
}

// Below this argument each option has its own arithmetic; from there on all share one.
template <typename Option>
inline constexpr double kNearEnd = kTableRoute<Option> ? kSeriesEnd : fits::kFitEnd;

// How many digits the function table gives with this choice. A user-defined method leaves the
// arguments outside its range to the function table with the declared guarantee.
template <typename Option> consteval Digits DigitsOf() {
    if constexpr (OptionLike<Option>)
    {
        return Option::kDigits;
    } else
    {
        return Digits::kGuaranteed;
    }
}

template <typename Option, typename T>
inline constexpr int kCorrections = table::kCorrections<T, DigitsOf<Option>()>;

// Compiled into its callers, so that an order known when compiling is a constant here.
template <typename Option, typename T, typename Out = T>
BOYS_FORCE_INLINE void AllOrdersAt(int nmax, T argument, Out* out) noexcept {
    Check<Option, T>();
    const double x = static_cast<double>(argument);
    assert(x >= 0.0 && nmax >= 0 && nmax <= kMaxOrder);

    if constexpr (OwnMethod<Option, T>)
    {
        if (ComputesItself<Option>(x))
        {
            if constexpr (std::same_as<T, Out>)
            {
                Option::AllOrders(nmax, argument, out);
            } else
            {
                T row[kMaxOrder + 1];
                Option::AllOrders(nmax, argument, row);
                std::copy(row, row + nmax + 1, out);
            }

            return;
        }
    } else if constexpr (!kTableRoute<Option>)
    {
        if (x < fits::kFitEnd)
        {
            fits::AllOrdersNear<Option, fit_tables::For<T, Option>>(nmax, x, out);
            return;
        }
    }

    table::AllOrders<T, DigitsOf<Option>()>(nmax, x, out);
}

template <typename Option, typename T> BOYS_FORCE_INLINE T SingleAt(int n, T argument) noexcept {
    Check<Option, T>();
    const double x = static_cast<double>(argument);
    assert(x >= 0.0 && n >= 0 && n <= kMaxOrder);

    if constexpr (OwnMethod<Option, T>)
    {
        if (ComputesItself<Option>(x))
        {
            if constexpr (requires { Option::Single(n, argument); })
            {
                return Option::Single(n, argument);
            } else
            {
                T row[kMaxOrder + 1];
                Option::AllOrders(n, argument, row);
                return row[n];
            }
        }
    } else if constexpr (!kTableRoute<Option>)
    {
        if (x < fits::kFitEnd)
        {
            using Table = fit_tables::For<T, Option>;
            return static_cast<T>(fits::SingleNear<Option, Table>(Table::kValues, n, x));
        }
    }

    return static_cast<T>(table::Single<T, DigitsOf<Option>()>(kSeriesTable, n, x));
}

// Stores one value for each of V::kWidth arguments, whose places in the array are at.
template <typename V, typename T>
BOYS_FORCE_INLINE void Scatter(T* out,
                               const std::size_t* at,
                               std::size_t stride,
                               typename V::Value v) noexcept {
    constexpr int kWidth = V::kWidth;

    if (stride == 1 && at[kWidth - 1] - at[0] == kWidth - 1)
    {
        V::Store(out + at[0], v);
        return;
    }

    double value[V::kWidth];
    V::Store(value, v);

    for (int j = 0; j < kWidth; ++j)
    {
        out[at[j] * stride] = static_cast<T>(value[j]);
    }
}

// Arguments of one kind and their places in the array.
template <typename V, typename T> struct Held {
    static constexpr std::size_t kBlock = 64;

    // One more than ever counted: each argument is written to all kinds and counted in one.
    T x[kBlock + V::kWidth];
    std::size_t at[kBlock + V::kWidth];
    std::size_t count = 0;

    // Runs group(V{}, places, arguments) for all full registers and keeps the rest.
    template <typename Group> BOYS_FORCE_INLINE void Run(const Group& group) noexcept {
        std::size_t done = 0;

        for (; done + V::kWidth <= count; done += V::kWidth)
        {
            group(V{}, at + done, x + done);
        }

        for (std::size_t j = done; j < count; ++j)
        {
            x[j - done] = x[j];
            at[j - done] = at[j];
        }

        count -= done;
    }

    // Fills up the last register with its first argument if at least half of it is there.
    BOYS_FORCE_INLINE void FillUp() noexcept {
        const std::size_t left = count % V::kWidth;

        if (2 * left < V::kWidth)
        {
            return;
        }

        const std::size_t first = count - left;

        for (; count < first + V::kWidth; ++count)
        {
            x[count] = x[first];
            at[count] = at[first];
        }
    }
};

// Computes the next V::kWidth arguments at once if they are all of one kind, and returns whether
// they were. The last register reaches back over arguments that are done, as long as nothing was
// put aside. Computing them twice gives the same values.
template <typename V, typename T, typename Own, typename Large>
BOYS_FORCE_INLINE bool Neighbours(const T* x,
                                  std::size_t count,
                                  double end,
                                  bool aside,
                                  std::size_t& i,
                                  const Own& own,
                                  const Large& large) noexcept {
    constexpr std::size_t kWidth = V::kWidth;

    if (i + kWidth > count && (i == count || aside || count < kWidth))
    {
        return false;
    }

    const std::size_t from = i + kWidth > count ? count - kWidth : i;
    const typename V::Value next = V::Load(x + from);
    const bool allOwn = V::AllBelow(next, end);

    if (!allOwn && !(V::NoneBelow(next, kSeriesEnd) && V::AllBelow(next, table::kSeriesScaled)))
    {
        return false;
    }

    std::size_t places[kWidth];

    for (std::size_t j = 0; j < kWidth; ++j)
    {
        places[j] = from + j;
    }

    if (allOwn)
    {
        own(V{}, places, x + from);
    } else
    {
        large(V{}, places, x + from);
    }

    i = from + kWidth;
    return true;
}

// Puts arguments of one kind together, V::kWidth at a time: those below end, which the option
// computes itself; those from there to kSeriesEnd; and those from kSeriesEnd to kSeriesScaled. Runs
// own, middle and large (V{}, places, arguments) for them, and one(place, argument) for the others.
template <typename V, typename T, typename Own, typename Middle, typename Large, typename One>
BOYS_FORCE_INLINE void InGroups(const T* x,
                                std::size_t count,
                                double end,
                                const Own& own,
                                const Middle& middle,
                                const Large& large,
                                const One& one) noexcept {
    std::size_t i = 0;

    if (count < V::kWidth)
    {
        if constexpr (V::kWidth > vec::Four::kWidth)
        {
            while (Neighbours<vec::Four>(x, count, end, false, i, own, large))
            {
            }
        }

        for (; i < count; ++i)
        {
            one(i, x[i]);
        }

        return;
    }

    bool aside = false; // whether arguments have been put aside
    Held<V, T> held[3];

    for (bool last = false; !last;)
    {
        while (Neighbours<V>(x, count, end, aside, i, own, large))
        {
        }

        // Not worth sorting.
        if (!aside && count - i < 2 * V::kWidth)
        {
            for (; i < count; ++i)
            {
                one(i, x[i]);
            }

            return;
        }

        const std::size_t block = Held<V, T>::kBlock;
        last = count - i <= block;
        aside = true;

        // Sorted first and computed afterwards, without a branch that the processor could not
        // foresee.
        for (const std::size_t stop = last ? count : i + block; i < stop; ++i)
        {
            const double argument = static_cast<double>(x[i]);

            if (!(argument < table::kSeriesScaled))
            {
                one(i, x[i]);
                continue;
            }

            const std::size_t notOwn = argument >= end ? 1 : 0;
            const std::size_t isFar = argument >= kSeriesEnd ? 1 : 0;
            const std::size_t kinds[3] = {1 - notOwn, notOwn - isFar, isFar};

            for (std::size_t kind = 0; kind < 3; ++kind)
            {
                held[kind].x[held[kind].count] = x[i];
                held[kind].at[held[kind].count] = i;
                held[kind].count += kinds[kind];
            }
        }

        for (std::size_t kind = 0; last && kind < 3; ++kind)
        {
            held[kind].FillUp();
        }

        held[0].Run(own);

        // The function table has no arguments of the second kind.
        if (end < kSeriesEnd)
        {
            held[1].Run(middle);
        }

        held[2].Run(large);
    }

    for (const Held<V, T>& left : held)
    {
        for (std::size_t j = 0; j < left.count; ++j)
        {
            one(left.at[j], left.x[j]);
        }
    }
}

template <typename Option, typename T>
BOYS_FORCE_INLINE void FixedNAt(
    int n, const T* x, T* out, std::size_t count, std::size_t stride) noexcept {
    Check<Option, T>();

    if constexpr (OwnMethod<Option, T>)
    {
        if constexpr (requires { Option::FixedN(n, x, out, count, stride); })
        {
            Option::FixedN(n, x, out, count, stride);
        } else
        {
            for (std::size_t i = 0; i < count; ++i)
            {
                out[i * stride] = SingleAt<Option, T>(n, x[i]);
            }
        }
    } else
    {
        const auto middle = [&](auto registers, const std::size_t* at, const T* arguments) {
            using V = decltype(registers);
            Scatter<V>(out,
                       at,
                       stride,
                       table::SingleNear<kCorrections<Option, T>, V>(n, V::Load(arguments)));
        };
        InGroups<vec::Wide>(
            x,
            count,
            kNearEnd<Option>,
            [&](auto registers, const std::size_t* at, const T* arguments) {
                using V = decltype(registers);
                if constexpr (kTableRoute<Option>)
                {
                    middle(registers, at, arguments);
                } else
                {
                    using Table = fit_tables::For<T, Option>;
                    Scatter<V>(out,
                               at,
                               stride,
                               fits::SinglesNear<Option, Table, V>(n, V::Load(arguments)));
                }
            },
            middle,
            [&](auto registers, const std::size_t* at, const T* arguments) {
                using V = decltype(registers);
                Scatter<V>(out,
                           at,
                           stride,
                           table::SinglesFar<DigitsOf<Option>(), V>(n, V::Load(arguments)));
            },
            [&](std::size_t i, T argument) { out[i * stride] = SingleAt<Option, T>(n, argument); });
    }
}

template <typename Option, typename T>
BOYS_FORCE_INLINE void AllNByArgument(
    int nmax, const T* x, T* out, std::size_t count, std::size_t stride) noexcept {
    Check<Option, T>();

    if constexpr (requires { Option::AllN(nmax, x, out, count, ByArgument{stride}); })
    {
        Option::AllN(nmax, x, out, count, ByArgument{stride});
    } else
    {
        for (std::size_t i = 0; i < count; ++i)
        {
            AllOrdersAt<Option, T>(nmax, x[i], out + i * stride);
        }
    }
}

// For an option whose registers hold several orders of one argument: computes V::kWidth arguments
// one after the other and turns the values.
template <typename Option, typename V, typename T>
BOYS_FORCE_INLINE void OrdersToColumns(
    int nmax, const std::size_t* at, const T* x, T* out, std::size_t count) noexcept {
    const bool neighbours = at[V::kWidth - 1] - at[0] == V::kWidth - 1;

    for (std::size_t j = 0; j < V::kWidth; j += 4)
    {
        double rows[4][kSeriesRow];

        for (std::size_t k = 0; k < 4; ++k)
        {
            AllOrdersAt<Option, T, double>(nmax, x[j + k], rows[k]);
        }

        if (neighbours)
        {
            table::StoreColumns(nmax, rows, count, out + at[j]);
            continue;
        }

        for (int n = 0; n <= nmax; ++n)
        {
            for (std::size_t k = 0; k < 4; ++k)
            {
                out[static_cast<std::size_t>(n) * count + at[j + k]] = static_cast<T>(rows[k][n]);
            }
        }
    }
}

template <typename Option, typename T>
BOYS_FORCE_INLINE void AllNByOrder(int nmax, const T* x, T* out, std::size_t count) noexcept {
    Check<Option, T>();
    const auto one = [&](std::size_t i, T argument) {
        T row[kSeriesRow];
        AllOrdersAt<Option, T>(nmax, argument, row);

        for (int n = 0; n <= nmax; ++n)
        {
            out[static_cast<std::size_t>(n) * count + i] = row[n];
        }
    };

    if constexpr (requires { Option::AllN(nmax, x, out, count, ByOrder{}); })
    {
        Option::AllN(nmax, x, out, count, ByOrder{});
    } else if constexpr (OwnMethod<Option, T>)
    {
        // It says itself which arguments it computes.
        std::size_t i = 0;

        for (; i + 4 <= count; i += 4)
        {
            const std::size_t at[4] = {i, i + 1, i + 2, i + 3};
            OrdersToColumns<Option, vec::Four>(nmax, at, x + i, out, count);
        }

        for (; i < count; ++i)
        {
            one(i, x[i]);
        }
    } else
    {
        const auto sink = [&](auto registers, const std::size_t* at) {
            using V = decltype(registers);
            return [out, count, at](int n, typename V::Value v) {
                Scatter<V>(out + static_cast<std::size_t>(n) * count, at, 1, v);
            };
        };
        const auto middle = [&](auto registers, const std::size_t* at, const T* arguments) {
            using V = decltype(registers);
            table::ArgumentsNear<kCorrections<Option, T>, V>(
                nmax, V::Load(arguments), sink(registers, at));
        };
        InGroups<vec::Wide>(
            x,
            count,
            kNearEnd<Option>,
            [&](auto registers, const std::size_t* at, const T* arguments) {
                using V = decltype(registers);
                if constexpr (kTableRoute<Option>)
                {
                    middle(registers, at, arguments);
                } else if constexpr (IsVectorOfArguments<Option>())
                {
                    using Table = fit_tables::For<T, Option>;
                    fits::Arguments<Option, Table, V>(
                        nmax, V::Load(arguments), sink(registers, at));
                } else
                {
                    OrdersToColumns<Option, V>(nmax, at, arguments, out, count);
                }
            },
            middle,
            [&](auto registers, const std::size_t* at, const T* arguments) {
                using V = decltype(registers);
                table::ArgumentsFar<DigitsOf<Option>(), V>(
                    nmax, V::Load(arguments), sink(registers, at));
            },
            one);
    }
}

template <typename Option, typename T>
inline void AllNAtOrdersByOrder(const int* n, const T* x, T* out, std::size_t count) noexcept {
    Check<Option, T>();

    if constexpr (requires { Option::AllNAtOrders(n, x, out, count, ByOrder{}); })
    {
        Option::AllNAtOrders(n, x, out, count, ByOrder{});
    } else
    {
        for (std::size_t i = 0; i < count; ++i)
        {
            T row[kSeriesRow];
            AllOrdersAt<Option, T>(n[i], x[i], row);

            for (int k = 0; k <= n[i]; ++k)
            {
                out[static_cast<std::size_t>(k) * count + i] = row[k];
            }
        }
    }
}

template <typename Option, typename T>
inline void AllNAtOrdersByArgument(
    const int* n, const T* x, T* out, std::size_t count, std::size_t stride) noexcept {
    Check<Option, T>();

    if constexpr (requires { Option::AllNAtOrders(n, x, out, count, ByArgument{stride}); })
    {
        Option::AllNAtOrders(n, x, out, count, ByArgument{stride});
    } else
    {
        for (std::size_t i = 0; i < count; ++i)
        {
            assert(static_cast<std::size_t>(n[i]) < stride);
            AllOrdersAt<Option, T>(n[i], x[i], out + i * stride);
        }
    }
}

} // namespace calls

/// \endcond

/// F_n(x) at an order known when compiling.
///
/// \tparam kOrder the order n, from 0 to \c kMaxOrder
/// \tparam Choice the option to use; the build's default where it is left out
/// \param x       the argument
/// \return F_n(x) in the type of \p x
template <int kOrder, typename Choice = Default, Value T> BOYS_FORCE_INLINE T Single(T x) noexcept {
    static_assert(kOrder >= 0 && kOrder <= kMaxOrder, "the order is from 0 to kMaxOrder");
    return calls::SingleAt<typename calls::Resolve<Choice, T, Call::kSingle>::Type, T>(kOrder, x);
}

/// F_n(x) at an order known only at run time.
///
/// \tparam Choice the option to use; the build's default where it is left out
/// \param n       the order, from 0 to \c kMaxOrder
/// \param x       the argument
/// \return F_n(x) in the type of \p x
template <typename Choice = Default, Value T> inline T Single(int n, T x) noexcept {
    return calls::SingleAt<typename calls::Resolve<Choice, T, Call::kSingle>::Type, T>(n, x);
}

/// All orders at one argument, `out[n] = F_n(x)` for n from 0 to an order known when compiling.
///
/// \tparam kOrder the highest order, from 0 to \c kMaxOrder
/// \tparam Choice the option to use; the build's default where it is left out
/// \param x       the argument
/// \param out     receives `kOrder + 1` values
template <int kOrder, typename Choice = Default, Value T>
BOYS_FORCE_INLINE void AllOrders(std::type_identity_t<T> x, T* out) noexcept {
    static_assert(kOrder >= 0 && kOrder <= kMaxOrder, "the order is from 0 to kMaxOrder");
    calls::AllOrdersAt<typename calls::Resolve<Choice, T, Call::kAllOrders>::Type, T>(
        kOrder, x, out);
}

/// All orders at one argument, `out[n] = F_n(x)` for n from 0 to \p nmax.
///
/// \tparam Choice the option to use; the build's default where it is left out
/// \param nmax    the highest order, from 0 to \c kMaxOrder
/// \param x       the argument
/// \param out     receives `nmax + 1` values
template <typename Choice = Default, Value T>
inline void AllOrders(int nmax, std::type_identity_t<T> x, T* out) noexcept {
    calls::AllOrdersAt<typename calls::Resolve<Choice, T, Call::kAllOrders>::Type, T>(nmax, x, out);
}

/// One order at many arguments, `out[i * stride] = F_n(x[i])`.
///
/// \tparam kOrder the order n, from 0 to \c kMaxOrder
/// \tparam Choice the option to use; the build's default where it is left out
/// \param x       the arguments
/// \param out     receives the values
/// \param count   the number of arguments; 0 is allowed
/// \param stride  the distance between two values in \p out
template <int kOrder, typename Choice = Default, Value T>
inline void FixedN(const T* x, T* out, std::size_t count, std::size_t stride = 1) noexcept {
    static_assert(kOrder >= 0 && kOrder <= kMaxOrder, "the order is from 0 to kMaxOrder");
    calls::FixedNAt<typename calls::Resolve<Choice, T, Call::kFixedN>::Type, T>(
        kOrder, x, out, count, stride);
}

/// The same at an order known only at run time.
///
/// \tparam Choice the option to use; the build's default where it is left out
/// \param n       the order, from 0 to \c kMaxOrder
/// \param x       the arguments
/// \param out     receives the values
/// \param count   the number of arguments; 0 is allowed
/// \param stride  the distance between two values in \p out
template <typename Choice = Default, Value T>
inline void FixedN(int n, const T* x, T* out, std::size_t count, std::size_t stride = 1) noexcept {
    calls::FixedNAt<typename calls::Resolve<Choice, T, Call::kFixedN>::Type, T>(
        n, x, out, count, stride);
}

/// All orders at many arguments, the values of one argument together:
/// `out[i * (kOrder + 1) + n] = F_n(x[i])`, or `out[i * stride + n]` where the layout names a
/// stride.
///
/// \tparam kOrder the highest order, from 0 to \c kMaxOrder
/// \tparam Choice the option to use; the build's default where it is left out
/// \param x       the arguments
/// \param out     receives `count * (kOrder + 1)` values
/// \param count   the number of arguments; 0 is allowed
/// \param layout  \c ByArgument{} or \c ByArgument{stride}
template <int kOrder, typename Choice = Default, Value T>
inline void AllN(const T* x, T* out, std::size_t count, ByArgument layout) noexcept {
    static_assert(kOrder >= 0 && kOrder <= kMaxOrder, "the order is from 0 to kMaxOrder");
    const std::size_t stride = layout.stride == 0 ? std::size_t{kOrder} + 1 : layout.stride;
    calls::AllNByArgument<typename calls::Resolve<Choice, T, Call::kAllN>::Type, T>(
        kOrder, x, out, count, stride);
}

/// The same at an order known only at run time.
///
/// \tparam Choice the option to use; the build's default where it is left out
/// \param nmax    the highest order, from 0 to \c kMaxOrder
/// \param x       the arguments
/// \param out     receives `count * (nmax + 1)` values
/// \param count   the number of arguments; 0 is allowed
/// \param layout  \c ByArgument{} or \c ByArgument{stride}
template <typename Choice = Default, Value T>
inline void AllN(int nmax, const T* x, T* out, std::size_t count, ByArgument layout) noexcept {
    const std::size_t stride =
        layout.stride == 0 ? static_cast<std::size_t>(nmax) + 1 : layout.stride;
    calls::AllNByArgument<typename calls::Resolve<Choice, T, Call::kAllN>::Type, T>(
        nmax, x, out, count, stride);
}

/// All orders at many arguments, the values of one order together:
/// `out[n * count + i] = F_n(x[i])`.
///
/// \tparam kOrder the highest order, from 0 to \c kMaxOrder
/// \tparam Choice the option to use; the build's default where it is left out
/// \param x       the arguments
/// \param out     receives `count * (kOrder + 1)` values
/// \param count   the number of arguments; 0 is allowed
template <int kOrder, typename Choice = Default, Value T>
inline void AllN(const T* x, T* out, std::size_t count, ByOrder) noexcept {
    static_assert(kOrder >= 0 && kOrder <= kMaxOrder, "the order is from 0 to kMaxOrder");
    calls::AllNByOrder<typename calls::Resolve<Choice, T, Call::kAllN>::Type, T>(
        kOrder, x, out, count);
}

/// The same at an order known only at run time.
///
/// \tparam Choice the option to use; the build's default where it is left out
/// \param nmax    the highest order, from 0 to \c kMaxOrder
/// \param x       the arguments
/// \param out     receives `count * (nmax + 1)` values
/// \param count   the number of arguments; 0 is allowed
template <typename Choice = Default, Value T>
inline void AllN(int nmax, const T* x, T* out, std::size_t count, ByOrder) noexcept {
    calls::AllNByOrder<typename calls::Resolve<Choice, T, Call::kAllN>::Type, T>(
        nmax, x, out, count);
}

/// All orders at many arguments, each up to its own highest order, the values of one order
/// together: `out[k * count + i] = F_k(x[i])` for k from 0 to `n[i]`. Places above `n[i]` are not
/// touched.
///
/// \tparam Choice the option to use; the build's default where it is left out
/// \param n       the highest order of each argument, each from 0 to \c kMaxOrder
/// \param x       the arguments
/// \param out     has room for `count * (largest n[i] + 1)` values
/// \param count   the number of arguments; 0 is allowed
template <typename Choice = Default, Value T>
inline void AllNAtOrders(const int* n, const T* x, T* out, std::size_t count, ByOrder) noexcept {
    calls::AllNAtOrdersByOrder<typename calls::Resolve<Choice, T, Call::kAllNAtOrders>::Type, T>(
        n, x, out, count);
}

/// The same with the values of one argument together: `out[i * stride + k] = F_k(x[i])`.
///
/// \tparam Choice the option to use; the build's default where it is left out
/// \param n       the highest order of each argument, each from 0 to \c kMaxOrder
/// \param x       the arguments
/// \param out     has room for `count * stride` values
/// \param count   the number of arguments; 0 is allowed
/// \param layout  \c ByArgument{stride} with a stride of at least the largest `n[i] + 1`
template <typename Choice = Default, Value T>
inline void AllNAtOrders(
    const int* n, const T* x, T* out, std::size_t count, ByArgument layout) noexcept {
    calls::AllNAtOrdersByArgument<typename calls::Resolve<Choice, T, Call::kAllNAtOrders>::Type, T>(
        n, x, out, count, layout.stride);
}

} // namespace BOYS_ISA
} // namespace boys
