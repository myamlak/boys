#pragma once

/// \file
/// The calls of boys/boys.hpp with their arguments checked first. They take the same parameters and
/// return a \c Status instead of assuming that the caller is right. A call that does not return
/// \c Status::kOk has not written anything. With no arguments (a count of 0) only the order is
/// checked, because the other parameters are not used.

#include "boys/boys.hpp"

#include <cstddef>
#include <type_traits>

/// The functions of boys/boys.hpp with a check of their arguments. They return a Status.
namespace boys::checked {

/// What a check found.
enum class [[nodiscard]] Status : int {
    kOk = 0, ///< the values are written
    kBadOrder = 1, ///< an order is below 0 or above \c kMaxOrder
    kBadArgument = 2, ///< an argument is negative or not a number
    kBadArray = 3, ///< an array is missing
    kBadStride = 4, ///< a stride is too small for the values
};

/// \cond
namespace detail {

constexpr bool GoodOrder(int n) noexcept {
    return n >= 0 && n <= kMaxOrder;
}

// The order, the arrays, the arguments and the stride, in this turn. smallest is the smallest
// stride at which no value overwrites another.
template <Value T>
Status Check(int n,
             const T* x,
             const T* out,
             std::size_t count,
             std::size_t stride = 1,
             std::size_t smallest = 1) noexcept {
    if (!GoodOrder(n))
    {
        return Status::kBadOrder;
    }

    if (count == 0)
    {
        return Status::kOk;
    }

    if (x == nullptr || out == nullptr)
    {
        return Status::kBadArray;
    }

    for (std::size_t i = 0; i < count; ++i)
    {
        if (!(x[i] >= T(0)))
        {
            return Status::kBadArgument;
        }
    }

    return stride < smallest ? Status::kBadStride : Status::kOk;
}

constexpr std::size_t RowOf(int nmax) noexcept {
    return static_cast<std::size_t>(nmax) + 1;
}

// The same for AllN, where a stride of 0 means no gap.
template <Value T>
Status CheckRows(
    int nmax, const T* x, const T* out, std::size_t count, ByArgument layout) noexcept {
    const std::size_t row = GoodOrder(nmax) ? RowOf(nmax) : 1;
    return Check(nmax, x, out, count, layout.stride == 0 ? row : layout.stride, row);
}

// The same with an order for each argument. The stride is not checked where stride is null.
template <Value T>
Status CheckOrders(const int* n,
                   const T* x,
                   const T* out,
                   std::size_t count,
                   const std::size_t* stride = nullptr) noexcept {
    if (count > 0 && n == nullptr)
    {
        return Status::kBadArray;
    }

    int highest = 0;

    for (std::size_t i = 0; i < count; ++i)
    {
        if (!GoodOrder(n[i]))
        {
            return Status::kBadOrder;
        }

        highest = n[i] > highest ? n[i] : highest;
    }

    const std::size_t row = RowOf(highest);
    return Check(highest, x, out, count, stride == nullptr ? row : *stride, row);
}

} // namespace detail

/// \endcond

/// F_n(x), written to \p out.
template <typename Choice = Default, Value T> Status Single(int n, T x, T* out) noexcept {
    const Status status = detail::Check(n, &x, out, 1);

    if (status == Status::kOk)
    {
        *out = boys::Single<Choice>(n, x);
    }

    return status;
}

/// The same at an order known when compiling.
template <int kOrder, typename Choice = Default, Value T> Status Single(T x, T* out) noexcept {
    static_assert(kOrder >= 0 && kOrder <= kMaxOrder, "the order is from 0 to kMaxOrder");
    const Status status = detail::Check(kOrder, &x, out, 1);

    if (status == Status::kOk)
    {
        *out = boys::Single<kOrder, Choice>(x);
    }

    return status;
}

/// All orders at one argument, `out[k] = F_k(x)` for k from 0 to \p n.
template <typename Choice = Default, Value T>
Status AllOrders(int n, std::type_identity_t<T> x, T* out) noexcept {
    const Status status = detail::Check<T>(n, &x, out, 1);

    if (status == Status::kOk)
    {
        boys::AllOrders<Choice>(n, x, out);
    }

    return status;
}

/// The same at an order known when compiling.
template <int kOrder, typename Choice = Default, Value T>
Status AllOrders(std::type_identity_t<T> x, T* out) noexcept {
    static_assert(kOrder >= 0 && kOrder <= kMaxOrder, "the order is from 0 to kMaxOrder");
    const Status status = detail::Check<T>(kOrder, &x, out, 1);

    if (status == Status::kOk)
    {
        boys::AllOrders<kOrder, Choice>(x, out);
    }

    return status;
}

/// One order at many arguments, `out[i * stride] = F_n(x[i])`.
template <typename Choice = Default, Value T>
Status FixedN(int n, const T* x, T* out, std::size_t count, std::size_t stride = 1) noexcept {
    const Status status = detail::Check(n, x, out, count, stride);

    if (status == Status::kOk)
    {
        boys::FixedN<Choice>(n, x, out, count, stride);
    }

    return status;
}

/// The same at an order known when compiling.
template <int kOrder, typename Choice = Default, Value T>
Status FixedN(const T* x, T* out, std::size_t count, std::size_t stride = 1) noexcept {
    static_assert(kOrder >= 0 && kOrder <= kMaxOrder, "the order is from 0 to kMaxOrder");
    const Status status = detail::Check(kOrder, x, out, count, stride);

    if (status == Status::kOk)
    {
        boys::FixedN<kOrder, Choice>(x, out, count, stride);
    }

    return status;
}

/// All orders at many arguments, `out[i * stride + k] = F_k(x[i])` for k from 0 to \p n.
template <typename Choice = Default, Value T>
Status AllN(int n, const T* x, T* out, std::size_t count, ByArgument layout) noexcept {
    const Status status = detail::CheckRows(n, x, out, count, layout);

    if (status == Status::kOk)
    {
        boys::AllN<Choice>(n, x, out, count, layout);
    }

    return status;
}

/// The same at an order known when compiling.
template <int kOrder, typename Choice = Default, Value T>
Status AllN(const T* x, T* out, std::size_t count, ByArgument layout) noexcept {
    static_assert(kOrder >= 0 && kOrder <= kMaxOrder, "the order is from 0 to kMaxOrder");
    const Status status = detail::CheckRows(kOrder, x, out, count, layout);

    if (status == Status::kOk)
    {
        boys::AllN<kOrder, Choice>(x, out, count, layout);
    }

    return status;
}

/// All orders at many arguments, `out[k * count + i] = F_k(x[i])` for k from 0 to \p n.
template <typename Choice = Default, Value T>
Status AllN(int n, const T* x, T* out, std::size_t count, ByOrder layout) noexcept {
    const Status status = detail::Check(n, x, out, count);

    if (status == Status::kOk)
    {
        boys::AllN<Choice>(n, x, out, count, layout);
    }

    return status;
}

/// The same at an order known when compiling.
template <int kOrder, typename Choice = Default, Value T>
Status AllN(const T* x, T* out, std::size_t count, ByOrder layout) noexcept {
    static_assert(kOrder >= 0 && kOrder <= kMaxOrder, "the order is from 0 to kMaxOrder");
    const Status status = detail::Check(kOrder, x, out, count);

    if (status == Status::kOk)
    {
        boys::AllN<kOrder, Choice>(x, out, count, layout);
    }

    return status;
}

/// All orders at many arguments, each up to its own order, `out[i * stride + k] = F_k(x[i])`. The
/// layout has to name a stride.
template <typename Choice = Default, Value T>
Status AllNAtOrders(
    const int* n, const T* x, T* out, std::size_t count, ByArgument layout) noexcept {
    const Status status = detail::CheckOrders(n, x, out, count, &layout.stride);

    if (status == Status::kOk)
    {
        boys::AllNAtOrders<Choice>(n, x, out, count, layout);
    }

    return status;
}

/// All orders at many arguments, each up to its own order, `out[k * count + i] = F_k(x[i])`.
template <typename Choice = Default, Value T>
Status AllNAtOrders(const int* n, const T* x, T* out, std::size_t count, ByOrder layout) noexcept {
    const Status status = detail::CheckOrders(n, x, out, count);

    if (status == Status::kOk)
    {
        boys::AllNAtOrders<Choice>(n, x, out, count, layout);
    }

    return status;
}

} // namespace boys::checked
