#pragma once

/// \file
/// The calls of boys/boys.hpp with their arguments checked first. They take the same parameters and
/// return a \c Status instead of assuming that the caller is right. A call that does not return
/// \c Status::kOk has not written anything.

#include "boys/boys.hpp"

#include <cstddef>
#include <type_traits>

namespace boys::checked {

/// What a check found.
enum class Status : int {
    kOk = 0, ///< the values are written
    kBadOrder = 1, ///< an order is below 0 or above \c kMaxOrder
    kBadArgument = 2, ///< an argument is negative or not a number
    kBadArray = 3, ///< an array is missing
    kBadStride = 4, ///< a stride is too small for the values, or 0 where it has no meaning
};

/// \cond
namespace detail {

constexpr bool GoodOrder(int n) noexcept {
    return n >= 0 && n <= kMaxOrder;
}

template <Value T> Status Check(const T* x, const T* out, std::size_t count) noexcept {
    if (count > 0 && (x == nullptr || out == nullptr))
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

    return Status::kOk;
}

template <Value T>
Status CheckOrders(
    const int* n, const T* x, const T* out, std::size_t count, int& highest) noexcept {
    highest = 0;

    if (count > 0 && n == nullptr)
    {
        return Status::kBadArray;
    }

    for (std::size_t i = 0; i < count; ++i)
    {
        if (!GoodOrder(n[i]))
        {
            return Status::kBadOrder;
        }

        highest = n[i] > highest ? n[i] : highest;
    }

    return Check(x, out, count);
}

} // namespace detail

/// \endcond

/// F_n(x), written to \p out.
template <typename Choice = Default, Value T> Status Single(int n, T x, T* out) noexcept {
    if (!detail::GoodOrder(n))
    {
        return Status::kBadOrder;
    }

    const Status status = detail::Check(&x, out, 1);

    if (status == Status::kOk)
    {
        *out = boys::Single<Choice>(n, x);
    }

    return status;
}

/// All orders at one argument, `out[n] = F_n(x)` for n from 0 to \p nmax.
template <typename Choice = Default, Value T>
Status AllOrders(int nmax, std::type_identity_t<T> x, T* out) noexcept {
    if (!detail::GoodOrder(nmax))
    {
        return Status::kBadOrder;
    }

    const Status status = detail::Check(&x, out, 1);

    if (status == Status::kOk)
    {
        boys::AllOrders<Choice>(nmax, x, out);
    }

    return status;
}

/// One order at many arguments, `out[i * stride] = F_n(x[i])`.
template <typename Choice = Default, Value T>
Status FixedN(int n, const T* x, T* out, std::size_t count, std::size_t stride = 1) noexcept {
    if (!detail::GoodOrder(n))
    {
        return Status::kBadOrder;
    }

    if (stride == 0)
    {
        return Status::kBadStride;
    }

    const Status status = detail::Check(x, out, count);

    if (status == Status::kOk)
    {
        boys::FixedN<Choice>(n, x, out, count, stride);
    }

    return status;
}

/// All orders at many arguments, `out[i * stride + n] = F_n(x[i])`.
template <typename Choice = Default, Value T>
Status AllN(int nmax, const T* x, T* out, std::size_t count, ByArgument layout) noexcept {
    if (!detail::GoodOrder(nmax))
    {
        return Status::kBadOrder;
    }

    if (layout.stride != 0 && layout.stride < static_cast<std::size_t>(nmax) + 1)
    {
        return Status::kBadStride;
    }

    const Status status = detail::Check(x, out, count);

    if (status == Status::kOk)
    {
        boys::AllN<Choice>(nmax, x, out, count, layout);
    }

    return status;
}

/// All orders at many arguments, `out[n * count + i] = F_n(x[i])`.
template <typename Choice = Default, Value T>
Status AllN(int nmax, const T* x, T* out, std::size_t count, ByOrder layout) noexcept {
    if (!detail::GoodOrder(nmax))
    {
        return Status::kBadOrder;
    }

    const Status status = detail::Check(x, out, count);

    if (status == Status::kOk)
    {
        boys::AllN<Choice>(nmax, x, out, count, layout);
    }

    return status;
}

/// All orders at many arguments, each up to its own order, `out[i * stride + k] = F_k(x[i])`.
template <typename Choice = Default, Value T>
Status AllNAtOrders(
    const int* n, const T* x, T* out, std::size_t count, ByArgument layout) noexcept {
    int highest = 0;
    const Status status = detail::CheckOrders(n, x, out, count, highest);

    if (status == Status::kOk && layout.stride < static_cast<std::size_t>(highest) + 1)
    {
        return Status::kBadStride;
    }

    if (status == Status::kOk)
    {
        boys::AllNAtOrders<Choice>(n, x, out, count, layout);
    }

    return status;
}

/// All orders at many arguments, each up to its own order, `out[k * count + i] = F_k(x[i])`.
template <typename Choice = Default, Value T>
Status AllNAtOrders(const int* n, const T* x, T* out, std::size_t count, ByOrder layout) noexcept {
    int highest = 0;
    const Status status = detail::CheckOrders(n, x, out, count, highest);

    if (status == Status::kOk)
    {
        boys::AllNAtOrders<Choice>(n, x, out, count, layout);
    }

    return status;
}

} // namespace boys::checked
