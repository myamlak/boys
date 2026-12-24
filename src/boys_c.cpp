/// \file
/// The C interface: checks, and then the compiled calls.

#include <boys/boys.h>
#include <boys/compiled.hpp>
#include <boys/version.hpp>

namespace {

static_assert(BOYS_MAX_ORDER == boys::kMaxOrder);

template <typename T> int Check(int n, const T* x, const T* out, std::size_t count) noexcept {
    if (n < 0 || n > boys::kMaxOrder)
    {
        return BOYS_BAD_ORDER;
    }

    if (count > 0 && (x == nullptr || out == nullptr))
    {
        return BOYS_BAD_ARRAY;
    }

    for (std::size_t i = 0; i < count; ++i)
    {
        if (!(x[i] >= T(0)))
        {
            return BOYS_BAD_ARGUMENT;
        }
    }

    return BOYS_OK;
}

template <typename T> int Single(int n, T x, T* out) noexcept {
    const int code = Check(n, &x, out, 1);

    if (code == BOYS_OK)
    {
        *out = boys::compiled::Single(n, x);
    }

    return code;
}

template <typename T> int AllOrders(int nmax, T x, T* out) noexcept {
    const int code = Check(nmax, &x, out, 1);

    if (code == BOYS_OK)
    {
        boys::compiled::AllOrders(nmax, x, out);
    }

    return code;
}

template <typename T>
int FixedN(int n, const T* x, T* out, std::size_t count, std::size_t stride) noexcept {
    const int code = Check(n, x, out, count);

    if (code == BOYS_OK && stride == 0)
    {
        return BOYS_BAD_STRIDE;
    }

    if (code == BOYS_OK)
    {
        boys::compiled::FixedN(n, x, out, count, stride);
    }

    return code;
}

template <typename T> int ByOrder(int nmax, const T* x, T* out, std::size_t count) noexcept {
    const int code = Check(nmax, x, out, count);

    if (code == BOYS_OK)
    {
        boys::compiled::AllN(nmax, x, out, count, boys::ByOrder{});
    }

    return code;
}

template <typename T>
int ByArgument(int nmax, const T* x, T* out, std::size_t count, std::size_t stride) noexcept {
    const int code = Check(nmax, x, out, count);

    if (code == BOYS_OK && stride < static_cast<std::size_t>(nmax) + 1)
    {
        return BOYS_BAD_STRIDE;
    }

    if (code == BOYS_OK)
    {
        boys::compiled::AllN(nmax, x, out, count, boys::ByArgument{stride});
    }

    return code;
}

} // namespace

extern "C" {

int boys_single(int n, double x, double* out) {
    return Single(n, x, out);
}

int boys_single_f(int n, float x, float* out) {
    return Single(n, x, out);
}

int boys_all_orders(int nmax, double x, double* out) {
    return AllOrders(nmax, x, out);
}

int boys_all_orders_f(int nmax, float x, float* out) {
    return AllOrders(nmax, x, out);
}

int boys_fixed_n(int n, const double* x, double* out, size_t count, size_t stride) {
    return FixedN(n, x, out, count, stride);
}

int boys_fixed_n_f(int n, const float* x, float* out, size_t count, size_t stride) {
    return FixedN(n, x, out, count, stride);
}

int boys_all_n_by_order(int nmax, const double* x, double* out, size_t count) {
    return ByOrder(nmax, x, out, count);
}

int boys_all_n_by_order_f(int nmax, const float* x, float* out, size_t count) {
    return ByOrder(nmax, x, out, count);
}

int boys_all_n_by_argument(int nmax, const double* x, double* out, size_t count, size_t stride) {
    return ByArgument(nmax, x, out, count, stride);
}

int boys_all_n_by_argument_f(int nmax, const float* x, float* out, size_t count, size_t stride) {
    return ByArgument(nmax, x, out, count, stride);
}

const char* boys_version(void) {
    return boys::kVersion;
}

const char* boys_instruction_set(void) {
    return boys::compiled::InstructionSet();
}
}
