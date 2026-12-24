/// \file
/// The C interface: checks, and then the compiled calls.

#include <boys/boys.h>
#include <boys/checked.hpp>
#include <boys/compiled.hpp>
#include <boys/version.hpp>

namespace {

using boys::checked::Status;

static_assert(BOYS_MAX_ORDER == boys::kMaxOrder);

static_assert(BOYS_BAD_ORDER == static_cast<int>(Status::kBadOrder));
static_assert(BOYS_BAD_ARGUMENT == static_cast<int>(Status::kBadArgument));
static_assert(BOYS_BAD_ARRAY == static_cast<int>(Status::kBadArray));
static_assert(BOYS_BAD_STRIDE == static_cast<int>(Status::kBadStride));

template <typename T>
int Check(int n,
          const T* x,
          const T* out,
          std::size_t count,
          std::size_t stride = 1,
          std::size_t smallest = 1) noexcept {
    return static_cast<int>(boys::checked::detail::Check(n, x, out, count, stride, smallest));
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
    const int code = Check(n, x, out, count, stride);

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
    const int code = Check(nmax, x, out, count, stride, static_cast<std::size_t>(nmax) + 1);

    if (code == BOYS_OK)
    {
        boys::compiled::AllN(nmax, x, out, count, boys::ByArgument{stride});
    }

    return code;
}

template <typename T>
int AtOrdersByOrder(const int* n, const T* x, T* out, std::size_t count) noexcept {
    const int code = static_cast<int>(boys::checked::detail::CheckOrders(n, x, out, count));

    if (code == BOYS_OK)
    {
        boys::compiled::AllNAtOrders(n, x, out, count, boys::ByOrder{});
    }

    return code;
}

template <typename T>
int AtOrdersByArgument(
    const int* n, const T* x, T* out, std::size_t count, std::size_t stride) noexcept {
    const int code =
        static_cast<int>(boys::checked::detail::CheckOrders(n, x, out, count, &stride));

    if (code == BOYS_OK)
    {
        boys::compiled::AllNAtOrders(n, x, out, count, boys::ByArgument{stride});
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

int boys_all_n_at_orders_by_order(const int* n, const double* x, double* out, size_t count) {
    return AtOrdersByOrder(n, x, out, count);
}

int boys_all_n_at_orders_by_order_f(const int* n, const float* x, float* out, size_t count) {
    return AtOrdersByOrder(n, x, out, count);
}

int boys_all_n_at_orders_by_argument(
    const int* n, const double* x, double* out, size_t count, size_t stride) {
    return AtOrdersByArgument(n, x, out, count, stride);
}

int boys_all_n_at_orders_by_argument_f(
    const int* n, const float* x, float* out, size_t count, size_t stride) {
    return AtOrdersByArgument(n, x, out, count, stride);
}

const char* boys_version(void) {
    return boys::kVersion;
}

const char* boys_instruction_set(void) {
    return boys::compiled::InstructionSet();
}
}
