/// \file
/// Chooses the compiled calls for the processor.

#include "calls.hpp"
#include "processor.hpp"

#include <boys/compiled.hpp>

namespace boys::compiled {
namespace {

const Set& Choose() noexcept {
#if BOYS_X64
    switch (processor::Best())
    {
    case processor::Has::kAvx512:
        return kAvx512;
    case processor::Has::kAvx2:
        return kAvx2;
    case processor::Has::kBaseline:
        break;
    }
#endif

    return kBaseline;
}

const Set& Chosen() noexcept {
    static const Set& set = Choose();
    return set;
}

template <typename T> const Calls<T>& Of() noexcept;

template <> const Calls<double>& Of<double>() noexcept {
    return Chosen().fp64;
}

template <> const Calls<float>& Of<float>() noexcept {
    return Chosen().fp32;
}

std::size_t StrideOf(ByArgument layout, int nmax) noexcept {
    return layout.stride == 0 ? static_cast<std::size_t>(nmax) + 1 : layout.stride;
}

} // namespace

const char* InstructionSet() noexcept {
    return Chosen().name;
}

#define BOYS_DEFINE(T)                                                                             \
    T Single(int n, T x) noexcept {                                                                \
        return Of<T>().single(n, x);                                                               \
    }                                                                                              \
    void AllOrders(int nmax, T x, T* out) noexcept {                                               \
        Of<T>().allOrders(nmax, x, out);                                                           \
    }                                                                                              \
    void FixedN(int n, const T* x, T* out, std::size_t count, std::size_t stride) noexcept {       \
        Of<T>().fixedN(n, x, out, count, stride);                                                  \
    }                                                                                              \
    void AllN(int nmax, const T* x, T* out, std::size_t count, ByOrder) noexcept {                 \
        Of<T>().allNByOrder(nmax, x, out, count);                                                  \
    }                                                                                              \
    void AllN(int nmax, const T* x, T* out, std::size_t count, ByArgument layout) noexcept {       \
        Of<T>().allNByArgument(nmax, x, out, count, StrideOf(layout, nmax));                       \
    }                                                                                              \
    void AllNAtOrders(const int* n, const T* x, T* out, std::size_t count, ByOrder) noexcept {     \
        Of<T>().allNAtOrdersByOrder(n, x, out, count);                                             \
    }                                                                                              \
    void AllNAtOrders(                                                                             \
        const int* n, const T* x, T* out, std::size_t count, ByArgument layout) noexcept {         \
        Of<T>().allNAtOrdersByArgument(n, x, out, count, layout.stride);                           \
    }

BOYS_DEFINE(double)
BOYS_DEFINE(float)
#undef BOYS_DEFINE

} // namespace boys::compiled
