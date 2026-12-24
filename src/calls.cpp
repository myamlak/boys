/// \file
/// Compiled once for each instruction set, with BOYS_SET naming the object of src/calls.hpp it
/// defines.

#include "calls.hpp"

#include <boys/boys.hpp>

namespace boys::compiled {
namespace {

template <Value T> constexpr Calls<T> CallsOf() {
    return {
        [](int n, T x) noexcept { return boys::Single(n, x); },
        [](int nmax, T x, T* out) noexcept { boys::AllOrders(nmax, x, out); },
        [](int n, const T* x, T* out, std::size_t count, std::size_t stride) noexcept {
            boys::FixedN(n, x, out, count, stride);
        },
        [](int nmax, const T* x, T* out, std::size_t count) noexcept {
            boys::AllN(nmax, x, out, count, ByOrder{});
        },
        [](int nmax, const T* x, T* out, std::size_t count, std::size_t stride) noexcept {
            boys::AllN(nmax, x, out, count, ByArgument{stride});
        },
        [](const int* n, const T* x, T* out, std::size_t count) noexcept {
            boys::AllNAtOrders(n, x, out, count, ByOrder{});
        },
        [](const int* n, const T* x, T* out, std::size_t count, std::size_t stride) noexcept {
            boys::AllNAtOrders(n, x, out, count, ByArgument{stride});
        },
    };
}

} // namespace

extern constexpr Set BOYS_SET = {BOYS_AVX512 ? "AVX-512"
                                 : BOYS_AVX2 ? "AVX2"
                                             : "baseline",
                                 CallsOf<double>(),
                                 CallsOf<float>()};

} // namespace boys::compiled
