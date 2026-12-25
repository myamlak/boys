#pragma once

/// \file
/// Two published methods in the versions that the authors of FABO wrote with Highway
/// (benchmark/ports/cpu in https://github.com/LXYan2333/fabo): R. Vikhamar-Sandberg and M. Repisky,
/// J. Chem. Phys. 164, 154111 (2026), and D. N. Laikov, J. Chem. Phys. 163, 024104 (2025),
/// https://doi.org/10.1063/5.0275063. Both promise an absolute error, not a relative one. They need
/// GCC on Linux for x86-64: exp(-x) comes from the vector library of glibc. For a CUDA device there
/// is a version of the first one (benchmark/quick/vsr_boys.h) for the orders to 12. This adapter is
/// this repository's own code. The ports it calls are fetched separately with FABO under FABO's
/// license (MPL-2.0 or LGPL-3.0-only) and no code from them is in this file.

#include <boys/own_method.hpp>
#include <cassert>
#include <cstddef>

#if defined(__CUDACC__)
#include <benchmark/quick/vsr_boys.h>

namespace compare {

/// The method of Vikhamar-Sandberg and Repisky in a kernel.
template <int kTop> struct VikhamarRepisky {
    static constexpr const char* kName = "Vikhamar-Sandberg";
    static constexpr int kHighestOrder = kTop;

    static __device__ void DeviceAllOrders(
        const double*, int nmax, double x, double* out, std::size_t stride) {
        FaboVsrBoys(nmax, x, out, stride);
    }
};

} // namespace compare
#else
#include <hwy/highway.h>
#include <laikov_global_approximation/boys.h>
#include <vikhamar_sandberg_repisky_minimax/source/boys.h>

namespace compare {

/// What the two have in common. \p Library has a function `Boys<kTop>(d, x)`. The comparison calls
/// them with exactly this highest order, and they take no other.
template <typename Library, int kTop> struct Published {
    static constexpr int kHighestOrder = kTop;

    static BOYS_FORCE_INLINE void AllOrders(int nmax, double x, double* out) noexcept {
        assert(nmax == kTop);
        static_cast<void>(nmax);
        Vectors(hwy::HWY_NAMESPACE::CappedTag<double, 1>(), &x, out, 1);
    }

    static BOYS_FORCE_INLINE void AllN(
        int nmax, const double* x, double* out, std::size_t count, boys::ByOrder) noexcept {
        assert(nmax == kTop);
        static_cast<void>(nmax);
        Vectors(hwy::HWY_NAMESPACE::ScalableTag<double>(), x, out, count);
    }

private:
    template <typename D>
    static HWY_ATTR void Vectors(D d, const double* x, double* out, std::size_t count) {
        namespace hn = hwy::HWY_NAMESPACE;
        const std::size_t width = hn::Lanes(d);

        for (std::size_t i = 0; i < count; i += width)
        {
            const std::size_t left = count - i;
            const auto f = left < width ? Library::template Boys<kTop>(d, hn::LoadN(d, x + i, left))
                                        : Library::template Boys<kTop>(d, hn::LoadU(d, x + i));

            for (std::size_t n = 0; n <= kTop; ++n)
            {
                if (left < width)
                {
                    hn::StoreN(f[n], d, out + n * count + i, left);
                } else
                {
                    hn::StoreU(f[n], d, out + n * count + i);
                }
            }
        }
    }
};

struct VikhamarCode {
    template <int kTop, typename D, typename V> static HWY_INLINE auto Boys(D d, V x) {
        return fast_boys::benchmark::vikhamar_sandberg_repisky::boys<kTop>(d, x);
    }
};

struct LaikovCode {
    template <int kTop, typename D, typename V> static HWY_INLINE auto Boys(D d, V x) {
        return fast_boys::benchmark::laikov::boys<kTop>(d, x);
    }
};

/// The method of Vikhamar-Sandberg and Repisky.
template <int kTop> struct VikhamarRepisky : Published<VikhamarCode, kTop> {
    static constexpr const char* kName = "Vikhamar-Sandberg";
};

/// The method of Laikov.
template <int kTop> struct Laikov : Published<LaikovCode, kTop> {
    static constexpr const char* kName = "Laikov";
};

} // namespace compare
#endif
