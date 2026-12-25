#pragma once

/// \file
/// The Chebyshev interpolation of LibintX (https://github.com/ValeevGroup/LibintX) on the CPU, for
/// one argument and for the registers of std::experimental::simd, as its integrals use it. From x =
/// 36 (117 above order 8) on it leaves out exp(-x). This adapter is this repository's own code.
/// LibintX is fetched separately under LGPL-3.0 and no code from it is in this file.

#include <boys/own_method.hpp>
#include <cassert>
#include <cstddef>
#include <experimental/simd>
#include <libintx/boys/chebyshev.h>

namespace compare {

/// LibintX for the orders 0 to kTop with its table for the orders 0 to kTable. The comparison calls
/// it with exactly this highest order.
template <int kTop, int kTable = kTop> struct Libintx {
    static constexpr const char* kName = "LibintX";
    static constexpr int kHighestOrder = kTop;

    static BOYS_FORCE_INLINE void AllOrders(int nmax, double x, double* out) noexcept {
        assert(nmax == kTop);
        static_cast<void>(nmax);
        double f[kTop + 1] = {};
        libintx::boys::chebyshev<kTable>().template compute<kTop>(x, f);

        for (int n = 0; n <= kTop; ++n)
        {
            out[n] = f[n];
        }
    }

    static BOYS_FORCE_INLINE void AllN(
        int nmax, const double* x, double* out, std::size_t count, boys::ByOrder) noexcept {
        assert(nmax == kTop);
        static_cast<void>(nmax);
        using Values = std::experimental::native_simd<double>;
        constexpr std::size_t kWidth = Values::size();
        const auto& table = libintx::boys::chebyshev<kTable>();

        for (std::size_t i = 0; i < count; i += kWidth)
        {
            const std::size_t left = count - i < kWidth ? count - i : kWidth;
            const Values at([&](std::size_t lane) { return x[i + (lane < left ? lane : 0)]; });
            Values f[kTop + 1] = {};
            table.template compute<kTop>(at, f);

            for (std::size_t n = 0; n <= kTop; ++n)
            {
                if (left == kWidth)
                {
                    f[n].copy_to(out + n * count + i, std::experimental::element_aligned);
                } else
                {
                    for (std::size_t lane = 0; lane < left; ++lane)
                    {
                        out[n * count + i + lane] = f[n][lane];
                    }
                }
            }
        }
    }
};

/// The same with one table for all orders, for programs that need more than one.
template <int kTop> using LibintxOneTable = Libintx<kTop, 32>;

} // namespace compare
