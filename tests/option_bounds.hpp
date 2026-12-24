#pragma once

/// \file
/// The proved bound of every fitted option for x < 32, written by tools/published_bounds.py.

namespace options {

// clang-format off
/// By partition, then Horner, split Clenshaw and quotients, then kOrders and kArguments with the three
/// divisions, each with the compiler's exponential and the library's.
inline constexpr double kFitBounds[3][3][8] = {
    {
     {1.1e-15, 1.4e-15, 6.2e-15, 6.5e-15, 6.8e-15, 7.1e-15, 6.2e-15, 6.5e-15},
     {1.6e-15, 1.9e-15, 6.7e-15, 7.0e-15, 7.3e-15, 7.6e-15, 6.7e-15, 7.0e-15},
     {1.2e-15, 1.5e-15, 6.4e-15, 6.7e-15, 7.0e-15, 7.3e-15, 6.4e-15, 6.7e-15},
    },
    {
     {8.6e-16, 1.2e-15, 6.2e-15, 6.5e-15, 6.7e-15, 7.1e-15, 6.2e-15, 6.5e-15},
     {1.1e-15, 1.4e-15, 6.3e-15, 6.6e-15, 6.9e-15, 7.2e-15, 6.3e-15, 6.6e-15},
     {1.1e-15, 1.5e-15, 6.4e-15, 6.7e-15, 7.0e-15, 7.3e-15, 6.4e-15, 6.7e-15},
    },
    {
     {9.2e-16, 9.2e-16, 9.2e-16, 9.2e-16, 9.2e-16, 9.2e-16, 9.2e-16, 9.2e-16},
     {1.1e-15, 1.1e-15, 1.1e-15, 1.1e-15, 1.1e-15, 1.1e-15, 1.1e-15, 1.1e-15},
     {7.8e-16, 7.8e-16, 7.8e-16, 7.8e-16, 7.8e-16, 7.8e-16, 7.8e-16, 7.8e-16},
    },
};

/// In single precision by partition and family, on the CPU and on a CUDA device.
inline constexpr double kFitBoundsF32[3][3] = {{1.6e-7, 1.8e-7, 1.4e-7}, {1.8e-7, 2.1e-7, 1.3e-7}, {1.4e-7, 1.4e-7, 1.3e-7}};
inline constexpr double kFitBoundsDevice[3][3] = {{2.5e-7, 2.5e-7, 2.0e-7}, {2.4e-7, 2.2e-7, 1.8e-7}, {1.4e-7, 1.4e-7, 1.3e-7}};
// clang-format on

} // namespace options
