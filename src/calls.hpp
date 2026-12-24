#pragma once

/// \file
/// The calls of one precision, compiled for one instruction set.

#include <boys/options.hpp>
#include <cstddef>

namespace boys::compiled {

template <Value T> struct Calls {
    T (*single)(int, T) noexcept;
    void (*allOrders)(int, T, T*) noexcept;
    void (*fixedN)(int, const T*, T*, std::size_t, std::size_t) noexcept;
    void (*allNByOrder)(int, const T*, T*, std::size_t) noexcept;
    void (*allNByArgument)(int, const T*, T*, std::size_t, std::size_t) noexcept;
    void (*allNAtOrdersByOrder)(const int*, const T*, T*, std::size_t) noexcept;
    void (*allNAtOrdersByArgument)(const int*, const T*, T*, std::size_t, std::size_t) noexcept;
};

struct Set {
    const char* name;
    Calls<double> fp64;
    Calls<float> fp32;
};

// src/calls.cpp defines each of these where the build compiles it for that instruction set.
extern const Set kBaseline;
extern const Set kAvx2;
extern const Set kAvx512;

} // namespace boys::compiled
