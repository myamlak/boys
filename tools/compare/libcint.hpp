#pragma once

/// \file
/// The function of libcint (https://github.com/sunqm/libcint), compiled from its file src/fmt.c.
/// This adapter is this repository's own code. libcint is fetched separately under Apache-2.0 and
/// no code from it is in this file.

#include <boys/own_method.hpp>

extern "C" void gamma_inc_like(double* f, double t, int m);

namespace compare {

/// libcint's gamma_inc_like: all orders at one argument.
template <int kTop> struct Libcint {
    static constexpr const char* kName = "libcint";
    static constexpr int kHighestOrder = kTop;

    static void AllOrders(int nmax, double x, double* out) noexcept {
        gamma_inc_like(out, x, nmax);
    }
};

} // namespace compare
