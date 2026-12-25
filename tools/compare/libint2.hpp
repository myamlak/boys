#pragma once

/// \file
/// The two evaluators of Libint 2 (https://github.com/evaleev/libint): the Chebyshev interpolation
/// that its engine uses, and the Taylor series. Both compute all orders at one argument. This
/// adapter is this repository's own code. Libint 2 is fetched separately under LGPL-3.0 for the
/// library (GPL-3.0 for its compiler) and no code from it is in this file.

#include <boys/own_method.hpp>
#include <libint2/boys.h>

namespace compare {

/// libint2::FmEval_Chebyshev7, the default in Libint's engine.
template <int kTop> struct Libint2 {
    static constexpr const char* kName = "Libint 2";
    static constexpr int kHighestOrder = kTop;

    static BOYS_FORCE_INLINE void AllOrders(int nmax, double x, double* out) noexcept {
        static const libint2::FmEval_Chebyshev7<double>& evaluator = Evaluator();
        evaluator.eval(out, x, nmax);
    }

private:
    static const libint2::FmEval_Chebyshev7<double>& Evaluator() {
        static const libint2::FmEval_Chebyshev7<double> evaluator(boys::kMaxOrder);
        return evaluator;
    }
};

/// libint2::FmEval_Taylor with seven terms, asked for 1e-15.
template <int kTop> struct Libint2Taylor {
    static constexpr const char* kName = "Libint 2, Taylor";
    static constexpr int kHighestOrder = kTop;

    static BOYS_FORCE_INLINE void AllOrders(int nmax, double x, double* out) noexcept {
        static const libint2::FmEval_Taylor<double, 7>& evaluator = Evaluator();
        evaluator.eval(out, x, nmax);
    }

private:
    static const libint2::FmEval_Taylor<double, 7>& Evaluator() {
        static const libint2::FmEval_Taylor<double, 7> evaluator(boys::kMaxOrder, 1e-15);
        return evaluator;
    }
};

} // namespace compare
