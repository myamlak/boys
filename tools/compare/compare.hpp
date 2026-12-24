#pragma once

/// \file
/// The parts of the comparison that its files share. tools/compare_libraries.py compiles
/// compare_order.cpp once for each highest order, so that this can happen at the same time, and
/// compare.cpp once.

#include <algorithm>
#include <boys/boys.hpp>
#include <boys/every_option.hpp>
#include <boys/fit_tables/fp64_uniform_powers.hpp>
#include <boys/own_method.hpp>
#include <boys/reference.hpp>
#include <cstddef>
#include <functional>
#include <string>
#include <utility>
#include <vector>

// Defines compare::Orders, a std::integer_sequence of the highest orders, compare::Others<kOrder>,
// the other methods, and compare::OthersAtRunTime, those for an order known at run time.
#include "compared.hpp"

namespace compare {

using boys::ByOrder;

// The options of this library that take part.
using Own = boys::Methods<boys::FunctionTable, boys::Option<boys::Route::kChebyshev>>;

/// Arguments that stand together, and what belongs to them.
struct Work {
    std::string name;
    std::vector<double> x;
    std::vector<std::pair<std::size_t, int>> calls; // the end of each call and its order
};

/// F_n(x) of all orders with 28 digits.
struct Exact {
    boys::reference::Pair f[boys::reference::kTop + 1];
};

/// Arguments with their exact values.
struct Expected {
    Work work;
    std::vector<Exact> exact;
};

/// One method in one kind of call at one order, and its times.
struct Row {
    std::string call;
    int order; // -1: known at run time
    const Work* work;
    std::string method;
    std::function<void()> run;
    bool derived; // the method has no version of its own for this call
    double early = 1e300;
    double late = 1e300;
};

template <typename Method> std::string Name() {
    return boys::OptionLike<Method> ? "boys, " + boys::NameOf<Method>() : boys::NameOf<Method>();
}

template <typename Method> constexpr int HighestOrder() {
    if constexpr (requires { Method::kHighestOrder; })
    {
        return Method::kHighestOrder;
    } else
    {
        return boys::kMaxOrder;
    }
}

// Whether a method has versions of its own for these calls, as every option has. Otherwise
// boys/own_method.hpp makes them from AllOrders.
template <typename Method>
inline constexpr bool kHasSingle = boys::OptionLike<Method> || requires { Method::Single(0, 0.0); };

template <typename Method>
inline constexpr bool kHasFixedN =
    boys::OptionLike<Method> || requires(const double* x, double* out) {
        Method::FixedN(0, x, out, std::size_t{1}, std::size_t{1});
    };

template <typename Method>
inline constexpr bool kHasAllN =
    boys::OptionLike<Method> ||
    requires(const double* x, double* out) { Method::AllN(0, x, out, std::size_t{1}, ByOrder{}); };

// The results have a place of their own, which all methods share.
inline double* Out(std::size_t count) {
    static std::vector<double> out;

    if (out.size() < count)
    {
        out.resize(count);
    }

    return out.data();
}

/// Adds the rows of all methods at the highest order kOrder. Defined in compare_order.cpp.
template <int kOrder> void AddOrder(const Work& work, std::vector<Row>& rows);

/// Prints the errors of all methods at the highest order kOrder. Defined in compare_order.cpp.
template <int kOrder> void ErrorsAt(const Expected& expected);

} // namespace compare
