#pragma once

/// \file
/// A method whose highest order is a template argument, for calls that know it only at run time.

#include <boys/own_method.hpp>
#include <cstddef>
#include <utility>

namespace compare {

/// Chooses Method<nmax> for nmax from 0 to kHighest.
template <template <int> typename Method, int kHighest> struct AtRunTime {
    static constexpr const char* kName = Method<kHighest>::kName;
    static constexpr int kHighestOrder = kHighest;

    static void AllOrders(int nmax, double x, double* out) noexcept {
        Choose(nmax, [&]<int kOrder>() { Method<kOrder>::AllOrders(kOrder, x, out); });
    }

    static void AllN(
        int nmax, const double* x, double* out, std::size_t count, boys::ByOrder layout) noexcept {
        Choose(nmax, [&]<int kOrder>() { Method<kOrder>::AllN(kOrder, x, out, count, layout); });
    }

private:
    template <typename Call> static void Choose(int nmax, const Call& call) {
        [&]<int... kOrders>(std::integer_sequence<int, kOrders...>) {
            using Function = void (*)(const Call&);
            static constexpr Function kFunctions[] = {
                [](const Call& chosen) { chosen.template operator()<kOrders>(); }...};
            kFunctions[nmax](call);
        }(std::make_integer_sequence<int, kHighest + 1>{});
    }
};

} // namespace compare
