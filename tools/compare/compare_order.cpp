/// \file
/// The loops of all methods at one highest order, kOrder, which the compiler option
/// -DCOMPARE_ORDER=... gives.

#include "compare.hpp"

#include <cmath>
#include <cstdio>

namespace compare {
namespace {

template <int kOrder, typename Method> void AddKnown(const Work& work, std::vector<Row>& rows) {
    const double* const x = work.x.data();
    const std::size_t count = work.x.size();
    Out(count * (boys::kMaxOrder + 1));
    const auto add = [&](const char* call, bool own, std::function<void()> run) {
        rows.push_back({call, kOrder, &work, Name<Method>(), std::move(run), !own});
    };
    add("one order, one x", kHasSingle<Method>, [=] {
        double* const out = Out(count);

        for (std::size_t i = 0; i < count; ++i)
        {
            out[i] = boys::Single<kOrder, Method>(x[i]);
        }
    });
    add("all orders, one x", true, [=] {
        double* const out = Out(count);

        for (std::size_t i = 0; i < count; ++i)
        {
            boys::AllOrders<kOrder, Method>(x[i], out + i * (kOrder + 1));
        }
    });
    add("one order, many x", kHasFixedN<Method>, [=] {
        boys::FixedN<kOrder, Method>(x, Out(count), count);
    });
    add("all orders, many x", kHasAllN<Method>, [=] {
        boys::AllN<kOrder, Method>(x, Out(count), count, ByOrder{});
    });
}

// The largest errors of F_0 to F_kOrder in both calls for all orders: relative to F_n(x), which is
// what this library promises, and absolute, which is what some others promise.
template <int kOrder, typename Method> void Errors(const Expected& expected) {
    const Work& work = expected.work;
    const std::size_t count = work.x.size();
    constexpr std::size_t kOrders = kOrder + 1;
    std::vector<double> one(count * kOrders);
    std::vector<double> many(count * kOrders);
    boys::AllN<kOrder, Method>(work.x.data(), many.data(), count, ByOrder{});
    double relative = 0.0;
    double absolute = 0.0;
    int order = 0;
    double at = 0.0;

    for (std::size_t i = 0; i < count; ++i)
    {
        boys::AllOrders<kOrder, Method>(work.x[i], one.data() + i * kOrders);
        const boys::reference::Pair* const f = expected.exact[i].f;

        for (std::size_t n = 0; n < kOrders; ++n)
        {
            for (const double value : {one[i * kOrders + n], many[n * count + i]})
            {
                double error = boys::reference::Error(value, f[n]);
                error = error >= 0.0 ? error : INFINITY; // not a number
                absolute = std::max(absolute, error * f[n].high);

                if (f[n].high >= 2.3e-308 && error > relative)
                {
                    relative = error;
                    order = static_cast<int>(n);
                    at = work.x[i];
                }
            }
        }
    }

    std::printf("error;%d;%s;%s;%.3e;%.3e;%d;%.17g\n",
                kOrder,
                work.name.c_str(),
                Name<Method>().c_str(),
                relative,
                absolute,
                order,
                at);
}

} // namespace

template <int kOrder> void AddOrder(const Work& work, std::vector<Row>& rows) {
    const auto add = [&]<typename Method>() { AddKnown<kOrder, Method>(work, rows); };
    Own::ForEach(add);
    compare::Others<kOrder>::ForEach([&]<typename Method>() {
        if constexpr (HighestOrder<Method>() >= kOrder)
        {
            add.template operator()<Method>();
        }
    });
}

template <int kOrder> void ErrorsAt(const Expected& expected) {
    const auto see = [&]<typename Method>() {
        if constexpr (HighestOrder<Method>() >= kOrder)
        {
            Errors<kOrder, Method>(expected);
        }
    };
    Own::ForEach(see);
    compare::Others<kOrder>::ForEach(see);
}

template void AddOrder<COMPARE_ORDER>(const Work& work, std::vector<Row>& rows);
template void ErrorsAt<COMPARE_ORDER>(const Expected& expected);

} // namespace compare
