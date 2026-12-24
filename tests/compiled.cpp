/// \file
/// The compiled library and the C interface against the header, and the choice of the instructions.

#include "support.hpp"

#include <boys/boys.h>
#include <boys/boys.hpp>
#include <boys/compiled.hpp>
#include <boys/version.hpp>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

support::Checks g_checks;

// Two results of the same value can differ in the last digits between instruction sets.
template <typename T> bool Same(T a, T b) {
    return std::fabs(a - b) <= T(sizeof(T) == 8 ? 1e-15 : 1.3e-7) * std::fabs(b);
}

template <typename T, typename C> void Precision(const C& c) {
    constexpr int kOrder = 9;
    constexpr std::size_t kRow = kOrder + 1;
    constexpr std::size_t kCount = 21;
    T x[kCount];
    int n[kCount];
    T header[kCount * kRow];

    for (std::size_t i = 0; i < kCount; ++i)
    {
        x[i] = T(0.37) * static_cast<T>(i * i);
        n[i] = static_cast<int>(i % kRow);
    }

    boys::AllN(kOrder, x, header, kCount, boys::ByArgument{});
    T byOrder[kCount * kRow];
    T byArgument[kCount * kRow];
    T own[kCount * kRow] = {};
    T ownByArgument[kCount * kRow] = {};
    T cByOrder[kCount * kRow];
    T cByArgument[kCount * kRow];
    T cOwn[kCount * kRow] = {};
    T cOwnByArgument[kCount * kRow] = {};
    T fixed[kCount];
    T cFixed[kCount];
    boys::compiled::AllN(kOrder, x, byOrder, kCount, boys::ByOrder{});
    boys::compiled::AllN(kOrder, x, byArgument, kCount, boys::ByArgument{});
    boys::compiled::AllNAtOrders(n, x, own, kCount, boys::ByOrder{});
    boys::compiled::AllNAtOrders(n, x, ownByArgument, kCount, boys::ByArgument{kRow});
    boys::compiled::FixedN(kOrder, x, fixed, kCount);
    g_checks.That(c.byOrder(kOrder, x, cByOrder, kCount) == BOYS_OK, "boys_all_n_by_order");
    g_checks.That(c.byArgument(kOrder, x, cByArgument, kCount, kRow) == BOYS_OK,
                  "boys_all_n_by_argument");
    g_checks.That(c.ownByOrder(n, x, cOwn, kCount) == BOYS_OK, "boys_all_n_at_orders_by_order");
    g_checks.That(c.ownByArgument(n, x, cOwnByArgument, kCount, kRow) == BOYS_OK,
                  "boys_all_n_at_orders_by_argument");
    g_checks.That(c.fixedN(kOrder, x, cFixed, kCount, 1) == BOYS_OK, "boys_fixed_n");

    for (std::size_t i = 0; i < kCount; ++i)
    {
        T all[kRow];
        T cAll[kRow];
        boys::compiled::AllOrders(kOrder, x[i], all);
        g_checks.That(c.allOrders(kOrder, x[i], cAll) == BOYS_OK, "boys_all_orders");
        g_checks.That(Same(fixed[i], header[i * kRow + kOrder]) && Same(cFixed[i], fixed[i]),
                      "FixedN");

        for (std::size_t k = 0; k < kRow; ++k)
        {
            const T is = header[i * kRow + k];
            T single = T(0);
            g_checks.That(c.single(static_cast<int>(k), x[i], &single) == BOYS_OK, "boys_single");
            g_checks.That(Same(single, is) &&
                              Same(boys::compiled::Single(static_cast<int>(k), x[i]), is),
                          "Single");
            g_checks.That(Same(all[k], is) && Same(cAll[k], is), "AllOrders");
            g_checks.That(Same(byOrder[k * kCount + i], is) && Same(cByOrder[k * kCount + i], is),
                          "AllN by order");
            g_checks.That(Same(byArgument[i * kRow + k], is) && Same(cByArgument[i * kRow + k], is),
                          "AllN by argument");
            const T other = static_cast<int>(k) <= n[i] ? is : T(0);
            g_checks.That(Same(own[k * kCount + i], other) &&
                              Same(ownByArgument[i * kRow + k], other),
                          "AllNAtOrders");
            g_checks.That(Same(cOwn[k * kCount + i], other) &&
                              Same(cOwnByArgument[i * kRow + k], other),
                          "AllNAtOrders in C");
        }
    }

    T out = T(-7);
    const T negative = T(-1);
    g_checks.That(c.single(33, T(1), &out) == BOYS_BAD_ORDER, "an order above 32");
    g_checks.That(c.single(3, negative, &out) == BOYS_BAD_ARGUMENT, "a negative argument");
    g_checks.That(c.allOrders(3, std::numeric_limits<T>::quiet_NaN(), &out) == BOYS_BAD_ARGUMENT,
                  "a NaN");
    g_checks.That(c.single(3, T(1), nullptr) == BOYS_BAD_ARRAY, "a missing array");
    g_checks.That(c.byArgument(3, x, &out, 1, 3) == BOYS_BAD_STRIDE, "a short stride");
    g_checks.That(c.fixedN(3, x, &out, 1, 0) == BOYS_BAD_STRIDE, "a stride of 0");
    const int orders[2] = {0, 3};
    const int badOrders[2] = {0, 33};
    g_checks.That(c.ownByArgument(orders, x, &out, 2, 3) == BOYS_BAD_STRIDE,
                  "a stride below the largest order");
    g_checks.That(c.ownByArgument(orders, x, &out, 1, 0) == BOYS_BAD_STRIDE, "no stride");
    g_checks.That(c.ownByOrder(badOrders, x, &out, 2) == BOYS_BAD_ORDER, "an order in an array");
    g_checks.That(c.ownByOrder(nullptr, x, &out, 1) == BOYS_BAD_ARRAY, "missing orders");
    g_checks.That(c.ownByOrder(nullptr, nullptr, nullptr, 0) == BOYS_OK &&
                      c.ownByArgument(nullptr, nullptr, nullptr, 0, 0) == BOYS_OK &&
                      c.byArgument(3, nullptr, nullptr, 0, 0) == BOYS_OK &&
                      c.fixedN(3, nullptr, nullptr, 0, 0) == BOYS_OK,
                  "no arguments");
    g_checks.That(out == T(-7), "a refused call writes nothing");
}

// What the operating system says about the processor: not by the way the library asks.
void Processor() {
    using boys::processor::Has;
    const Has has = boys::processor::Best();
    const char* const names[] = {"baseline", "AVX2", "AVX-512"};
    g_checks.That(std::strcmp(boys_instruction_set(), names[static_cast<int>(has)]) == 0,
                  "the compiled library takes the best instruction set");
#if BOYS_X64 && defined(_WIN32)
    const bool avx2 = IsProcessorFeaturePresent(40) != 0; // PF_AVX2_INSTRUCTIONS_AVAILABLE
    const bool avx512 = IsProcessorFeaturePresent(41) != 0; // PF_AVX512F_INSTRUCTIONS_AVAILABLE
    g_checks.That(has == Has::kBaseline || avx2, "Windows reports AVX2");
    g_checks.That(has != Has::kAvx512 || avx512, "Windows reports AVX-512");
    g_checks.That(has != Has::kBaseline || !avx2, "AVX2 is found");
#elif BOYS_X64 && defined(__linux__)
    std::ifstream file("/proc/cpuinfo");
    std::string line;

    while (std::getline(file, line) && line.rfind("flags", 0) != 0)
    {
    }

    if (!line.empty())
    {
        const auto flag = [&](const char* name) {
            return (line + ' ').find(' ' + std::string(name) + ' ') != std::string::npos;
        };
        const bool avx2 = flag("avx2") && flag("fma");
        const bool avx512 = avx2 && flag("avx512f") && flag("avx512vl") && flag("avx512dq");
        g_checks.That(has == (avx512 ? Has::kAvx512
                              : avx2 ? Has::kAvx2
                                     : Has::kBaseline),
                      "/proc/cpuinfo names the same instruction set");
    }
#endif
}

} // namespace

int main() {
    std::printf("boys %s, %s\n", boys_version(), boys_instruction_set());
    g_checks.That(std::strcmp(boys_version(), boys::kVersion) == 0, "the version");

    struct {
        decltype(&boys_single) single = boys_single;
        decltype(&boys_all_orders) allOrders = boys_all_orders;
        decltype(&boys_fixed_n) fixedN = boys_fixed_n;
        decltype(&boys_all_n_by_order) byOrder = boys_all_n_by_order;
        decltype(&boys_all_n_by_argument) byArgument = boys_all_n_by_argument;
        decltype(&boys_all_n_at_orders_by_order) ownByOrder = boys_all_n_at_orders_by_order;
        decltype(&boys_all_n_at_orders_by_argument) ownByArgument =
            boys_all_n_at_orders_by_argument;
    } fp64;

    struct {
        decltype(&boys_single_f) single = boys_single_f;
        decltype(&boys_all_orders_f) allOrders = boys_all_orders_f;
        decltype(&boys_fixed_n_f) fixedN = boys_fixed_n_f;
        decltype(&boys_all_n_by_order_f) byOrder = boys_all_n_by_order_f;
        decltype(&boys_all_n_by_argument_f) byArgument = boys_all_n_by_argument_f;
        decltype(&boys_all_n_at_orders_by_order_f) ownByOrder = boys_all_n_at_orders_by_order_f;
        decltype(&boys_all_n_at_orders_by_argument_f) ownByArgument =
            boys_all_n_at_orders_by_argument_f;
    } fp32;

    Processor();
    Precision<double>(fp64);
    Precision<float>(fp32);
    return g_checks.Report();
}
