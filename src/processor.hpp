#pragma once

/// \file
/// What the processor and the operating system support.

#if defined(__x86_64__) || defined(_M_X64)
#define BOYS_X64 1
#else
#define BOYS_X64 0
#endif

#if BOYS_X64 && defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#elif BOYS_X64
#include <cpuid.h>
#endif

#include <cstring>
#include <string>

namespace boys::processor {

enum class Has { kBaseline, kAvx2, kAvx512 };

/// The best instruction set the library has code for.
inline Has Best() noexcept {
#if !BOYS_X64
    return Has::kBaseline;
#elif defined(_MSC_VER) && !defined(__clang__)
    int leaf[4];
    __cpuid(leaf, 0);

    if (leaf[0] < 7)
    {
        return Has::kBaseline;
    }

    __cpuid(leaf, 1);
    const bool saves = (leaf[2] & (1 << 27)) != 0;
    const bool fma = (leaf[2] & (1 << 12)) != 0;
    const unsigned long long state = saves ? _xgetbv(0) : 0;
    __cpuidex(leaf, 7, 0);
    const bool avx2 = (leaf[1] & (1 << 5)) != 0;
    const unsigned needed = (1u << 16) | (1u << 17) | (1u << 31); // F, DQ, VL
    const bool avx512 = (static_cast<unsigned>(leaf[1]) & needed) == needed;

    if (!fma || !avx2 || (state & 0x6) != 0x6)
    {
        return Has::kBaseline;
    }

    return avx512 && (state & 0xe6) == 0xe6 ? Has::kAvx512 : Has::kAvx2;
#else
    __builtin_cpu_init();

    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma"))
    {
        return Has::kBaseline;
    }

    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vl") &&
                   __builtin_cpu_supports("avx512dq")
               ? Has::kAvx512
               : Has::kAvx2;
#endif
}

/// The processor's own name for itself, where it has one.
inline std::string Name() {
#if !BOYS_X64
    return "this processor";
#else
    unsigned text[13] = {};

#if defined(_MSC_VER) && !defined(__clang__)
    int highest[4];
    __cpuid(highest, static_cast<int>(0x80000000u));
    const bool named = static_cast<unsigned>(highest[0]) >= 0x80000004u;
#else
    const bool named = __get_cpuid_max(0x80000000u, nullptr) >= 0x80000004u;
#endif

    for (unsigned part = 0; named && part < 3; ++part)
    {
#if defined(_MSC_VER) && !defined(__clang__)
        int leaf[4];
        __cpuid(leaf, static_cast<int>(0x80000002u + part));
        std::memcpy(text + 4 * part, leaf, sizeof(leaf));
#else
        __get_cpuid(0x80000002u + part,
                    text + 4 * part,
                    text + 4 * part + 1,
                    text + 4 * part + 2,
                    text + 4 * part + 3);
#endif
    }

    std::string name(reinterpret_cast<const char*>(text));
    name.erase(0, name.find_first_not_of(' '));
    return name.empty() ? "this processor" : name;
#endif
}

} // namespace boys::processor
