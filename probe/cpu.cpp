/// \file
/// The CPU's part of the probe, apart from the measured loops (cpu_options.cpp).

#include "cpu.hpp"

#include "processor.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>

namespace probe {

const char* const kTarget = "kCpu";

// Where the sums go, so that the compiler cannot leave the reading out.
volatile double g_sink = 0.0;

void ReadOtherData(std::size_t bytes) {
    if (bytes == 0)
    {
        return;
    }

    static const std::vector<double> data(bytes / sizeof(double) + 1, 1.0);
    double sum = 0.0;

    for (std::size_t i = 0; i < bytes / sizeof(double); i += 64 / sizeof(double))
    {
        sum += data[i];
    }

    g_sink = sum;
}

std::string Compiler() {
#if defined(__clang__)
    return "Clang " + std::to_string(__clang_major__) + "." + std::to_string(__clang_minor__);
#elif defined(__GNUC__)
    return "GCC " + std::to_string(__GNUC__) + "." + std::to_string(__GNUC_MINOR__);
#elif defined(_MSC_VER)
    return "Visual C++ " + std::to_string(_MSC_VER / 100) + "." + std::to_string(_MSC_VER % 100);
#else
    return "an unknown compiler";
#endif
}

std::string Machine() {
    return std::string(boys::processor::Name()) + ", compiled for " + CompiledFor() + " by " +
           Compiler();
}

std::string Warning() {
    using boys::processor::Has;
    const Has has = boys::processor::Best();
    const std::string compiled = CompiledFor();
    const bool less =
        (has == Has::kAvx512 && compiled != "AVX-512") || (has == Has::kAvx2 && compiled != "AVX2");
    return less
               ? std::string("This processor also has ") +
                     (has == Has::kAvx512 ? "AVX-512" : "AVX2") +
                     ", which the probe is not compiled for. That is right only if your program is "
                     "not compiled for it either (CMake variable BOYS_PROBE_FLAGS)."
               : "";
}

std::vector<Candidate> Candidates(const Work& work) {
    std::vector<Candidate> all;

    for (const Register part : {RegisterFp64Family0,
                                RegisterFp64Family1,
                                RegisterFp64Family2,
                                RegisterFp32Family0,
                                RegisterFp32Family1,
                                RegisterFp32Family2})
    {
        part(work, all);
    }

    return all;
}

double NsOfTheRest(const Work& work, boys::Call, bool) {
    using Clock = std::chrono::steady_clock;

    if (work.otherData == 0)
    {
        return 0.0; // one look at the clock for the whole work
    }

    static double best = 1e300;
    std::chrono::duration<double, std::nano> took{};

    for (std::size_t i = 0; i < work.blocks.size(); ++i)
    {
        const auto start = Clock::now();
        took += Clock::now() - start;
    }

    best = std::min(best, took.count() / static_cast<double>(work.x.size()));
    return best;
}

} // namespace probe
