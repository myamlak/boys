#pragma once

/// \file
/// What the option probe's main program (probe.cpp) and its two measuring parts, for the CPU
/// (cpu.cpp, cpu_options.cpp) and for a CUDA device (cuda.cu, cuda_options.cu), share.

#include <array>
#include <boys/boys.hpp>
#include <boys/own_method.hpp>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

/// The order where the build names one (the CMake variable BOYS_PROBE_ORDER), or -1: the calls are
/// then measured with an order known only at run time.
#if !defined(BOYS_PROBE_ORDER)
#define BOYS_PROBE_ORDER (-1)
#endif

// The user's own methods (the CMake variable BOYS_PROBE_METHODS): a header that defines
// BoysProbeMethods as a boys::Methods<...>.
#if defined(BOYS_PROBE_METHODS)
#include BOYS_PROBE_METHODS
#endif

namespace probe {

#if defined(BOYS_PROBE_METHODS)
/// The name of that header, for the file of defaults.
inline constexpr const char* kMethodsHeader = BOYS_PROBE_METHODS_NAME;
#endif

/// What a method of the user's own says about the size of its tables.
template <typename Method> constexpr std::size_t TableBytesOf() {
    if constexpr (requires { Method::kTableBytes; })
    {
        return Method::kTableBytes;
    } else
    {
        return 0;
    }
}

inline constexpr int kKnownOrder = BOYS_PROBE_ORDER;
inline constexpr int kOrders = boys::kMaxOrder + 1;

/// Arguments with the same order that a program has at the same time.
struct Block {
    std::size_t begin;
    std::size_t count;
    int order;
};

/// What the calls get to do: the program's own arguments and orders, or ones like them.
struct Work {
    std::vector<double> x;
    std::vector<int> order; ///< the order of each argument
    std::vector<Block> blocks; ///< the calls for many arguments
    std::vector<int> mixedOrders; ///< for the call with an order for each argument
    std::size_t otherData = 0; ///< bytes the program reads between two blocks
    bool byArgument = false; ///< the layout of the calls for all orders at many arguments

    template <typename T> std::vector<T> Arguments() const {
        std::vector<T> converted;
        converted.reserve(x.size());

        for (const double each : x)
        {
            converted.push_back(static_cast<T>(each));
        }

        return converted;
    }
};

/// One option in one kind of call.
struct Candidate {
    boys::Call call;
    bool fp64;
    std::string name;
    std::string code; ///< the option in C++
    std::string header; ///< its coefficients; empty for the function table
    std::size_t tableBytes; ///< what it reads for x below 32
    std::function<double()> nsPerArgument; ///< runs the work once
};

/// A part of the options, which one source file measures.
using Register = void (*)(const Work&, std::vector<Candidate>&);

/// The bytes of the function table below 32.
template <typename Real>
inline constexpr std::size_t kFunctionTableBytes =
    std::size_t{32} * 16 * boys::kSeriesRow * sizeof(Real);

/// \name What each of the two programs provides
/// \{
extern const char* const kTarget; ///< "kCpu" or "kCuda"
std::string Machine(); ///< the processor or device, and how the probe was compiled for it
std::string Warning(); ///< something the user should know first, or nothing
std::vector<Candidate> Candidates(const Work& work);
/// The time per argument that the measurement itself adds to the library's calls: the shortest one
/// since the program started.
double NsOfTheRest(const Work& work, boys::Call call, bool fp64);
/// \}

} // namespace probe
