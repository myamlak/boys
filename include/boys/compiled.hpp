#pragma once

/// \file
/// The default options, compiled for several instruction sets. The first call finds out what the
/// processor has. Use this where one program has to run on any processor, and link \c
/// boys::compiled (CMake) or the library file.
///
/// A program compiled for the processor it runs on is faster with boys/boys.hpp, which needs no
/// library: these calls cannot be compiled into a loop. Prefer the ones for many arguments here.
///
/// The parameters and the rules are those of boys/boys.hpp. The exact last digit can differ between
/// instruction sets.

#include "boys/options.hpp"

#include <cstddef>

/// The functions of the compiled library, which selects the instruction set at run time.
namespace boys::compiled {

/// The instruction set in use: "AVX-512", "AVX2" or "baseline".
const char* InstructionSet() noexcept;

/// F_n(x).
double Single(int n, double x) noexcept;
/// F_n(x) in single precision.
float Single(int n, float x) noexcept;

/// All orders at one argument, `out[n] = F_n(x)` for n from 0 to \p nmax.
void AllOrders(int nmax, double x, double* out) noexcept;
/// The same in single precision.
void AllOrders(int nmax, float x, float* out) noexcept;

/// One order at many arguments, `out[i * stride] = F_n(x[i])`.
void FixedN(
    int n, const double* x, double* out, std::size_t count, std::size_t stride = 1) noexcept;
/// The same in single precision.
void FixedN(int n, const float* x, float* out, std::size_t count, std::size_t stride = 1) noexcept;

/// All orders at many arguments, `out[n * count + i] = F_n(x[i])`.
void AllN(int nmax, const double* x, double* out, std::size_t count, ByOrder layout) noexcept;
/// The same in single precision.
void AllN(int nmax, const float* x, float* out, std::size_t count, ByOrder layout) noexcept;
/// All orders at many arguments, `out[i * stride + n] = F_n(x[i])`.
void AllN(int nmax, const double* x, double* out, std::size_t count, ByArgument layout) noexcept;
/// The same in single precision.
void AllN(int nmax, const float* x, float* out, std::size_t count, ByArgument layout) noexcept;

/// All orders at many arguments, each up to its own order, `out[k * count + i] = F_k(x[i])`.
void AllNAtOrders(
    const int* n, const double* x, double* out, std::size_t count, ByOrder layout) noexcept;
/// The same in single precision.
void AllNAtOrders(
    const int* n, const float* x, float* out, std::size_t count, ByOrder layout) noexcept;
/// All orders at many arguments, each up to its own order, `out[i * stride + k] = F_k(x[i])`. The
/// layout has to name a stride.
void AllNAtOrders(
    const int* n, const double* x, double* out, std::size_t count, ByArgument layout) noexcept;
/// The same in single precision.
void AllNAtOrders(
    const int* n, const float* x, float* out, std::size_t count, ByArgument layout) noexcept;

} // namespace boys::compiled
