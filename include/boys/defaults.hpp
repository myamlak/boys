#pragma once

/// \file
/// The option each kind of call uses where a program names none: the function table, except on a
/// CUDA device in single precision for all orders at many arguments and for one order at many
/// arguments. A build can bring its own file instead. The option probe measures a processor or a
/// device and writes `boys_own_defaults.hpp` (docs/measuring.md). To use it, set the CMake
/// variable `BOYS_OWN_DEFAULTS` to its path; without CMake, define the macro `BOYS_OWN_DEFAULTS` as
/// 1 and put the file on the include path. Every source file of a program must be compiled with the
/// same choice.

#include "boys/options.hpp"

#if defined(__CUDACC__) || defined(__CUDA_ARCH__)
#include "boys/fit_tables/fp32_coarsest_powers.hpp"
#include "boys/fit_tables/fp32_narrow_powers.hpp"
#endif

#if defined(BOYS_OWN_DEFAULTS) && BOYS_OWN_DEFAULTS
#include <boys_own_defaults.hpp>
#endif
