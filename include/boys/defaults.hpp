#pragma once

/// \file
/// The option each kind of call uses where a program names none: the function table, unless the
/// build brings a file of its own. The option probe measures a processor or a device and writes
/// that file, `boys_own_defaults.hpp` (docs/choosing-an-option.md). To use it, set the CMake
/// variable `BOYS_OWN_DEFAULTS` to its path; without CMake, define the macro `BOYS_OWN_DEFAULTS` as
/// 1 and put the file on the include path. Every source file of a program must be compiled with the
/// same choice.

#include "boys/options.hpp"

#if defined(BOYS_OWN_DEFAULTS) && BOYS_OWN_DEFAULTS
#include <boys_own_defaults.hpp>
#endif
