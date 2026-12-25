#pragma once

/// \file
/// A file of defaults such as the option probe writes, for tests/own_defaults.cpp.

#include "boys/fit_tables/fp32_uniform_quotient.hpp"
#include "boys/fit_tables/fp64_narrow_powers.hpp"
#include "boys/options.hpp"

template <> struct boys::DefaultOption<boys::Target::kCpu, double, boys::Call::kAllN> {
    using Type = boys::Option<boys::Route::kChebyshev,
                              boys::Partition::kNarrow,
                              boys::Scheme::kHorner,
                              boys::Pack::kArguments>;
};

template <> struct boys::DefaultOption<boys::Target::kCpu, float, boys::Call::kSingle> {
    using Type = boys::Option<boys::Route::kRational>;
};

// Also restore the function table where the library's own default is a fit.
template <> struct boys::DefaultOption<boys::Target::kCuda, float, boys::Call::kAllN> {
    using Type = boys::FunctionTable;
};
