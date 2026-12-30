#pragma once

/// \file
/// Every option's coefficients and tables. Include it where a program compares options; a program
/// that has chosen one includes that option's header alone and compiles faster.

#include "boys/device_tables/fp64_even_large.hpp"
#include "boys/device_tables/fp64_fine.hpp"
#include "boys/device_tables/fp64_fine_large.hpp"
#include "boys/fit_tables/fp32_coarsest_chebyshev.hpp"
#include "boys/fit_tables/fp32_coarsest_powers.hpp"
#include "boys/fit_tables/fp32_coarsest_quotient.hpp"
#include "boys/fit_tables/fp32_narrow_chebyshev.hpp"
#include "boys/fit_tables/fp32_narrow_powers.hpp"
#include "boys/fit_tables/fp32_narrow_quotient.hpp"
#include "boys/fit_tables/fp32_uniform_chebyshev.hpp"
#include "boys/fit_tables/fp32_uniform_powers.hpp"
#include "boys/fit_tables/fp32_uniform_quotient.hpp"
#include "boys/fit_tables/fp64_coarsest_chebyshev.hpp"
#include "boys/fit_tables/fp64_coarsest_powers.hpp"
#include "boys/fit_tables/fp64_coarsest_quotient.hpp"
#include "boys/fit_tables/fp64_narrow_chebyshev.hpp"
#include "boys/fit_tables/fp64_narrow_powers.hpp"
#include "boys/fit_tables/fp64_narrow_quotient.hpp"
#include "boys/fit_tables/fp64_uniform_chebyshev.hpp"
#include "boys/fit_tables/fp64_uniform_powers.hpp"
#include "boys/fit_tables/fp64_uniform_quotient.hpp"
