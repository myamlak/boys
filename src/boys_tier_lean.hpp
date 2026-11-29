#pragma once

// The include point of the library's tier-varying units. Private and never installed; in a dispatch
// build only a carried tier unit may include it. A tier object is lean by what its bodies call
// (the token's helpers, kDataOf, the tier codec), not by this set, which reaches the front door;
// tools/check_tier_symbols.py asserts the outcome.

#if BOYS_ISA_DISPATCH && !defined(BOYS_ISA_TIER_UNIT)
#error "boys_tier_lean.hpp is a carried tier's include point: in a dispatch build only a tier unit \
(BOYS_ISA_TIER_UNIT) includes it, and a client includes boys/boys.hpp"
#endif

#include "boys/boys.hpp"
