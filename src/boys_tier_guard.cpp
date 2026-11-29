// The two refusals a carried tier's announcement can reach, defined once, at the baseline tier: a
// tier object names them and carries none of the C runtime's printing (the UCRT's fprintf is
// inline, and would be one name in both tier objects). Every other unit keeps the inline copy in
// boys/isa_tiers.hpp; the lines printed are that copy's, word for word.

#include "boys/isa_tiers.hpp"

#if !BOYS_ISA_DISPATCH
#error "boys_tier_guard.cpp defines the dispatch build's out-of-line refusals; the header-only \
shape keeps them inline"
#endif

#include <cstdio>
#include <cstdlib>

namespace boys::detail::tier_guard {

namespace {

using ::boys::BOYS_DETAIL_ISA_NAMESPACE::kernel::tier_guard::IsaProfile;

} // namespace

void MixedTiers(const char* axis, const char* mine, const char* theirs) noexcept {
    std::fprintf(stderr,
                 "boys: %s is not one flag set across this program - this translation unit is "
                 "%s, an earlier one was %s; compile every translation unit of a program, this "
                 "library's included, with one flag set\n",
                 axis, mine, theirs);
    std::fflush(stderr);
    std::abort();
}

void RefusedClientTier(int tier) noexcept {
    std::fprintf(stderr,
                 "boys: this translation unit was compiled at %s in a dispatch build, where every "
                 "unit that is not one of the library's tier units must be compiled at %s; the "
                 "vector tier is selected at run time by the library's dispatcher\n",
                 IsaProfile(tier), IsaProfile(0));
    std::fflush(stderr);
    std::abort();
}

} // namespace boys::detail::tier_guard
