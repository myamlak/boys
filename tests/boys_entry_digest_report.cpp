// The cross-release record: one JSON line per runnable tier with the entry digest of every default
// entry (tests/entry_digest.hpp). Built at two releases and compared by tools/compare_entry_digests.py,
// equal lines are the evidence a release is a patch. It reads only the public surface and the sweep
// header, so the same file builds at a release that does not carry it.

#include <boys/boys.hpp>

#include "entry_digest.hpp"

#include <cstdint>
#include <cstdio>

namespace {

/// Prints one record line.
///
/// \param label  what the caller named this build (toolchain, configuration), echoed verbatim
/// \param shape  `dispatch` or `compile-time`
/// \param tier   the tier the digest was read at
/// \param digest the entry digest
void PrintLine(const char* label, const char* shape, const char* tier, std::uint64_t digest) {
    std::printf("{\"boys\": \"%s\", \"build\": \"%s\", \"shape\": \"%s\", \"tier\": \"%s\", "
                "\"fp16_seam\": %d, \"digest\": \"%016llx\"}\n",
                boys::kVersionString, label, shape, tier, BoysFp16 ? 1 : 0,
                static_cast<unsigned long long>(digest));
}

} // namespace

int main(int argc, char** argv) {
    const char* label = argc > 1 ? argv[1] : "unlabelled";

#if BOYS_ISA_DISPATCH && BOYS_ISA_TIER_FORCING
    // Every carried tier this processor can execute, each forced in turn; the dispatcher's own
    // selection is restored before the program leaves.
    if (boys::BoysForceTier(boys::BoysIsaTier::kBaseline))
    {
        PrintLine(label, "dispatch", "baseline", entry_digest::Bits());
    }

    if (boys::BoysAvx2Available() && boys::BoysForceTier(boys::BoysIsaTier::kAvx2))
    {
        PrintLine(label, "dispatch", "avx2", entry_digest::Bits());
    }

    boys::BoysClearForcedTier();
#elif BOYS_ISA_DISPATCH
    PrintLine(label, "dispatch", "selected", entry_digest::Bits());
#else
    PrintLine(label, "compile-time", BOYS_ISA_AVX2_FMA ? "avx2" : "baseline",
              entry_digest::Bits());
#endif

    return 0;
}
