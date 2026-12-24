#pragma once

/// \file
/// What the test programs share.

#include "processor.hpp"

#include <boys/platform.hpp>
#include <cstdio>

// The build says which instructions a test is for. The library must have chosen them.
#if defined(BOYS_TEST_AVX512)
static_assert(BOYS_AVX512, "the compiler's options do not give this test AVX-512");
#elif defined(BOYS_TEST_AVX2)
static_assert(BOYS_AVX2 && !BOYS_AVX512, "the compiler's options do not give this test AVX2");
#endif

namespace support {

/// The exit code of a test that the processor cannot run.
inline constexpr int kSkipped = 77;

/// Whether this processor has the instructions this program is compiled for.
inline bool CanRun() {
    using boys::processor::Has;
    const Has has = boys::processor::Best();
    const bool can = BOYS_AVX512 ? has == Has::kAvx512 : BOYS_AVX2 ? has != Has::kBaseline : true;

    if (!can)
    {
        std::puts(
            "skipped: the processor does not have the instructions this test is compiled for");
    }

    return can;
}

/// Counts what went wrong.
class Checks {
public:
    /// Prints \p what where \p good is false.
    void That(bool good, const char* what) {
        ++made_;

        if (!good)
        {
            ++failed_;

            if (failed_ <= 20)
            {
                std::printf("FAILED: %s\n", what);
            }
        }
    }

    /// The exit code of the program.
    int Report() const {
        std::printf("%d checks, %d failed\n%s\n", made_, failed_, failed_ == 0 ? "PASS" : "FAIL");
        return failed_ == 0 && made_ > 0 ? 0 : 1;
    }

private:
    int made_ = 0;
    int failed_ = 0;
};

} // namespace support
