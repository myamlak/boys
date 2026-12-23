// The fast region-B exponential in a unit compiled with -ffast-math. Reassociation, no signed zeros
// and no traps together let a compiler cancel an added and subtracted constant, so a rounding
// written that way is lost although each flag alone leaves it intact. This unit holds the fast
// member against the accurate one over region B, at every partition that reaches region B.

#include <boys/boys_all.hpp>

#include <cmath>
#include <cstdio>

namespace {

template <boys::FitGranularity kGranularity, boys::RegionBExp kExp>
using Policy = boys::SeamPolicy<boys::FitRoute::kChebyshev,
                                boys::EvalScheme::kSplitClenshaw,
                                boys::BoysBudget::kFloat,
                                boys::PackAxis::kArguments,
                                kGranularity,
                                boys::DivisionForm::kExactDivision,
                                kExp>;

constexpr int kTop = 32;

template <boys::FitGranularity kGranularity>
bool Agrees(const char* name) {
    double worst = 0.0;
    double worstF32 = 0.0;

    for (int i = 0; i <= 1900; ++i)
    {
        const double x = 12.0 + 0.01 * i;
        double fast[kTop + 1];
        double accurate[kTop + 1];
        float fastF32[kTop + 1];
        float accurateF32[kTop + 1];
        boys::BoysAllOrders<Policy<kGranularity, boys::RegionBExp::kFast>>(kTop, x, fast);
        boys::BoysAllOrders<Policy<kGranularity, boys::RegionBExp::kAccurate>>(kTop, x, accurate);
        boys::BoysAllOrdersF32<Policy<kGranularity, boys::RegionBExp::kFast>>(
            kTop, static_cast<float>(x), fastF32);
        boys::BoysAllOrdersF32<Policy<kGranularity, boys::RegionBExp::kAccurate>>(
            kTop, static_cast<float>(x), accurateF32);

        for (int n = 0; n <= kTop; ++n)
        {
            worst = std::fmax(worst, std::fabs(fast[n] - accurate[n]) / accurate[0]);
            worstF32 = std::fmax(
                worstF32,
                std::fabs(static_cast<double>(fastF32[n]) - static_cast<double>(accurateF32[n])) /
                    static_cast<double>(accurateF32[0]));
        }
    }

    const bool ok = worst <= 1e-13 && worstF32 <= 1.5e-7;
    std::printf("%s: fast against accurate exponential, double %.2e, single %.2e of F_0: %s\n",
                name,
                worst,
                worstF32,
                ok ? "ok" : "FAIL");
    return ok;
}

} // namespace

int main() {
    const bool coarsest = Agrees<boys::FitGranularity::kCoarsest>("coarsest");
    const bool narrow = Agrees<boys::FitGranularity::kNarrow>("narrow");
    return coarsest && narrow ? 0 : 1;
}
