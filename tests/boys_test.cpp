#include "boys/boys_coefficients_d_far.hpp"
#include "boys/boys_coefficients_d_coarse_cheb.hpp"
#include "boys/kernels.hpp"
#include "boys/boys_coefficients.hpp"
// The far representation's scaled table: this test names it and the default set does not open it.
// The split Clenshaw fit at the coarsest granularity: the SIMD lane's scalar reading.
#include "boys/boys_impl.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <gtest/gtest.h>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

// The bars below that stand on a measured figure of the shipped build's arm: what the
// far-representation entries deliver resolves through the build's default rows (src/boys.cpp runs
// their ladders at kDefaultDivisionForm), so a configure pointed at another header
// (-DBOYS_BUILD_DEFAULTS) serves another arithmetic, and JudgeShippedBar is where that is read.
#if defined(BOYS_BUILD_DEFAULTS_REPLACED)
constexpr bool kDefaultRowsAreReplaced = true;
#else
constexpr bool kDefaultRowsAreReplaced = false;
#endif

// True when a value is under a bar that is a measured figure of the shipped build's arm: a build
// whose default rows are a replacement's takes and prints the reading instead of judging it.
bool JudgeShippedBar(double value, const char* what, int n, double x, double bar) {
    if (kDefaultRowsAreReplaced)
    {
        std::printf("recorded, not judged: %s = %.6g at n = %d, x = %.17g; the bar %.3g is the "
                    "shipped build's figure, and this build's default rows are a replacement's, "
                    "so its own figures are the option probe's report\n",
                    what, value, n, x, bar);
        return true;
    }

    return value <= bar;
}

struct ReferenceRow {
    int n;
    double x;
    double value;
};

// The committed reference grid (tools/gen_boys_coefficients.py, 45-digit mpmath
// values of F_n at the double in each row's x column): the kernel's accuracy gate.
std::vector<ReferenceRow> LoadReference() {
    const std::string path = std::string(BoysDataDir) + "/boys_reference.csv";
    std::ifstream file(path);

    if (!file)
    {
        ADD_FAILURE() << "missing reference data: " << path;
        return {};
    }

    std::vector<ReferenceRow> rows;
    std::string line;
    std::getline(file, line); // header

    while (std::getline(file, line))
    {
        std::stringstream ss(line);
        std::string cell;
        ReferenceRow row{};
        std::getline(ss, cell, ',');
        row.n = std::stoi(cell);
        std::getline(ss, cell, ',');
        row.x = std::strtod(cell.c_str(), nullptr);
        std::getline(ss, cell, ',');
        row.value = std::strtod(cell.c_str(), nullptr);
        // The committed grid ends at x = 100, beyond which region C's asymptotic form
        // covers every F_n; the filter guards an extension past the series' limit (~x = 250).
        if (row.x <= 100.0)
        {
            rows.push_back(row);
        }
    }

    return rows;
}

// The flat absolute bar the double lanes' fits were placed against over region C, with a small
// margin over the design target: the reference values carry ~1e-17 double-rounding, and the fits
// are validated at 4.5e-14. It is kept for the flat readings of a whole-grid worst below; each
// cell is judged at the lane's published figure, DoubleBound below.
constexpr double kDoubleTolerance = 5.5e-14;
constexpr float kFloatTolerance = 1.5e-7f;

// Per-region worst bounds for the double single lane, each within one significant
// digit of its measured worst - region A <= 5e-15 (3.109e-15: the (5, 1/16) grid's
// low-x rounding, bit-identical on every toolchain and an order inside the promise
// there), B <= 3e-14 (2.9e-14), C the flat bar (5.0e-14 at (32, x1)).
constexpr double kRegionATolerance = 5e-15;
constexpr double kRegionBTolerance = 3e-14;

// Region bucketing: A is x < kExtendedBX0, E the extended band [kExtendedBX0, kX0)
// (per-range F0 seed + upward recursion, per kmax tier), B is [kX0, kX1), C is
// x >= kX1. The boundaries are the shipped kernel's own (boys_coefficients.hpp).
enum class BoysRegion : std::uint8_t { A, B, C, E };

BoysRegion RegionOf(double x) {
    using boys::detail::kExtendedBX0;
    using boys::detail::kX0;
    using boys::detail::kX1;

    if (x < kX0)
    {
        return x >= kExtendedBX0 ? BoysRegion::E : BoysRegion::A;
    }

    if (x < kX1)
    {
        return BoysRegion::B;
    }

    return BoysRegion::C;
}

// Per-region worst-error accumulator over the committed reference grid.
struct RegionWorsts {
    double a = 0.0;
    double b = 0.0;
    double c = 0.0;
    double e = 0.0;

    // The candidate error and its x - the per-region max accumulator's pair.
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
    void Update(double error, double x) {
        switch (RegionOf(x))
        {
        case BoysRegion::A:
            a = std::max(a, error);
            break;

        case BoysRegion::B:
            b = std::max(b, error);
            break;

        case BoysRegion::C:
            c = std::max(c, error);
            break;

        case BoysRegion::E:
            e = std::max(e, error);
            break;
        }
    }
};

std::vector<ReferenceRow> gReference = LoadReference();

// The double lanes' published figure at a cell whose ladder rung is F_0(x): the larger of
// 1e-13 * F_n(x) and 1e-13 * F_0(x), and F falling with the order makes the rung's arm the wider
// one (README.md, "What the bound is, and what it is not").
double DoubleBound(double rung) { return 1e-13 * rung; }

// The ladder's first rung F_0(x) at each argument of the committed reference, whose every x
// carries an order-0 row.
double Rung(double x) {
    static const std::map<double, double> rungs = [] {
        std::map<double, double> out;
        for (const ReferenceRow& row : gReference)
        {
            if (row.n == 0)
            {
                out[row.x] = row.value;
            }
        }
        return out;
    }();

    const auto it = rungs.find(x);
    EXPECT_TRUE(it != rungs.end()) << "the reference carries no F_0 row at x=" << x;
    return it != rungs.end() ? it->second : 0.0;
}

#if BoysFp16
// The fp16 reference is the certified double lane (5e-14) at the fp16-rounded argument,
// and the tolerance is the 1e-7 base of the fp16 bound plus one half-ULP of that reference,
// strictly stronger than the error-bounded 1.5e-7 + 1/2 ULP contract - the fp16 output
// quantizes at ~1e-3 near x = 0, far above any 1e-7 absolute assertion.
double HalfUlp(boys::F16 x) {
    return 0.5 * (static_cast<double>(boys::NextUp(x)) - static_cast<double>(x));
}

double HalfUlp(boys::Bf16 x) {
    return 0.5 * (static_cast<double>(boys::NextUp(x)) - static_cast<double>(x));
}

// Reference-grid sweep shared by the F16/Bf16 single and batch tests. The half type is
// the API: the engine receives the fp16-rounded argument, the reference is the certified
// double lane at that same rounded argument, and the tolerance is the fp16 bound above.
template <typename Half,
          Half (*SingleFn)(int, Half) noexcept,
          void (*BatchFn)(int, Half, Half*) noexcept>
void RunReferenceChecks(const char* label) {
    double worstSingle = 0.0;
    double worstBatch = 0.0;
    RegionWorsts singleWorst;
    RegionWorsts batchWorst;
    RegionWorsts singleWorstTolerance;
    RegionWorsts batchWorstTolerance;
    std::vector<Half> batch(boys::kMaxBoysOrder + 1);

    for (const auto& row : gReference)
    {
        // Two steps on purpose: the F16/Bf16 fallback constructors are float-taking,
        // so the narrowing is spelled out rather than left to the compiler.
        const Half x = static_cast<Half>(static_cast<float>(row.x));
        const double reference = boys::BoysSingle(row.n, static_cast<double>(x));
        const Half half = static_cast<Half>(static_cast<float>(reference));
        const double tolerance = 1e-7 + HalfUlp(half);
        const double single = static_cast<double>(SingleFn(row.n, x));
        const double singleError = std::abs(single - reference);
        EXPECT_LE(singleError, tolerance)
            << "n=" << row.n << " x=" << row.x << " got=" << single << " want=" << reference;
        worstSingle = std::max(worstSingle, singleError);
        singleWorst.Update(singleError, row.x);
        singleWorstTolerance.Update(tolerance, row.x);
        BatchFn(row.n, x, batch.data());

        for (int k = 0; k <= row.n; ++k)
        {
            // The row tolerance is tied to F_{row.n}(x), which underflows to fp16 zero at
            // large x for high orders; each batch element needs its own F_k(x) half-ULP.
            const double batchReference = boys::BoysSingle(k, static_cast<double>(x));
            const double batchTolerance =
                1e-7 + HalfUlp(static_cast<Half>(static_cast<float>(batchReference)));
            const double batchError = std::abs(static_cast<double>(batch[k]) - batchReference);
            EXPECT_LE(batchError, batchTolerance)
                << "batch F" << k << " at x=" << row.x << " got=" << static_cast<double>(batch[k])
                << " want=" << batchReference;
            worstBatch = std::max(worstBatch, batchError);
            batchWorst.Update(batchError, row.x);
            batchWorstTolerance.Update(batchTolerance, row.x);
        }
    }

    // fp16 accuracy cells: per-region worst <= 1e-7 + one half-ULP of representation,
    // the certified mixed-precision contract; the per-value asserts above imply it.
    EXPECT_LE(singleWorst.a, singleWorstTolerance.a) << "fp16 single region A (x < kX0)";
    EXPECT_LE(singleWorst.b, singleWorstTolerance.b) << "fp16 single region B (kX0 <= x < kX1)";
    EXPECT_LE(singleWorst.c, singleWorstTolerance.c) << "fp16 single region C (x >= kX1)";
    EXPECT_LE(singleWorst.e, singleWorstTolerance.e)
        << "fp16 single extended band (kExtendedBX0 <= x < kX0)";
    EXPECT_LE(batchWorst.a, batchWorstTolerance.a) << "fp16 batch region A (x < kX0)";
    EXPECT_LE(batchWorst.b, batchWorstTolerance.b) << "fp16 batch region B (kX0 <= x < kX1)";
    EXPECT_LE(batchWorst.c, batchWorstTolerance.c) << "fp16 batch region C (x >= kX1)";
    EXPECT_LE(batchWorst.e, batchWorstTolerance.e)
        << "fp16 batch extended band (kExtendedBX0 <= x < kX0)";

    std::printf(
        "%s: worst single |error| = %.3e (region A %.3e, region B %.3e, region C %.3e, "
        "extended band %.3e), "
        "worst batch |error| = %.3e (region A %.3e, region B %.3e, region C %.3e, "
        "extended band %.3e); "
        "single region budgets %.3e/%.3e/%.3e/%.3e, batch region budgets %.3e/%.3e/%.3e/%.3e\n",
        label,
        worstSingle,
        singleWorst.a,
        singleWorst.b,
        singleWorst.c,
        singleWorst.e,
        worstBatch,
        batchWorst.a,
        batchWorst.b,
        batchWorst.c,
        batchWorst.e,
        singleWorstTolerance.a,
        singleWorstTolerance.b,
        singleWorstTolerance.c,
        singleWorstTolerance.e,
        batchWorstTolerance.a,
        batchWorstTolerance.b,
        batchWorstTolerance.c,
        batchWorstTolerance.e);
}

// SIMD-lane sweep shared by the F16/Bf16 tests: each region lane must agree with the
// scalar fp16 lane within one half-ULP (both compute in F32 and round to the same half
// type). Draw ranges stay inside the region bands: fp16 spacing is 2^-7 near x0 and
// 2^-6 near x1, so the double ranges used above would round across a boundary.
template <typename Half,
          Half (*SingleFn)(int, Half) noexcept,
          void (*BatchFn)(int, Half, Half*) noexcept,
          void (*SimdAFn)(int, const Half*, Half*, std::size_t) noexcept,
          void (*SimdBFn)(int, const Half*, Half*, std::size_t) noexcept,
          void (*SimdCFn)(int, const Half*, Half*, std::size_t) noexcept>
void RunSimdLaneChecks() {
    std::mt19937_64 rng(97531);
    constexpr std::size_t kCount = 4096;
    const int n = 8;
    std::vector<Half> x(kCount);
    std::vector<Half> out(kCount);
    std::vector<Half> batchOut(kCount * (boys::kMaxBoysOrder + 1));

    // Region A (x < x0): same-n array. The tolerance is one full ULP here and in regions
    // B and C: the SIMD kernel maps x to the Chebyshev argument with one fused
    // multiply-add where the scalar lane rounds each step separately, so the two F32
    // values can straddle a half grid step within ~1e-10 of an fp16 rounding boundary.
    std::uniform_real_distribution<float> xdA(1e-4f, 11.85f);

    for (auto& v : x)
    {
        v = static_cast<Half>(xdA(rng));
    }

    SimdAFn(n, x.data(), out.data(), kCount);

    for (std::size_t i = 0; i < kCount; ++i)
    {
        const Half scalar = SingleFn(n, x[i]);
        EXPECT_LE(std::abs(static_cast<float>(out[i]) - static_cast<float>(scalar)),
                  2.0 * HalfUlp(scalar))
            << "region A i=" << i << " x=" << static_cast<float>(x[i]);
    }

    // Region B (x0 <= x < x1): full batch layout.
    std::uniform_real_distribution<float> xdB(11.95f, 28.95f);

    for (auto& v : x)
    {
        v = static_cast<Half>(xdB(rng));
    }

    SimdBFn(n, x.data(), batchOut.data(), kCount);

    for (std::size_t i = 0; i < kCount; ++i)
    {
        std::array<Half, boys::kMaxBoysOrder + 1> scalar{};
        BatchFn(n, x[i], scalar.data());

        for (int k = 0; k <= n; ++k)
        {
            EXPECT_LE(std::abs(static_cast<float>(batchOut[k * kCount + i]) -
                               static_cast<float>(scalar[k])),
                      2.0 * HalfUlp(scalar[k]))
                << "region B i=" << i << " k=" << k << " x=" << static_cast<float>(x[i]);
        }
    }

    // Region C (x >= x1).
    std::uniform_real_distribution<float> xdC(29.1f, 60.0f);

    for (auto& v : x)
    {
        v = static_cast<Half>(xdC(rng));
    }

    SimdCFn(n, x.data(), out.data(), kCount);

    for (std::size_t i = 0; i < kCount; ++i)
    {
        const Half scalar = SingleFn(n, x[i]);
        EXPECT_LE(std::abs(static_cast<float>(out[i]) - static_cast<float>(scalar)),
                  2.0 * HalfUlp(scalar))
            << "region C i=" << i << " x=" << static_cast<float>(x[i]);
    }

    // Tail fallbacks: counts that are not multiples of eight exercise the scalar tail;
    // count = 0 must be a no-op; each region takes its own domain's arguments (documented).
    const std::array<Half, 5> tailA = {static_cast<Half>(1.0f),
                                       static_cast<Half>(2.0f),
                                       static_cast<Half>(5.0f),
                                       static_cast<Half>(8.0f),
                                       static_cast<Half>(11.0f)};
    const std::array<Half, 5> tailC = {static_cast<Half>(30.0f),
                                       static_cast<Half>(35.0f),
                                       static_cast<Half>(40.0f),
                                       static_cast<Half>(45.0f),
                                       static_cast<Half>(50.0f)};
    std::array<Half, 5> tailOut{};
    SimdAFn(n, tailA.data(), tailOut.data(), 5);

    for (std::size_t i = 0; i < 5; ++i)
    {
        EXPECT_LE(
            std::abs(static_cast<float>(tailOut[i]) - static_cast<float>(SingleFn(n, tailA[i]))),
            HalfUlp(SingleFn(n, tailA[i])));
    }

    SimdCFn(n, tailC.data(), tailOut.data(), 5);

    for (std::size_t i = 0; i < 5; ++i)
    {
        EXPECT_LE(
            std::abs(static_cast<float>(tailOut[i]) - static_cast<float>(SingleFn(n, tailC[i]))),
            HalfUlp(SingleFn(n, tailC[i])));
    }

    SimdAFn(n, tailA.data(), tailOut.data(), 0);
    SimdBFn(n, tailA.data(), batchOut.data(), 0);
    SimdCFn(n, tailC.data(), tailOut.data(), 0);
}
#endif // BoysFp16

} // namespace

TEST(BoysTest, ReferenceDataLoaded) {
    EXPECT_GT(gReference.size(), 500u);
}

TEST(BoysTest, SingleMatchesReferenceDouble) {
    double worst = 0.0;
    RegionWorsts regionWorst;

    for (const auto& row : gReference)
    {
        const double value = boys::BoysSingle(row.n, row.x);
        const double error = std::abs(value - row.value);
        EXPECT_LE(error, DoubleBound(Rung(row.x)))
            << "n=" << row.n << " x=" << row.x << " got=" << value << " want=" << row.value;
        worst = std::max(worst, error);
        regionWorst.Update(error, row.x);
    }

    // Per-region worsts over the committed grid against the accuracy
    // record's cells (see kRegionATolerance/kRegionBTolerance above).
    EXPECT_LE(regionWorst.a, kRegionATolerance) << "region A (x < kX0)";
    EXPECT_LE(regionWorst.b, kRegionBTolerance) << "region B (kX0 <= x < kX1)";
    EXPECT_LE(regionWorst.c, kDoubleTolerance) << "region C (x >= kX1)";

    EXPECT_LE(regionWorst.e, kRegionBTolerance) << "extended band (kExtendedBX0 <= x < kX0)";

    std::printf("BoysSingle: worst |error| = %.3e (region A %.3e, region B %.3e, region C %.3e, "
                "extended band %.3e)\n",
                worst,
                regionWorst.a,
                regionWorst.b,
                regionWorst.c,
                regionWorst.e);
}

TEST(BoysTest, BatchMatchesReferenceDouble) {
    // The batch downward recursion is the path the weighted region-A fits
    // exist for; it must hold the same tolerance as the single evaluations.
    double worst = 0.0;
    RegionWorsts regionWorst;
    std::vector<double> batch(boys::kMaxBoysOrder + 1);

    for (const auto& row : gReference)
    {
        boys::BoysAllOrders(row.n, row.x, batch.data());

        for (int k = 0; k <= row.n; ++k)
        {
            // The reference value for (k, row.x), scanned out of the grid.
            double reference = 0.0;

            for (const auto& other : gReference)
            {
                if (other.n == k && other.x == row.x)
                {
                    reference = other.value;
                    break;
                }
            }

            const double error = std::abs(batch[k] - reference);
            EXPECT_LE(error, DoubleBound(Rung(row.x)))
                << "batch F" << k << " at x=" << row.x << " got=" << batch[k]
                << " want=" << reference;
            worst = std::max(worst, error);
            regionWorst.Update(error, row.x);
        }
    }

    // The batch lane's flat reading per region is the fits' own bar, 5.5e-14 - the
    // weighted region-A worst was measured at 1.6e-14, so a 1e-15 bound would not hold
    // here - while each cell above is judged at the lane's published figure, the
    // ladder-scaled arm.
    EXPECT_LE(regionWorst.a, kDoubleTolerance) << "batch region A (x < kX0)";
    EXPECT_LE(regionWorst.b, kDoubleTolerance) << "batch region B (kX0 <= x < kX1)";
    EXPECT_LE(regionWorst.c, kDoubleTolerance) << "batch region C (x >= kX1)";
    EXPECT_LE(regionWorst.e, kDoubleTolerance) << "batch extended band (kExtendedBX0 <= x < kX0)";

    std::printf("BoysAllOrders: worst |error| = %.3e (region A %.3e, region B %.3e, region C %.3e, "
                "extended band %.3e)\n",
                worst,
                regionWorst.a,
                regionWorst.b,
                regionWorst.c,
                regionWorst.e);
}

TEST(BoysTest, SingleMatchesReferenceFloat) {
    float worst = 0.0f;
    RegionWorsts regionWorst;

    for (const auto& row : gReference)
    {
        if (row.x > 100.0)
        {
            continue;
        }

        const float value = boys::BoysSingleF32(row.n, static_cast<float>(row.x));
        const float error = std::abs(value - static_cast<float>(row.value));
        EXPECT_LE(error, kFloatTolerance)
            << "n=" << row.n << " x=" << row.x << " got=" << value << " want=" << row.value;
        worst = std::max(worst, error);
        regionWorst.Update(static_cast<double>(error), row.x);
    }

    // Float accuracy rows are budget-style cells: <= 1.5e-7 per region.
    EXPECT_LE(regionWorst.a, static_cast<double>(kFloatTolerance)) << "region A (x < kX0)";
    EXPECT_LE(regionWorst.b, static_cast<double>(kFloatTolerance)) << "region B (kX0 <= x < kX1)";
    EXPECT_LE(regionWorst.c, static_cast<double>(kFloatTolerance)) << "region C (x >= kX1)";
    EXPECT_LE(regionWorst.e, static_cast<double>(kFloatTolerance))
        << "extended band (kExtendedBX0 <= x < kX0)";

    std::printf("BoysSingleF32: worst |error| = %.3e (region A %.3e, region B %.3e, region C %.3e, "
                "extended band %.3e)\n",
                worst,
                regionWorst.a,
                regionWorst.b,
                regionWorst.c,
                regionWorst.e);
}

TEST(BoysTest, BatchMatchesReferenceFloat) {
    float worst = 0.0f;
    RegionWorsts regionWorst;
    std::vector<float> batch(boys::kMaxBoysOrder + 1);

    for (const auto& row : gReference)
    {
        if (row.x > 100.0)
        {
            continue;
        }

        boys::BoysAllOrdersF32(row.n, static_cast<float>(row.x), batch.data());

        for (int k = 0; k <= row.n; ++k)
        {
            double reference = 0.0;

            for (const auto& other : gReference)
            {
                if (other.n == k && other.x == row.x)
                {
                    reference = other.value;
                    break;
                }
            }

            const float error = std::abs(batch[k] - static_cast<float>(reference));
            EXPECT_LE(error, kFloatTolerance) << "batch F" << k << " at x=" << row.x
                                              << " got=" << batch[k] << " want=" << reference;
            worst = std::max(worst, error);
            regionWorst.Update(static_cast<double>(error), row.x);
        }
    }

    // Float accuracy rows are budget-style cells: <= 1.5e-7 per region.
    EXPECT_LE(regionWorst.a, static_cast<double>(kFloatTolerance)) << "batch region A (x < kX0)";
    EXPECT_LE(regionWorst.b, static_cast<double>(kFloatTolerance))
        << "batch region B (kX0 <= x < kX1)";
    EXPECT_LE(regionWorst.c, static_cast<double>(kFloatTolerance)) << "batch region C (x >= kX1)";
    EXPECT_LE(regionWorst.e, static_cast<double>(kFloatTolerance))
        << "batch extended band (kExtendedBX0 <= x < kX0)";

    std::printf("BoysAllOrdersF32: worst |error| = %.3e (region A %.3e, region B %.3e, region C %.3e, "
                "extended band %.3e)\n",
                worst,
                regionWorst.a,
                regionWorst.b,
                regionWorst.c,
                regionWorst.e);
}

TEST(BoysTest, ZeroArgumentIsExact) {
    for (int n = 0; n <= boys::kMaxBoysOrder; ++n)
    {
        EXPECT_DOUBLE_EQ(boys::BoysSingle(n, 0.0), 1.0 / (2.0 * n + 1.0));
        EXPECT_FLOAT_EQ(boys::BoysSingleF32(n, 0.0f), 1.0f / (2.0f * static_cast<float>(n) + 1.0f));
    }

    double batch[boys::kMaxBoysOrder + 1];
    boys::BoysAllOrders(8, 0.0, batch);

    for (int k = 0; k <= 8; ++k)
    {
        EXPECT_DOUBLE_EQ(batch[k], 1.0 / (2.0 * k + 1.0));
    }

    float batchF32[boys::kMaxBoysOrder + 1];
    boys::BoysAllOrdersF32(8, 0.0f, batchF32);

    for (int k = 0; k <= 8; ++k)
    {
        EXPECT_FLOAT_EQ(batchF32[k], 1.0f / (2.0f * static_cast<float>(k) + 1.0f));
    }
}

TEST(BoysTest, BatchConsistentWithSingleDouble) {
    // Two arithmetic paths (seed + recursion vs. per-order fits), combined bound.
    std::mt19937_64 rng(12345);
    std::uniform_real_distribution<double> xd(1e-4, 40.0);
    std::vector<double> batch(boys::kMaxBoysOrder + 1);

    for (int sample = 0; sample < 200; ++sample)
    {
        const double x = xd(rng);
        const int nmax = static_cast<int>(rng() % (boys::kMaxBoysOrder + 1));
        boys::BoysAllOrders(nmax, x, batch.data());

        for (int k = 0; k <= nmax; ++k)
        {
            const double single = boys::BoysSingle(k, x);
            EXPECT_LE(std::abs(batch[k] - single), 1e-13) << "n=" << k << " x=" << x;
        }
    }
}

TEST(BoysTest, AsymptoticBehavior) {
    // F_0(x) ~ 1/2 sqrt(pi/x) for large x; values decay monotonically.
    for (double x : {30.0, 40.0, 50.0, 100.0})
    {
        const double f0 = boys::BoysSingle(0, x);
        EXPECT_NEAR(f0, 0.886226925452758014 / std::sqrt(x), 5e-14);
    }

    double previous = 2.0;

    for (int i = 0; i <= 100; ++i)
    {
        const double x = 0.1 * i;
        const double f0 = boys::BoysSingle(0, x);
        EXPECT_LE(f0, previous);
        previous = f0;
    }
}

TEST(BoysTest, ScaledFarRepresentationIsSelectableAndNotSelected) {
    // The table's name is held to its contract: the default entry's outside its span, and the
    // committed reference grid's inside. The arguments straddle the span, its edges and the region
    // boundaries, so a fallback that missed any of them would show here.
    using boys::FarRepresentation;
    constexpr int kMax = boys::kMaxBoysOrder;
    std::vector<double> named(kMax + 1);
    std::vector<double> shipped(kMax + 1);

    for (double x : {0.5, 11.5, 12.5, 28.5, boys::detail::kX1, 30.0, 60.0, 116.0, 117.0, 400.0})
    {
        // The table's name is the default entry's outside the span, bit for bit:
        // the table answers [kScaledFarX0, kScaledFarX1) and nothing beside it.
        if (x < boys::detail::kScaledFarX0 || x >= boys::detail::kScaledFarX1)
        {
            boys::BoysAllOrders(kMax, x, shipped.data());
            boys::BoysAllOrdersWithFarRepresentation<FarRepresentation::kScaledTable>(
                kMax, x, named.data());

            for (int n = 0; n <= kMax; ++n)
            {
                EXPECT_EQ(named[n], shipped[n]) << "n=" << n << " x=" << x;
            }
        }
    }

    // Held to the committed reference grid and not to the default entry: inside the span the two
    // are two arithmetics, each with a delivered figure of its own, so a comparison between them
    // would be measuring one approximation against another rather than against the function.
    double worst = 0.0;
    double worst_x = 0.0;
    int worst_n = 0;
    std::size_t checked = 0;

    for (const auto& row : gReference)
    {
        if (row.x < boys::detail::kScaledFarX0 || row.x >= boys::detail::kScaledFarX1)
        {
            continue;
        }

        boys::BoysAllOrdersWithFarRepresentation<FarRepresentation::kScaledTable>(
            row.n, row.x, named.data());
        const double rel = std::abs(named[row.n] - row.value) / std::abs(row.value);

        if (rel > worst)
        {
            worst = rel;
            worst_x = row.x;
            worst_n = row.n;
        }

        ++checked;
    }

    // Measured, not derived: 1.3219e-15 at n = 32, x = 31 over these 330 cells, against the
    // row's own delivered figure of 1.7764e-15 - itself the same fused and separate, so the
    // margin below is over a quantity that does not move with the multiply-add route.
    EXPECT_GT(checked, 300u) << "the reference grid carries too few cells in the span to hold it";
    // The bar is that measurement of the shipped build's arm; JudgeShippedBar states where it is
    // judged.
    EXPECT_TRUE(JudgeShippedBar(worst, "the scaled table's span against the grid", worst_n, worst_x,
                                3e-15))
        << "worst " << worst << " at n=" << worst_n << " x=" << worst_x;
}

TEST(BoysTest, CorrectedSeedIsTheFarDefaultAndBareLadderIsSelectable) {
    // The far default above the fitted grid's top is the corrected seed: the plain entries
    // return that arm's values bit for bit, and the fitted path answers below kFlatHi. The bare
    // ladder is served by name and is held to its own contract: the same function reached more
    // cheaply, not a second definition.
    using boys::FarRepresentation;
    constexpr int kMax = boys::kMaxBoysOrder;
    std::vector<double> named(kMax + 1);
    std::vector<double> shipped(kMax + 1);

    // Below kX1 the fitted regions answer and the name changes nothing: bit for bit,
    // down to the double immediately under the boundary.
    for (double x : {0.5, 11.5, 12.5, 28.5, std::nextafter(boys::detail::kX1, 0.0)})
    {
        boys::BoysAllOrders(kMax, x, shipped.data());
        boys::BoysAllOrdersWithFarRepresentation<FarRepresentation::kCorrectedSeed>(
            kMax, x, named.data());

        for (int n = 0; n <= kMax; ++n)
        {
            EXPECT_EQ(named[n], shipped[n]) << "n=" << n << " x=" << x;
        }
    }

    // Above the grid's top the plain entries are the corrected seed bit for bit. kFlatHi
    // belongs to the fitted grid - the locator clamps the last interval to it - so the first
    // ladder argument above it is the first double above kFlatHi.
    const double kFirstAbove = std::nextafter(boys::detail::kFlatHi, 1.0e300);
    for (double x : {kFirstAbove, 32.0, 61.5, 641.0})
    {
        boys::BoysAllOrders(kMax, x, shipped.data());
        // The batch and scalar class rows divide in their own forms, so each is held to the
        // same corrected-seed body under its own policy's division form.
        using AllOrdersPolicy =
            boys::DefaultPolicy<boys::Precision::kFp64, boys::Shape::kAllOrders>;
        using SinglePolicy =
            boys::DefaultPolicy<boys::Precision::kFp64, boys::Shape::kSingle>;
        double batchArm[kMax + 1] = {};
        boys::detail::CorrectedSeedAllOrders<AllOrdersPolicy::kDivision>(kMax, x, batchArm);

        for (int n = 0; n <= kMax; ++n)
        {
            EXPECT_EQ(batchArm[n], shipped[n]) << "batch n=" << n << " x=" << x;
            double scalarArm[kMax + 1] = {};
            boys::detail::CorrectedSeedAllOrders<SinglePolicy::kDivision>(n, x, scalarArm);
            EXPECT_EQ(scalarArm[n], boys::BoysSingle(n, x)) << "scalar n=" << n << " x=" << x;
        }
    }

    // The bare ladder remains selectable by name above its span's left edge and differs from the
    // default there; the corrected-seed name still evaluates its own arm under the default
    // division form.
    bool differs = false;
    std::vector<double> correctedNamed(kMax + 1);
    double correctedDefault[kMax + 1] = {};

    for (double x : {kFirstAbove, 32.0, 61.5, 641.0})
    {
        boys::BoysAllOrders(kMax, x, shipped.data());
        boys::BoysAllOrdersWithFarRepresentation<FarRepresentation::kAsymptoticRecurrence>(
            kMax, x, named.data());
        boys::BoysAllOrdersWithFarRepresentation<FarRepresentation::kCorrectedSeed>(
            kMax, x, correctedNamed.data());
        boys::detail::CorrectedSeedAllOrders<boys::kDefaultDivisionForm>(
            kMax, x, correctedDefault);

        for (int n = 0; n <= kMax; ++n)
        {
            differs = differs || (named[n] != shipped[n]);
            EXPECT_EQ(correctedDefault[n], correctedNamed[n]) << "named corrected n=" << n;
        }
    }

    EXPECT_TRUE(differs) << "the named bare ladder matches the corrected-seed default everywhere";

    // Region C against the committed reference grid, the shipped arm measured over the same
    // cells so the repair's worth is in the failure text; above the grid's top it reaches nothing.
    double worst = 0.0;
    double worst_x = 0.0;
    double shipped_worst = 0.0;
    double shipped_x = 0.0;
    int worst_n = 0;
    int shipped_n = 0;
    std::size_t checked = 0;

    for (const auto& row : gReference)
    {
        if (row.x < boys::detail::kX1)
        {
            continue;
        }

        boys::BoysAllOrdersWithFarRepresentation<FarRepresentation::kCorrectedSeed>(
            row.n, row.x, named.data());
        boys::BoysAllOrders(row.n, row.x, shipped.data());

        const double rel = std::abs(named[row.n] - row.value) / std::abs(row.value);
        const double srel = std::abs(shipped[row.n] - row.value) / std::abs(row.value);

        if (rel > worst)
        {
            worst = rel;
            worst_x = row.x;
            worst_n = row.n;
        }

        if (srel > shipped_worst)
        {
            shipped_worst = srel;
            shipped_x = row.x;
            shipped_n = row.n;
        }

        ++checked;
    }

    EXPECT_EQ(checked, 330u) << "the reference grid has stopped covering region C";
    // Measured at 1.958e-15, n = 32, x = 29, alike on msvc, gcc and clang and alike
    // under both multiply-add routes. The bar stands at twice that: a regression bar
    // with headroom over the measurement, and not the measurement.
    EXPECT_TRUE(JudgeShippedBar(worst, "the corrected seed's region C against the grid", worst_n,
                                worst_x, 4.0e-15))
        << "worst " << worst << " at n=" << worst_n << " x=" << worst_x << ", the shipped arm at n="
        << shipped_n << " x=" << shipped_x << " being " << shipped_worst;

    // The join at ONE argument: the seed the branch below would have built, against the closed
    // form the branch above uses - the step the placement creates, and not the caller's own step.
    const double join = boys::detail::kSeedCorrectionX1;
    const double m = boys::detail::kBoysHalfSqrtPi / std::sqrt(join);
    const double fitted = m * (1.0 + boys::detail::SeedCorrectionAt(join));
    // The measured step is one unit roundoff of this value (1.84e-16), which is the
    // claim: the correction ends where it has nothing left to remove.
    EXPECT_LE(std::abs(fitted - m) / m, 4.0e-16)
        << "the seed steps by " << std::abs(fitted - m) / m << " where the correction stops";

    // At the join the correction is off and the seed is the closed form, bit for bit;
    // at that same argument the branch below would have built a different seed. Together
    // with the step above, that is what the branch placement states.
    boys::BoysAllOrdersWithFarRepresentation<FarRepresentation::kCorrectedSeed>(
        0, join, named.data());
    EXPECT_EQ(named[0], m);
    EXPECT_NE(fitted, m);

    // And the caller's own step across the join, over the whole ladder: the two
    // branches read at the two doubles that straddle it.
    std::vector<double> below(kMax + 1);
    std::vector<double> above(kMax + 1);
    boys::BoysAllOrdersWithFarRepresentation<FarRepresentation::kCorrectedSeed>(
        kMax, std::nextafter(join, 0.0), below.data());
    boys::BoysAllOrdersWithFarRepresentation<FarRepresentation::kCorrectedSeed>(
        kMax, join, above.data());

    double step = 0.0;
    int step_n = 0;

    for (int n = 0; n <= kMax; ++n)
    {
        const double at = std::abs(below[n] - above[n]) / std::abs(above[n]);

        if (at > step)
        {
            step = at;
            step_n = n;
        }
    }

    // Measured at 5.87e-15 at n = 32, 1.2e-28 absolute. The bar stands above the
    // measurement, as the one over the grid does, and it is judged on the same terms: both
    // ends of the step come from the arm that resolves through the build's default rows.
    EXPECT_TRUE(JudgeShippedBar(step, "the corrected seed's step across the join", step_n, join,
                                2.0e-14))
        << "the ladder steps by " << step << " relative ("
        << std::abs(below[step_n] - above[step_n]) << " absolute) at n=" << step_n
        << " across the join";
}

TEST(BoysTest, FarRepresentationArmsAreNotSubstituted) {
    // The axis's own discriminator: each name serves the arithmetic it names, so the two names a
    // substitution would fuse are held apart here, at an argument inside both spans. The bare
    // ladder's span opens at the fitted grid's hi-bound, and below it that name answers as the
    // default entry by design: kX1, a region-B argument, holds nothing apart.
    using boys::FarRepresentation;
    const double x = boys::detail::kFlatHi;

    // What the pairing rests on: the argument is inside the bare ladder's span and inside the span
    // where the seed correction is in force. A re-cut that moves either bound re-pairs this case
    // rather than leaving a pair that cannot differ here.
    static_assert(boys::detail::kFlatHi >= boys::detail::kX1,
                  "kFlatHi must sit inside both spans or no argument holds the two names apart");
    static_assert(boys::detail::kFlatHi < boys::detail::kSeedCorrectionX1,
                  "the seed correction must be in force at the argument the arms are cut at");

    std::vector<double> bare(boys::kMaxBoysOrder + 1);
    std::vector<double> corrected(boys::kMaxBoysOrder + 1);

    // At order 0 the ladders have taken no step, so what separates them is the seed alone. The
    // bare seed is F_0 * H_0 with H_0 held at 1 and the corrected one carries H_0 - 1, so the gap
    // between them is erfc(sqrt(x)): measured at 3.488e-15 for an erfc of 3.435e-15.
    boys::BoysAllOrdersWithFarRepresentation<FarRepresentation::kAsymptoticRecurrence>(
        0, x, bare.data());
    boys::BoysAllOrdersWithFarRepresentation<FarRepresentation::kCorrectedSeed>(
        0, x, corrected.data());

    const double seed_error = std::erfc(std::sqrt(x));
    const double seed_gap = std::abs(bare[0] - corrected[0]) / std::abs(corrected[0]);
    EXPECT_NEAR(seed_gap, seed_error, 0.02 * seed_error)
        << "the two seeds differ by " << seed_gap << " at kFlatHi, against erfc(sqrt(kFlatHi)) = "
        << seed_error;

    // At order 32 the step separates them as well: the bare step drops the exp(-x)/2 term, which
    // at kFlatHi is larger than F_32 itself, so the bare ladder is more than twice the other's
    // value: measured at 1.396 at kFlatHi.
    boys::BoysAllOrdersWithFarRepresentation<FarRepresentation::kAsymptoticRecurrence>(
        32, x, bare.data());
    boys::BoysAllOrdersWithFarRepresentation<FarRepresentation::kCorrectedSeed>(
        32, x, corrected.data());

    const double step_gap = std::abs(bare[32] - corrected[32]) / std::abs(corrected[32]);
    EXPECT_GT(step_gap, 1.0) << "the two ladders differ by " << step_gap
                             << " at n = 32, so the step under the first name is not the bare one";
}

// Region-B exp-Taylor gather-table pin: the shipped ExpTable is private to its TU, so this is a
// deliberately independent replica - 3001 rows at step 0.01, row i the quartic Taylor polynomial of
// e^{-x} in the monomial basis of the ABSOLUTE argument x, sign folded into the row, and Eval
// mirroring the SIMD chain's Horner form at i = min(3000, trunc(x / 0.01)), the cvtpd_epi32 semantics.
struct ExpTaylorReplica {
    static constexpr double kStep = 0.01;
    static constexpr int kNumPoints = 3000;
    static constexpr int kDegree = 4;
    std::array<std::array<double, 5>, kNumPoints + 1> c{};

    ExpTaylorReplica() {
        for (int i = 0; i <= kNumPoints; ++i)
        {
            const double x = i * kStep;
            const double decay = std::exp(-x);

            // partialSum[m] = sum_{j=0..m} x^j / j!.
            double term = 1.0;
            double running = 1.0;
            double partialSum[kDegree + 1];
            partialSum[0] = 1.0;

            for (int m = 1; m <= kDegree; ++m)
            {
                term *= x / m;
                running += term;
                partialSum[m] = running;
            }

            double factorial = 1.0;

            for (int k = 0; k <= kDegree; ++k)
            {
                c[i][k] = decay * partialSum[kDegree - k] / factorial;
                factorial *= k + 1;
            }
        }
    }

    double Eval(double x) const {
        int i = std::min(static_cast<int>(x / kStep), kNumPoints);
        const double c0 = c[i][0];
        const double c1 = c[i][1];
        const double c2 = c[i][2];
        const double c3 = c[i][3];
        const double c4 = c[i][4];
        double result = c4 * x - c3;
        result = result * x + c2;
        result = result * x - c1;
        result = result * x + c0;
        return result;
    }
};

TEST(BoysTest, ExpTaylorGatherTableRegionB) {
    using boys::detail::kX0;
    using boys::detail::kX1;

    const ExpTaylorReplica table;
    double worst = 0.0;
    double worstX = 0.0;

    // Dense deterministic sweep of [kX0, kX1) at 1e-4 (the error is smooth,
    // so the row-midpoint peaks are caught far inside the pin's headroom).
    constexpr double kSweepStep = 1e-4;

    for (int j = 0;; ++j)
    {
        const double x = kX0 + j * kSweepStep;

        if (x >= kX1)
        {
            break;
        }

        const double error = std::abs(table.Eval(x) - std::exp(-x));

        if (error > worst)
        {
            worst = error;
            worstX = x;
        }
    }

    // One order above the measured 1.83e-17 and ~500x below the 5e-14 target:
    // std::exp feeds the table construction, so libm differences can move it.
    EXPECT_LE(worst, 1e-16) << "exp-Taylor worst at x=" << worstX;
    std::printf("ExpTaylor[%g, %g): worst |error| = %.3e at x = %.6f\n", kX0, kX1, worst, worstX);
}

TEST(BoysTest, FootprintSizes) {
    namespace detail = boys::detail;

    // The committed footprint beside the two flat layouts a table of the same reach could use: ~18 KB
    // of Chebyshev coefficients (17,904 B incl. metadata), a ~192 KB region-B gather table, a ~5 MB
    // flat Taylor table. The flat figures follow the comparator geometry (maxn = 24, step 0.01,
    // limit = 50 -> nx = 5000): _b is (maxn + 1) x (nx + 1) x 5 doubles per order, _c (nx + 1) x 6.
    const std::size_t chebyshevBytes =
        detail::kCoeffs.size() * sizeof(double) + detail::kBcoeffs.size() * sizeof(double) +
        detail::f32::kCoeffs.size() * sizeof(float) + detail::f32::kBcoeffs.size() * sizeof(float);
    const std::size_t pieceMetadataBytes =
        detail::kPieces.size() * sizeof(detail::OrderPiece) +
        detail::kPieceStart.size() * sizeof(int) +
        detail::f32::kPieces.size() * sizeof(detail::f32::OrderPiece) +
        detail::f32::kPieceStart.size() * sizeof(int);
    const std::size_t gatherBytes = std::size_t{3001} * 8u * sizeof(double);
    const std::size_t flatTaylorBytes = std::size_t{25} * 5001u * 5u * sizeof(double);
    const std::size_t flatExpBytes = std::size_t{5001} * 6u * sizeof(double);

    std::printf("footprint: Chebyshev coefficients %zu B (%.1f KB) + piece metadata %zu B "
                "(%.1f KB); region-B gather table %zu B (%.1f KB); flat Taylor table %zu B "
                "(%.1f MB) + e^-x table %zu B (%.1f KB)\n",
                chebyshevBytes,
                chebyshevBytes / 1000.0,
                pieceMetadataBytes,
                pieceMetadataBytes / 1000.0,
                gatherBytes,
                gatherBytes / 1000.0,
                flatTaylorBytes,
                flatTaylorBytes / 1.0e6,
                flatExpBytes,
                flatExpBytes / 1000.0);
}

TEST(BoysTest, SimdMatchesScalarWhenAvailable) {
    if (!boys::BoysAvx2Available())
    {
        GTEST_SKIP() << "AVX2 + FMA not available on this CPU";
    }

    std::mt19937_64 rng(67890);
    constexpr std::size_t kCount = 4096;
    std::vector<double> x(kCount);
    std::vector<double> out(kCount);
    std::vector<double> batchOut(kCount * (boys::kMaxBoysOrder + 1));

    // Region A (x < x0): same-n array. In the extended band the SIMD lane serves the region-A
    // per-order fits where the scalar single uses the per-range extended seed, so band draws
    // agree within the two budgets (3e-14 + 1e-15); below-band draws within 2e-15 (1.35e-15
    // measured on the re-cut grid, both routes inside the published promise).
    std::uniform_real_distribution<double> xdA(1e-4, 11.89);

    for (auto& v : x)
    {
        v = xdA(rng);
    }

    const int n = 8;
    boys::detail::BoysRegionASimd(n, x.data(), out.data(), kCount);

    for (std::size_t i = 0; i < kCount; ++i)
    {
        const double tolerance = x[i] >= boys::detail::kExtendedBX0 ? 3e-14 + 1e-15 : 2e-15;
        EXPECT_NEAR(out[i], boys::BoysSingle(n, x[i]), tolerance);
    }

    // Region B (x0 <= x < x1): full batch layout.
    std::uniform_real_distribution<double> xdB(11.90, 28.98);

    for (auto& v : x)
    {
        v = xdB(rng);
    }

    boys::detail::BoysRegionBSimd(n, x.data(), batchOut.data(), kCount);

    // The lane is the split Clenshaw recurrence over the shipped tables, so the
    // scalar reading it has to reproduce is that policy's - not the default
    // entry's, which is whatever the last measurement chose.
    using LanePolicy = boys::SeamPolicy<boys::FitRoute::kChebyshev,
                                        boys::EvalScheme::kSplitClenshaw,
                                        boys::BoysBudget::kFloat,
                                        boys::PackAxis::kArguments,
                                        boys::FitGranularity::kCoarsest>;

    for (std::size_t i = 0; i < kCount; ++i)
    {
        double scalar[boys::kMaxBoysOrder + 1];
        boys::BoysAllOrders<LanePolicy>(n, x[i], scalar);

        for (int k = 0; k <= n; ++k)
        {
            EXPECT_NEAR(batchOut[k * kCount + i], scalar[k], 1e-15);
        }
    }

    // Region C from where the entry this lane is compared against reaches it: every partition's
    // fitted band stops at the grid's own top, kFlatHi - below it the scalar single answers from
    // the fit, above it from the far ladder the lane runs - so the comparison starts there rather
    // than at the join the narrower bands stopped at before the grid arrived.
    constexpr double kEntryRegionCJoin = boys::detail::kFlatHi;

    std::uniform_real_distribution<double> xdC(kEntryRegionCJoin, 60.0);

    for (auto& v : x)
    {
        v = xdC(rng);
    }

    boys::detail::BoysRegionCSimd(n, x.data(), out.data(), kCount);

    for (std::size_t i = 0; i < kCount; ++i)
    {
        EXPECT_NEAR(out[i], boys::BoysSingle(n, x[i]), 1e-15);
    }

    // Tail fallbacks: counts that are not multiples of four (count = 5 exercises the scalar
    // tail; count = 0 must be a no-op). Region functions take their own domain's arguments,
    // the documented precondition; the A tail uses the combined budgets above and the C tail
    // opens above the grid's top, 32 where 30 sat one above the old 29.
    double tailA[5] = {1.0, 2.0, 5.0, 8.0, 11.0};
    double tailC[5] = {32.0, 35.0, 40.0, 45.0, 50.0};
    double tailOut[5] = {};
    boys::detail::BoysRegionASimd(n, tailA, tailOut, 5);

    for (std::size_t i = 0; i < 5; ++i)
    {
        const double tolerance = tailA[i] >= boys::detail::kExtendedBX0 ? 3e-14 + 1e-15 : 1e-15;
        EXPECT_NEAR(tailOut[i], boys::BoysSingle(n, tailA[i]), tolerance);
    }

    boys::detail::BoysRegionCSimd(n, tailC, tailOut, 5);

    for (std::size_t i = 0; i < 5; ++i)
    {
        EXPECT_NEAR(tailOut[i], boys::BoysSingle(n, tailC[i]), 1e-15);
    }

    boys::detail::BoysRegionASimd(n, tailA, tailOut, 0);
    boys::detail::BoysRegionBSimd(n, tailA, batchOut.data(), 0);
    boys::detail::BoysRegionCSimd(n, tailC, tailOut, 0);
}

#if BoysFp16
TEST(BoysTest, SingleMatchesReferenceF16) {
    RunReferenceChecks<boys::F16, boys::BoysSingleF16, boys::BoysAllOrdersF16>("BoysF16");
}

TEST(BoysTest, BatchMatchesReferenceF16) {
    // Covered by the single sweep's batch half; the name documents the fp16 batch gate.
    RunReferenceChecks<boys::F16, boys::BoysSingleF16, boys::BoysAllOrdersF16>("BoysF16(batch)");
}

TEST(BoysTest, SingleMatchesReferenceBf16) {
    RunReferenceChecks<boys::Bf16, boys::BoysSingleBf16, boys::BoysAllOrdersBf16>("BoysBf16");
}

TEST(BoysTest, BatchMatchesReferenceBf16) {
    RunReferenceChecks<boys::Bf16, boys::BoysSingleBf16, boys::BoysAllOrdersBf16>("BoysBf16(batch)");
}

TEST(BoysTest, ZeroArgumentIsExactF16) {
    // The engine computes in float: 1/(2n+1) must survive to fp16 within one half-ULP of it.
    for (int n = 0; n <= boys::kMaxBoysOrder; ++n)
    {
        const boys::F16 got = boys::BoysSingleF16(n, boys::F16{0.0f});
        const boys::F16 want = static_cast<boys::F16>(1.0f / (2.0f * static_cast<float>(n) + 1.0f));
        EXPECT_LE(std::abs(static_cast<float>(got) - static_cast<float>(want)), HalfUlp(want))
            << "n=" << n;
    }

    std::array<boys::F16, boys::kMaxBoysOrder + 1> batchF16{};
    boys::BoysAllOrdersF16(8, boys::F16{0.0f}, batchF16.data());

    for (int k = 0; k <= 8; ++k)
    {
        const boys::F16 want = static_cast<boys::F16>(1.0f / (2.0f * static_cast<float>(k) + 1.0f));
        EXPECT_LE(std::abs(static_cast<float>(batchF16[k]) - static_cast<float>(want)),
                  HalfUlp(want))
            << "k=" << k;
    }
}

TEST(BoysTest, ZeroArgumentIsExactBf16) {
    for (int n = 0; n <= boys::kMaxBoysOrder; ++n)
    {
        const boys::Bf16 got = boys::BoysSingleBf16(n, boys::Bf16{0.0f});
        const boys::Bf16 want =
            static_cast<boys::Bf16>(1.0f / (2.0f * static_cast<float>(n) + 1.0f));
        EXPECT_LE(std::abs(static_cast<float>(got) - static_cast<float>(want)), HalfUlp(want))
            << "n=" << n;
    }

    std::array<boys::Bf16, boys::kMaxBoysOrder + 1> batchBf16{};
    boys::BoysAllOrdersBf16(8, boys::Bf16{0.0f}, batchBf16.data());

    for (int k = 0; k <= 8; ++k)
    {
        const boys::Bf16 want =
            static_cast<boys::Bf16>(1.0f / (2.0f * static_cast<float>(k) + 1.0f));
        EXPECT_LE(std::abs(static_cast<float>(batchBf16[k]) - static_cast<float>(want)),
                  HalfUlp(want))
            << "k=" << k;
    }
}

TEST(BoysTest, BatchConsistentWithSingleF16) {
    // Seed + downward recursion (batch) and per-order fits (single) are independent float paths,
    // each holding the 1e-7 absolute budget against the certified value; where F_n is tiny their
    // sum can straddle an fp16 rounding boundary, so two budgets plus one ULP is the bound.
    std::mt19937_64 rng(24680);
    std::uniform_real_distribution<float> xd(1e-4f, 100.0f);
    std::vector<boys::F16> batch(boys::kMaxBoysOrder + 1);

    for (int sample = 0; sample < 200; ++sample)
    {
        const boys::F16 x = static_cast<boys::F16>(xd(rng));
        const int nmax = static_cast<int>(rng() % (boys::kMaxBoysOrder + 1));
        boys::BoysAllOrdersF16(nmax, x, batch.data());

        for (int k = 0; k <= nmax; ++k)
        {
            const boys::F16 single = boys::BoysSingleF16(k, x);
            EXPECT_LE(std::abs(static_cast<float>(batch[k]) - static_cast<float>(single)),
                      2.0 * (1e-7 + HalfUlp(single)))
                << "n=" << k << " x=" << static_cast<float>(x);
        }
    }
}

TEST(BoysTest, BatchConsistentWithSingleBf16) {
    // Same two-budgets-plus-one-ULP bound as the F16 variant: both paths hold the 1e-7 absolute
    // budget, and their sum can straddle a half grid step where F_n is tiny.
    std::mt19937_64 rng(24681);
    std::uniform_real_distribution<float> xd(1e-4f, 100.0f);
    std::vector<boys::Bf16> batch(boys::kMaxBoysOrder + 1);

    for (int sample = 0; sample < 200; ++sample)
    {
        const boys::Bf16 x = static_cast<boys::Bf16>(xd(rng));
        const int nmax = static_cast<int>(rng() % (boys::kMaxBoysOrder + 1));
        boys::BoysAllOrdersBf16(nmax, x, batch.data());

        for (int k = 0; k <= nmax; ++k)
        {
            const boys::Bf16 single = boys::BoysSingleBf16(k, x);
            EXPECT_LE(std::abs(static_cast<float>(batch[k]) - static_cast<float>(single)),
                      2.0 * (1e-7 + HalfUlp(single)))
                << "n=" << k << " x=" << static_cast<float>(x);
        }
    }
}

TEST(BoysTest, SimdMatchesScalarF16) {
    if (!boys::BoysAvx2Available())
    {
        GTEST_SKIP() << "AVX2 + FMA not available on this CPU";
    }

    RunSimdLaneChecks<boys::F16,
                      boys::BoysSingleF16,
                      boys::BoysAllOrdersF16,
                      boys::detail::BoysRegionASimdF16,
                      boys::detail::BoysRegionBSimdF16,
                      boys::detail::BoysRegionCSimdF16>();
}

TEST(BoysTest, SimdMatchesScalarBf16) {
    if (!boys::BoysAvx2Available())
    {
        GTEST_SKIP() << "AVX2 + FMA not available on this CPU";
    }

    RunSimdLaneChecks<boys::Bf16,
                      boys::BoysSingleBf16,
                      boys::BoysAllOrdersBf16,
                      boys::detail::BoysRegionASimdBf16,
                      boys::detail::BoysRegionBSimdBf16,
                      boys::detail::BoysRegionCSimdBf16>();
}
#endif // BoysFp16

// The five host classes whose rows the default-policy table did not carry: the float lane's
// fixed-order and per-element-top-order batches and the half lane's three array shapes. Each entry is
// a composition and not a second engine, so what the tests hold them to is the value at every (order,
// argument) being the per-argument entry's at the same pair, bit for bit.
TEST(BoysHostClassesTest, TheNewFixedNEntriesAreTheirPerArgumentLoop) {
    const std::array<int, 4> orders{0, 1, 6, boys::kMaxBoysOrder};
    const std::array<double, 8> args{0.0, 1.0e-8, 0.05, 0.7, 3.5, 12.0, 80.0, 640.0};
    const std::size_t count = args.size();
    const std::size_t stride = 3;

    // The comparison is the single-order body at THIS entry's own class row: a seam may give the
    // two classes rows that differ in a value-moving axis - measured 2026-10-12, an emitted seam
    // whose fp32 single and fixed-N rows name different division forms - and at the same row the
    // equality below is the loop property itself, bit for bit.
    using FixedNClass = boys::DefaultPolicy<boys::Precision::kFp32, boys::Shape::kFixedN>;

    std::vector<float> floats(count);

    for (std::size_t i = 0; i < count; ++i)
    {
        floats[i] = static_cast<float>(args[i]);
    }

    std::vector<float> out32(count * stride, -1.0f);

    for (const int n : orders)
    {
        boys::BoysFixedNF32(n, floats.data(), out32.data(), count, stride);

        for (std::size_t i = 0; i < count; ++i)
        {
            EXPECT_EQ(out32[i * stride], boys::BoysSingleF32<FixedNClass>(n, floats[i]))
                << "n=" << n << " x=" << args[i];
        }

        // The stride is the entry's own surface: every slot it does not own keeps
        // the caller's value.
        for (std::size_t k = 0; k < count; ++k)
        {
            for (std::size_t s = 1; s < stride; ++s)
            {
                EXPECT_EQ(out32[k * stride + s], -1.0f) << "slot " << k * stride + s;
            }
        }
    }

#if BoysFp16
    using HalfFixedNClass = boys::DefaultPolicy<boys::Precision::kFp16, boys::Shape::kFixedN>;

    std::vector<boys::F16> halves(count);

    for (std::size_t i = 0; i < count; ++i)
    {
        halves[i] = static_cast<boys::F16>(static_cast<float>(args[i]));
    }

    std::vector<boys::F16> out16(count * stride, boys::F16{-1.0f});

    for (const int n : orders)
    {
        boys::BoysFixedNF16(n, halves.data(), out16.data(), count, stride);

        for (std::size_t i = 0; i < count; ++i)
        {
            // The same fp32 body the float entry runs, stored to half once.
            EXPECT_EQ(static_cast<float>(out16[i * stride]),
                      static_cast<float>(boys::BoysSingleF16<HalfFixedNClass>(n, halves[i])))
                << "n=" << n << " x=" << args[i];
        }
    }
#endif // BoysFp16
}

TEST(BoysHostClassesTest, TheNewBatchEntriesAreTheirPerArgumentLoop) {
    const std::array<double, 5> args{0.0, 0.35, 2.5, 30.0, 900.0};
    const std::array<int, 5> tops{0, 4, 9, 15, boys::kMaxBoysOrder};
    const std::size_t count = args.size();
    const std::size_t nmax = static_cast<std::size_t>(boys::kMaxBoysOrder);

    // Each comparison is the plain entry at THIS batch's own class row: the batch names no policy,
    // so it resolves its own row, and a seam may give the two classes rows that differ in a
    // value-moving axis - the emitted seam's fp16 all-orders row carries the narrow partition
    // where its all-N row carries the grid. At the same row the equality is the loop, bit for bit.
    using AtOrdersClass = boys::DefaultPolicy<boys::Precision::kFp32, boys::Shape::kAllNAtOrders>;

    std::vector<float> floats(count);

    for (std::size_t i = 0; i < count; ++i)
    {
        floats[i] = static_cast<float>(args[i]);
    }

    // The per-element-top-order shape: each column stops at its own top, and the
    // cells above it are the caller's.
    std::vector<float> ragged32(count * (nmax + 1), -1.0f);
    boys::BoysAllNAtOrdersF32(tops.data(), floats.data(), ragged32.data(), count);

    for (std::size_t i = 0; i < count; ++i)
    {
        std::array<float, boys::kMaxBoysOrder + 1> column{};
        boys::BoysAllOrdersF32<AtOrdersClass>(tops[i], floats[i], column.data());

        for (std::size_t k = 0; k <= nmax; ++k)
        {
            const float got = ragged32[k * count + i];

            if (static_cast<int>(k) <= tops[i])
            {
                EXPECT_EQ(got, column[k]) << "top=" << tops[i] << " x=" << args[i] << " k=" << k;
            }
            else
            {
                EXPECT_EQ(got, -1.0f) << "cell above the top: i=" << i << " k=" << k;
            }
        }
    }

#if BoysFp16
    // The half lane's two shapes, each read at its own batch's row for the reason above.
    using AllNClass = boys::DefaultPolicy<boys::Precision::kFp16, boys::Shape::kAllN>;
    using HalfAtOrdersClass =
        boys::DefaultPolicy<boys::Precision::kFp16, boys::Shape::kAllNAtOrders>;

    std::vector<boys::F16> halves(count);

    for (std::size_t i = 0; i < count; ++i)
    {
        halves[i] = static_cast<boys::F16>(static_cast<float>(args[i]));
    }

    std::vector<boys::F16> planes16(count * (nmax + 1), boys::F16{-1.0f});
    boys::BoysAllNF16(boys::kMaxBoysOrder, halves.data(), planes16.data(), count);

    std::vector<boys::F16> ragged16(count * (nmax + 1), boys::F16{-1.0f});
    boys::BoysAllNAtOrdersF16(tops.data(), halves.data(), ragged16.data(), count);

    for (std::size_t i = 0; i < count; ++i)
    {
        std::array<boys::F16, boys::kMaxBoysOrder + 1> ladder{};
        boys::BoysAllOrdersF16<AllNClass>(boys::kMaxBoysOrder, halves[i], ladder.data());

        for (std::size_t k = 0; k <= nmax; ++k)
        {
            EXPECT_EQ(static_cast<float>(planes16[k * count + i]), static_cast<float>(ladder[k]))
                << "x=" << args[i] << " k=" << k;
        }

        std::array<boys::F16, boys::kMaxBoysOrder + 1> column{};
        boys::BoysAllOrdersF16<HalfAtOrdersClass>(tops[i], halves[i], column.data());

        for (std::size_t k = 0; k <= nmax; ++k)
        {
            const float got = static_cast<float>(ragged16[k * count + i]);

            if (static_cast<int>(k) <= tops[i])
            {
                EXPECT_EQ(got, static_cast<float>(column[k]))
                    << "top=" << tops[i] << " x=" << args[i] << " k=" << k;
            }
            else
            {
                EXPECT_EQ(got, -1.0f) << "cell above the top: i=" << i << " k=" << k;
            }
        }
    }
#endif // BoysFp16
}
