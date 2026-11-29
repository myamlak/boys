// A consumer of <boys/boys.hpp> alone: this file's first and only library include, no internal
// header named, and the probe below fails if src/ ever reaches the include path. Every documented
// public choice is exercised, values judged against the bound their entry documents, the committed
// 45-digit grid the reference; claims on one arithmetic follow the configure's measurement.

#include <algorithm>
#include <array>
#include <boys/boys_all.hpp>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <span>
#include <string>
#include <vector>

// The library's private src/ is not on this file's include path: a consumer gets include/ and
// nothing else. Each name below resolves only if a directory holding that source file is on the
// path, and those five files are the library's sources, so renaming one does not retire the probe.
#if __has_include("boys.cpp") ||                                                                   \
                  __has_include("boys_simd.cpp") ||                                                \
                                __has_include("boys_orders_simd.cpp") ||                           \
                                              __has_include("boys_c.cpp") ||                       \
                                                            __has_include("boys_probe.cpp")
#error                                                                                             \
    "this consumer check is compiled with src/ on its include path; it does not prove that a consumer can build against the public headers alone"
#endif

// The build's own version, so the check can assert that the header a caller
// reads agrees with the project() call rather than the two being two answers.
// A build that drops the definition would otherwise skip the check silently.
#ifndef BoysExpectedVersion
#error "this consumer check needs BoysExpectedVersion (the project version of the build it runs in); the boys-consumer-umbrella target carries it"
#endif

namespace {

// --- the check's framework --------------------------------------------------

/// One named rule: the cells it judged and the worst ratio it saw. A ratio at
/// or below 1 is a cell inside its documented bound.
struct Rule {
    std::string name;
    std::size_t cells = 0;
    std::size_t exceeded = 0;
    double worst = 0.0;
    int worstN = -1;
    double worstX = 0.0;
};

/// Assertions that are not a ratio: a constant's value, two entries agreeing, a
/// buffer the caller declared empty staying untouched.
struct Report {
    std::size_t assertions = 0;
    std::size_t failed = 0;

    /// The bit-for-bit comparisons this run made of an entry's exact form, and how
    /// many held. Printed on every build; a count below the other names a host that
    /// parts company with the exact form by a figure rather than a silent pass.
    std::size_t exactCompared = 0;
    std::size_t exactHeld = 0;
};

/// A deque, not a vector: the checks hold a reference to a rule while they
/// register the next one, and a deque keeps those references valid.
std::deque<Rule> gRules;
std::size_t gPrinted = 0;
constexpr std::size_t kPrintedPerRule = 5;

void Fail(const Rule& rule, int n, double x, double measured, double reference, double bound) {
    if (gPrinted < kPrintedPerRule)
    {
        std::printf("  EXCEEDED %s n=%d x=%.17g measured=%.17g reference=%.17g bound=%.6g\n",
                    rule.name.c_str(),
                    n,
                    x,
                    measured,
                    reference,
                    bound);
        ++gPrinted;
    }
}

/// Judge one cell: |measured - reference| against the bound documented for it.
/// A value that is not a finite number is counted as exceeded rather than compared,
/// because a ratio against a bound is false for every NaN and would slip through.
void Judge(Rule& rule, double measured, double reference, double bound, int n, double x) {
    const double error = std::abs(measured - reference);
    const double ratio = bound > 0.0 ? error / bound : 0.0;

    ++rule.cells;

    if (!std::isfinite(measured) || error > bound)
    {
        ++rule.exceeded;
        Fail(rule, n, x, measured, reference, bound);
    }

    if (ratio > rule.worst)
    {
        rule.worst = ratio;
        rule.worstN = n;
        rule.worstX = x;
    }
}

void Require(Report& report, bool ok, const char* what) {
    ++report.assertions;

    if (!ok)
    {
        ++report.failed;
        std::printf("  FAILED %s\n", what);
    }
}

/// Count one bit-for-bit comparison of an entry's exact form; a seam whose two class rows carry
/// different arithmetics compiles every call of it out.
[[maybe_unused]] void Compare(Report& report, bool holds) {
    ++report.exactCompared;
    report.exactHeld += holds ? 1 : 0;
}

/// A rule registered up front, so the verdict lists every rule it intended to run.
Rule& NewRule(const std::string& name) {
    gRules.push_back(Rule{name, 0, 0, 0.0, -1, 0.0});
    return gRules.back();
}

/// The documented entries this run reached. The verdict prints the count, so "what
/// of the surface is covered" is a statement about the run, not about this file.
std::vector<std::string> gCovered;

void Covered(const char* name) {
    if (std::find(gCovered.begin(), gCovered.end(), name) == gCovered.end())
    {
        gCovered.emplace_back(name);
    }
}

void PrintRules() {
    for (const Rule& rule : gRules)
    {
        std::printf("  %-56s %7zu cells  worst %.4g of the bound",
                    rule.name.c_str(),
                    rule.cells,
                    rule.worst);

        if (rule.worstN >= 0)
        {
            std::printf(" (n=%d, x=%.6g)", rule.worstN, rule.worstX);
        }

        std::printf("  exceeded %zu\n", rule.exceeded);
    }
}

// --- the committed reference grid -------------------------------------------

/// One cell of the committed 45-digit grid: F_n(x) to more digits than any lane
/// here returns.
struct Cell {
    int n = 0;
    double x = 0.0;
    double value = 0.0;
};

std::vector<Cell> LoadGrid(const char* path) {
    std::vector<Cell> cells;
    std::ifstream in(path);

    if (!in)
    {
        return cells;
    }

    std::string line;
    std::getline(in, line); // the header row

    while (std::getline(in, line))
    {
        const std::size_t first = line.find(',');
        const std::size_t second =
            first == std::string::npos ? std::string::npos : line.find(',', first + 1);

        if (first == std::string::npos || second == std::string::npos)
        {
            continue;
        }

        Cell cell{};
        cell.n = std::atoi(line.substr(0, first).c_str());
        cell.x = std::atof(line.substr(first + 1, second - first - 1).c_str());
        cell.value = std::atof(line.substr(second + 1).c_str());

        if (cell.value >= 0.0 && std::isfinite(cell.x) && cell.n >= 0 &&
            cell.n <= boys::kMaxBoysOrder)
        {
            cells.push_back(cell);
        }
    }

    return cells;
}

/// The grid's cell for one (order, argument), or nullptr when the grid does not
/// carry it. The grid is n-major and its argument sets are per order.
const Cell* Find(const std::vector<Cell>& cells, int n, double x) {
    for (const Cell& cell : cells)
    {
        if (cell.n == n && cell.x == x)
        {
            return &cell;
        }
    }

    return nullptr;
}

/// The distinct arguments of the grid, ascending: the batch entries take an
/// argument array, and the grid holds one cell per order at each argument.
std::vector<double> DistinctArgs(const std::vector<Cell>& cells) {
    std::vector<double> args;
    args.reserve(cells.size());

    for (const Cell& cell : cells)
    {
        args.push_back(cell.x);
    }

    std::sort(args.begin(), args.end());
    args.erase(std::unique(args.begin(), args.end()), args.end());
    return args;
}

// --- the documented bounds --------------------------------------------------

/// The double single lane's per-region budgets at x, the bars the lane's fits were placed
/// against and not the figure it publishes: 1e-15 below the tightest per-order end of
/// region A, 3e-14 below the end of region A (the extended band's figure, which covers
/// region A as well), and 5.5e-14 past it.
double SingleBound(double x) {
    if (x < 1.0855)
    {
        return 1e-15;
    }

    if (x < boys::kRegionAEnd)
    {
        return 3e-14;
    }

    return 5.5e-14;
}

/// The double batch lane's bar: one absolute figure over the whole argument line, the figure its
/// contract row carries and not the ladder-scaled bound the lane publishes.
double BatchBound() {
    return 5.5e-14;
}

/// The quantum (one ULP) of a binary16 or bfloat16 value of the given
/// significand width: 2^(e - bits) for a normal value 1.f * 2^e, and zero at
/// zero, where no quantum is defined. The half lanes' bounds below call it.
#if BoysFp16
double QuantumOf(double v, int significandBits) {
    if (v == 0.0)
    {
        return 0.0;
    }

    int exponent = 0;
    (void)std::frexp(std::abs(v), &exponent);
    return std::ldexp(1.0, exponent - 1 - significandBits);
}
#endif // BoysFp16

// The half lanes' ceilings, which belong to the lanes the BoysFp16 seam
// declares and leave the build with them: the smallest positive normal
// binary16 value, the floor of the native half lane's documented domain, and
// the two I/O lanes' bounds. main states the lanes this build does not carry.
#if BoysFp16
/// The smallest positive normal binary16 value: the floor of the documented domain
/// of the native half lane, whose claim holds where the returned value is a normal
/// half.
constexpr double kHalfMinNormal = 6.103515625e-05; // 2^-14

/// The fp16 lane's bound at a returned value: 1e-7 plus the representation
/// term, one half-ULP of the returned half.
double F16IoBound(double returned) {
    return 1e-7 + 0.5 * QuantumOf(returned, 10);
}

/// The bf16 lane's bound: 1e-7 plus one half-ULP of the returned bf16, whose
/// significand is 8 bits wide.
double Bf16IoBound(double returned) {
    return 1e-7 + 0.5 * QuantumOf(returned, 7);
}

/// One ULP of a normal half value: 2^(e - 10) for a value 1.f * 2^e. The
/// native half lane's bound is stated in these, so it belongs to that lane.
double HalfUlpOf(double v) {
    return QuantumOf(v, 10);
}
#endif // BoysFp16

/// The region-A product's bound per mode: the fit term, plus the two split
/// modes' 32-bit accumulator floor.
double ProductBound(Report& report, boys::ProductMode mode) {
    // Read out of the library's own report rather than restated here: the bounds are
    // what BoysProductModes answers, so a mode added to the enumeration arrives in
    // this sweep with its own bound instead of the 2.5e-7 the split modes carry.
    for (const boys::ProductModeInfo& row : boys::BoysProductModes())
    {
        if (row.mode == mode)
        {
            return row.fitTerm + row.floor;
        }
    }

    Require(report, false, "every mode the sweep names has a BoysProductModes row");
    return 0.0;
}

/// The reference lane's own figure, carried by every composed comparison: the
/// certified double lane stands in for the grid wherever a format conversion
/// sits between the grid and the entry, and 5.5e-14 is the absolute figure its
/// contract row carries (docs/lane-contract.md).
constexpr double kOracleBound = 5.5e-14;

/// A value no Boys entry returns: F_n(x) is positive and at most 1 for every
/// supported order and argument, so a negative marker says "not written".
constexpr double kUnwritten = -1.0;

/// The figure the float lane's contract publishes for one class's division form:
/// the base the lane documents, plus the term the plain reciprocal adds beside it
/// where that form is the one the class runs. README's contract row states the
/// figure per form - "float single / batch | <= 1.5e-7, or <= 2.5e-7 in the
/// plain-reciprocal form" - and the form a call runs is its own class's row, so a
/// rule judged at one form's figure while the entry divides in the other measures
/// the call against an arithmetic it did not run. Both numbers are read from
/// BoysLaneContracts rather than written here: the base is the row's own
/// documented figure and the term beside it is the row's own plain-form term.
template <boys::Precision kPrecision, boys::Shape kShape>
double FloatFigure() {
    using Class = boys::DefaultPolicy<kPrecision, kShape>;
    double base = 0.0;
    double plainTerm = 0.0;

    for (const boys::LaneContractInfo& row : boys::BoysLaneContracts())
    {
        if (row.precision == kPrecision)
        {
            base = row.bound;
            plainTerm = row.plainAdditive;
        }
    }

    return base + (Class::kDivision == boys::DivisionForm::kPlainReciprocal ? plainTerm : 0.0);
}

// --- the entries the rules sweep --------------------------------------------
// Each helper names its entry at the lane's own default policy - the call an entry naming no policy
// compiles. A rule reading a policy of its own calls the entry, so it is named where read.

double Single(int n, double x) {
    return boys::BoysSingle<>(n, x);
}

void AllOrders(int nmax, double x, double* out) {
    boys::BoysAllOrders<>(nmax, x, out);
}

void FixedN(int n, const double* x, double* out, std::size_t count, std::size_t stride) {
    boys::BoysFixedN<>(n, x, out, count, stride);
}

void AllN(int nmax, const double* x, double* out, std::size_t count, std::size_t* ws) {
    boys::BoysAllN<>(nmax, x, out, count, ws);
}

void AllNSorted(int nmax, const double* x, double* out, std::size_t count) {
    boys::BoysAllN<>(nmax, x, out, count, boys::BoysSortedArgs{});
}

void AllNAtOrders(const int* n, const double* x, double* out, std::size_t count) {
    boys::BoysAllNAtOrders<>(n, x, out, count);
}

// A route a report's row names, at the row's own call: the entry is compiled per route, so the
// row's route picks its arm here, and a route the enumeration does not name reaches the entry's
// own fallback.
void AllOrdersWithRoute(boys::FitRoute route, int nmax, double x, double* out) {
    switch (route) {
    case boys::FitRoute::kChebyshev:
        boys::BoysAllOrdersWithRoute<boys::FitRoute::kChebyshev>(nmax, x, out);
        return;

    case boys::FitRoute::kRationalMinimax:
        boys::BoysAllOrdersWithRoute<boys::FitRoute::kRationalMinimax>(nmax, x, out);
        return;
    }

    boys::BoysAllOrdersWithRoute<static_cast<boys::FitRoute>(99)>(nmax, x, out);
}

void AllNF32(int nmax, const float* x, float* out, std::size_t count) {
    boys::BoysAllNF32<>(nmax, x, out, count);
}

float SingleF32(int n, float x) {
    return boys::BoysSingleF32<>(n, x);
}

// The float lane's route entry, picked the same way.
float SingleF32WithRoute(boys::FitRoute route, int n, float x) {
    switch (route) {
    case boys::FitRoute::kChebyshev:
        return boys::BoysSingleF32WithRoute<boys::FitRoute::kChebyshev>(n, x);

    case boys::FitRoute::kRationalMinimax:
        return boys::BoysSingleF32WithRoute<boys::FitRoute::kRationalMinimax>(n, x);
    }

    return boys::BoysSingleF32WithRoute<static_cast<boys::FitRoute>(99)>(n, x);
}

void AllOrdersF32(int nmax, float x, float* out) {
    boys::BoysAllOrdersF32<>(nmax, x, out);
}

// The fp16 and bf16 I/O lanes' call sites: the entries the BoysFp16 seam
// declares, so they are compiled with the seam and CheckHalfIo, the check that
// names them, is too.
#if BoysFp16
boys::F16 SingleF16(int n, boys::F16 x) {
    return boys::BoysSingleF16<>(n, x);
}

void AllOrdersF16(int nmax, boys::F16 x, boys::F16* out) {
    boys::BoysAllOrdersF16<>(nmax, x, out);
}

boys::Bf16 SingleBf16(int n, boys::Bf16 x) {
    return boys::BoysSingleBf16<>(n, x);
}

void AllOrdersBf16(int nmax, boys::Bf16 x, boys::Bf16* out) {
    boys::BoysAllOrdersBf16<>(nmax, x, out);
}
#endif // BoysFp16

void RegionAProduct(boys::ProductMode mode,
                    boys::RegionABand band,
                    int nmax,
                    const double* x,
                    double* out,
                    std::size_t count) {
    switch (mode)
    {
    case boys::ProductMode::kFp64:
        boys::BoysRegionAProduct<boys::ProductMode::kFp64>(band, nmax, x, out, count);
        return;
    case boys::ProductMode::kTf32x3:
        boys::BoysRegionAProduct<boys::ProductMode::kTf32x3>(band, nmax, x, out, count);
        return;
    case boys::ProductMode::kBf16x6:
        boys::BoysRegionAProduct<boys::ProductMode::kBf16x6>(band, nmax, x, out, count);
        return;
    case boys::ProductMode::kTf32:
        boys::BoysRegionAProduct<boys::ProductMode::kTf32>(band, nmax, x, out, count);
        return;
    case boys::ProductMode::kBf16:
        boys::BoysRegionAProduct<boys::ProductMode::kBf16>(band, nmax, x, out, count);
        return;
    case boys::ProductMode::kFp16:
        boys::BoysRegionAProduct<boys::ProductMode::kFp16>(band, nmax, x, out, count);
        return;
    }
}

// --- the two classes the cross-lane identities compare ----------------------
// Single and FixedN above name no policy, so each resolves its own class's row in this build's
// default-policy table. The identities in CheckDoubleLanes are the committed seam's own, whose two
// rows carry one arithmetic; a replacement may answer the two classes with different cells.

using SingleClass = boys::DefaultPolicy<boys::Precision::kFp64, boys::Shape::kSingle>;
using FixedNClass = boys::DefaultPolicy<boys::Precision::kFp64, boys::Shape::kFixedN>;

// Whether either class's partition is one the recursing bodies serve, which is where the region-B
// exponential reaches a value.
constexpr bool kRegionBExpReachesAValue =
    SingleClass::kGranularity != boys::FitGranularity::kUniform ||
    FixedNClass::kGranularity != boys::FitGranularity::kUniform;

// Whether the two rows carry one arithmetic, which is what the identities in CheckDoubleLanes rest
// on: a build whose seam answers the two classes differently carries none of them.
constexpr bool kOneArithmeticAcrossTheLanes =
    SingleClass::kRoute == FixedNClass::kRoute && SingleClass::kScheme == FixedNClass::kScheme &&
    SingleClass::kGranularity == FixedNClass::kGranularity &&
    SingleClass::kDivision == FixedNClass::kDivision &&
    (!kRegionBExpReachesAValue || SingleClass::kRegionBExp == FixedNClass::kRegionBExp);

#if defined(BOYS_BUILD_DEFAULTS_COMMITTED)
// The committed seam's two rows carry one arithmetic, and holding that here is what keeps the
// identities below at the whole of what they assert on the seam this tree commits.
static_assert(kOneArithmeticAcrossTheLanes,
              "the committed seam answers the single class and the fixed-order class with one "
              "arithmetic, which is what the cross-lane identities below rest on");
#endif

// Whether this build's default rows are the committed ones. A relation whose tolerance is the
// shipped rows' own measurement is judged where those rows are in force, and taken as a reading
// where a replacement answers instead.
#if defined(BOYS_BUILD_DEFAULTS_REPLACED)
constexpr bool kDefaultRowsAreCommitted = false;
#else
constexpr bool kDefaultRowsAreCommitted = true;
#endif

// The name a route carries in the library's own report, read from that table rather than spelled
// here.
const char* RouteCellName(boys::FitRoute route) {
    for (const boys::FitRouteInfo& row : boys::BoysFitRoutes())
    {
        if (row.route == route)
        {
            return row.name;
        }
    }

    return "unknown";
}

/// Whether the two class rows answer a cell differently. Read through parameters: where a seam
/// gives the two classes one row, the two spellings resolve to one type and comparing them
/// directly is a self-comparison the strict warnings refuse.
template <typename Enum>
constexpr bool Differs(Enum fixedN, Enum single) noexcept {
    return fixedN != single;
}

/// The cells the two rows differ in, as "axis: fixed-order vs single": what a seam that answers
/// the two classes with two arithmetics leaves to report where an identity was not judged. Every
/// call site is a branch a seam with one arithmetic discards, so the committed header leaves it
/// uncalled.
[[maybe_unused]] std::string LaneCellDifferences() {
    std::string text;

    const auto note = [&text](const char* axis, const char* fixedN, const char* single) {
        if (!text.empty())
        {
            text += ", ";
        }

        text += axis;
        text += ": ";
        text += fixedN;
        text += " vs ";
        text += single;
    };

    if (Differs(FixedNClass::kRoute, SingleClass::kRoute))
    {
        note("fit route", RouteCellName(FixedNClass::kRoute), RouteCellName(SingleClass::kRoute));
    }

    if (Differs(FixedNClass::kScheme, SingleClass::kScheme))
    {
        note("scheme", boys::EvalSchemeName(FixedNClass::kScheme),
             boys::EvalSchemeName(SingleClass::kScheme));
    }

    if (Differs(FixedNClass::kGranularity, SingleClass::kGranularity))
    {
        note("partition", boys::GranularityName(FixedNClass::kGranularity),
             boys::GranularityName(SingleClass::kGranularity));
    }

    if (Differs(FixedNClass::kDivision, SingleClass::kDivision))
    {
        note("division form", boys::DivisionFormName(FixedNClass::kDivision),
             boys::DivisionFormName(SingleClass::kDivision));
    }

    if (kRegionBExpReachesAValue && Differs(FixedNClass::kRegionBExp, SingleClass::kRegionBExp))
    {
        note("region-B exponential", boys::RegionBExpName(FixedNClass::kRegionBExp),
             boys::RegionBExpName(SingleClass::kRegionBExp));
    }

    return text;
}

// --- the checks -------------------------------------------------------------

void CheckConstants(Report& report) {
    Require(report, boys::kMaxBoysOrder == 32, "kMaxBoysOrder is the documented 32");
    Require(report,
            boys::kBoysFullAccuracyMultiplier == 1.0,
            "kBoysFullAccuracyMultiplier is the documented 1.0");
    Require(report,
            boys::kRegionA1Edge == 5.94992407605424223,
            "kRegionA1Edge is the documented join of the two bands");
    Require(report,
            boys::kRegionAEnd == 11.899848152108484,
            "kRegionAEnd is the documented end of region A");
#if BoysFp16
    Require(report,
            boys::kHalfNativeScaleExponent == 15,
            "kHalfNativeScaleExponent is the documented 2^15 scale");
#endif

    // The version a caller reads is the version the build was configured at: the build carries
    // BoysExpectedVersion (from project()), so a release that bumps one and not the other fails.
    // Parsed by hand: sscanf is deprecated on MSVC and this tree builds warnings as errors.
    int major = 0;
    int minor = 0;
    int patch = 0;
    {
        int* parts[] = {&major, &minor, &patch};
        const char* p = BoysExpectedVersion;

        for (int i = 0; i < 3 && *p != '\0'; ++i)
        {
            while (*p == '.')
            {
                ++p;
            }

            while (*p >= '0' && *p <= '9')
            {
                *parts[i] = *parts[i] * 10 + (*p - '0');
                ++p;
            }
        }
    }
    Require(report,
            boys::kVersionMajor == major && boys::kVersionMinor == minor &&
                boys::kVersionPatch == patch,
            "the version constants are the version the build was configured at");
    char spelled[64];
    std::snprintf(spelled, sizeof(spelled), "%d.%d.%d", major, minor, patch);
    Require(report,
            std::string(boys::VersionString()) == spelled,
            "VersionString() spells the same version as the constants");
    Covered("boys::VersionString");
    Covered("boys::kVersionMajor");
    Covered("boys::kMaxBoysOrder");
    Covered("boys::kBoysFullAccuracyMultiplier");
    Covered("boys::RegionABand");
    Covered("boys::kRegionA1Edge");
    Covered("boys::kRegionAEnd");
    Covered("boys::BoysAllNWorkspaceSize");

#if BoysFp16
    Covered("boys::kHalfNativeScaleExponent");
#endif

    // The capability predicate is documented as a pure function of the
    // processor, and as reporting false on every non-x86_64 target.
    const bool first = boys::BoysAvx2Available();
    Require(
        report, boys::BoysAvx2Available() == first, "BoysAvx2Available() is stable across calls");
#if !defined(__x86_64__) && !defined(_M_X64)
    Require(report, !first, "BoysAvx2Available() reports false on a non-x86_64 target");
#endif
    Covered("boys::BoysAvx2Available");

    // The library publishes whether this build contracts a bare product-plus-add, measured at
    // configure time, and the lane's claims below are compiled against that answer - checked here
    // in the unit that makes them, since a build whose flags reached this file but not the
    // measurement would assert the other arithmetic's claim and be green for it.
#if defined(BOYS_SCALAR_CONTRACTS)
    Require(report,
            boys::backend::ScalarFp64::Contracts() == (BOYS_SCALAR_CONTRACTS != 0),
            "the configure-time contraction measurement is this translation unit's");
#endif
}

/// BoysSingle, BoysAllOrders and BoysFixedN over the whole grid, at the double
/// lane's own default policy.
void CheckDoubleLanes(Report& report, const std::vector<Cell>& cells) {
    // The three entries at one policy, judged cell by cell.
    {
        Rule& single = NewRule("BoysSingle (grid sweep)");
        Rule& batch = NewRule("BoysAllOrders (grid sweep)");
        Rule& fixed = NewRule("BoysFixedN (strided)");

        for (const Cell& cell : cells)
        {
            Judge(single,
                  Single(cell.n, cell.x),
                  cell.value,
                  SingleBound(cell.x),
                  cell.n,
                  cell.x);
        }

        if constexpr (!kOneArithmeticAcrossTheLanes)
        {
            // A skipped check, not a passing one: the two rows are the classes', so a seam that
            // answers them differently leaves the two values two arithmetics'.
            std::printf(
                "  the fixed-order entry's values are NOT held to the single lane's on this build: "
                "its seam answers the two classes with two arithmetics (%s)\n",
                LaneCellDifferences().c_str());
        }

        // The fixed-order entry's worst reading of the single lane's bar, over the grid cells and
        // the strided ones: recorded where the seam answers the two classes with different rows.
        double fixedWorstOfBar = 0.0;

        for (const double x : DistinctArgs(cells))
        {
            double all[boys::kMaxBoysOrder + 1] = {};
            AllOrders(boys::kMaxBoysOrder, x, all);

            for (const Cell& cell : cells)
            {
                if (cell.x == x)
                {
                    Judge(batch, all[cell.n], cell.value, BatchBound(), cell.n, cell.x);
                }
            }

            // Documented: each output element of the fixed-order entry carries the single lane's
            // per-region bound and value bit for bit. Both are the committed seam's own, judged
            // where this build's seam carries them too; a seam answering the classes with
            // different rows leaves the entry another row's, printed in place of the judgment.
            const std::size_t comparedBefore = report.exactCompared;
            const std::size_t heldBefore = report.exactHeld;
            std::size_t outsideBound = 0;

            for (const Cell& cell : cells)
            {
                if (cell.x != x)
                {
                    continue;
                }

                double plain = kUnwritten;
                FixedN(cell.n, &x, &plain, 1, 1);

                if constexpr (kOneArithmeticAcrossTheLanes)
                {
                    Judge(fixed, plain, cell.value, SingleBound(cell.x), cell.n, cell.x);
                }
                else
                {
                    fixedWorstOfBar = std::max(
                        fixedWorstOfBar, std::abs(plain - cell.value) / SingleBound(cell.x));
                }

                const double singleValue = Single(cell.n, x);

                if (std::abs(plain - singleValue) > SingleBound(cell.x))
                {
                    ++outsideBound;
                }

                if constexpr (kOneArithmeticAcrossTheLanes)
                {
                    Compare(report, plain == singleValue);
                }
            }

            if constexpr (kOneArithmeticAcrossTheLanes)
            {
                Require(report,
                        outsideBound == 0,
                        "BoysFixedN returns what BoysSingle returns inside the single lane's bound");

                Require(report,
                        report.exactHeld - heldBefore == report.exactCompared - comparedBefore,
                        "BoysFixedN returns what BoysSingle returns, bit for bit");
            }

            // Documented: out[i * stride] = F_n(x[i]), so a stride-1 call and a stride-3 call
            // place the same value at offsets 0 and 0/3, the slots between them the caller's,
            // untouched. The bound holds on every build; the exact offset is the committed seam's
            // own, held where the two class rows carry one arithmetic.
            const double two[2] = {x, x * 0.5 + 0.25};
            const double one = Single(3, x);
            const double other = Single(3, two[1]);
            double strided[7];
            std::fill(std::begin(strided), std::end(strided), kUnwritten);
            FixedN(3, two, strided, 2, 3);
            if constexpr (kOneArithmeticAcrossTheLanes)
            {
                Require(report,
                        std::abs(strided[0] - one) <= SingleBound(x),
                        "a stride of 3 writes the first value inside the single lane's bound");
            }
            else
            {
                fixedWorstOfBar =
                    std::max(fixedWorstOfBar, std::abs(strided[0] - one) / SingleBound(x));
            }

            Require(report,
                    strided[1] == kUnwritten && strided[2] == kUnwritten,
                    "a stride of 3 leaves the padding between values untouched");

            if constexpr (kOneArithmeticAcrossTheLanes)
            {
                Require(report,
                        std::abs(strided[3] - other) <= SingleBound(two[1]),
                        "a stride of 3 writes the second value inside the single lane's bound");
            }
            else
            {
                fixedWorstOfBar = std::max(fixedWorstOfBar,
                                           std::abs(strided[3] - other) / SingleBound(two[1]));
            }

            if constexpr (kOneArithmeticAcrossTheLanes)
            {
                Compare(report, strided[0] == one);
                Compare(report, strided[3] == other);
#if defined(BOYS_SCALAR_CONTRACTS) && BOYS_SCALAR_CONTRACTS == 0
                Require(report,
                        strided[0] == one,
                        "a stride of 3 writes the first value at offset 0");
                Require(report,
                        strided[3] == other,
                        "a stride of 3 writes the second value at offset 3");
#endif
            }

            // Documented: count may be 0, and then nothing is written.
            double untouched[2] = {kUnwritten, kUnwritten};
            FixedN(3, two, untouched, 0, 1);
            Require(report,
                    untouched[0] == kUnwritten && untouched[1] == kUnwritten,
                    "BoysFixedN writes nothing for count = 0");
        }

        if constexpr (!kOneArithmeticAcrossTheLanes)
        {
            std::printf(
                "  recorded, not judged: BoysFixedN's worst is %.3g of the single lane's bound; its "
                "bars are the committed rows' placement figures, and this build's seam answers the "
                "two classes with two arithmetics (%s)\n",
                fixedWorstOfBar,
                LaneCellDifferences().c_str());
        }

        Covered("boys::BoysSingle<>");
        Covered("boys::BoysAllOrders<>");
        Covered("boys::BoysFixedN<>");
    }
}

/// The run-time fit routes. A consumer reaches the choice through the public report
/// alone: which routes exist, the interval each fit covers, the argument each
/// selector takes over at and the bar each is certified against all come from
/// BoysFitRoutes(), so every row here is judged against the figures that row states.
void CheckFitRoutes(Report& report, const std::vector<Cell>& cells) {
    const std::span<const boys::FitRouteInfo> routes = boys::BoysFitRoutes();
    const std::vector<double> args = DistinctArgs(cells);

    // The class every unnamed call here is made through, and the domain of the table it reads:
    // a BoysFitRoutes row states the intervals a per-order partition's fits cover, while a class
    // row naming the grid reads one fixed table whose domain is its own BoysFitGranularities row -
    // [0, kFlatHi) whole, region A's and region B's arguments alike, so naming a route reaches it.
    using AllOrdersDefault =
        boys::DefaultPolicy<boys::Precision::kFp64, boys::Shape::kAllOrders>;
    const boys::FitGranularityInfo* partition = nullptr;

    for (const boys::FitGranularityInfo& row : boys::BoysFitGranularities())
    {
        if (row.granularity == AllOrdersDefault::kGranularity)
        {
            partition = &row;
        }
    }

    const bool readsGrid =
        partition != nullptr && partition->granularity == boys::FitGranularity::kUniform;

    Require(report, !routes.empty(), "BoysFitRoutes reports the routes this build carries");

    bool chebyshev = false;
    bool rational = false;
    bool regionA = false;
    bool regionB = false;

    for (const boys::FitRouteInfo& row : routes)
    {
        Require(report, row.name != nullptr && row.name[0] != '\0', "a route row names its route");
        Require(report, row.lo < row.hi, "a route row states a non-empty interval");
        Require(report,
                row.servesFrom >= row.lo && row.servesFrom < row.hi,
                "a route row's served domain is inside the interval its fit covers");
        Require(report, row.stored > 0, "a route row states the coefficients its fit stores");
        Require(report,
                row.delivered <= row.bound,
                "a route row's bar covers the error it reports delivering");

        chebyshev = chebyshev || row.route == boys::FitRoute::kChebyshev;
        rational = rational || row.route == boys::FitRoute::kRationalMinimax;
        regionA = regionA || row.region == boys::AccuracyRegion::kA;
        regionB = regionB || row.region == boys::AccuracyRegion::kB;

        const std::string name =
            std::string("BoysAllOrdersWithRoute(") + row.name +
            (row.region == boys::AccuracyRegion::kA ? ", region A)" : ", region B)");
        Rule& rule = NewRule(name);
        std::size_t changed = 0;

        for (const double x : args)
        {
            // Inside the domain the row serves, and nowhere else: a row that hands its
            // fit over per order states the argument from which it does, so this is the
            // domain the row's own figures are a promise over.
            if (x < row.servesFrom || x >= row.hi)
            {
                continue;
            }

            double plain[boys::kMaxBoysOrder + 1] = {};
            double out[boys::kMaxBoysOrder + 1] = {};
            AllOrders(boys::kMaxBoysOrder, x, plain);
            AllOrdersWithRoute(row.route, boys::kMaxBoysOrder, x, out);

            for (const Cell& cell : cells)
            {
                if (cell.x != x)
                {
                    continue;
                }

                Judge(rule, out[cell.n], cell.value, row.bound, cell.n, cell.x);

                if (out[cell.n] != plain[cell.n])
                {
                    ++changed;
                }
            }
        }

        // A route a caller cannot reach a difference through is not an option,
        // whatever its row reports. The default route is the other half of the same
        // statement: naming it is the default entry, so it changes nothing anywhere.
        char message[160];

        if (row.route == boys::FitRoute::kRationalMinimax)
        {
            std::snprintf(message,
                          sizeof(message),
                          "naming the rational route changes values inside %s's domain",
                          name.c_str());
            Require(report, changed > 0, message);
        } else
        {
            std::snprintf(message,
                          sizeof(message),
                          "naming the default route over %s is the default entry, bit for bit",
                          name.c_str());
            Require(report, changed == 0, message);
        }
    }

    Require(report,
            chebyshev && rational,
            "the report carries both the default and the rational route");
    Require(report, regionA && regionB, "the report covers region A and region B");

    // Documented: outside the intervals a route's own fits cover, naming a route runs the default
    // entry's own code, so a caller who names one and one who does not agree. Which intervals
    // those are is the class row's, read from the two reports: a per-order partition leaves the
    // route rows' own boundaries, a class row naming the grid the partition's cover.
    std::size_t outside = 0;
    std::size_t changedOutside = 0;

    for (const double x : args)
    {
        bool served = readsGrid && x >= partition->lo && x < partition->hi;

        if (!readsGrid)
        {
            for (const boys::FitRouteInfo& row : routes)
            {
                served = served || (x >= row.servesFrom && x < row.hi);
            }
        }

        if (served)
        {
            continue;
        }

        ++outside;
        double plain[boys::kMaxBoysOrder + 1] = {};
        double out[boys::kMaxBoysOrder + 1] = {};
        AllOrders(boys::kMaxBoysOrder, x, plain);
        boys::BoysAllOrdersWithRoute<boys::FitRoute::kRationalMinimax>(
            boys::kMaxBoysOrder, x, out);

        for (int n = 0; n <= boys::kMaxBoysOrder; ++n)
        {
            if (out[n] != plain[n])
            {
                ++changedOutside;
            }
        }
    }

    Require(report, outside > 0, "the grid reaches arguments outside every route's served domain");
    Require(report,
            changedOutside == 0,
            "outside a route's served domain the entry is the default entry, bit for bit");

    // Documented: a value outside the enumerators is not a route, and every
    // entry on this surface treats it as the default rather than guessing.
    std::size_t changedUnknown = 0;

    for (const double x : args)
    {
        double plain[boys::kMaxBoysOrder + 1] = {};
        double out[boys::kMaxBoysOrder + 1] = {};
        AllOrders(boys::kMaxBoysOrder, x, plain);
        boys::BoysAllOrdersWithRoute<static_cast<boys::FitRoute>(99)>(
            boys::kMaxBoysOrder, x, out);

        for (int n = 0; n <= boys::kMaxBoysOrder; ++n)
        {
            if (out[n] != plain[n])
            {
                ++changedUnknown;
            }
        }
    }

    Require(report,
            changedUnknown == 0,
            "a route value outside the enumeration evaluates at the default, bit for bit");

    // The two axes meet in one call: the route named where the call is compiled and the scheme at
    // run time, and a caller holds one fixed to see the other move - if an axis did not reach the
    // call, a count below would be zero. The rational route's scheme account is the library's own:
    // boys/boys.hpp's three-selector overload, boys_impl.hpp's PolicyRegionAValue.
    std::size_t routeAtClenshaw = 0;
    std::size_t routeAtHorner = 0;
    std::size_t schemeOnRational = 0;
    std::size_t schemeInsideTheFits = 0;
    std::size_t partsTheRationalFitsDoNotServe = 0;

    for (const double x : args)
    {
        // Inside the fitted domain the class reads, and inside the rational
        // route's own part of it, at this argument.
        const bool fitted = partition != nullptr && x >= partition->lo && x < partition->hi;
        bool rationalServes = readsGrid && fitted;

        if (!readsGrid)
        {
            for (const boys::FitRouteInfo& row : routes)
            {
                if (row.route == boys::FitRoute::kRationalMinimax)
                {
                    rationalServes = rationalServes || (x >= row.servesFrom && x < row.hi);
                }
            }
        }

        if (fitted && !rationalServes)
        {
            ++partsTheRationalFitsDoNotServe;
        }

        std::array<double, 33> rationalClenshaw = {};
        std::array<double, 33> rationalHorner = {};
        std::array<double, 33> chebyshevClenshaw = {};
        std::array<double, 33> chebyshevHorner = {};
        boys::BoysAllOrdersWithRoute<boys::FitRoute::kRationalMinimax>(
            boys::EvalScheme::kSplitClenshaw,
            boys::kMaxBoysOrder,
            x,
            rationalClenshaw.data());
        boys::BoysAllOrdersWithRoute<boys::FitRoute::kRationalMinimax>(
            boys::EvalScheme::kHorner, boys::kMaxBoysOrder, x, rationalHorner.data());
        boys::BoysAllOrdersWithRoute<boys::FitRoute::kChebyshev>(
            boys::EvalScheme::kSplitClenshaw, boys::kMaxBoysOrder, x, chebyshevClenshaw.data());
        boys::BoysAllOrdersWithRoute<boys::FitRoute::kChebyshev>(
            boys::EvalScheme::kHorner, boys::kMaxBoysOrder, x, chebyshevHorner.data());

        for (int n = 0; n <= boys::kMaxBoysOrder; ++n)
        {
            const std::size_t j = static_cast<std::size_t>(n);

            if (rationalClenshaw[j] != chebyshevClenshaw[j])
            {
                ++routeAtClenshaw;
            }

            if (rationalHorner[j] != chebyshevHorner[j])
            {
                ++routeAtHorner;
            }

            if (rationalClenshaw[j] != rationalHorner[j])
            {
                ++schemeOnRational;
                schemeInsideTheFits += rationalServes ? 1 : 0;
            }
        }
    }

    Require(report,
            routeAtClenshaw > 0,
            "naming the rational route changes values with the scheme held at the default");
    Require(report,
            routeAtHorner > 0,
            "naming the rational route changes values with the Horner scheme held");
    // The two counts behind the reading above, printed rather than left in the assertions: the
    // differences inside the rational route's own domain are what the region-A read at the
    // policy's scheme reaches, and the count outside it is the domain the axis is live over
    // on this build.
    std::printf("  scheme on the rational route: %zu differing cell(s), %zu of them inside the "
                "domain that route's own fits answer, over %zu swept argument(s) outside it\n",
                schemeOnRational,
                schemeInsideTheFits,
                partsTheRationalFitsDoNotServe);
    // Read off the partition: where the class row leaves parts the route's own fits do not
    // serve, naming a scheme reaches them; a class row naming the grid leaves none, the shape
    // it names being one fit under either scheme, so the axis is live on this route nowhere
    // and the count above states that rather than asserting it away.
    Require(report,
            partsTheRationalFitsDoNotServe == 0 || schemeOnRational > 0,
            "naming a scheme on the rational route reaches the parts its own fits do not serve");

    // Documented: the two-selector overload names a route and no scheme, so it is one call with
    // the three-selector call naming the scheme the class's own row carries - an unnamed axis
    // is the class's choice, not the seam's five (boys/boys.hpp, DefaultPolicy) - and the two
    // overloads answer one call, on an argument the route's served domain holds.
    {
        double rationalFrom = 0.0;
        double rationalHi = 0.0;

        for (const boys::FitRouteInfo& row : routes)
        {
            if (row.route == boys::FitRoute::kRationalMinimax &&
                row.region == boys::AccuracyRegion::kA)
            {
                rationalFrom = row.servesFrom;
                rationalHi = row.hi;
            }
        }

        const double x = 0.5 * (rationalFrom + rationalHi);

        std::array<double, boys::kMaxBoysOrder + 1> twoSelectors = {};
        std::array<double, boys::kMaxBoysOrder + 1> threeSelectors = {};
        boys::BoysAllOrdersWithRoute<boys::FitRoute::kRationalMinimax>(
            boys::kMaxBoysOrder, x, twoSelectors.data());
        boys::BoysAllOrdersWithRoute<boys::FitRoute::kRationalMinimax>(
            AllOrdersDefault::kScheme, boys::kMaxBoysOrder, x, threeSelectors.data());

        std::size_t differing = 0;

        for (int n = 0; n <= boys::kMaxBoysOrder; ++n)
        {
            const std::size_t j = static_cast<std::size_t>(n);
            differing += twoSelectors[j] == threeSelectors[j] ? 0 : 1;
        }

        Require(report,
                differing == 0,
                "naming the class's own scheme on the three-selector overload is the "
                "two-selector call, bit for bit");
    }

    Covered("boys::FitRoute");
    Covered("boys::FitRouteInfo");
    Covered("boys::BoysFitRoutes");
    Covered("boys::BoysAllOrdersWithRoute");
}

/// The float lane's fit routes, reached the same way: every figure this file judges
/// a row by comes from BoysFitRoutesF32's own row rather than from a number carried
/// here, so the report and the entry cannot agree with each other and both be wrong.
void CheckFitRoutesF32(Report& report, const std::vector<Cell>& cells) {
    const std::span<const boys::FitRouteInfo> routes = boys::BoysFitRoutesF32();
    const std::vector<double> args = DistinctArgs(cells);

    Require(report, !routes.empty(), "BoysFitRoutesF32 reports the routes this build carries");

    bool chebyshev = false;
    bool rational = false;

    for (const boys::FitRouteInfo& row : routes)
    {
        Require(report, row.name != nullptr && row.name[0] != '\0', "a float route row names its route");
        Require(report, row.lo < row.hi, "a float route row states a non-empty interval");
        Require(report,
                row.servesFrom >= row.lo && row.servesFrom < row.hi,
                "a float route row's served domain is inside the interval its fit covers");
        Require(report, row.stored > 0, "a float route row states the coefficients its fit stores");
        Require(report,
                row.delivered <= row.bound,
                "a float route row's bar covers the error it reports delivering");

        chebyshev = chebyshev || row.route == boys::FitRoute::kChebyshev;
        rational = rational || row.route == boys::FitRoute::kRationalMinimax;

        const std::string name =
            std::string("BoysSingleF32WithRoute(") + row.name +
            (row.region == boys::AccuracyRegion::kA ? ", region A)" : ", region B)");
        NewRule(name);
        std::size_t changed = 0;
        std::size_t unknownDiff = 0;

        for (const double x : args)
        {
            if (x < row.servesFrom || x >= row.hi)
            {
                continue;
            }

            const float xf = static_cast<float>(x);

            for (int n = 0; n <= boys::kMaxBoysOrder; ++n)
            {
                const float plain = boys::BoysSingleF32(n, xf);
                const float selected = SingleF32WithRoute(row.route, n, xf);
                const float unknown =
                    boys::BoysSingleF32WithRoute<static_cast<boys::FitRoute>(99)>(n, xf);

                Require(report,
                        std::isfinite(selected),
                        "a float route row's entry returns a finite value over the domain it "
                        "serves");

                if (selected != plain)
                {
                    ++changed;
                }

                if (unknown != plain)
                {
                    ++unknownDiff;
                }
            }
        }

        // The default route is the default entry by construction, so only a
        // row that names a different fit is required to change a value; the
        // route the default names is read from the build's own row, because a
        // seam may default this class to either route.
        Require(report,
                row.route == boys::DefaultPolicy<boys::Precision::kFp32,
                                                 boys::Shape::kSingle>::kRoute ||
                    changed > 0,
                "naming a float route other than the default changes values inside the domain "
                "its own row serves");
        Require(report,
                unknownDiff == 0,
                "an unnamed route value is the default entry, bit for bit, on the float lane");
    }

    Require(report, chebyshev, "BoysFitRoutesF32 carries the default route");
    Require(report, rational, "BoysFitRoutesF32 carries the rational route");

    Covered("boys::BoysSingleF32WithRoute");
    Covered("boys::BoysFitRoutesF32");
}

/// The float lane's policy path, which a consumer reaches as a template argument on
/// the entries themselves rather than through the route entry. Three readings
/// make that path an option rather than a name: a policy naming the pair the entry's
/// own class row carries (the route and the scheme that row names, read off the row
/// rather than written here) is the entry naming no policy, bit for bit; naming a row
/// other than the class's own - the OTHER scheme or the OTHER route, whichever member
/// of the axis the class's row does not carry - changes values the class's own row
/// answers with, where that axis reaches the class at all; and each route's policy
/// answers exactly what that route's entry answers, which is one body
/// reached two ways rather than two wirings that happen to agree.
///
/// Which member is the other one is read off the class's row rather than written here
/// as Horner or as the rational route, so a build whose row moves the scheme moves
/// which word the other one is.
///
/// The two axes are counted apart, because they do not reach every class alike. Naming
/// the other ROUTE answers the other stored fit's values, the two routes being two fits
/// of one function. Naming the other SCHEME changes values only where the class's route
/// stores the fit in a form its scheme selects: the rational route's numerator and
/// denominator are monomial and read by Horner, so on that route the scheme reaches this
/// lane through the region-A seed alone, a double-precision read rounded into a float,
/// and two summations that agree to a few double ulps answer the same float. The batch
/// reading below therefore stands on the pair - one axis or the other - and prints both
/// counts, so a zero on the scheme is visible as the agreement it is and not as a
/// missing option.
void CheckFloatPolicies(Report& report, const std::vector<Cell>& cells) {
    // The name each entry read below resolves to when no policy is named: its own class's row,
    // the five above where this build's seam carries no row for the class, the row where it
    // does. Held to this name for the reason CheckEvalSchemes states: a name that happens to
    // agree with the entry's default is not the entry's default.
    using SingleDefault = boys::DefaultPolicy<boys::Precision::kFp32, boys::Shape::kSingle>;
    using AllOrdersDefault =
        boys::DefaultPolicy<boys::Precision::kFp32, boys::Shape::kAllOrders>;

    // The scheme each class does not run: the axis has two members and this names the one
    // that class's row leaves at the other, so what the readings below separate is the
    // scheme and not the word a build compiled it at.
    constexpr boys::EvalScheme kOtherScheme =
        SingleDefault::kScheme == boys::EvalScheme::kHorner ? boys::EvalScheme::kSplitClenshaw
                                                           : boys::EvalScheme::kHorner;
    constexpr boys::EvalScheme kOtherBatchScheme =
        AllOrdersDefault::kScheme == boys::EvalScheme::kHorner
            ? boys::EvalScheme::kSplitClenshaw
            : boys::EvalScheme::kHorner;

    // The route each class does not carry, named the same way: the readings below ask
    // whether naming a route changes anything, and a route equal to the one the row
    // already holds would read the class's own route against itself.
    constexpr boys::FitRoute kOtherRoute = SingleDefault::kRoute == boys::FitRoute::kChebyshev
                                               ? boys::FitRoute::kRationalMinimax
                                               : boys::FitRoute::kChebyshev;
    // Per class, as the scheme above is: two classes of one precision carry a route each,
    // and need not carry the same one. Taken from the single-order row alone, this would
    // name the batch class's own route whenever the seam gives the two classes different
    // ones, and the reading below would then compare that class against itself.
    constexpr boys::FitRoute kOtherBatchRoute =
        AllOrdersDefault::kRoute == boys::FitRoute::kChebyshev ? boys::FitRoute::kRationalMinimax
                                                               : boys::FitRoute::kChebyshev;

    // Each policy below is one class's row with a single axis replaced, so the reading it
    // carries is about that axis and nothing else about the class.
    using OtherScheme =
        boys::SeamPolicy<SingleDefault::kRoute,
                         kOtherScheme,
                         SingleDefault::kBudget,
                         SingleDefault::kPack,
                         SingleDefault::kGranularity,
                         SingleDefault::kDivision,
                         SingleDefault::kRegionBExp>;
    using OtherRoute =
        boys::SeamPolicy<kOtherRoute,
                         SingleDefault::kScheme,
                         SingleDefault::kBudget,
                         SingleDefault::kPack,
                         SingleDefault::kGranularity,
                         SingleDefault::kDivision,
                         SingleDefault::kRegionBExp>;
    using BatchOtherScheme =
        boys::SeamPolicy<AllOrdersDefault::kRoute,
                         kOtherBatchScheme,
                         AllOrdersDefault::kBudget,
                         AllOrdersDefault::kPack,
                         AllOrdersDefault::kGranularity,
                         AllOrdersDefault::kDivision,
                         AllOrdersDefault::kRegionBExp>;
    using BatchOtherRoute =
        boys::SeamPolicy<kOtherBatchRoute,
                         AllOrdersDefault::kScheme,
                         AllOrdersDefault::kBudget,
                         AllOrdersDefault::kPack,
                         AllOrdersDefault::kGranularity,
                         AllOrdersDefault::kDivision,
                         AllOrdersDefault::kRegionBExp>;

    // Naming the other scheme moves the scheme and nothing else, which is what
    // makes the reading below a reading about the scheme rather than about a
    // pair of values that differ in two places; the same holds for the other route.
    static_assert(OtherScheme{}.kRoute == SingleDefault{}.kRoute &&
                      OtherScheme{}.kDivision == SingleDefault{}.kDivision &&
                      OtherScheme{}.kScheme != SingleDefault{}.kScheme,
                  "the policy this check calls the other-scheme one differs from the "
                  "single-order class's row in its scheme alone, at either setting of the axis");
    static_assert(OtherRoute{}.kScheme == SingleDefault{}.kScheme &&
                      OtherRoute{}.kDivision == SingleDefault{}.kDivision &&
                      OtherRoute{}.kRoute != SingleDefault{}.kRoute,
                  "the policy this check calls the other-route one differs from the "
                  "single-order class's row in its route alone, at either setting of the axis");
    static_assert(BatchOtherScheme{}.kRoute == AllOrdersDefault{}.kRoute &&
                      BatchOtherScheme{}.kScheme != AllOrdersDefault{}.kScheme,
                  "the other-scheme policy on the batch class differs from that class's row in "
                  "its scheme alone");
    static_assert(BatchOtherRoute{}.kScheme == AllOrdersDefault{}.kScheme &&
                      BatchOtherRoute{}.kRoute != AllOrdersDefault{}.kRoute,
                  "the other-route policy on the batch class differs from that class's row in "
                  "its route alone");

    std::size_t sameAsDefault = 0;
    std::size_t sameAsSelector[2] = {0, 0};
    std::size_t changedByScheme = 0;
    std::size_t changedByRoute = 0;
    bool allFinite = true;

    for (const Cell& cell : cells)
    {
        const float xf = static_cast<float>(cell.x);
        const float byDefault = boys::BoysSingleF32(cell.n, xf);
        const float byItsDefault = boys::BoysSingleF32<SingleDefault>(cell.n, xf);
        const float otherScheme = boys::BoysSingleF32<OtherScheme>(cell.n, xf);
        const float otherRoute = boys::BoysSingleF32<OtherRoute>(cell.n, xf);
        const float bySelector[2] = {
            boys::BoysSingleF32WithRoute<SingleDefault::kRoute>(cell.n, xf),
            boys::BoysSingleF32WithRoute<kOtherRoute>(cell.n, xf)};

        sameAsDefault += (byItsDefault == byDefault) ? 1 : 0;
        sameAsSelector[0] += (byItsDefault == bySelector[0]) ? 1 : 0;
        sameAsSelector[1] += (otherRoute == bySelector[1]) ? 1 : 0;
        changedByScheme += (otherScheme != byItsDefault) ? 1 : 0;
        changedByRoute += (otherRoute != byItsDefault) ? 1 : 0;
        allFinite = allFinite && std::isfinite(otherScheme) && std::isfinite(otherRoute);
    }

    Require(report,
            allFinite,
            "a float policy this build stores answers a finite value at every cell of the "
            "reference grid");
    Require(report,
            cells.size() > 0 && sameAsDefault == cells.size(),
            "naming the default route and scheme is the entry naming no policy, bit for bit, at "
            "every cell of the reference grid");
    Require(report,
            sameAsSelector[0] == cells.size() && sameAsSelector[1] == cells.size(),
            "each route's policy answers what that route's entry answers, bit for "
            "bit, so the two ways in read one body");
    // The scheme axis is a reading only where the class's route stores both schemes: the lane
    // stores both forms of its Chebyshev family and one of the rational family, so a row at the
    // rational route has no second scheme to read and naming one changes nothing. Measured
    // 2026-10-12 on an emitted seam whose float single class names the rational route.
    Require(report,
            changedByScheme > 0 || SingleDefault::kRoute != boys::FitRoute::kChebyshev,
            "naming the scheme the single-order class does not carry changes values the "
            "unnamed call answers with, so the unnamed call is not reading that scheme's "
            "tables");
    Require(report,
            changedByRoute > 0,
            "naming the route the single-order class does not carry changes values the class's "
            "own route answers with somewhere on the reference grid");

    // The same pair on the all-orders shape. Its seeds are not the single entry's -
    // region A's is the double lane's fit at the policy's route and scheme, region
    // B's is this lane's - so the reading here is reachability, not identity: the
    // pair reaches this entry too.
    std::size_t batchSameAsDefault = 0;
    std::size_t batchChangedByScheme = 0;
    std::size_t batchChangedByRoute = 0;
    std::size_t batchArgs = 0;
    bool batchFinite = true;

    for (const double x : DistinctArgs(cells))
    {
        const float xf = static_cast<float>(x);
        std::array<float, boys::kMaxBoysOrder + 1> plain = {};
        std::array<float, boys::kMaxBoysOrder + 1> named = {};
        std::array<float, boys::kMaxBoysOrder + 1> otherScheme = {};
        std::array<float, boys::kMaxBoysOrder + 1> otherRoute = {};

        boys::BoysAllOrdersF32(boys::kMaxBoysOrder, xf, plain.data());
        boys::BoysAllOrdersF32<AllOrdersDefault>(boys::kMaxBoysOrder, xf, named.data());
        boys::BoysAllOrdersF32<BatchOtherScheme>(boys::kMaxBoysOrder, xf, otherScheme.data());
        boys::BoysAllOrdersF32<BatchOtherRoute>(boys::kMaxBoysOrder, xf, otherRoute.data());

        ++batchArgs;
        batchSameAsDefault +=
            std::memcmp(plain.data(), named.data(), sizeof(plain)) == 0 ? 1 : 0;
        batchChangedByScheme +=
            std::memcmp(plain.data(), otherScheme.data(), sizeof(plain)) == 0 ? 0 : 1;
        batchChangedByRoute +=
            std::memcmp(plain.data(), otherRoute.data(), sizeof(plain)) == 0 ? 0 : 1;

        for (std::size_t k = 0; k < plain.size(); ++k)
        {
            batchFinite =
                batchFinite && std::isfinite(otherScheme[k]) && std::isfinite(otherRoute[k]);
        }
    }

    Require(report,
            batchFinite,
            "a policy this build stores answers a finite value at every order of the batch entry");
    Require(report,
            batchArgs > 0 && batchSameAsDefault == batchArgs,
            "naming the default pair on the batch entry is the call naming no policy, bit for "
            "bit, at every argument of the reference grid");
    Require(report,
            batchChangedByRoute + batchChangedByScheme > 0,
            "the batch entry reads a policy a caller names: naming a row other than the one it "
            "carries changes the values the unnamed call answers with");
    // The entry's own row is what the unnamed call already is, so the row above that separates
    // an entry reading its policy from one reading none is the other one, on either axis. Both
    // counts are printed because the axes do not reach this class alike: the route does, and the
    // scheme reaches it only through the region-A seed, a double read rounded into a float.
    std::printf("  the batch entry's other pair: %zu of %zu argument(s) answered differently on "
                "the route, %zu on the scheme\n",
                batchChangedByRoute,
                batchArgs,
                batchChangedByScheme);

    Covered("boys::BoysSingleF32");
    Covered("boys::BoysAllOrdersF32");
}

/// The many-argument entry in all four of its documented shapes: the
/// workspace-supplied call, the internally allocated one, the sorted-argument
/// overload, and arguments in the wrong order.
void CheckManyArgumentLanes(Report& report, const std::vector<Cell>& cells) {
    const std::vector<double> args = DistinctArgs(cells);
    const std::size_t count = args.size();
    const std::size_t plane = boys::kMaxBoysOrder + 1;
    std::vector<double> planes(count * plane);
    std::vector<double> again(count * plane);
    std::vector<double> reversed(count);
    std::vector<std::size_t> workspace(boys::BoysAllNWorkspaceSize(count));

    std::reverse_copy(args.begin(), args.end(), reversed.begin());

    // The four shapes at the double lane's own default policy.
    {
        Rule& rule = NewRule("BoysAllN (grid sweep, four shapes)");

        std::fill(planes.begin(), planes.end(), kUnwritten);
        AllN(boys::kMaxBoysOrder, args.data(), planes.data(), count, nullptr);

        std::fill(again.begin(), again.end(), kUnwritten);
        AllN(boys::kMaxBoysOrder, args.data(), again.data(), count, workspace.data());
        Require(report,
                std::equal(planes.begin(), planes.end(), again.begin()),
                "the caller's workspace returns the same planes as the internal one");

        std::fill(again.begin(), again.end(), kUnwritten);
        AllNSorted(boys::kMaxBoysOrder, args.data(), again.data(), count);
        Require(report,
                std::equal(planes.begin(), planes.end(), again.begin()),
                "the sorted-argument overload returns the same planes as the sorting one");

        // Documented: arguments may arrive in any order; the entry classifies
        // and groups them and returns the results in the caller's order, so
        // plane k, position i holds F_k(reversed[i]).
        std::fill(again.begin(), again.end(), kUnwritten);
        AllN(boys::kMaxBoysOrder, reversed.data(), again.data(), count, nullptr);

        std::size_t missing = 0;

        for (std::size_t i = 0; i < count; ++i)
        {
            for (int n = 0; n <= boys::kMaxBoysOrder; ++n)
            {
                const Cell* sorted = Find(cells, n, args[i]);
                const Cell* shuffled = Find(cells, n, reversed[i]);
                const std::size_t index = static_cast<std::size_t>(n) * count + i;

                if (sorted == nullptr || shuffled == nullptr)
                {
                    ++missing;
                    continue;
                }

                Judge(rule, planes[index], sorted->value, BatchBound(), n, args[i]);
                Judge(rule, again[index], shuffled->value, BatchBound(), n, reversed[i]);
            }
        }

        Require(report, missing == 0, "the grid carries every cell this rule looks up");

        // Documented: count may be 0, and then nothing is written.
        double untouched[4] = {kUnwritten, kUnwritten, kUnwritten, kUnwritten};
        AllN(boys::kMaxBoysOrder, args.data(), untouched, 0, nullptr);
        AllNSorted(boys::kMaxBoysOrder, args.data(), untouched, 0);
        Require(report,
                untouched[0] == kUnwritten,
                "BoysAllN writes nothing for count = 0, in both shapes");
        Covered("boys::BoysAllN<>");
        Covered("boys::BoysAllN<> (BoysSortedArgs)");
        Covered("boys::BoysSortedArgs");
    }
}

/// The lanes whose per-element order is not the batch's: the double order-array
/// batch, where each argument carries its own top order, and the float all-N
/// batch, whose shape is the double one in single precision.
void CheckPerElementOrderLanes(Report& report, const std::vector<Cell>& cells) {
    const std::vector<double> args = DistinctArgs(cells);
    const std::size_t count = args.size();
    const int nmax = boys::kMaxBoysOrder;
    const std::size_t plane = static_cast<std::size_t>(nmax) + 1;

    // The name each entry below resolves to when no policy is named: its own class's row, the
    // five where this build's seam carries no row for the class, the row where it does - as in
    // the block above. The identity each check reads is documented for an all-orders body read
    // at this entry's own name: two classes whose rows differ answer two arithmetics.
    using AllNAtOrdersDefault =
        boys::DefaultPolicy<boys::Precision::kFp64, boys::Shape::kAllNAtOrders>;
    using AllNF32Default = boys::DefaultPolicy<boys::Precision::kFp32, boys::Shape::kAllN>;

    std::vector<int> raggeds(count);
    std::vector<int> commons(count, nmax);
    std::vector<double> planes(count * plane);
    std::vector<double> row(plane);
    std::vector<float> argsF(count);
    std::vector<float> planesF(count * plane);
    std::vector<float> rowF(plane);

    // A ragged top order per argument, so the entry runs where the planes above
    // an argument's own top order are the caller's to keep, and with arguments
    // at the highest order as well, so a ragged batch still carries full columns.
    for (std::size_t i = 0; i < count; ++i)
    {
        raggeds[i] = static_cast<int>(i % plane);
    }

    for (std::size_t i = 0; i < count; ++i)
    {
        argsF[i] = static_cast<float>(args[i]);
    }

    // The per-argument entry, and the same entry at one common top order, at the
    // double lane's own default policy.
    {
        Rule& ragged = NewRule("BoysAllNAtOrders (ragged top order per argument)");
        Rule& common = NewRule("BoysAllNAtOrders (one top order for the batch)");

        std::fill(planes.begin(), planes.end(), kUnwritten);
        AllNAtOrders(raggeds.data(), args.data(), planes.data(), count);

        std::size_t missing = 0;
        std::size_t above = 0;
        std::size_t kept = 0;
        std::size_t differs = 0;

        for (std::size_t i = 0; i < count; ++i)
        {
            // Documented: the column stops at the argument's own top order and
            // is, bit for bit, the per-argument all-orders entry's value at that
            // argument and that top order - that entry at this entry's own
            // class row, which is the name the call above resolves to.
            boys::BoysAllOrders<AllNAtOrdersDefault>(raggeds[i], args[i], row.data());

            for (int n = 0; n <= nmax; ++n)
            {
                const std::size_t index = static_cast<std::size_t>(n) * count + i;

                if (n > raggeds[i])
                {
                    ++above;
                    kept += planes[index] == kUnwritten ? 1 : 0;
                    continue;
                }

                const Cell* cell = Find(cells, n, args[i]);

                if (cell == nullptr)
                {
                    ++missing;
                    continue;
                }

                Judge(ragged, planes[index], cell->value, BatchBound(), n, args[i]);
                differs += planes[index] == row[static_cast<std::size_t>(n)] ? 0 : 1;
            }
        }

        Require(report, missing == 0, "the grid carries every cell this rule looks up");
        Require(report,
                above > 0 && kept == above,
                "BoysAllNAtOrders leaves the cells above each argument's top order untouched");
        Require(report,
                differs == 0,
                "BoysAllNAtOrders returns the per-argument entry's values bit for bit");

        // One top order for the whole batch is the shape BoysAllN has, and the
        // order-array entry answers it at the same documented bound.
        std::fill(planes.begin(), planes.end(), kUnwritten);
        AllNAtOrders(commons.data(), args.data(), planes.data(), count);

        for (std::size_t i = 0; i < count; ++i)
        {
            for (int n = 0; n <= nmax; ++n)
            {
                const Cell* cell = Find(cells, n, args[i]);

                if (cell != nullptr)
                {
                    Judge(common,
                          planes[static_cast<std::size_t>(n) * count + i],
                          cell->value,
                          BatchBound(),
                          n,
                          args[i]);
                }
            }
        }

        // Documented: count may be 0, and then nothing is written.
        double untouched[2] = {kUnwritten, kUnwritten};
        AllNAtOrders(raggeds.data(), args.data(), untouched, 0);
        Require(report,
                untouched[0] == kUnwritten && untouched[1] == kUnwritten,
                "BoysAllNAtOrders writes nothing for count = 0");

        Covered("boys::BoysAllNAtOrders<>");
    }

    // The float all-N batch at the float lane's own default policy.
    {
        Rule& rule = NewRule("BoysAllNF32 (the float all-N batch)");
        const double bound =
            FloatFigure<boys::Precision::kFp32, boys::Shape::kAllN>() + kOracleBound;

        std::fill(planesF.begin(), planesF.end(), static_cast<float>(kUnwritten));
        AllNF32(nmax, argsF.data(), planesF.data(), count);

        std::size_t differs = 0;

        for (std::size_t i = 0; i < count; ++i)
        {
            // The float lane rounds its argument to float before evaluating, so
            // the reference is the certified double entry at that rounded
            // argument, in the same shape.
            boys::BoysAllOrders<>(nmax, static_cast<double>(argsF[i]), row.data());
            // Documented: each column of this entry is that entry's value at the
            // same (nmax, x[i]) bit for bit - the float all-orders entry at this
            // entry's own class row, which is the name the call above resolves to.
            boys::BoysAllOrdersF32<AllNF32Default>(nmax, argsF[i], rowF.data());

            for (int n = 0; n <= nmax; ++n)
            {
                const std::size_t index = static_cast<std::size_t>(n) * count + i;

                Judge(rule, static_cast<double>(planesF[index]), row[n], bound, n, args[i]);
                differs += planesF[index] == rowF[static_cast<std::size_t>(n)] ? 0 : 1;
            }
        }

        Require(report, differs == 0, "BoysAllNF32 returns BoysAllOrdersF32's values bit for bit");

        // Documented: count may be 0, and then nothing is written.
        float untouched[2] = {-1.0f, -1.0f};
        AllNF32(nmax, argsF.data(), untouched, 0);
        Require(report,
                untouched[0] == -1.0f && untouched[1] == -1.0f,
                "BoysAllNF32 writes nothing for count = 0");

        Covered("boys::BoysAllNF32<>");
    }
}

/// The fp32 lane. Its argument is a float, so the reference is the certified
/// double lane at that same float argument, and the composed bound is the
/// lane's own figure plus the reference lane's.
void CheckFloatLane(const std::vector<Cell>& cells) {
    // The float lane at its own default policy, judged against the double lane at
    // the same rounded argument.
    {
        Rule& single = NewRule("BoysSingleF32 (vs the double lane at float(x))");
        Rule& batch = NewRule("BoysAllOrdersF32 (vs the double lane at float(x))");
        // Each rule's own figure: the two entries are two classes, and this build
        // may name them two forms.
        const double singleBound =
            FloatFigure<boys::Precision::kFp32, boys::Shape::kSingle>() + kOracleBound;
        const double batchBound =
            FloatFigure<boys::Precision::kFp32, boys::Shape::kAllOrders>() + kOracleBound;

        for (const Cell& cell : cells)
        {
            const float xf = static_cast<float>(cell.x);
            const double oracle = boys::BoysSingle<>(cell.n, static_cast<double>(xf));
            Judge(single,
                  static_cast<double>(SingleF32(cell.n, xf)),
                  oracle,
                  singleBound,
                  cell.n,
                  cell.x);
        }

        for (const double x : DistinctArgs(cells))
        {
            const float xf = static_cast<float>(x);
            float out[boys::kMaxBoysOrder + 1] = {};
            AllOrdersF32(boys::kMaxBoysOrder, xf, out);

            for (const Cell& cell : cells)
            {
                if (cell.x == x)
                {
                    const double oracle = boys::BoysSingle<>(cell.n, static_cast<double>(xf));
                    Judge(batch,
                          static_cast<double>(out[cell.n]),
                          oracle,
                          batchBound,
                          cell.n,
                          cell.x);
                }
            }
        }

        Covered("boys::BoysSingleF32<>");
        Covered("boys::BoysAllOrdersF32<>");
    }
}

// The two half lanes below name entries the BoysFp16 seam declares, so both checks
// are compiled with the entries they measure. A consumer that builds this tree with
// the seam closed has no such entry to name, and main prints those lanes as ones
// this build does not carry.
#if BoysFp16
/// The fp16 and bf16 I/O lanes. Both round their argument to the 16-bit format
/// before evaluating, so the reference is the certified double lane at that rounded
/// argument. The bound is the lane's own figure, claimed only where the value
/// exceeds it; cells past that ceiling are counted rather than judged.
void CheckHalfIo(const std::vector<Cell>& cells) {
    // Both I/O lanes at their own default policy, judged where the reference
    // exceeds the lane's bound.
    {
        Rule& f16Single = NewRule("BoysSingleF16 (cells above its bound)");
        Rule& bf16Single = NewRule("BoysSingleBf16 (cells above its bound)");
        Rule& f16Batch = NewRule("BoysAllOrdersF16 (cells above its bound)");
        Rule& bf16Batch = NewRule("BoysAllOrdersBf16 (cells above its bound)");
        std::size_t f16Past = 0;
        std::size_t bf16Past = 0;

        for (const Cell& cell : cells)
        {
            const float xf = static_cast<float>(cell.x);
            const boys::F16 h = boys::F16(xf);
            const boys::Bf16 b = boys::Bf16(xf);
            const double oracleF16 = boys::BoysSingle<>(cell.n, static_cast<double>(h));
            const double oracleBf16 = boys::BoysSingle<>(cell.n, static_cast<double>(b));
            const double gotF16 = static_cast<double>(SingleF16(cell.n, h));
            const double gotBf16 = static_cast<double>(SingleBf16(cell.n, b));
            const double boundF16 = F16IoBound(gotF16);
            const double boundBf16 = Bf16IoBound(gotBf16);

            if (std::abs(oracleF16) > boundF16)
            {
                Judge(f16Single, gotF16, oracleF16, boundF16, cell.n, cell.x);
            } else
            {
                ++f16Past;
            }

            if (std::abs(oracleBf16) > boundBf16)
            {
                Judge(bf16Single, gotBf16, oracleBf16, boundBf16, cell.n, cell.x);
            } else
            {
                ++bf16Past;
            }
        }

        for (const double x : DistinctArgs(cells))
        {
            const float xf = static_cast<float>(x);
            const boys::F16 h = boys::F16(xf);
            const boys::Bf16 b = boys::Bf16(xf);
            boys::F16 outF16[boys::kMaxBoysOrder + 1] = {};
            boys::Bf16 outBf16[boys::kMaxBoysOrder + 1] = {};
            AllOrdersF16(boys::kMaxBoysOrder, h, outF16);
            AllOrdersBf16(boys::kMaxBoysOrder, b, outBf16);

            for (const Cell& cell : cells)
            {
                if (cell.x != x)
                {
                    continue;
                }

                const double oracleF16 = boys::BoysSingle<>(cell.n, static_cast<double>(h));
                const double oracleBf16 = boys::BoysSingle<>(cell.n, static_cast<double>(b));
                const double gotF16 = static_cast<double>(outF16[cell.n]);
                const double gotBf16 = static_cast<double>(outBf16[cell.n]);
                const double boundF16 = F16IoBound(gotF16);
                const double boundBf16 = Bf16IoBound(gotBf16);

                if (std::abs(oracleF16) > boundF16)
                {
                    Judge(f16Batch, gotF16, oracleF16, boundF16, cell.n, cell.x);
                }

                if (std::abs(oracleBf16) > boundBf16)
                {
                    Judge(bf16Batch, gotBf16, oracleBf16, boundBf16, cell.n, cell.x);
                }
            }
        }

        std::printf("  %-56s fp16 %zu cells past its bound, bf16 %zu\n",
                    "fp16/bf16 I/O lanes (cells at or below their bound)",
                    f16Past,
                    bf16Past);

        Covered("boys::BoysSingleF16<>");
        Covered("boys::BoysAllOrdersF16<>");
        Covered("boys::BoysSingleBf16<>");
        Covered("boys::BoysAllOrdersBf16<>");
        Covered("boys::F16");
        Covered("boys::Bf16");
    }
}

/// The native packed half lane: region C only, arguments at or above the fp16
/// value of the region-C boundary, results scaled by 2^15, and a bound of 8 ULP
/// of the returned value, claimed only where that value is a normal half.
void CheckNativeHalf(Report& report, const std::vector<Cell>& cells) {
    constexpr double kHalfRegionCBoundary = 28.984375;
    Rule& pair = NewRule("BoysAllOrdersHalf2 (cells at or above a normal half)");
    Rule& array = NewRule("BoysAllNF16Native (cells at or above a normal half)");
    std::size_t inDomain = 0;
    std::size_t outOfDomain = 0;

    for (const double x : DistinctArgs(cells))
    {
        if (x < kHalfRegionCBoundary)
        {
            continue;
        }

        const boys::F16 h = boys::F16(static_cast<float>(x));
        const boys::Half2 packed(h, h);
        boys::Half2 results[boys::kMaxBoysOrder + 1] = {};
        boys::BoysAllOrdersHalf2(boys::kMaxBoysOrder, packed, results);

        const boys::F16 arrayIn[2] = {h, h};
        boys::F16 arrayOut[2 * (boys::kMaxBoysOrder + 1)] = {};
        boys::BoysAllNF16Native(boys::kMaxBoysOrder, arrayIn, arrayOut, 2);

        for (const Cell& cell : cells)
        {
            if (cell.x != x)
            {
                continue;
            }

            // Documented: the output is 2^kHalfNativeScaleExponent * F_k(x),
            // for both halves of the pair and for both entries of the array
            // form's plane, which the same argument fills.
            const double want = std::ldexp(1.0, boys::kHalfNativeScaleExponent) * cell.value;
            const double low = static_cast<double>(results[cell.n].Low());
            const double high = static_cast<double>(results[cell.n].High());
            const double first =
                static_cast<double>(arrayOut[static_cast<std::size_t>(cell.n) * 2]);
            const double second =
                static_cast<double>(arrayOut[static_cast<std::size_t>(cell.n) * 2 + 1]);

            // Documented: the claim holds where the returned value is a normal
            // half, and orders 9 to 32 have no argument at all where this lane
            // returns a value inside its bound.
            if (cell.n >= 9)
            {
                Require(report,
                        low < kHalfMinNormal && high < kHalfMinNormal && first < kHalfMinNormal &&
                            second < kHalfMinNormal,
                        "orders 9 and above return no value inside the lane's bound");
                ++outOfDomain;
            } else if (low >= kHalfMinNormal)
            {
                ++inDomain;
                Judge(pair, low, want, 8.0 * HalfUlpOf(low), cell.n, cell.x);
                Judge(pair, high, want, 8.0 * HalfUlpOf(high), cell.n, cell.x);
                Judge(array, first, want, 8.0 * HalfUlpOf(first), cell.n, cell.x);
                Judge(array, second, want, 8.0 * HalfUlpOf(second), cell.n, cell.x);
            } else
            {
                ++outOfDomain;
            }
        }
    }

    // Documented: count may be 0, and then nothing is written.
    const boys::F16 countZeroIn[2] = {boys::F16(30.0f), boys::F16(30.0f)};
    boys::F16 countZeroOut[4];
    std::fill(std::begin(countZeroOut), std::end(countZeroOut), boys::F16(-1.0f));
    boys::BoysAllNF16Native(boys::kMaxBoysOrder, countZeroIn, countZeroOut, 0);
    Require(report,
            static_cast<double>(countZeroOut[0]) == -1.0 &&
                static_cast<double>(countZeroOut[3]) == -1.0,
            "the native half array form writes nothing for count = 0");

    std::printf("  %-56s %zu cells in the domain, %zu past it\n",
                "native half lane (x >= 28.984375)",
                inDomain,
                outOfDomain);
    Covered("boys::BoysAllOrdersHalf2");
    Covered("boys::BoysAllNF16Native");
    Covered("boys::Half2");
}
#endif // BoysFp16

/// The region-A transform, in every arithmetic mode the enumeration carries,
/// over both bands. The entry is a lane of its own: its bound is the mode's, and
/// its domain is region A. Every mode is instantiated in the library's own
/// translation unit, so these calls link against those instantiations rather
/// than compiling second copies.
void CheckProductModes(Report& report, const std::vector<Cell>& cells) {
    struct ModeSpec {
        boys::ProductMode mode;
        const char* name;
    };

    const ModeSpec kModes[] = {{boys::ProductMode::kFp64, "kFp64"},
                               {boys::ProductMode::kTf32x3, "kTf32x3"},
                               {boys::ProductMode::kBf16x6, "kBf16x6"},
                               {boys::ProductMode::kTf32, "kTf32"},
                               {boys::ProductMode::kBf16, "kBf16"},
                               {boys::ProductMode::kFp16, "kFp16"}};

    // Every enumerator has exactly one report row, and every row is an enumerator: a
    // mode a caller can name but cannot ask about is the gap this check exists for,
    // and so is a row for a mode that is not in the enumeration.
    {
        const std::span<const boys::ProductModeInfo> rows = boys::BoysProductModes();
        Require(report,
                rows.size() == std::size(kModes),
                "BoysProductModes has one row per ProductMode enumerator");

        for (const ModeSpec& mode : kModes)
        {
            std::size_t seen = 0;

            for (const boys::ProductModeInfo& row : rows)
            {
                seen += row.mode == mode.mode ? 1u : 0u;
            }

            Require(report, seen == 1, "BoysProductModes has exactly one row per mode");
        }

        Covered("boys::ProductModeInfo");
        Covered("boys::ModeCertification");
        Covered("boys::BoysProductModes");

        // The report is the only place a caller learns which rows a card is held to,
        // so the class has to be reported rather than implied.
        int certified = 0;

        for (const boys::ProductModeInfo& row : rows)
        {
            Require(report,
                    row.model != nullptr && row.model[0] != '\0',
                    "every mode row names what its bound is a claim about");

            if (row.certification == boys::ModeCertification::kCertified)
            {
                ++certified;
                Require(report,
                        row.mode == boys::ProductMode::kFp64,
                        "only the fp64 mode is certified, and it is");
            }
        }

        Require(report,
                certified == 1,
                "exactly one product mode is certified by a measurement of hardware");
    }
    const std::vector<double> all = DistinctArgs(cells);

    for (const ModeSpec& mode : kModes)
    {
        for (const boys::RegionABand band : {boys::RegionABand::kA1, boys::RegionABand::kA2})
        {
            const bool lower = band == boys::RegionABand::kA1;
            std::vector<double> args;

            for (const double x : all)
            {
                const bool inBand = lower ? x < boys::kRegionA1Edge
                                          : x >= boys::kRegionA1Edge && x < boys::kRegionAEnd;

                if (inBand)
                {
                    args.push_back(x);
                }
            }

            const std::string name =
                std::string("BoysRegionAProduct<") + mode.name + (lower ? ", kA1>" : ", kA2>");
            Rule& rule = NewRule(name);
            std::vector<double> out(args.size() * (boys::kMaxBoysOrder + 1));
            std::fill(out.begin(), out.end(), kUnwritten);
            RegionAProduct(
                mode.mode, band, boys::kMaxBoysOrder, args.data(), out.data(), args.size());

            for (std::size_t i = 0; i < args.size(); ++i)
            {
                for (int n = 0; n <= boys::kMaxBoysOrder; ++n)
                {
                    const Cell* cell = Find(cells, n, args[i]);

                    if (cell != nullptr)
                    {
                        Judge(rule,
                              out[static_cast<std::size_t>(n) * args.size() + i],
                              cell->value,
                              ProductBound(report, mode.mode),
                              n,
                              args[i]);
                    }
                }
            }

            // Documented: count may be 0, and then nothing is written.
            double untouched[2] = {kUnwritten, kUnwritten};
            const double one[1] = {args.empty() ? 0.0 : args[0]};
            RegionAProduct(mode.mode, band, 0, one, untouched, 0);
            Require(report,
                    untouched[0] == kUnwritten && untouched[1] == kUnwritten,
                    "BoysRegionAProduct writes nothing for count = 0");
        }

        Covered("boys::ProductMode");
        Covered("boys::BoysRegionAProduct (every mode, both bands)");
    }
}

// The packed half type's surface. This file includes only <boys/boys.hpp>, so the
// type arrives with the seam: a closed-seam consumer has no boys::Half2, boys::F16
// or boys::Bf16 to name, and main prints the surface as one this build lacks.
#if BoysFp16
/// The packed half type's own surface: construction, the accessors, and the
/// arithmetic, on values whose results are exactly representable in binary16 -
/// so a correct operation is asserted exactly, not within a tolerance.
void CheckHalf2Surface(Report& report) {
    const boys::F16 kOneAndAHalf(1.5f);
    const boys::F16 kQuarter(0.25f);
    const boys::F16 kTwo(2.0f);
    const boys::F16 kThree(3.0f);
    const boys::F16 kFour(4.0f);
    const boys::F16 kNine(9.0f);
    const boys::Half2 a(kOneAndAHalf, kTwo);
    const boys::Half2 b(kQuarter, boys::F16(0.5f));

    Require(report,
            static_cast<double>(a.Low()) == 1.5 && static_cast<double>(a.High()) == 2.0,
            "Half2(low, high) packs the halves it is given");
    Require(report, boys::Half2::FromBits(a.Bits()) == a, "Half2::FromBits inverts Bits()");
    Require(report,
            boys::Half2::Broadcast(kOneAndAHalf).Low() == kOneAndAHalf &&
                boys::Half2::Broadcast(kOneAndAHalf).High() == kOneAndAHalf,
            "Half2::Broadcast puts one value in both halves");

    const boys::Half2 sum = boys::Half2Add(a, b);
    const boys::Half2 difference = boys::Half2Sub(a, b);
    const boys::Half2 product = boys::Half2Mul(a, boys::Half2(kTwo, kThree));
    const boys::Half2 quotient =
        boys::Half2Div(boys::Half2(kThree, kFour), boys::Half2(kTwo, kTwo));
    const boys::Half2 root = boys::Half2Sqrt(boys::Half2(kFour, kNine));

    Require(report,
            static_cast<double>(sum.Low()) == 1.75 && static_cast<double>(sum.High()) == 2.5,
            "Half2Add adds both halves");
    Require(report,
            static_cast<double>(difference.Low()) == 1.25 &&
                static_cast<double>(difference.High()) == 1.5,
            "Half2Sub subtracts both halves");
    Require(report,
            static_cast<double>(product.Low()) == 3.0 && static_cast<double>(product.High()) == 6.0,
            "Half2Mul multiplies both halves");
    Require(report,
            static_cast<double>(quotient.Low()) == 1.5 &&
                static_cast<double>(quotient.High()) == 2.0,
            "Half2Div divides both halves");
    Require(report,
            static_cast<double>(root.Low()) == 2.0 && static_cast<double>(root.High()) == 3.0,
            "Half2Sqrt takes the root of both halves");

    // The widening conversions, and NextUp as the successor of a half value.
    Require(report,
            static_cast<double>(kOneAndAHalf) == 1.5 && static_cast<float>(kQuarter) == 0.25f,
            "the half types widen to float and double exactly");
    Require(report,
            static_cast<double>(boys::NextUp(kQuarter)) > static_cast<double>(kQuarter),
            "NextUp returns the successor of a half value");
    Require(report,
            static_cast<double>(boys::F16(boys::NextUp(kQuarter))) ==
                static_cast<double>(boys::NextUp(kQuarter)),
            "the successor of a half value is itself a half value");
    Require(report,
            static_cast<double>(boys::Bf16(1.5f)) == 1.5,
            "the bf16 type round-trips a value its format holds");

    Covered("boys::Half2");
    Covered("boys::Half2Add");
    Covered("boys::Half2Sub");
    Covered("boys::Half2Mul");
    Covered("boys::Half2Div");
    Covered("boys::Half2Sqrt");
    Covered("boys::NextUp");
}
#endif // BoysFp16

/// The evaluation schemes a consumer can ask about and ask for. What a consumer
/// reads here is the whole of the option: which arithmetic is in force, what each
/// scheme promises on each stored fit, and that the entries answer under the scheme
/// that was named - which a reading of the enumeration alone cannot show.
void CheckEvalSchemes(Report& report, const std::vector<Cell>& cells) {
    const std::span<const boys::EvalSchemeInfo> schemes = boys::BoysEvalSchemes();
    const std::span<const boys::EvalFitInfo> fits = boys::BoysEvalSchemeFits();

    Require(report, !schemes.empty(), "BoysEvalSchemes reports at least one scheme");
    Require(report, !fits.empty(), "BoysEvalSchemeFits reports at least one stored fit");

    // The route the bounds are stated in, taken from the table a consumer reads
    // for the arithmetic rather than from a compile-time guess.
    boys::backend::MulAddRoute route = boys::backend::MulAddRoute::kFused;
    bool routeFound = false;

    for (const boys::backend::BackendInfo& info : boys::backend::BoysBackends())
    {
        if (std::strcmp(info.name, "scalar-fp64") == 0)
        {
            route = info.route;
            routeFound = true;
        }
    }

    Require(report,
            routeFound,
            "BoysBackends names the scalar-fp64 arithmetic the scheme bounds are in");

    for (const boys::EvalSchemeInfo& info : schemes)
    {
        Require(report, info.name != nullptr && *info.name != '\0', "a scheme row carries a name");
        Require(report,
                std::strcmp(boys::EvalSchemeName(info.scheme), info.name) == 0,
                "EvalSchemeName agrees with the name the row carries");
        Require(report, info.lanes > 0, "a scheme row serves at least one stored fit");
        Require(report, info.deg > 0 && info.stored > info.deg,
                "a scheme row carries a degree and the stored count that degree needs");
        Require(report, info.delivered > 0.0, "a scheme row promises a positive bound");
        Require(report,
                info.route == route,
                "a scheme row's bound is stated in the arithmetic this build runs");

        bool anyFit = false;

        for (const boys::EvalFitInfo& fit : fits)
        {
            if (fit.scheme != info.scheme)
            {
                continue;
            }

            anyFit = true;
            const double bound = boys::BoysEvalSchemeDelivered(fit.scheme, fit.lane);
            Require(report, bound > 0.0, "every stored fit has a positive bound");
            Require(report, bound <= info.delivered, "the aggregate is the worst fit's bound");
            Require(report,
                    bound == (route == boys::backend::MulAddRoute::kSeparate ? fit.separate
                                                                            : fit.fused),
                    "the bound is the one the route in force carries");
        }

        Require(report, anyFit, "every scheme row has its fits");
    }

    // A pair no scheme carries answers zero rather than a guess.
    Require(report,
            boys::BoysEvalSchemeDelivered(static_cast<boys::EvalScheme>(99),
                                          boys::EvalLane::kRegionA) == 0.0,
            "a scheme this build does not carry delivers no bound");

    const auto schemeBound = [&](boys::EvalScheme scheme) {
        double worst = 0.0;

        for (const boys::EvalFitInfo& fit : fits)
        {
            if (fit.scheme == scheme)
            {
                worst = std::max(worst, boys::BoysEvalSchemeDelivered(fit.scheme, fit.lane));
            }
        }

        return worst;
    };

    const double worstSchemeBound = schemeBound(boys::EvalScheme::kHorner);
    Require(report, worstSchemeBound > 0.0, "the Horner scheme publishes a bound");

    // The two axes compose into one selection: a policy names the fit route and the scheme
    // together, and every templated entry takes that policy. The name a call naming no policy
    // resolves to, per class, is its own class's row - the five above where this build's seam
    // carries no row (boys/boys.hpp, DefaultPolicy) - not the point the five compose to.
    using SingleDefault = boys::DefaultPolicy<boys::Precision::kFp64, boys::Shape::kSingle>;
    using AllOrdersDefault =
        boys::DefaultPolicy<boys::Precision::kFp64, boys::Shape::kAllOrders>;

    using SplitClenshawPolicy = boys::SeamPolicy<boys::FitRoute::kChebyshev,
                                                 boys::EvalScheme::kSplitClenshaw>;
    using HornerPolicy = boys::SeamPolicy<boys::FitRoute::kChebyshev, boys::EvalScheme::kHorner>;

    // The scheme each class does not run, named the same way the float lane's section
    // names it: which of the two words is the other one is the row's, and the reading
    // below is the same reading at either setting of the axis.
    constexpr boys::EvalScheme kOtherScheme =
        SingleDefault::kScheme == boys::EvalScheme::kHorner ? boys::EvalScheme::kSplitClenshaw
                                                            : boys::EvalScheme::kHorner;
    constexpr boys::EvalScheme kOtherBatchScheme =
        AllOrdersDefault::kScheme == boys::EvalScheme::kHorner
            ? boys::EvalScheme::kSplitClenshaw
            : boys::EvalScheme::kHorner;

    // Each other-scheme policy is its own class's row with the scheme replaced, so what
    // the readings below separate is the scheme and nothing else about the class.
    using OtherSchemePolicy =
        boys::SeamPolicy<SingleDefault::kRoute,
                         kOtherScheme,
                         SingleDefault::kBudget,
                         SingleDefault::kPack,
                         SingleDefault::kGranularity,
                         SingleDefault::kDivision,
                         SingleDefault::kRegionBExp>;
    using BatchOtherSchemePolicy =
        boys::SeamPolicy<AllOrdersDefault::kRoute,
                         kOtherBatchScheme,
                         AllOrdersDefault::kBudget,
                         AllOrdersDefault::kPack,
                         AllOrdersDefault::kGranularity,
                         AllOrdersDefault::kDivision,
                         AllOrdersDefault::kRegionBExp>;

    // The policy's fields read back what it was named with, so a consumer can ask a
    // policy which pair it carries rather than reading its type; and each other-scheme
    // policy is pinned to its own class's row on every axis but the scheme, so the
    // readings below are readings about the scheme.
    static_assert(HornerPolicy{}.kScheme == boys::EvalScheme::kHorner &&
                      SplitClenshawPolicy{}.kScheme == boys::EvalScheme::kSplitClenshaw,
                  "a policy carries the scheme it was named with");
    static_assert(OtherSchemePolicy{}.kRoute == SingleDefault{}.kRoute &&
                      OtherSchemePolicy{}.kDivision == SingleDefault{}.kDivision &&
                      OtherSchemePolicy{}.kScheme != SingleDefault{}.kScheme,
                  "the policy this check calls the other-scheme one differs from the "
                  "single-order class's row in its scheme alone");
    static_assert(BatchOtherSchemePolicy{}.kRoute == AllOrdersDefault{}.kRoute &&
                      BatchOtherSchemePolicy{}.kScheme != AllOrdersDefault{}.kScheme,
                  "the other-scheme policy on the batch class differs from that class's row in "
                  "its scheme alone");

    // The two schemes sum one polynomial, so the entries that name them differ by no
    // more than their own bounds and either entry is inside the other's error plus
    // twice that. A scheme that reached the wrong fit would be wrong by orders of
    // magnitude rather than by a bound, which is what this separates.
    std::size_t schemePartsFromOther = 0;
    std::size_t batchSchemePartsFromOther = 0;
    std::size_t otherSchemeOutside = 0;
    double otherSchemeWorstMargin = 0.0;
    int otherSchemeWorstN = -1;
    double otherSchemeWorstX = 0.0;

    for (const Cell& cell : cells)
    {
        const double byDefault = boys::BoysSingle<>(cell.n, cell.x);
        const double byDefaultNamed = boys::BoysSingle<SingleDefault>(cell.n, cell.x);
        Require(report,
                byDefault == byDefaultNamed,
                "a call naming no policy is the pair its class's row names, bit for bit");

        std::array<double, 33> un = {};
        std::array<double, 33> named = {};
        boys::BoysAllOrders<>(cell.n, cell.x, un.data());
        boys::BoysAllOrders<AllOrdersDefault>(cell.n, cell.x, named.data());
        Require(report,
                std::memcmp(un.data(), named.data(), sizeof(un)) == 0,
                "a batch call naming no policy is the pair its class's row names, bit "
                "for bit");

        // The unnamed call reads the scheme its own class's row carries, and the reading that
        // says so is the other scheme's: the two sum one fit, so they agree inside their bounds
        // and part somewhere, and that part makes the unnamed call's scheme a reading rather
        // than the only one. Which word the other is belongs to the row and is named here.
        const double byOtherScheme = boys::BoysSingle<OtherSchemePolicy>(cell.n, cell.x);
        schemePartsFromOther += (byDefault != byOtherScheme) ? 1 : 0;
        Require(report, std::isfinite(byOtherScheme), "the other scheme answers a finite value");

        // The same reading on the batch entry, at that entry's own class's row: the
        // two entries name two classes, so the batch arm is its own class's row with
        // its scheme replaced rather than the single entry's policy.
        std::array<double, 33> otherSchemeOut = {};
        boys::BoysAllOrders<BatchOtherSchemePolicy>(cell.n, cell.x, otherSchemeOut.data());
        const double batchOtherScheme = otherSchemeOut[static_cast<std::size_t>(cell.n)];
        Require(report,
                std::isfinite(batchOtherScheme),
                "the batch entry's other scheme answers a finite value");
        batchSchemePartsFromOther +=
            (batchOtherScheme != un[static_cast<std::size_t>(cell.n)]) ? 1 : 0;

        // The tolerance is the two schemes' delivered figures, the shipped rows' own measurement:
        // judged where those rows are in force, and recorded where a replacement answers instead.
        const double otherSchemeMargin = std::abs(byOtherScheme - cell.value) -
                                         (std::abs(byDefault - cell.value) + 2.0 * worstSchemeBound);

        if (otherSchemeMargin > 0.0)
        {
            ++otherSchemeOutside;

            if (otherSchemeMargin > otherSchemeWorstMargin)
            {
                otherSchemeWorstMargin = otherSchemeMargin;
                otherSchemeWorstN = cell.n;
                otherSchemeWorstX = cell.x;
            }
        }

        if constexpr (kDefaultRowsAreCommitted)
        {
            Require(report,
                    otherSchemeMargin <= 0.0,
                    "the other scheme's entry is inside the default entry's error plus the "
                    "two schemes' own bounds");
        }
    }

    if constexpr (!kDefaultRowsAreCommitted)
    {
        std::printf("  recorded, not judged: %zu cell(s) put the other scheme's entry outside the "
                    "default entry's error plus the two schemes' own bounds, worst %.3g beyond at "
                    "n = %d, x = %.17g; the bounds are the shipped rows' figures, and this build's "
                    "default rows are a replacement's\n",
                    otherSchemeOutside, otherSchemeWorstMargin, otherSchemeWorstN,
                    otherSchemeWorstX);
    }

    // The scheme axis is a reading only where the class's route stores both schemes: the lane
    // stores both forms of its Chebyshev family and one of the rational family, so a row at the
    // rational route has no second scheme to read and naming one changes nothing, for the batch
    // class as for the single one. Measured 2026-10-12 on an emitted seam.
    Require(report,
            schemePartsFromOther > 0 ||
                SingleDefault::kRoute != boys::FitRoute::kChebyshev,
            "naming the scheme the single-order class does not carry changes values the unnamed "
            "call answers with somewhere on the reference grid, so the unnamed call reads the "
            "class row's scheme and not the other one's tables");
    Require(report,
            batchSchemePartsFromOther > 0 ||
                AllOrdersDefault::kRoute != boys::FitRoute::kChebyshev,
            "naming the scheme the batch class does not carry changes values the unnamed batch "
            "call answers with somewhere on the reference grid");

    Covered("boys::EvalScheme");
    Covered("boys::kDefaultEvalScheme");
    Covered("boys::EvalSchemeName");
    Covered("boys::EvalSchemeInfo");
    Covered("boys::EvalFitInfo");
    Covered("boys::EvalLane");
    Covered("boys::BoysEvalSchemes");
    Covered("boys::BoysEvalSchemeFits");
    Covered("boys::BoysEvalSchemeDelivered");
    Covered("boys::SeamPolicy");
    Covered("boys::FitRoute");
    Covered("boys::kDefaultFitRoute");
}

// The interval-granularity axis, reached the way a consumer reaches it: naming the partition on
// the policy and calling the entries. The member is a second partition of the fitted domain -
// region A's pieces, region B's seed - so naming it moves values at both regions the two tables
// are cut in, nothing above both published ends, and between them that partition's tables answer.
void CheckGranularityLane(Report& report, const std::vector<Cell>& cells) {
    // The axis' default member, named: the policy the entry compiles when no policy is named -
    // the row its own class carries - so the reading is that the member a call reaches by naming
    // nothing is the member that row names. `BoysSingle<>` is the entry read, so the class is
    // the double lane's single-order one.
    using DefaultPolicy = boys::DefaultPolicy<boys::Precision::kFp64, boys::Shape::kSingle>;

    // The other member, named: every axis that row carries, with the partition set to the word
    // the row does not name - which of the two that is belongs to the row - so the readings
    // below separate the two partitions rather than which one a build calls the default.
    constexpr boys::FitGranularity kOtherGranularity =
        DefaultPolicy::kGranularity == boys::FitGranularity::kCoarsest
            ? boys::FitGranularity::kNarrow
            : boys::FitGranularity::kCoarsest;
    using OtherPolicy = boys::SeamPolicy<DefaultPolicy::kRoute,
                                         DefaultPolicy::kScheme,
                                         DefaultPolicy::kBudget,
                                         DefaultPolicy::kPack,
                                         kOtherGranularity,
                                         DefaultPolicy::kDivision,
                                         DefaultPolicy::kRegionBExp>;

    static_assert(OtherPolicy{}.kGranularity == kOtherGranularity &&
                      kOtherGranularity != DefaultPolicy{}.kGranularity,
                  "a policy carries the partition it was named with: the one this check calls "
                  "the other carries a member the class row does not name");
    static_assert(OtherPolicy{}.kRoute == DefaultPolicy{}.kRoute &&
                      OtherPolicy{}.kScheme == DefaultPolicy{}.kScheme &&
                      OtherPolicy{}.kBudget == DefaultPolicy{}.kBudget &&
                      OtherPolicy{}.kPack == DefaultPolicy{}.kPack &&
                      OtherPolicy{}.kDivision == DefaultPolicy{}.kDivision &&
                      OtherPolicy{}.kGranularity != DefaultPolicy{}.kGranularity,
                  "the policy this check calls the other-partition one differs from the class "
                  "row in its partition alone, so what the readings below separate is the "
                  "partition");
    static_assert(!std::is_same_v<DefaultPolicy::Fit, OtherPolicy::Fit>,
                  "the two partitions are different fits: neither is the other under a second "
                  "name");

    Require(report,
            std::strcmp(boys::GranularityName(boys::FitGranularity::kCoarsest),
                        boys::GranularityName(boys::FitGranularity::kNarrow)) != 0,
            "the two partitions are reported under different names rather than one blank");

    Rule& rule = NewRule("granularity: both partitions through the entries");

    // The two ends, read off the public surface rather than transcribed: a BoysFitGranularities
    // row states the interval its tables serve, `hi` one past the highest argument they reach.
    // The two partitions do not serve the same interval: the per-order ones end where region C
    // begins, the grid covers the fitted domain whole and reaches past it to its own join.
    const boys::FitGranularityInfo* otherRow = nullptr;
    const boys::FitGranularityInfo* defaultRow = nullptr;

    for (const boys::FitGranularityInfo& row : boys::BoysFitGranularities())
    {
        if (row.granularity == kOtherGranularity)
        {
            otherRow = &row;
        }

        if (row.granularity == DefaultPolicy::kGranularity)
        {
            defaultRow = &row;
        }
    }

    Require(report,
            otherRow != nullptr && defaultRow != nullptr,
            "BoysFitGranularities carries a row for each partition this check names, so the "
            "interval each of them serves is read off the public surface and not transcribed");

    const double defaultEnd = defaultRow != nullptr ? defaultRow->hi : 0.0;
    const double otherEnd = otherRow != nullptr ? otherRow->hi : 0.0;
    const double lowerEnd = std::min(defaultEnd, otherEnd);
    const double upperEnd = std::max(defaultEnd, otherEnd);
    const bool endsApart = lowerEnd < upperEnd;

    std::size_t inA = 0;
    std::size_t changedInA = 0;
    std::size_t inB = 0;
    std::size_t changedInB = 0;
    std::size_t inBand = 0;
    std::size_t changedInBand = 0;
    std::size_t aboveBoth = 0;
    std::size_t changedAboveBoth = 0;
    std::size_t defaultDiffering = 0;

    for (const Cell& cell : cells)
    {
        const double byDefault = boys::BoysSingle<>(cell.n, cell.x);
        // The default member, named, and the other member, named: the call that names
        // neither is the default one of them, and it is named through the same class-row
        // alias the rest of this check reads - the same reason the entries in
        // CheckEvalSchemes above are held to their class's name.
        const double byDefaultNamed = boys::BoysSingle<DefaultPolicy>(cell.n, cell.x);
        const double other = boys::BoysSingle<OtherPolicy>(cell.n, cell.x);

        if (cell.x < boys::kRegionAEnd)
        {
            ++inA;

            if (other != byDefault)
            {
                ++changedInA;
            }
        } else if (cell.x < lowerEnd)
        {
            ++inB;

            if (other != byDefault)
            {
                ++changedInB;
            }
        } else if (cell.x < upperEnd)
        {
            ++inBand;

            if (other != byDefault)
            {
                ++changedInBand;
            }
        } else
        {
            ++aboveBoth;

            if (other != byDefault)
            {
                ++changedAboveBoth;
            }
        }

        if (byDefaultNamed != byDefault)
        {
            ++defaultDiffering;
        }

        Judge(rule, other, cell.value, SingleBound(cell.x), cell.n, cell.x);
        Judge(rule, byDefaultNamed, cell.value, SingleBound(cell.x), cell.n, cell.x);
    }

    // Each rule says which cells it measured rather than passing on an empty sweep:
    // a grid that carries no argument of a region would leave the reading vacuous.
    Require(report,
            inA > 0 && changedInA > 0,
            "naming the partition the class row does not carry changes region A's values "
            "against the default call: the member cuts region A's pieces as well as region B's "
            "seed, and the change is visible through the entry");
    Require(report,
            inB > 0 && changedInB > 0,
            "naming the partition the class row does not carry changes region B's values "
            "against the default call: the member is a partition and not the class row's seed "
            "under another name");
    // Where the two ends differ, the band between them is where the grid must answer for itself:
    // two readings of one function that are each correctly rounded agree to the last bit at about
    // a tenth of arguments - measured here, 5982 of 66000, scattered - so the require is the
    // falsifier: were the grid to stop answering there, not one cell would differ.
    Require(report,
            !endsApart || (inBand > 0 && changedInBand > 0),
            "naming the partition whose own tables reach between the two published ends changes "
            "some argument there: where the two ends differ there is at least one such argument "
            "and the entry answers it from the tables its own row covers, so the axis is a "
            "selection between two stored tables and still reaches the interval of each");
    Require(report,
            aboveBoth > 0 && changedAboveBoth == 0,
            "naming the partition the class row does not carry changes nothing at or above both "
            "partitions' published ends: above them the entry reads the asymptotic path, which "
            "no partition of the stored fits is part of");
    Require(report,
            defaultDiffering == 0,
            "naming the partition the class row carries is the default call bit for bit, so the "
            "row's member is the default and not a third reading beside the two");

    std::printf("  %-56s %7zu cells  %zu of %zu in region A changed, %zu of %zu in region B, "
                "%zu of %zu between the published ends [%.17g, %.17g), %zu of %zu above both\n",
                rule.name.c_str(),
                rule.cells,
                changedInA,
                inA,
                changedInB,
                inB,
                changedInBand,
                inBand,
                lowerEnd,
                upperEnd,
                changedAboveBoth,
                aboveBoth);

    Covered("boys::FitGranularity");
    Covered("boys::kDefaultFitGranularity");
    Covered("boys::GranularityName");
    Covered("boys::FitGranularityInfo");
    Covered("boys::BoysFitGranularities");
}

// --- the accuracy a combination carries, and the tolerance a caller names ----

/// The three entries a consumer picks an option with: the bound a combination
/// carries, the figure it was measured to deliver, and the entry that answers
/// whether either is at the tolerance the caller names.
///
/// The first two are different numbers and the library says which is which in the
/// `reading` field of each answer, so this check reads them apart rather than
/// comparing them. The third is the question a caller with a target has - "is this
/// at what I need" - and this check reads it the way such a caller does, at a
/// request the run itself derives.
///
/// The whole cross is walked rather than a chosen pair, so the counts below are of
/// every combination this build's tables name: the query's figures are required to
/// be the accessors' figures, and its verdict the comparison of the request with them.
void CheckOptionAccuracy(Report& report) {
    const auto laneName = [](boys::Precision precision) {
        for (const boys::LaneContractInfo& row : boys::BoysLaneContracts())
        {
            if (row.precision == precision)
            {
                return std::string(row.name);
            }
        }

        return std::string("no lane of this library");
    };

    const auto routeName = [](boys::FitRoute route) {
        for (const boys::FitRouteInfo& row : boys::BoysFitRoutes())
        {
            if (row.route == route)
            {
                return std::string(row.name);
            }
        }

        return std::string("no fit route of this library");
    };

    const auto axesName = [&laneName, &routeName](boys::Precision precision,
                                                  boys::FitRoute route,
                                                  boys::EvalScheme scheme,
                                                  boys::PackAxis axis,
                                                  boys::FitGranularity granularity) {
        char text[256];
        std::snprintf(text,
                      sizeof(text),
                      "%s, %s, %s, %s, %s",
                      laneName(precision).c_str(),
                      routeName(route).c_str(),
                      boys::EvalSchemeName(scheme),
                      boys::PackAxisName(axis),
                      boys::GranularityName(granularity));
        return std::string(text);
    };

    // A combination this build serves, taken as the first the cross names so
    // that a lane's own default policy is the one the reader is shown.
    bool haveServed = false;
    boys::Precision servedPrecision = boys::Precision::kFp64;
    boys::FitRoute servedRoute = boys::FitRoute::kChebyshev;
    boys::EvalScheme servedScheme = boys::EvalScheme::kSplitClenshaw;
    boys::PackAxis servedAxis = boys::PackAxis::kArguments;
    boys::FitGranularity servedGranularity = boys::FitGranularity::kCoarsest;

    // A combination this build refuses, and the reason it gives: the first the cross
    // refuses, so the example moves with the tables rather than being hard-coded.
    bool haveRefused = false;
    boys::Precision refusedPrecision = boys::Precision::kFp64;
    boys::FitRoute refusedRoute = boys::FitRoute::kChebyshev;
    boys::EvalScheme refusedScheme = boys::EvalScheme::kSplitClenshaw;
    boys::PackAxis refusedAxis = boys::PackAxis::kArguments;
    boys::FitGranularity refusedGranularity = boys::FitGranularity::kCoarsest;

    std::size_t carried = 0;
    std::size_t refused = 0;
    std::size_t answeredOutside = 0;
    std::size_t answeredOnTheMeasurement = 0;
    std::size_t deliveredAbsent = 0;
    std::size_t disagreements = 0;

    for (const boys::LaneContractInfo& lane : boys::BoysLaneContracts())
    {
        for (const boys::FitRouteInfo& route : boys::BoysFitRoutes())
        {
            for (const boys::EvalSchemeInfo& scheme : boys::BoysEvalSchemes())
            {
                for (const boys::FitGranularityInfo& partition : boys::BoysFitGranularities())
                {
                    for (const boys::PackAxisInfo& axis : boys::BoysPackAxes())
                    {
                        const boys::AccuracyFigure guaranteed = boys::BoysAccuracyGuaranteed(
                            lane.precision, 0, 0.0, route.route, scheme.scheme, axis.axis,
                            partition.granularity);
                        const boys::AccuracyFigure delivered = boys::BoysAccuracyDelivered(
                            lane.precision, route.route, scheme.scheme, axis.axis,
                            partition.granularity);
                        const boys::CombinationCoverage asked = boys::QueryCombination(
                            lane.precision, 0, 0.0, route.route, scheme.scheme, axis.axis,
                            partition.granularity, guaranteed.value);

                        if (!guaranteed.available)
                        {
                            ++refused;

                            if (!haveRefused)
                            {
                                haveRefused = true;
                                refusedPrecision = lane.precision;
                                refusedRoute = route.route;
                                refusedScheme = scheme.scheme;
                                refusedAxis = axis.axis;
                                refusedGranularity = partition.granularity;
                            }

                            disagreements +=
                                asked.verdict != boys::ToleranceVerdict::kNotCarried ||
                                        asked.bound != 0.0 || asked.delivered != 0.0 ||
                                        asked.deliveredKnown || asked.reason[0] == '\0' ||
                                        guaranteed.value != 0.0 || delivered.value != 0.0
                                    ? 1
                                    : 0;

                            continue;
                        }

                        ++carried;

                        if (!haveServed)
                        {
                            haveServed = true;
                            servedPrecision = lane.precision;
                            servedRoute = route.route;
                            servedScheme = scheme.scheme;
                            servedAxis = axis.axis;
                            servedGranularity = partition.granularity;
                        }

                        // The query is the comparison of the request with the two
                        // figures, and the figures are the accessors': both are
                        // required on every row, not only the row this check prints.
                        if (asked.bound != guaranteed.value ||
                            asked.deliveredKnown != delivered.available ||
                            (delivered.available && asked.delivered != delivered.value) ||
                            asked.requested != guaranteed.value ||
                            asked.verdict != boys::ToleranceVerdict::kGuaranteedInside ||
                            guaranteed.reading != boys::AccuracyReading::kGuaranteed ||
                            delivered.reading != boys::AccuracyReading::kDelivered)
                        {
                            ++disagreements;

                            continue;
                        }

                        const boys::CombinationCoverage half = boys::QueryCombination(
                            lane.precision, 0, 0.0, route.route, scheme.scheme, axis.axis,
                            partition.granularity, guaranteed.value * 0.5);

                        if (half.verdict == boys::ToleranceVerdict::kGuaranteedInside)
                        {
                            ++disagreements;
                        } else if (half.verdict == boys::ToleranceVerdict::kDeliveredInside)
                        {
                            ++answeredOnTheMeasurement;
                        } else
                        {
                            ++answeredOutside;
                        }

                        deliveredAbsent += delivered.available ? 0 : 1;
                    }
                }
            }
        }
    }

    // The cross refuses combinations: the uniform partition is served at one route and one
    // packing axis, its other cells refused where named, and the first refusal the walk reaches
    // is printed below. The fallback is for a revision serving the whole space and names a value
    // outside the enumerations, which names no combination at all.
    if (!haveRefused)
    {
        refusedPrecision = boys::Precision::kFp32;
        refusedRoute = static_cast<boys::FitRoute>(97);
        haveRefused = true;
    }

    Require(report, haveServed, "some combination of this build is served");
    Require(report, haveRefused, "nothing reached the refusal path");
    Require(report, disagreements == 0,
            "the tolerance query answers the two accessors' figures and their comparison on every "
            "combination of the cross");

    // A caller with a target, read at requests on one combination: the numbers each answer was
    // made on are printed beside it, so the "yes" and the "no" are the caller's request
    // against the library's figures. The requests run from above the bound to below both, so
    // every verdict but a refusal is reached, and the measured figure only where it is tighter.
    const boys::AccuracyFigure servedBound = boys::BoysAccuracyGuaranteed(
        servedPrecision, 0, 0.0, servedRoute, servedScheme, servedAxis, servedGranularity);
    const boys::AccuracyFigure servedDelivered = boys::BoysAccuracyDelivered(
        servedPrecision, servedRoute, servedScheme, servedAxis, servedGranularity);
    // Read the delivered figure once. The request below both figures is built
    // from this read, so every later use must be the same figure; reading the
    // struct again here let the build see one answer in the request and another
    // in the print on arm64.
    const bool servedDeliveredKnown = servedDelivered.available;
    const double servedDeliveredValue = servedDelivered.value;
    const char* const servedDeliveredReason = servedDelivered.reason;
    const double smaller = std::min(servedBound.value,
                                    servedDeliveredKnown ? servedDeliveredValue
                                                         : servedBound.value);

    std::printf("\n  a combination's accuracy, read from <boys/boys.hpp> alone: %s\n",
                axesName(servedPrecision, servedRoute, servedScheme, servedAxis, servedGranularity)
                    .c_str());
    std::printf("    the bound the lane documents, to rely on: %.6g, from %s (%s)\n",
                servedBound.value,
                servedBound.source,
                servedBound.reading == boys::AccuracyReading::kGuaranteed ? "the guarantee"
                                                                         : "not the guarantee");

    if (servedDeliveredKnown)
    {
        std::printf("    the figure it was measured to deliver, to rank options by: %.6g, from %s "
                    "(%s)\n",
                    servedDeliveredValue,
                    servedDelivered.source,
                    servedDelivered.reading == boys::AccuracyReading::kDelivered
                        ? "a measurement"
                        : "not a measurement");
    } else
    {
        std::printf("    the figure it was measured to deliver: this build holds none (%s)\n",
                    servedDeliveredReason);
    }

    std::vector<double> requests{servedBound.value * 2.0, servedBound.value, smaller * 0.5};
    std::vector<const char*> requestNames{
        "twice the bound", "the bound itself", "half of the smaller of the two figures"};

    if (servedDeliveredKnown && servedDeliveredValue < servedBound.value)
    {
        requests.insert(requests.begin() + 2, servedDeliveredValue);
        requestNames.insert(requestNames.begin() + 2, "the figure it was measured to deliver");
    }

    for (std::size_t i = 0; i < requests.size(); ++i)
    {
        const boys::CombinationCoverage asked = boys::QueryCombination(
            servedPrecision, 0, 0.0, servedRoute, servedScheme, servedAxis, servedGranularity,
            requests[i]);
        const char* const verdict = asked.verdict == boys::ToleranceVerdict::kGuaranteedInside
                                        ? "yes, at the bound"
                                    : asked.verdict == boys::ToleranceVerdict::kDeliveredInside
                                        ? "yes, at the measurement - not at the bound"
                                    : asked.verdict == boys::ToleranceVerdict::kOutside
                                        ? "no"
                                        : "no verdict (refused)";

        std::printf("    asked for %.6g (%s): %s [bound %.6g", asked.requested, requestNames[i],
                    verdict, asked.bound);

        if (asked.deliveredKnown)
        {
            std::printf(", measured to deliver %.6g]\n", asked.delivered);
        } else
        {
            std::printf(", no figure measured]\n");
        }
    }

    const boys::CombinationCoverage above =
        boys::QueryCombination(servedPrecision, 0, 0.0, servedRoute, servedScheme, servedAxis,
                               servedGranularity, servedBound.value * 2.0);
    const boys::CombinationCoverage below = boys::QueryCombination(
        servedPrecision, 0, 0.0, servedRoute, servedScheme, servedAxis, servedGranularity,
        smaller * 0.5);

    Require(report, above.verdict == boys::ToleranceVerdict::kGuaranteedInside && above.bound != 0.0,
            "a request the bound is inside answers yes");
    Require(report, below.verdict == boys::ToleranceVerdict::kOutside && below.bound != 0.0 &&
                        below.deliveredKnown == servedDeliveredKnown,
            "a request below both figures answers no, with the figures still carried");

    // A combination the library refuses: no figure, no verdict, and the reason
    // is the library's own sentence rather than a second vocabulary.
    const boys::CombinationCoverage refusedAsk =
        boys::QueryCombination(refusedPrecision, 0, 0.0, refusedRoute, refusedScheme, refusedAxis,
                               refusedGranularity, 1e-12);

    std::printf("  a combination this build refuses, asked the same question: %s\n",
                axesName(refusedPrecision, refusedRoute, refusedScheme, refusedAxis,
                         refusedGranularity)
                    .c_str());
    std::printf("    verdict %s, bound %g, delivered %s, and the library's own reason: %s\n",
                refusedAsk.verdict == boys::ToleranceVerdict::kNotCarried ? "no verdict"
                                                                          : "a verdict",
                refusedAsk.bound,
                refusedAsk.deliveredKnown ? "held" : "not held",
                refusedAsk.reason);

    // And a precision no lane of this library answers for, which is the other
    // kind of refusal: not work this library has not done, but a combination
    // that is not a member of the space at all. The sentence says which.
    const boys::CombinationCoverage noLane =
        boys::QueryCombination(static_cast<boys::Precision>(99), 0, 0.0, servedRoute, servedScheme,
                               servedAxis, servedGranularity, 1e-12);
    const boys::AccuracyFigure noLaneFigure = boys::BoysAccuracyGuaranteed(
        static_cast<boys::Precision>(99), 0, 0.0, servedRoute, servedScheme, servedAxis,
        servedGranularity);

    std::printf("    a precision with no lane: the accessor returns no figure (%s), and the "
                "query agrees: %s\n",
                noLaneFigure.reason,
                noLane.verdict == boys::ToleranceVerdict::kNotCarried ? "no verdict" : "a verdict");

    Require(report, noLaneFigure.value == 0.0 && !noLaneFigure.available && noLane.bound == 0.0 &&
                        noLane.verdict == boys::ToleranceVerdict::kNotCarried,
            "a combination this build does not carry returns no figure and no verdict");

    std::printf("  the accuracy accessors over the whole cross: %zu combination(s) carried, %zu "
                "refused;\n    every carried one asked at the figure its lane publishes "
                "answered inside it, and asked\n    at half of that figure %zu more answered "
                "outside while %zu were inside on the figure\n    they were measured to deliver; "
                "%zu carried rows hold no measured figure to rank by;\n    %zu disagreement(s) "
                "against the two accessors\n",
                carried,
                refused,
                answeredOutside,
                answeredOnTheMeasurement,
                deliveredAbsent,
                disagreements);

    Covered("boys::AccuracyFigure");
    Covered("boys::AccuracyReading");
    Covered("boys::BoysAccuracyGuaranteed");
    Covered("boys::BoysAccuracyDelivered");
    Covered("boys::BoysLaneContracts");
    Covered("boys::LaneContractInfo");
    Covered("boys::CombinationCoverage");
    Covered("boys::ToleranceVerdict");
    Covered("boys::QueryCombination");
}

} // namespace

int main(int argc, char** argv) {
    const char* gridPath = argc > 1 ? argv[1] : BoysConsumerReference;
    const std::vector<Cell> cells = LoadGrid(gridPath);

    if (cells.empty())
    {
        std::printf("consumer check: cannot read the reference grid at %s\n", gridPath);
        return 1;
    }

    Report report;
    CheckConstants(report);
    CheckEvalSchemes(report, cells);
    CheckGranularityLane(report, cells);
    CheckDoubleLanes(report, cells);
    CheckFitRoutes(report, cells);
    CheckFitRoutesF32(report, cells);
    CheckFloatPolicies(report, cells);
    CheckManyArgumentLanes(report, cells);
    CheckPerElementOrderLanes(report, cells);
    CheckFloatLane(cells);
#if BoysFp16
    CheckHalfIo(cells);
    CheckNativeHalf(report, cells);
#else
    // Stated, not skipped: these are lanes this build does not carry, and a
    // reader of this report is told so beside the lanes that were checked.
    std::printf("  %-56s not carried by this build (BoysFp16 = 0)\n",
                "fp16/bf16 I/O and native half lanes (not checked)");
#endif
    CheckProductModes(report, cells);
#if BoysFp16
    CheckHalf2Surface(report);
#else
    // Stated, not skipped: the packed half type comes to this file through the
    // umbrella header, so a closed-seam build carries none of it.
    std::printf("  %-56s not carried by this build (BoysFp16 = 0)\n",
                "packed half type surface (not checked)");
#endif
    CheckOptionAccuracy(report);

    std::printf("consumer check through <boys/boys.hpp>: %zu grid cells\n", cells.size());
    PrintRules();
    std::printf("  %zu assertions, %zu failed; %zu documented entries covered\n",
                report.assertions,
                report.failed,
                gCovered.size());
    // The two entries that share a recurrence, compared bit for bit and counted
    // rather than only asserted, so a host that parts company with the exact
    // form on a build this run did not assert it for is named here by a figure.
    std::printf("  fixed-order against single-lane, bit for bit: %zu compared, %zu agreed\n",
                report.exactCompared,
                report.exactHeld);

    if constexpr (!kOneArithmeticAcrossTheLanes)
    {
        std::printf("  the fixed-order entry's identity with the single lane was not judged on "
                    "this build: its seam answers the two classes with two arithmetics (%s), so "
                    "the count above is of the comparisons that were made, not of a check\n",
                    LaneCellDifferences().c_str());
    }

    return report.failed == 0 ? 0 : 1;
}
