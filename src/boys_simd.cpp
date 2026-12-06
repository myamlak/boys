#include "boys_tier_lean.hpp"
#include "boys/boys_coefficients.hpp"
#include "boys/boys_effective_degrees.hpp"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

// The AVX2 tier is x86_64-only by construction: AVX2/FMA intrinsics, compiled /arch:AVX2 (MSVC) or
// -mavx2 -mfma -mf16c. BOYS_SIMD_X86 answers whether this TU is an x86_64 target - stated by the
// CMake probe or detected from the predefines below, and an #error where it is unstated and not
// x86_64. BOYS_ISA_AVX2_FMA answers the tier's own question; the lanes below need both answers.
#ifdef BOYS_SIMD_X86

// The build answered; nothing to detect.

#elif defined(__x86_64__) || defined(_M_X64)

// Unstated, but the compiler says x86_64 — the same two macros the
// CMakeLists probe tests for, so the detected answer and the probed one agree.

#define BOYS_SIMD_X86 1

#else

#error "BOYS_SIMD_X86 is unset and this is not x86_64: define it (1 on x86_64, 0 elsewhere)"

#endif

// The packed arithmetic backends this TU's kernels are written against.
#include "boys_backend_registry.hpp"
#include "boys_backend_simd.hpp"

#if BOYS_SIMD_X86 && BOYS_ISA_AVX2_FMA

#include <immintrin.h>

#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif

// What stays out of line is measurement-only: the region B/C entries, the fp16/bf16 lanes and the
// packed half of the backend table. A consumer's unit reaches the arguments lane, the far ladder
// and the across-orders packed lane on the installed path instead (boys/boys_arguments_lanes.hpp,
// boys/boys_orders_lanes.hpp), the caller's flags; the option probe measures it against this.

namespace boys {

inline namespace BOYS_DETAIL_ISA_NAMESPACE {

namespace kernel {

namespace {

using detail::kX0;
using detail::kX1;

// e^{-x} on [0, 30]: a degree-4 Taylor table, one row per abscissa x_i = i * kStep, padded to 8
// doubles for the gathers' legal scale 8; worst absolute error 1.83e-17. A row holds the quartic
// Taylor polynomial at x_i in the monomial basis of the ABSOLUTE argument - a_k = e^{-x_i} *
// (-1)^k * S_{4-k} / k! - and stores (-1)^k a_k, the sign taken back out by Eval4's FMA chain.
class ExpTable {
public:
    static constexpr double kStep = 0.01;
    static constexpr int kNumPoints = 3000;
    static constexpr int kDegree = 4;

    ExpTable() noexcept {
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

            // Row entry k = e^{-x_i} * S_{4-k} / k!.
            double factorial = 1.0;

            for (int k = 0; k <= kDegree; ++k)
            {
                _coefficients[i][k] = decay * partialSum[kDegree - k] / factorial;
                factorial *= k + 1;
            }
        }
    }

    __m256d Eval4(__m256d x) const noexcept {
        __m128i index = _mm256_cvtpd_epi32(_mm256_mul_pd(x, _mm256_set1_pd(1.0 / kStep)));
        index = _mm_min_epi32(index, _mm_set1_epi32(kNumPoints));
        // Rows are 8 doubles apart: a grid index scaled by 8 is a row address.
        index = _mm_slli_epi32(index, 3);
        __m256d c0 = _mm256_i32gather_pd(&_coefficients[0][0], index, 8);
        __m256d c1 = _mm256_i32gather_pd(&_coefficients[0][1], index, 8);
        __m256d c2 = _mm256_i32gather_pd(&_coefficients[0][2], index, 8);
        __m256d c3 = _mm256_i32gather_pd(&_coefficients[0][3], index, 8);
        __m256d c4 = _mm256_i32gather_pd(&_coefficients[0][4], index, 8);
        // The stored coefficients carry the alternating sign: evaluate
        // c4*x^4 - c3*x^3 + c2*x^2 - c1*x + c0.
        __m256d result = _mm256_fmsub_pd(c4, x, c3);
        result = _mm256_fmadd_pd(result, x, c2);
        result = _mm256_fmsub_pd(result, x, c1);
        result = _mm256_fmadd_pd(result, x, c0);
        return result;
    }

private:
    double _coefficients[kNumPoints + 1][8]{};
};

// The region-B seed, at a compile-time degree where kDeg >= 0 and at the
// caller's where it is not. The constant bound is what lets MSVC unroll the
// odd/even recurrences and inline the kernel into the RegionB loop.
template <backend::ArithmeticBackend B, int kDeg>
typename B::Packed RegionBClenshaw(const typename B::Value* c,
                                   int deg,
                                   typename B::Packed xv) noexcept {
    using V = typename B::Value;
    const V lo = static_cast<V>(kX0);
    // The double lane's shipped seed is fitted over [kX0, kFlatHi); the float's over [kX0, kX1).
    const V span = static_cast<V>(std::is_same_v<V, float> ? (kX1 - kX0) : (kFlatHi - kX0));
    const typename B::Packed t = B::MulAdd(B::Sub(xv, B::Broadcast(lo)),
                                           B::Broadcast(V{2} / span), B::Broadcast(-V{1}));
    const int d = (kDeg >= 0) ? kDeg : deg;
    return ClenshawSplit<B>(c, d, t);
}

// The fit's full degree, known at compile time.
inline __m256d ClenshawB4(__m256d xv) noexcept {
    return RegionBClenshaw<backend::Avx2Fp64<>, detail::kBDeg>(kDataOf<detail::kBcoeffs>, 0, xv);
}

} // namespace

// No entry point calls this lane; its callers are the tests and the benchmark. It takes no
// policy, so a caller cannot name it with a division form, and its vector
// body forms 1/x once - the plain reciprocal, not the kRefinedReciprocal the entries default to.
void BoysRegionBSimd(int n, const double* x, double* out, std::size_t count) noexcept {
    assert(n >= 0 && n <= kMaxBoysOrder);
    assert(BoysAvx2Available());

    static const ExpTable expTable;

    {
        for (std::size_t i = 0; i + 3 < count; i += 4)
        {
            const __m256d xv = _mm256_loadu_pd(x + i);
            __m256d f = ClenshawB4(xv);
            const __m256d expx = expTable.Eval4(xv);
            const __m256d invx = _mm256_div_pd(_mm256_set1_pd(1.0), xv);
            _mm256_storeu_pd(out + i, f);

            for (int l = 0; l < n; ++l)
            {
                f = _mm256_fmadd_pd(
                    _mm256_set1_pd(l + 0.5), f, _mm256_mul_pd(_mm256_set1_pd(-0.5), expx));
                f = _mm256_mul_pd(f, invx);
                _mm256_storeu_pd(out + (l + 1) * count + i, f);
            }
        }
    }

    for (std::size_t i = count - (count % 4); i < count; ++i)
    {
        double batch[kMaxBoysOrder + 1];
        BoysAllOrders<>(n, x[i], batch);

        for (int l = 0; l <= n; ++l)
        {
            out[l * count + i] = batch[l];
        }
    }
}

// The corrected seed's step at one order, four arguments at once: DivideLanes' body (see
// boys_arguments_lanes.hpp) at this TU's own name, the refined form's recovery included.
template <DivisionForm kForm>
inline __m256d DivideFourLanes(__m256d a, __m256d x, __m256d invx) noexcept {
    if constexpr (kForm == DivisionForm::kExactDivision)
    {
        static_cast<void>(invx);
        return _mm256_div_pd(a, x);
    } else if constexpr (kForm == DivisionForm::kPlainReciprocal)
    {
        static_cast<void>(x);
        return _mm256_mul_pd(a, invx);
    } else
    {
        const __m256d quotient = _mm256_mul_pd(a, invx);
        const __m256d refined = _mm256_fmadd_pd(
            _mm256_fmadd_pd(_mm256_sub_pd(_mm256_setzero_pd(), quotient), x, a), invx, quotient);

        return _mm256_blendv_pd(refined, quotient,
                                _mm256_cmp_pd(x, _mm256_set1_pd(HUGE_VAL), _CMP_EQ_OQ));
    }
}

// The corrected seed's region-C lane: four arguments at a time, the seed and the step's exp read
// per argument through the scalar bodies and every order stepped in vectors at the form the
// default class's row names.
void RegionCFarCorrectedSimd(int n, const double* x, double* out, std::size_t count) noexcept {
    // The twin this lane answers beside is the class's own default entry (BoysSingle<>), whose row
    // is DefaultPolicy<kFp64, kSingle> and not the seam's point: the step's form is the row's.
    constexpr DivisionForm kForm = DefaultPolicy<Precision::kFp64, Shape::kSingle>::kDivision;

    for (std::size_t i = 0; i + 3 < count; i += 4)
    {
        alignas(32) double seeds[4];
        alignas(32) double exps[4];

        for (int t = 0; t < 4; ++t)
        {
            seeds[t] = FarSeedAt(x[i + static_cast<std::size_t>(t)]);
            exps[t] = RegionBHalfExp<RegionBExp::kAccurate>(x[i + static_cast<std::size_t>(t)]);
        }

        const __m256d xv = _mm256_loadu_pd(x + i);
        const __m256d expx = _mm256_loadu_pd(exps);
        __m256d invx = _mm256_setzero_pd();
        __m256d f = _mm256_loadu_pd(seeds);

        if constexpr (kForm != DivisionForm::kExactDivision)
        {
            invx = _mm256_div_pd(_mm256_set1_pd(1.0), xv);
        }

        for (int l = 1; l <= n; ++l)
        {
            const __m256d step = _mm256_sub_pd(_mm256_mul_pd(_mm256_set1_pd(l - 0.5), f), expx);
            f = DivideFourLanes<kForm>(step, xv, invx);
        }

        _mm256_storeu_pd(out + i, f);
    }

    for (std::size_t i = count - (count % 4); i < count; ++i)
    {
        out[i] = BoysSingle<>(n, x[i]);
    }
}

// The bare asymptotic ladder's region-C lane: the closed-form walk a build that names the bare
// arm as its default runs, the same values the ladder's product form writes.
void RegionCFarBareSimd(int n, const double* x, double* out, std::size_t count) noexcept {
    const __m256d a = _mm256_set1_pd(kDoubleFactorial[n]);
    const __m256d f0 = _mm256_set1_pd(kHalfSqrtPi);

    for (std::size_t i = 0; i + 3 < count; i += 4)
    {
        const __m256d xv = _mm256_loadu_pd(x + i);
        const __m256d r = _mm256_div_pd(_mm256_set1_pd(1.0), _mm256_sqrt_pd(xv));

        if (n <= kFarRecurOrders)
        {
            __m256d f = _mm256_mul_pd(f0, r);

            if (n >= 1)
            {
                const __m256d h = _mm256_mul_pd(_mm256_set1_pd(0.5), _mm256_mul_pd(r, r));
                const __m256d step = _mm256_add_pd(h, h);
                __m256d c = h;

                for (int m = 1; m <= n; ++m)
                {
                    f = _mm256_mul_pd(f, c);
                    c = _mm256_add_pd(c, step);
                }
            }

            _mm256_storeu_pd(out + i, f);
            continue;
        }

        const __m256d h = _mm256_mul_pd(_mm256_set1_pd(0.5), _mm256_mul_pd(r, r));
        const __m256d h2 = _mm256_mul_pd(h, h);
        const __m256d h4 = _mm256_mul_pd(h2, h2);
        const __m256d wq[4] = {_mm256_mul_pd(f0, r),
                               _mm256_mul_pd(f0, _mm256_mul_pd(r, h)),
                               _mm256_mul_pd(f0, _mm256_mul_pd(r, h2)),
                               _mm256_mul_pd(f0, _mm256_mul_pd(r, _mm256_mul_pd(h2, h)))};

        __m256d p = _mm256_set1_pd(1.0);

        for (int j = n / 4; j > 0; --j)
        {
            p = _mm256_mul_pd(p, h4);
        }

        _mm256_storeu_pd(out + i, _mm256_mul_pd(_mm256_mul_pd(wq[n & 3], a), p));
    }

    for (std::size_t i = count - (count % 4); i < count; ++i)
    {
        out[i] = BoysSingle<>(n, x[i]);
    }
}

// No entry point calls this lane; its callers are the tests and the benchmark. It runs the default
// far arm and returns BoysSingle's value bit for bit on the build it is compiled in.
void BoysRegionCSimd(int n, const double* x, double* out, std::size_t count) noexcept {
    assert(n >= 0 && n <= kMaxBoysOrder);
    assert(BoysAvx2Available());

    if constexpr (kDefaultFarRepresentation == FarRepresentation::kCorrectedSeed)
    {
        RegionCFarCorrectedSimd(n, x, out, count);
    } else {
        RegionCFarBareSimd(n, x, out, count);
    }
}

#if BoysFp16
// fp16 / bf16 lanes, AVX2 scope (8 lanes; the fp32 engine, F16C/bit-trick I/O): the same
// region-partitioned engine pattern as the F64 lanes, around the certified fp32 fits of
// detail::f32. The half lanes' branches use the fp16 budget (1e-7) with the F32 piece tables.
bool DetectF16c() noexcept {
#ifdef _MSC_VER
    int cpuInfo[4] = {};
    __cpuidex(cpuInfo, 1, 0);
    return (cpuInfo[2] & (1u << 29)) != 0; // F16C
#else
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;

    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx) == 0)
    {
        return false;
    }

    return (ecx & (1u << 29)) != 0; // F16C
#endif
}

// 8-wide fp32 Clenshaw over one piece, at the given degree: the float
// instantiation of the same body the double lane runs. The generator only emits
// even degrees.
inline __m256 Clenshaw8SplitF32Deg(const detail::f32::OrderPiece& piece,
                                   int deg,
                                   __m256 xv) noexcept {
    return RegionAClenshaw<backend::Avx2Fp32<>>(kDataOf<detail::f32::kCoeffs>, piece, deg, xv);
}

// The piece's full degree.
inline __m256 Clenshaw8SplitF32(const detail::f32::OrderPiece& piece, __m256 xv) noexcept {
    return Clenshaw8SplitF32Deg(piece, piece.deg, xv);
}

// The fit's full degree, known at compile time.
inline __m256 ClenshawB8F32(__m256 xv) noexcept {
    return RegionBClenshaw<backend::Avx2Fp32<>, detail::f32::kBDeg>(
        kDataOf<detail::f32::kBcoeffs>, 0, xv);
}

// e^{-x} for 8 floats from the double Taylor table (two 4-wide evaluations).
__m256 Eval8Exp(const ExpTable& table, __m256 xv) noexcept {
    const __m256d lo = _mm256_cvtps_pd(_mm256_castps256_ps128(xv));
    const __m256d hi = _mm256_cvtps_pd(_mm256_extractf128_ps(xv, 1));
    const __m128 loF = _mm256_cvtpd_ps(table.Eval4(lo));
    const __m128 hiF = _mm256_cvtpd_ps(table.Eval4(hi));
    return _mm256_insertf128_ps(_mm256_castps128_ps256(loF), hiF, 1);
}

// Per-half-type I/O: F16C load/store for fp16, the RNE bit trick for bf16
// (no AVX-512_BF16 in the AVX2 scope). The memcpy round-trip through a
// uint16_t buffer works whether HalfT is a stdfloat alias or the self-contained
// F16/Bf16 wrapper, and the compiler folds it into the same vector load/store.
struct F16Lane {
    using HalfT = F16;

    static __m256 Load(const HalfT* p) noexcept {
        std::uint16_t raw[8];
        std::memcpy(raw, p, sizeof(raw));
        return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(raw)));
    }

    static void Store(HalfT* p, __m256 v) noexcept {
        std::uint16_t raw[8];
        _mm_storeu_si128(reinterpret_cast<__m128i*>(raw),
                         _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
        std::memcpy(p, raw, sizeof(raw));
    }

    static HalfT Single(int n, HalfT x) noexcept {
        return BoysSingleF16<>(n, x);
    }

    static void Batch(int n, HalfT x, HalfT* out) noexcept {
        BoysAllOrdersF16<>(n, x, out);
    }
};

struct Bf16Lane {
    using HalfT = Bf16;

    static __m256 Load(const HalfT* p) noexcept {
        std::uint16_t raw[8];
        std::memcpy(raw, p, sizeof(raw));
        const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(raw));
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(lo), 16));
    }

    static void Store(HalfT* p, __m256 v) noexcept {
        // fp32 -> bf16 with round-to-nearest-even:
        //   bits += 0x7FFF + ((bits >> 16) & 1);  bits >>= 16
        // A NaN is written as the scalar wrapper writes it - sign and top payload
        // bits kept, quiet bit set - so the two conversions agree bit for bit.
        std::uint16_t raw[8];
        const __m256i original = _mm256_castps_si256(v);
        __m256i bits = original;
        const __m256i magnitude = _mm256_and_si256(original, _mm256_set1_epi32(0x7fffffff));
        const __m256i nan = _mm256_cmpgt_epi32(magnitude, _mm256_set1_epi32(0x7f800000));
        const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
        bits = _mm256_add_epi32(_mm256_add_epi32(bits, _mm256_set1_epi32(0x7fff)), lsb);
        // The 256-bit packus takes the low 128 of each operand, so an 8-wide
        // operand would duplicate elements 0-3 and drop 4-7; the 128-bit pack
        // of the two halves assembles {lo0-3, hi4-7}.
        const __m256i quiet = _mm256_or_si256(_mm256_srli_epi32(original, 16),
                                              _mm256_set1_epi32(0x40));
        const __m256i hi = _mm256_blendv_epi8(_mm256_srli_epi32(bits, 16), quiet, nan);
        const __m128i packed =
            _mm_packus_epi32(_mm256_castsi256_si128(hi), _mm256_extracti128_si256(hi, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(raw), packed);
        std::memcpy(p, raw, sizeof(raw));
    }

    static HalfT Single(int n, HalfT x) noexcept {
        return BoysSingleBf16<>(n, x);
    }

    static void Batch(int n, HalfT x, HalfT* out) noexcept {
        BoysAllOrdersBf16<>(n, x, out);
    }
};

// The 8-wide half-I/O region kernels hold the published half-lane budget
// (1e-7 plus one half-ULP) on the region each documents as its precondition,
// on the x86_64 targets that carry those kernels.

// Implementation note: their scalar tails call the half-lane scalar entries, the
// vector bodies run the fp32 fit at full degree where the scalar lane truncates
// it, and the two need not return the same bits.

// The 8-wide half-I/O region kernels never drift from the certified scalar half
// lane by a value the 1e-7 fit budgets cannot absorb, on the x86_64
// targets that carry those kernels.
template <typename Lane>
void RegionASimdHalf(int n,
                     const typename Lane::HalfT* x,
                     typename Lane::HalfT* out,
                     std::size_t count) noexcept {
    const int first = kDataOf<detail::f32::kPieceStart>[n];
    const int last = kDataOf<detail::f32::kPieceStart>[n + 1];

    {
        for (std::size_t i = 0; i + 7 < count; i += 8)
        {
            const __m256 xv = Lane::Load(x + i);
            __m256 acc = _mm256_setzero_ps();

            for (int p = first; p < last; ++p)
            {
                const detail::f32::OrderPiece& piece = kDataOf<detail::f32::kPieces>[p];
                const __m256 mask =
                    _mm256_and_ps(_mm256_cmp_ps(xv, _mm256_set1_ps(piece.a), _CMP_GE_OQ),
                                  _mm256_cmp_ps(xv, _mm256_set1_ps(piece.b), _CMP_LT_OQ));
                acc = _mm256_blendv_ps(acc, Clenshaw8SplitF32(piece, xv), mask);
            }

            Lane::Store(out + i, acc);
        }
    }

    for (std::size_t i = count - (count % 8); i < count; ++i)
    {
        out[i] = Lane::Single(n, x[i]);
    }
}

template <typename Lane>
void RegionBSimdHalf(int n,
                     const typename Lane::HalfT* x,
                     typename Lane::HalfT* out,
                     std::size_t count) noexcept {
    static const ExpTable expTable;

    {
        for (std::size_t i = 0; i + 7 < count; i += 8)
        {
            const __m256 xv = Lane::Load(x + i);
            __m256 f = ClenshawB8F32(xv);
            const __m256 expx = Eval8Exp(expTable, xv);
            Lane::Store(out + i, f);

            for (int l = 0; l < n; ++l)
            {
                // Divide by x rather than multiply by the rounded 1/x: the upward recurrence amplifies a relative
                // perturbation by ((l + 1/2)/x) per step, so past l = x the 6e-8 reciprocal rounding compounds to
                // tens of per cent at the highest orders. The certified scalar lane divides.
                f = _mm256_div_ps(
                    _mm256_fmadd_ps(_mm256_set1_ps(static_cast<float>(l) + 0.5f),
                                    f,
                                    _mm256_mul_ps(_mm256_set1_ps(-0.5f), expx)),
                    xv);
                Lane::Store(out + (l + 1) * count + i, f);
            }
        }
    }

    for (std::size_t i = count - (count % 8); i < count; ++i)
    {
        // Storage, not half objects: the type is implicit-lifetime, so its objects begin here
        // without its constructor, which would be one untokenized function in both tier objects.
        using HalfT = typename Lane::HalfT;
        alignas(HalfT) unsigned char batchStorage[sizeof(HalfT) * (kMaxBoysOrder + 1)];
        HalfT* const batch = __builtin_launder(reinterpret_cast<HalfT*>(batchStorage));
        Lane::Batch(n, x[i], batch);

        for (int l = 0; l <= n; ++l)
        {
            out[l * count + i] = batch[l];
        }
    }
}

template <typename Lane>
void RegionCSimdHalf(int n,
                     const typename Lane::HalfT* x,
                     typename Lane::HalfT* out,
                     std::size_t count) noexcept {
    for (std::size_t i = 0; i + 7 < count; i += 8)
    {
        const __m256 xv = Lane::Load(x + i);
        const __m256 invx = _mm256_div_ps(_mm256_set1_ps(1.0f), xv);
        __m256 f =
            _mm256_mul_ps(_mm256_set1_ps(static_cast<float>(kHalfSqrtPi)), _mm256_sqrt_ps(invx));

        // The step's exp(-x)/2 term, which the scalar entries this lane is compared against
        // carry: the whole grid's worth of it cannot move a half, and its absence would leave
        // the two shapes solving different recurrences.
        float arguments[8];
        _mm256_storeu_ps(arguments, xv);

        for (float& argument : arguments)
        {
            argument = RegionBHalfExpF32<RegionBExp::kAccurate>(argument);
        }

        const __m256 expv = _mm256_loadu_ps(arguments);

        for (int l = 0; l < n; ++l)
        {
            f = _mm256_mul_ps(
                _mm256_sub_ps(_mm256_mul_ps(f, _mm256_set1_ps(static_cast<float>(l) + 0.5f)),
                              expv),
                invx);
        }

        Lane::Store(out + i, f);
    }

    for (std::size_t i = count - (count % 8); i < count; ++i)
    {
        out[i] = Lane::Single(n, x[i]);
    }
}

// F16C is implied by AVX2 on every shipping x86 CPU; this check is defensive
// and routes to the certified scalar lane if it ever fires.
bool F16cAvailable() noexcept {
    static const bool available = DetectF16c();
    return available;
}

void BoysRegionASimdF16(int n, const F16* x, F16* out, std::size_t count) noexcept {
    assert(n >= 0 && n <= kMaxBoysOrder);
    assert(BoysAvx2Available());

    if (!F16cAvailable())
    {
        for (std::size_t i = 0; i < count; ++i)
        {
            out[i] = BoysSingleF16<>(n, x[i]);
        }

        return;
    }

    RegionASimdHalf<F16Lane>(n, x, out, count);
}

void BoysRegionBSimdF16(int n, const F16* x, F16* out, std::size_t count) noexcept {
    assert(n >= 0 && n <= kMaxBoysOrder);
    assert(BoysAvx2Available());

    if (!F16cAvailable())
    {
        // Storage, not F16 objects: F16 is implicit-lifetime, so its objects begin here without its
        // constructor, which would be one untokenized function in both tier objects.
        alignas(F16) unsigned char batchStorage[sizeof(F16) * (kMaxBoysOrder + 1)];
        F16* const batch = __builtin_launder(reinterpret_cast<F16*>(batchStorage));

        for (std::size_t i = 0; i < count; ++i)
        {
            BoysAllOrdersF16<>(n, x[i], batch);

            for (int l = 0; l <= n; ++l)
            {
                out[l * count + i] = batch[l];
            }
        }

        return;
    }

    RegionBSimdHalf<F16Lane>(n, x, out, count);
}

void BoysRegionCSimdF16(int n, const F16* x, F16* out, std::size_t count) noexcept {
    assert(n >= 0 && n <= kMaxBoysOrder);
    assert(BoysAvx2Available());

    if (!F16cAvailable())
    {
        for (std::size_t i = 0; i < count; ++i)
        {
            out[i] = BoysSingleF16<>(n, x[i]);
        }

        return;
    }

    RegionCSimdHalf<F16Lane>(n, x, out, count);
}

void BoysRegionASimdBf16(int n, const Bf16* x, Bf16* out, std::size_t count) noexcept {
    assert(n >= 0 && n <= kMaxBoysOrder);
    assert(BoysAvx2Available());

    if (!F16cAvailable())
    {
        for (std::size_t i = 0; i < count; ++i)
        {
            out[i] = BoysSingleBf16<>(n, x[i]);
        }

        return;
    }

    RegionASimdHalf<Bf16Lane>(n, x, out, count);
}

void BoysRegionBSimdBf16(int n, const Bf16* x, Bf16* out, std::size_t count) noexcept {
    assert(n >= 0 && n <= kMaxBoysOrder);
    assert(BoysAvx2Available());

    if (!F16cAvailable())
    {
        // Storage, not Bf16 objects: Bf16 is implicit-lifetime, so its objects begin here without its
        // constructor, which would be one untokenized function in both tier objects.
        alignas(Bf16) unsigned char batchStorage[sizeof(Bf16) * (kMaxBoysOrder + 1)];
        Bf16* const batch = __builtin_launder(reinterpret_cast<Bf16*>(batchStorage));

        for (std::size_t i = 0; i < count; ++i)
        {
            BoysAllOrdersBf16<>(n, x[i], batch);

            for (int l = 0; l <= n; ++l)
            {
                out[l * count + i] = batch[l];
            }
        }

        return;
    }

    RegionBSimdHalf<Bf16Lane>(n, x, out, count);
}

void BoysRegionCSimdBf16(int n, const Bf16* x, Bf16* out, std::size_t count) noexcept {
    assert(n >= 0 && n <= kMaxBoysOrder);
    assert(BoysAvx2Available());

    if (!F16cAvailable())
    {
        for (std::size_t i = 0; i < count; ++i)
        {
            out[i] = BoysSingleBf16<>(n, x[i]);
        }

        return;
    }

    RegionCSimdHalf<Bf16Lane>(n, x, out, count);
}
#endif // BoysFp16

} // namespace kernel

} // namespace BOYS_DETAIL_ISA_NAMESPACE

} // namespace boys

#else // BOYS_SIMD_X86

// A target with no vector engine compiled in: the same entry points, defined against the
// certified scalar lanes. Each returns the certified scalar lane's value bit for bit at the same
// argument, over the region the entry documents as its precondition and every supported order;
// the region contract stays a sufficient precondition, just not a required one.
namespace boys {

inline namespace BOYS_DETAIL_ISA_NAMESPACE {

namespace kernel {

// No entry point calls this lane here either, and it takes no policy, so wiring it is a
// signature change. It forms no reciprocal of its own:
// the run goes to the scalar lane at that lane's unnamed division form, the build
// default rather than a caller's choice.
void BoysRegionBSimd(int n, const double* x, double* out, std::size_t count) noexcept {
    assert(n >= 0 && n <= kMaxBoysOrder);

    double batch[kMaxBoysOrder + 1];

    for (std::size_t i = 0; i < count; ++i)
    {
        BoysAllOrders<>(n, x[i], batch);

        for (int l = 0; l <= n; ++l)
        {
            out[l * count + i] = batch[l];
        }
    }
}

// No entry point calls this lane here either, and it takes no policy, so wiring it is a
// signature change. It forms no reciprocal of its own:
// the run goes to the scalar lane at that lane's unnamed division form, the build
// default rather than a caller's choice.
void BoysRegionCSimd(int n, const double* x, double* out, std::size_t count) noexcept {
    assert(n >= 0 && n <= kMaxBoysOrder);

    for (std::size_t i = 0; i < count; ++i)
    {
        out[i] = BoysSingle<>(n, x[i]);
    }
}

#if BoysFp16
void BoysRegionASimdF16(int n, const F16* x, F16* out, std::size_t count) noexcept {
    assert(n >= 0 && n <= kMaxBoysOrder);

    for (std::size_t i = 0; i < count; ++i)
    {
        out[i] = BoysSingleF16<>(n, x[i]);
    }
}

void BoysRegionBSimdF16(int n, const F16* x, F16* out, std::size_t count) noexcept {
    assert(n >= 0 && n <= kMaxBoysOrder);

    // Storage, not F16 objects: F16 is implicit-lifetime, so its objects begin here without its
    // constructor, which would be one untokenized function in both tier objects.
    alignas(F16) unsigned char batchStorage[sizeof(F16) * (kMaxBoysOrder + 1)];
    F16* const batch = __builtin_launder(reinterpret_cast<F16*>(batchStorage));

    for (std::size_t i = 0; i < count; ++i)
    {
        BoysAllOrdersF16<>(n, x[i], batch);

        for (int l = 0; l <= n; ++l)
        {
            out[l * count + i] = batch[l];
        }
    }
}

void BoysRegionCSimdF16(int n, const F16* x, F16* out, std::size_t count) noexcept {
    assert(n >= 0 && n <= kMaxBoysOrder);

    for (std::size_t i = 0; i < count; ++i)
    {
        out[i] = BoysSingleF16<>(n, x[i]);
    }
}

void BoysRegionASimdBf16(int n, const Bf16* x, Bf16* out, std::size_t count) noexcept {
    assert(n >= 0 && n <= kMaxBoysOrder);

    for (std::size_t i = 0; i < count; ++i)
    {
        out[i] = BoysSingleBf16<>(n, x[i]);
    }
}

void BoysRegionBSimdBf16(int n, const Bf16* x, Bf16* out, std::size_t count) noexcept {
    assert(n >= 0 && n <= kMaxBoysOrder);

    // Storage, not Bf16 objects: Bf16 is implicit-lifetime, so its objects begin here without its
    // constructor, which would be one untokenized function in both tier objects.
    alignas(Bf16) unsigned char batchStorage[sizeof(Bf16) * (kMaxBoysOrder + 1)];
    Bf16* const batch = __builtin_launder(reinterpret_cast<Bf16*>(batchStorage));

    for (std::size_t i = 0; i < count; ++i)
    {
        BoysAllOrdersBf16<>(n, x[i], batch);

        for (int l = 0; l <= n; ++l)
        {
            out[l * count + i] = batch[l];
        }
    }
}

void BoysRegionCSimdBf16(int n, const Bf16* x, Bf16* out, std::size_t count) noexcept {
    assert(n >= 0 && n <= kMaxBoysOrder);

    for (std::size_t i = 0; i < count; ++i)
    {
        out[i] = BoysSingleBf16<>(n, x[i]);
    }
}
#endif // BoysFp16

} // namespace kernel

} // namespace BOYS_DETAIL_ISA_NAMESPACE

} // namespace boys

#endif // BOYS_SIMD_X86

// The backend table's packed half. In a dispatch build it is the AVX2 tier's tokenized entry, and
// the baseline caller (boys_dispatch.cpp) asks the machine before entering it: a function compiled
// at AVX2 must not be entered to learn whether AVX2 exists, because its prologue is the compiler's.
#if !BOYS_ISA_DISPATCH

// The packed half of the backend table: this unit's flags are what make its contraction answer
// differ from the scalar one, so the pair is measured here, and it is listed only where the tier
// is both compiled in and available at run time. The route reported is the instantiation's own,
// unfiltered by the contraction question: the packed steps name two instructions.
namespace boys::backend {
namespace detail {

std::size_t AppendPackedBackends(BackendInfo* out) noexcept {
#if BOYS_SIMD_X86 && BOYS_ISA_AVX2_FMA
    if (!BoysAvx2Available())
    {
        return 0;
    }

    out[0] = BackendInfo{Avx2Fp64<>::kName, Avx2Fp64<>::Contracts(), Avx2Fp64<>::kRoute};
    out[1] = BackendInfo{Avx2Fp32<>::kName, Avx2Fp32<>::Contracts(), Avx2Fp32<>::kRoute};
    return 2;
#else
    (void)out;
    return 0;
#endif
}

} // namespace detail
} // namespace boys::backend

#elif BOYS_ISA_AVX2_FMA

namespace boys {

inline namespace BOYS_DETAIL_ISA_NAMESPACE {

namespace kernel {

std::size_t AppendPackedBackends(backend::BackendInfo* out) noexcept {
    out[0] = backend::BackendInfo{backend::Avx2Fp64<>::kName, backend::Avx2Fp64<>::Contracts(),
                                  backend::Avx2Fp64<>::kRoute};
    out[1] = backend::BackendInfo{backend::Avx2Fp32<>::kName, backend::Avx2Fp32<>::Contracts(),
                                  backend::Avx2Fp32<>::kRoute};
    return 2;
}

} // namespace kernel

} // namespace BOYS_DETAIL_ISA_NAMESPACE

} // namespace boys

#endif // !BOYS_ISA_DISPATCH
