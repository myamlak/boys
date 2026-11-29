#pragma once

/// \file boys_orders_lanes.hpp
/// The across-orders packed lane: one argument's orders in a single pass, four orders to a vector.
///
/// It is the companion of the arguments axis' lanes, not a replacement: those vectorise four
/// ARGUMENTS of one order, this one four ORDERS of one argument - the shape BoysAllOrders asks
/// for. A lane here is either the tier's own packed body or, at the scalar tier, the certified
/// scalar single lane walked one order at a time. The tier is \c BOYS_ISA_AVX2_FMA
/// (boys/isa_tiers.hpp).
///
/// What lives here is what a consumer's own translation unit reaches: the policy's entry on the
/// orders axis, in both precisions, and the closure every one of its cells is summed from. The
/// reference reading of the same lane - the entries the benchmark and the option probe measure -
/// stays out of line, in src/boys_orders_simd.cpp, with the private header that declares it.

#include "boys/backend.hpp"
#include "boys/boys_backend_simd.hpp"
#include "boys/boys_coefficients.hpp"
#include "boys/dependent_false.hpp"
#include "boys/isa_tiers.hpp"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <type_traits>

namespace boys {

inline namespace BOYS_DETAIL_ISA_NAMESPACE {

namespace kernel {

/// How the across-orders lane sums a stored fit.
///
/// The axis and the scheme are separate choices, and the lane offers the
/// combinations so that the two can be told apart by measurement: every entry
/// here sums the SAME stored fits, in the same vector lanes, and differs only
/// in the summation.
enum class OrdersScheme {
    /// The certified scheme, summed exactly as boys_impl.hpp's ClenshawSplit
    /// sums it, with the four orders' coefficients gathered a step at a time.
    kSplitClenshaw,
    /// The direct sum: the Chebyshev series term by term, T_k by the forward
    /// recurrence. Two multiply-adds per coefficient against the split
    /// Clenshaw's one, and no dependence between the terms.
    kDirectSum,
    /// Horner over the monomial form of the same fit, the second certified
    /// scheme: one multiply-add per stored coefficient.
    kHorner,
    /// One past the last scheme this enumeration names, and not a scheme: the
    /// bound a check reads to walk the enumerators above and prove it has named
    /// every one of them.
    kCount,
};

} // namespace kernel

} // namespace BOYS_DETAIL_ISA_NAMESPACE

} // namespace boys

#if BOYS_ISA_AVX2_FMA

#include <immintrin.h>

namespace boys {

inline namespace BOYS_DETAIL_ISA_NAMESPACE {

namespace kernel {

// The closure the packed cells are summed from: the coefficient fetches, the four summations of
// one stored fit, the order lanes' three partitions and the scalar single lane every fallback
// hands its orders to. One translation unit compiled for the vector tier walks it whole.

// The multiply-add route the lane's steps run: a build fact (backend.hpp, kSelectedRoute)
// and a template argument here as on the packed backends. The spellings are explicit
// because `a * b + c` contracts - g++ 15.2.0 at -O2 -mfma fuses mul+add, so only
// -ffp-contract=off makes the separate route two roundings. `a * b - c` is one operation on.
template <backend::MulAddRoute kMulAddRoute>
__m256d StepMulAdd(__m256d a, __m256d b, __m256d c) noexcept {
    if constexpr (kMulAddRoute == backend::MulAddRoute::kFused)
    {
        return _mm256_fmadd_pd(a, b, c);
    } else
    {
        return _mm256_add_pd(_mm256_mul_pd(a, b), c);
    }
}

template <backend::MulAddRoute kMulAddRoute>
__m256d StepMulSub(__m256d a, __m256d b, __m256d c) noexcept {
    if constexpr (kMulAddRoute == backend::MulAddRoute::kFused)
    {
        return _mm256_fmsub_pd(a, b, c);
    } else
    {
        return _mm256_sub_pd(_mm256_mul_pd(a, b), c);
    }
}

// The float lane's routed step is the packed backend's arithmetic named rather than
// respelled: naming Avx2Fp32 is what makes the lane evaluate through the arithmetic the
// library reports for it (boys_simd.cpp, AppendPackedBackends). The route stays a template
// parameter, and the subtraction stays this lane's own (see the note above).
template <backend::MulAddRoute kMulAddRoute>
__m256 StepMulAdd(__m256 a, __m256 b, __m256 c) noexcept {
    return backend::Avx2Fp32<kMulAddRoute>::MulAdd(a, b, c);
}

template <backend::MulAddRoute kMulAddRoute>
__m256 StepMulSub(__m256 a, __m256 b, __m256 c) noexcept {
    if constexpr (kMulAddRoute == backend::MulAddRoute::kFused)
    {
        return _mm256_fmsub_ps(a, b, c);
    } else
    {
        return _mm256_sub_ps(_mm256_mul_ps(a, b), c);
    }
}

// Four orders in one register rest on every order's region-A fit being cut at the same
// boundaries to the same degree. That is a property of the generated table rather than a
// given, so it is checked against it: a regenerated table with per-order degrees sends the
// entry to the certified scalar fits instead of to a wrong answer.
inline bool PiecesShareShape() noexcept {
    const int perOrder = kDataOf<kPieceStart>[1] - kDataOf<kPieceStart>[0];

    if (perOrder < 1)
    {
        return false;
    }

    for (int n = 0; n <= kMaxBoysOrder; ++n)
    {
        if (kDataOf<kPieceStart>[n + 1] - kDataOf<kPieceStart>[n] != perOrder)
        {
            return false;
        }
    }

    for (int p = 0; p < perOrder; ++p)
    {
        const OrderPiece& shape = kDataOf<kPieces>[kDataOf<kPieceStart>[0] + p];

        for (int n = 1; n <= kMaxBoysOrder; ++n)
        {
            const OrderPiece& other = kDataOf<kPieces>[kDataOf<kPieceStart>[n] + p];

            if (other.a != shape.a || other.b != shape.b || other.deg != shape.deg)
            {
                return false;
            }
        }
    }

    return true;
}

inline bool UniformPieces() noexcept {
    static const bool uniform = PiecesShareShape();
    return uniform;
}

// These pieces are cut per order - 8 to 11 an order, against the shipped partition's two
// bands every order shares - so a fixed argument lands in a different piece in each lane.
// The lane needs every piece stored to the SAME degree: a group is read at the largest of
// its four lanes' certified degrees. A table property, so it is checked against the table.
inline bool NarrowPiecesShareDegree() noexcept {
    for (const OrderPiece& piece : kNarrowAPieces)
    {
        if (piece.deg != kNarrowADeg)
        {
            return false;
        }
    }

    return true;
}

inline bool NarrowPiecesUniform() noexcept {
    static const bool uniform = NarrowPiecesShareDegree();
    return uniform;
}

// The coefficients one step of a summation reads, for the four orders the vector carries.
// The gather is one instruction and a microcode assist; the composed form is four loads and
// the shuffles that join them. Which costs less is a property of the machine, and the
// benchmark measures it.
template <bool kComposed>
__m256d StepCoefficients(const double* base, int orderStride, __m128i step, int k) noexcept {
    if constexpr (kComposed)
    {
        return _mm256_set_pd(
            base[3 * orderStride + k], base[2 * orderStride + k], base[orderStride + k], base[k]);
    } else
    {
        return _mm256_i32gather_pd(base + k, step, 8);
    }
}

// The same fetch for the scalar tail, where the four lanes are one order.
struct BroadcastCoefficients {
    const double* base;

    __m256d operator()(int k) const noexcept {
        return _mm256_set1_pd(base[k]);
    }
};

// Split Clenshaw, transcribed from boys_impl.hpp's ClenshawSplit onto gathered coefficients:
// the same steps, order and route, so a lane's value is the across-arguments lane's value
// for that order, bit for bit.
template <backend::MulAddRoute kMulAddRoute, class C>
__m256d ClenshawSplitGathered(C coeff, int deg, __m256d t) noexcept {
    if (deg == 0)
    {
        return coeff(0);
    }

    if (deg == 1)
    {
        return StepMulAdd<kMulAddRoute>(t, coeff(1), coeff(0));
    }

    const __m256d v =
        StepMulAdd<kMulAddRoute>(_mm256_set1_pd(2.0), _mm256_mul_pd(t, t), _mm256_set1_pd(-1.0));
    const __m256d twoV = _mm256_add_pd(v, v);

    if (deg == 2)
    {
        return StepMulAdd<kMulAddRoute>(t, coeff(1),
                                        StepMulAdd<kMulAddRoute>(v, coeff(2), coeff(0)));
    }

    assert(deg >= 4);

    const int m = deg / 2;
    const int mo = (deg + 1) / 2;
    __m256d b1 = coeff(2 * m);
    __m256d b2 = _mm256_setzero_pd();

    for (int k = m - 1; k >= 1; --k)
    {
        const __m256d b0 =
            StepMulAdd<kMulAddRoute>(twoV, b1, _mm256_sub_pd(coeff(2 * k), b2));
        b2 = b1;
        b1 = b0;
    }

    const __m256d even = StepMulAdd<kMulAddRoute>(v, b1, _mm256_sub_pd(coeff(0), b2));

    __m256d o1 = coeff(2 * mo - 1);
    __m256d o2 = _mm256_setzero_pd();

    for (int k = mo - 2; k >= 1; --k)
    {
        const __m256d o0 =
            StepMulAdd<kMulAddRoute>(twoV, o1, _mm256_sub_pd(coeff(2 * k + 1), o2));
        o2 = o1;
        o1 = o0;
    }

    const __m256d odd = StepMulAdd<kMulAddRoute>(_mm256_sub_pd(twoV, _mm256_set1_pd(1.0)), o1,
                                                 _mm256_sub_pd(coeff(1), o2));
    return StepMulAdd<kMulAddRoute>(t, odd, even);
}

// The direct sum: the Chebyshev series term by term, T_k by the forward recurrence
// T_k = 2t T_{k-1} - T_{k-2}. Two multiply-adds per coefficient against the split
// Clenshaw's one, and no dependence between the terms - the shape an across-orders
// vector fills.
template <backend::MulAddRoute kMulAddRoute, class C>
__m256d ChebyshevDirectSum(C coeff, int deg, __m256d t) noexcept {
    if (deg == 0)
    {
        return coeff(0);
    }

    __m256d sum = StepMulAdd<kMulAddRoute>(t, coeff(1), coeff(0));

    if (deg == 1)
    {
        return sum;
    }

    const __m256d twoT = _mm256_add_pd(t, t);
    __m256d prev = _mm256_set1_pd(1.0); // T_0
    __m256d cur = t; // T_1

    for (int k = 2; k <= deg; ++k)
    {
        const __m256d next = StepMulSub<kMulAddRoute>(twoT, cur, prev);
        sum = StepMulAdd<kMulAddRoute>(coeff(k), next, sum);
        prev = cur;
        cur = next;
    }

    return sum;
}

// Horner over the monomial form of the fit, transcribed from HornerMono onto
// gathered coefficients.
template <backend::MulAddRoute kMulAddRoute, class C>
__m256d HornerGathered(C coeff, int deg, __m256d t) noexcept {
    __m256d acc = coeff(deg);

    for (int k = deg - 1; k >= 0; --k)
    {
        acc = StepMulAdd<kMulAddRoute>(acc, t, coeff(k));
    }

    return acc;
}

// The same walk at a degree the caller fixes. kDeg is a constant expression, so the trip count
// is one and the coefficient index is a compile-time offset into each tap: the compare, the
// branch and the pointer step leave the body. The taps are HornerGathered's, coefficient for
// coefficient and in the same order, so the sum is the same double.
template <backend::MulAddRoute kMulAddRoute, int kDeg, class C>
__m256d HornerAtDegree(C coeff, __m256d t) noexcept {
    static_assert(kDeg > 0, "a fixed degree is a positive one; the runtime walk is HornerGathered");

    __m256d acc = coeff(kDeg);

    for (int k = kDeg - 1; k >= 0; --k)
    {
        acc = StepMulAdd<kMulAddRoute>(acc, t, coeff(k));
    }

    return acc;
}

// One order's fit at one argument, in the lane's own arithmetic and mapping:
// the scalar tail runs this so that its value is the vector's. kDeg fixed at a positive degree
// reads the Horner walk at that degree; 0 reads it at the runtime `deg`.
template <backend::MulAddRoute kMulAddRoute, OrdersScheme kScheme, int kDeg = 0>
double ScalarFit(const double* base, int deg, double t) noexcept {
    const BroadcastCoefficients coeff{base};
    const __m256d tv = _mm256_set1_pd(t);
    double lanes[4];

    if constexpr (kScheme == OrdersScheme::kHorner)
    {
        if constexpr (kDeg > 0)
        {
            static_cast<void>(deg);
            _mm256_storeu_pd(lanes, HornerAtDegree<kMulAddRoute, kDeg>(coeff, tv));
        } else
        {
            _mm256_storeu_pd(lanes, HornerGathered<kMulAddRoute>(coeff, deg, tv));
        }
    } else if constexpr (kScheme == OrdersScheme::kDirectSum)
    {
        _mm256_storeu_pd(lanes, ChebyshevDirectSum<kMulAddRoute>(coeff, deg, tv));
    } else
    {
        _mm256_storeu_pd(lanes, ClenshawSplitGathered<kMulAddRoute>(coeff, deg, tv));
    }

    return lanes[0];
}

// The degree a stored fit is read at: the two readers below differ only in the numbers they
// hand a group of four orders - geometry, fetch, summation and store are the same under
// either.

// The reference reading: every stored fit at its own stored degree.
struct StoredDegree {
    static int At(std::size_t, int stored) noexcept { return stored; }
};

// A stored reading: every stored fit at the degree the truncation criterion
// certifies for that fit's piece. The table is flat over the piece table, so one
// index names the piece.
template <typename Table>
struct RungDegree {
    const Table& table;

    int At(std::size_t flat, int stored) const noexcept {
        static_cast<void>(stored);
        return table[flat];
    }
};

// Which summation of the polynomial table a policy's scheme names. The
// across-orders axis offers the direct sum beside the two the public
// enumeration carries.
constexpr OrdersScheme OrdersSchemeOf(EvalScheme scheme) noexcept {
    return scheme == EvalScheme::kHorner ? OrdersScheme::kHorner : OrdersScheme::kSplitClenshaw;
}

// The degree a vector of four orders is read at: the largest of the four lanes'
// own. Reading above a lane's own cut costs nothing claimed - the
// dropped-coefficient tail is non-increasing in the degree.
template <class Degrees>
int GroupDegree(Degrees degrees, std::size_t flat, int pieceStride, int stored) noexcept {
    int deg = degrees.At(flat, stored);

    for (int j = 1; j < 4; ++j)
    {
        const int own = degrees.At(flat + static_cast<std::size_t>(j) * pieceStride, stored);
        deg = own > deg ? own : deg;
    }

    return deg;
}

// One group of four orders' values, summed by the scheme's own recurrence: the
// fetch is the caller's, the summation this.
template <backend::MulAddRoute kMulAddRoute, OrdersScheme kScheme, class C>
__m256d GroupSum(C coeff, int deg, __m256d tv) noexcept {
    if constexpr (kScheme == OrdersScheme::kHorner)
    {
        return HornerGathered<kMulAddRoute>(coeff, deg, tv);
    } else if constexpr (kScheme == OrdersScheme::kDirectSum)
    {
        return ChebyshevDirectSum<kMulAddRoute>(coeff, deg, tv);
    } else
    {
        return ClenshawSplitGathered<kMulAddRoute>(coeff, deg, tv);
    }
}

// GroupSum at a degree the caller fixes where the table's own is a compile-time constant.
// Only the Horner walk carries one: the other two schemes are read at a degree a group of four
// orders takes the largest of (GroupDegree), which is a runtime value by construction.
template <backend::MulAddRoute kMulAddRoute, OrdersScheme kScheme, int kDeg, class C>
__m256d GroupSumAtDegree(C coeff, int deg, __m256d tv) noexcept {
    if constexpr (kScheme == OrdersScheme::kHorner && kDeg > 0)
    {
        static_cast<void>(deg);
        return HornerAtDegree<kMulAddRoute, kDeg>(coeff, tv);
    } else
    {
        return GroupSum<kMulAddRoute, kScheme>(coeff, deg, tv);
    }
}

// One vector of four orders' values from a polynomial table, the group's first
// order being l.
template <backend::MulAddRoute kMulAddRoute, OrdersScheme kScheme, bool kComposed>
__m256d ShippedGroup(
    const double* base, int l, int orderStride, int deg, __m128i step, __m256d tv) noexcept {
    const double* const groupBase = base + static_cast<std::ptrdiff_t>(l) * orderStride;
    const auto coeff = [&](int k) {
        return StepCoefficients<kComposed>(groupBase, orderStride, step, k);
    };

    return GroupSum<kMulAddRoute, kScheme>(coeff, deg, tv);
}

// A group of four orders into the caller's layout.
inline void StoreGroup(double* out, int l, std::size_t stride, __m256d value) noexcept {
    if (stride == 1)
    {
        _mm256_storeu_pd(out + l, value);
        return;
    }

    // No scatter in AVX2: the plane's order stride costs one store per lane,
    // which is the across-orders axis's own price on that shape.
    alignas(32) double lanes[4];
    _mm256_store_pd(lanes, value);

    for (int j = 0; j < 4; ++j)
    {
        out[static_cast<std::size_t>(l + j) * stride] = lanes[j];
    }
}

/// The far ladder's four-orders lane: one argument's terms, four orders to a vector.
///
/// The arithmetic is FarLadderRun's walk (boys_impl.hpp) and not a second one. A term there is
/// \c (w[q] * A[l]) * p with \c p the running \c h^(4j) and \c A the double factorial table;
/// here the same two multiplies carry four orders at once - the table read is four consecutive
/// entries, \c w the four lanes as one vector, \c p one broadcast - so a group costs two vector
/// multiplies and the walk's own \c p *= h4 advances it. The region's terms are independent
/// products, which is what lets one register hold four orders of them and what the flat grid's
/// orders lane cannot do with a fit. Same operands, same order, same roundings: every order is
/// the walk's value bit for bit, and the far-lane identity test (tests/boys_all_n_test.cpp) is
/// what would see a lane that drifted.
///
/// The table read is aligned, and how it comes out aligned is arithmetic: kDoubleFactorial
/// carries alignas(32), a group starts at l = 0, 4, 8, ..., and 8l bytes is 32 * (l / 4), so
/// every group's first entry sits on a 32-byte boundary. Groups stop at the last l with
/// \c l + 3 <= nmax <= kMaxBoysOrder, so the widest load ends at index 31; index 32, the table's
/// last entry in its 264 bytes, is read by the scalar tail alone. Nothing needs padding.
///
/// Two call shapes, the across-orders lane's own (StoreGroup): a stride-1 caller gets one
/// register store a group, and a strided caller the same values at one store an order, which is
/// that layout's price where no scatter exists.
///
/// The lane shares the cut with the scalar run: the orders up to \c kFarRecurOrders are the
/// recurrence's, written by this lane's own call to \c BoysFarRecurLowOrdersFromR at the \c r
/// the walk below goes on with - one sqrt a call, the region's own prologue either way - and
/// the walk takes up at order \c kFarRecurOrders + 1 with its registers seeded from that
/// state: lane 1 of the group kFarRecurOrders..+3, at the running power \c h^4 the walk's own
/// schedule gives that order. A request that reaches that group's last lane forms the group in
/// one store, its other lanes the walk's own terms, and restores lane 0 to the recurrence's
/// value; a shorter one steps the lanes scalar. Orders above the cut are the walk's values bit
/// for bit, orders up to it the recurrence's, and the axis's low orders are the per-order lane's
/// own.
///
/// No branch guards the powers' underflow, here as in the walk: \c h^32 leaves the normal range
/// above x = 2.06e9 and flushes to true zero above x = 6.48e9, where the largest order's value is
/// below 7.7e-285 - under every figure the far region publishes.
///
/// \param nmax   highest order, kFarRecurOrders + 1..kMaxBoysOrder
/// \param x      argument, kX1 <= x
/// \param stride distance between two orders in \c out
/// \param out    receives nmax + 1 values, out[l * stride] = F_l(x)
inline void BoysFarLadderOrdersLane(int nmax, double x, std::size_t stride, double* out) noexcept {
    // The lane is entered past the cut: a request that stops there is answered by the recurrence
    // in FarLadderRun before its dispatch.
    assert(nmax > kFarRecurOrders && nmax <= kMaxBoysOrder);

    // The orders up to the cut, through the scalar body the per-order lane runs - at the r this
    // lane goes on to walk with, so the pair pays one sqrt, not two.
    const double r = 1.0 / std::sqrt(x);
    BoysFarRecurLowOrdersFromR(kFarRecurOrders, r, stride, out);

    // The walk's quantities, formed unguarded: nmax is past the cut, so every order this body
    // answers reads them all.
    const double h = 0.5 * (r * r);
    const double h2 = h * h;
    const double h4 = h2 * h2;
    const double w[4] = {kBoysHalfSqrtPi * r, kBoysHalfSqrtPi * (r * h), kBoysHalfSqrtPi * (r * h2),
                         kBoysHalfSqrtPi * (r * (h2 * h))};

    // The walk from order kFarRecurOrders + 1. A request that stops inside that group steps its
    // lanes scalar, one store an order; one that reaches the group's last lane covers it whole -
    // its lanes past the cut are the terms the scalar step would form one by one, and lane 0 is
    // the recurrence's order kFarRecurOrders, already written, restored after the group's store.
    double p = h4;
    int l = kFarRecurOrders + 1;

    if (nmax < kFarRecurOrders + 4)
    {
        for (; l <= nmax && (l & 3) != 0; ++l)
        {
            out[static_cast<std::size_t>(l) * stride] = (w[l & 3] * kDoubleFactorial[l]) * p;
        }

        return;
    }

    const __m256d wv = _mm256_loadu_pd(w);
    const double fCut = out[static_cast<std::size_t>(kFarRecurOrders) * stride];

    StoreGroup(out, kFarRecurOrders, stride,
               _mm256_mul_pd(_mm256_mul_pd(wv, _mm256_load_pd(kDoubleFactorial + kFarRecurOrders)),
                             _mm256_set1_pd(p)));
    out[static_cast<std::size_t>(kFarRecurOrders) * stride] = fCut;

    // The power is the walk's own h^4 at the group the cut sits in and advances as its own p does.
    p *= h4;
    l = kFarRecurOrders + 4;

    // Four orders a group, advanced by the walk's own h4; the orders left over are the walk's.
    for (; l + 3 <= nmax; l += 4)
    {
        const __m256d a = _mm256_load_pd(kDoubleFactorial + l);
        StoreGroup(out, l, stride, _mm256_mul_pd(_mm256_mul_pd(wv, a), _mm256_set1_pd(p)));
        p *= h4;
    }

    for (; l <= nmax; ++l)
    {
        out[static_cast<std::size_t>(l) * stride] = (w[l & 3] * kDoubleFactorial[l]) * p;
    }
}

// The shipped partition's two stored forms. A scheme reads one of them, and the
// selector names only that one: an argument is evaluated whatever the callee does
// with it, and a translation unit that instantiates one scheme must not odr-use
// the other form's array.
template <bool kHorner>
const double* ShippedCoeffTable() noexcept {
    if constexpr (kHorner)
    {
        static_assert(kCoefficientGroupPresent<
                          DependentGroup<std::integral_constant<bool, kHorner>, CoarseMonoGroup>> ||
                          kAlwaysFalse<std::integral_constant<bool, kHorner>>,
                      "this scheme reads boys/boys_coefficients_d_coarse_mono.hpp: include that "
                      "header before boys/boys.hpp in the translation unit that names this scheme");
        return kDataOf<kMonoCoeffs>;
    }
    else
    {
        static_assert(kCoefficientGroupPresent<
                          DependentGroup<std::integral_constant<bool, kHorner>, CoarseChebGroup>> ||
                          kAlwaysFalse<std::integral_constant<bool, kHorner>>,
                      "this scheme reads boys/boys_coefficients_d_coarse_cheb.hpp: include that "
                      "header before boys/boys.hpp in the translation unit that names this scheme");
        return kDataOf<kCoeffs>;
    }
}

template <backend::MulAddRoute kMulAddRoute,
          OrdersScheme kScheme,
          bool kComposed,
          class Degrees>
void OrdersBody(int nmax, double x, double* out, std::size_t stride, Degrees degrees) noexcept {
    // Both tables are cut identically, so the geometry is the same whichever
    // one the scheme reads: a scheme picks a table and a summation.
    const double* const table = ShippedCoeffTable<kScheme == OrdersScheme::kHorner>();

    const OrderPiece& piece = FindPiece(0, x);
    const int index = static_cast<int>(&piece - kDataOf<kPieces>) - kDataOf<kPieceStart>[0];
    const int orderStride =
        kDataOf<kPieces>[kDataOf<kPieceStart>[1] + index].offset - piece.offset; // equal to nmax for the rest
    const int pieceStride = kDataOf<kPieceStart>[1] - kDataOf<kPieceStart>[0];
    const std::size_t firstFlat = static_cast<std::size_t>(kDataOf<kPieceStart>[0] + index);

    const double* const base = table + piece.offset;
    const double t = std::fma(x - piece.a, 2.0 / (piece.b - piece.a), -1.0);

    const __m128i step = _mm_set_epi32(3 * orderStride, 2 * orderStride, orderStride, 0);
    const __m256d tv = _mm256_set1_pd(t);

    int l = 0;

    if (nmax >= 3)
    {
        for (; l + 3 <= nmax; l += 4)
        {
            // The group's four orders start at this order's coefficients; the
            // stride between them and the next order's is the table's.
            const std::size_t flat = firstFlat + static_cast<std::size_t>(l) * pieceStride;
            const int deg = GroupDegree(degrees, flat, pieceStride, piece.deg);

            StoreGroup(out,
                       l,
                       stride,
                       ShippedGroup<kMulAddRoute, kScheme, kComposed>(
                           base, l, orderStride, deg, step, tv));
        }
    }

    for (; l <= nmax; ++l)
    {
        const std::size_t flat = firstFlat + static_cast<std::size_t>(l) * pieceStride;

        out[static_cast<std::size_t>(l) * stride] = ScalarFit<kMulAddRoute, kScheme>(
            base + static_cast<std::ptrdiff_t>(l) * orderStride,
            degrees.At(flat, piece.deg),
            t);
    }
}

// The uniform grid is interval-major - [interval][order][coefficient] - so one argument's
// whole ladder is contiguous and the step from one order to the next is the same stride
// everywhere. Where the shipped body derives piece, mapped argument, degree and coefficient
// base from the piece table, this one reads them off an index and recurs nowhere.

// The grid's stored shape is the lane's premise - the interval's degree fixes how many
// coefficients an order holds there, and the offsets where its block starts - so both are
// checked against the table. The degree is the interval's own and not one stride: a group's
// four orders are one argument's and share it.
static_assert(std::size(kFlatOffsets) == static_cast<std::size_t>(kFlatIntervals) + 1 &&
                  kDataOf<kFlatOffsets>[kFlatIntervals] == static_cast<int>(std::size(kFlatCoeffs)),
              "the uniform grid is addressed as [interval][order][coefficient] through the "
              "offsets, so they must run one per interval and end at the stored count");
static_assert(std::size(kFlatMonoCoeffs) == std::size(kFlatCoeffs),
              "the grid's two stored forms are parallel - same intervals, same orders, same "
              "degrees - so a scheme picks a table and a summation and changes no geometry");

// The transposed twin is a permutation of those blocks and its read rule is a stride, so a
// twin emitted with the wrong one is a compile error rather than a wrong value at a caller.
// Its extents are checked here; the permutation itself is checked in
// tests/boys_coefficients_pair_check.cpp, the one translation unit that includes both tables.
static_assert(std::size(kFlatTransposedCoeffs) ==
                      static_cast<std::size_t>(kFlatIntervals) * kFlatTwinBlock &&
                  std::size(kFlatTransposedMonoCoeffs) ==
                      static_cast<std::size_t>(kFlatIntervals) * kFlatTwinBlock,
              "the transposed twin holds one padded block per interval, addressed by its own "
              "row and block strides, so the interval-major form's offsets do not reach it");
static_assert(FlatDegreesCarried(),
              "every interval of the uniform grid must be fitted at a degree between 4 and the "
              "read cap: below 4 the split Clenshaw recurrence this lane sums the far orders "
              "with is not written, and a degree above the cap is beyond the coefficients the "
              "interval stores");

// The uniform grid's two stored forms, each with its own selector: the interval-major
// table for the scalar tail and the transposed twin for the group walk. One scheme reads
// one form of each, and the selector keeps the other form's array out of the
// instantiation.
template <bool kHorner>
const double* FlatCoeffTable() noexcept {
    if constexpr (kHorner)
    {
        static_assert(
            kCoefficientGroupPresent<
                DependentGroup<std::integral_constant<bool, kHorner>, UniformMonoGroup>> ||
                kAlwaysFalse<std::integral_constant<bool, kHorner>>,
            "this scheme reads boys/boys_coefficients_d_uniform_mono.hpp: include that "
            "header before boys/boys.hpp in the translation unit that names this scheme");
        return kDataOf<kFlatMonoCoeffs>;
    }
    if constexpr (!kHorner)
    {
        static_assert(
            kCoefficientGroupPresent<
                DependentGroup<std::integral_constant<bool, kHorner>, UniformChebGroup>> ||
                kAlwaysFalse<std::integral_constant<bool, kHorner>>,
            "this scheme reads boys/boys_coefficients_d_uniform_cheb.hpp: include that "
            "header before boys/boys.hpp in the translation unit that names this scheme");
        return kDataOf<kFlatCoeffs>;
    }
}

template <bool kHorner>
const double* FlatTransposedCoeffTable() noexcept {
    if constexpr (kHorner)
    {
        static_assert(kCoefficientGroupPresent<DependentGroup<std::integral_constant<bool, kHorner>,
                                                              UniformMonoTransposedGroup>> ||
                          kAlwaysFalse<std::integral_constant<bool, kHorner>>,
                      "this scheme reads boys/boys_coefficients_d_uniform_mono_transposed.hpp: "
                      "include that header before boys/boys.hpp in the translation unit that names this scheme");
        return kDataOf<kFlatTransposedMonoCoeffs>;
    }
    if constexpr (!kHorner)
    {
        static_assert(kCoefficientGroupPresent<DependentGroup<std::integral_constant<bool, kHorner>,
                                                              UniformChebTransposedGroup>> ||
                          kAlwaysFalse<std::integral_constant<bool, kHorner>>,
                      "this scheme reads boys/boys_coefficients_d_uniform_cheb_transposed.hpp: "
                      "include that header before boys/boys.hpp in the translation unit that names this scheme");
        return kDataOf<kFlatTransposedCoeffs>;
    }
}

// One group of four orders out of the transposed twin: the four orders' k-th coefficients
// are four consecutive doubles at a stride of one order count, so the fetch is a load where
// the interval-major form pays a load and a join per lane. The grid stores the shape its
// lane reads, which is what settles the choice the shipped tables' fetch has to weigh.
template <backend::MulAddRoute kMulAddRoute, OrdersScheme kScheme, int kDeg = 0>
__m256d TransposedGroup(const double* base, int l, int orders, int deg, __m256d tv) noexcept {
    const double* const groupBase = base + l;
    const auto coeff = [&](int k) {
        return _mm256_loadu_pd(groupBase + static_cast<std::ptrdiff_t>(k) * orders);
    };

    return GroupSumAtDegree<kMulAddRoute, kScheme, kDeg>(coeff, deg, tv);
}

// One interval's ladder, at a degree the caller fixes where it is a constant and at `deg`
// otherwise: kDeg = 0 is the runtime walk. The interval is the caller's, so the two forms
// differ in nothing but the coefficient walk.
template <backend::MulAddRoute kMulAddRoute, OrdersScheme kScheme, int kDeg>
void UniformOrdersAt(int nmax,
                     double* out,
                     std::size_t stride,
                     const double* base,
                     const double* rows,
                     int orderStride,
                     int deg,
                     double t) noexcept {
    const __m256d tv = _mm256_set1_pd(t);

    int l = 0;

    if (nmax >= 3)
    {
        for (; l + 3 <= nmax; l += 4)
        {
            // Every order is read at this interval's own stored degree, so the
            // group has no degree to take the largest of.
            StoreGroup(out,
                       l,
                       stride,
                       TransposedGroup<kMulAddRoute, kScheme, kDeg>(base, l, kFlatTwinRow,
                                                                   deg, tv));
        }
    }

    for (; l <= nmax; ++l)
    {
        out[static_cast<std::size_t>(l) * stride] = ScalarFit<kMulAddRoute, kScheme, kDeg>(
            rows + static_cast<std::ptrdiff_t>(l) * orderStride, deg, t);
    }
}

template <backend::MulAddRoute kMulAddRoute, OrdersScheme kScheme>
void UniformOrdersBody(int nmax, double x, double* out, std::size_t stride) noexcept {
    // The groups read the transposed twin and the tail the interval-major form: four orders'
    // coefficients are consecutive in one and one order's own are consecutive in the other.
    const double* const transposed =
        FlatTransposedCoeffTable<kScheme == OrdersScheme::kHorner>();
    const double* const table = FlatCoeffTable<kScheme == OrdersScheme::kHorner>();

    const FlatPoint at = FlatLocate(x);
    const int orderStride = kFlatDeg + 1;
    const double* const base = transposed + at.iv * static_cast<std::size_t>(kFlatTwinBlock);
    const double* const rows = table + at.block;

    // Every interval is fitted at the grid's one degree (FlatDegreesUniform), so the walk is the
    // constant-trip-count Horner at a constant stride and the runtime arm has no grid to serve:
    // the one arm below is the case the switch ran for this degree, at the same bits.
    UniformOrdersAt<kMulAddRoute, kScheme, kFlatDeg>(nmax, out, stride, base, rows, orderStride,
                                                     kFlatDeg, at.t);
}

// Four orders of one argument still share a register; what changes is where the coefficients
// come from. These pieces are cut per order, so at one argument the four lanes are routinely
// in four different pieces, of four different degrees: each lane's own piece is looked up
// and the four coefficients gathered from the four lanes' own offsets.

// One group's four lanes at one argument: their pieces' coefficient offsets,
// the argument mapped into each lane's own interval, and the largest of their
// certified degrees.
template <class Degrees>
void NarrowGeometry(int l,
                    double x,
                    Degrees degrees,
                    __m128i& offsets,
                    int& deg,
                    __m256d& tv) noexcept {
    alignas(32) double mapped[4];
    int off[4];
    int degs[4];

    for (int j = 0; j < 4; ++j)
    {
        const OrderPiece& piece = FindNarrowAPiece(l + j, x);
        const std::size_t flat = static_cast<std::size_t>(&piece - kDataOf<kNarrowAPieces>);
        off[j] = piece.offset;
        degs[j] = degrees.At(flat, piece.deg);
        // The shipped lane's own mapping, so a lane's value here is the value
        // its fit returns under the same summation; the interval is the lane's
        // own piece's, the narrow partition being cut per order.
        mapped[j] = std::fma(x - piece.a, 2.0 / (piece.b - piece.a), -1.0);
    }

    offsets = _mm_loadu_si128(reinterpret_cast<const __m128i*>(off));
    tv = _mm256_load_pd(mapped);

    deg = degs[0];

    for (int j = 1; j < 4; ++j)
    {
        deg = degs[j] > deg ? degs[j] : deg;
    }
}

// One vector of four orders from the narrow pieces, each lane fetched from its
// own piece's block: `offsets` holds the four lanes' coefficient offsets, so
// the gather at step k reads the k-th coefficient of each lane's own piece.
template <backend::MulAddRoute kMulAddRoute, OrdersScheme kScheme>
__m256d NarrowGroup(const double* table, __m128i offsets, int deg, __m256d tv) noexcept {
    const auto coeff = [&](int k) { return _mm256_i32gather_pd(table + k, offsets, 8); };

    if constexpr (kScheme == OrdersScheme::kHorner)
    {
        return HornerGathered<kMulAddRoute>(coeff, deg, tv);
    } else if constexpr (kScheme == OrdersScheme::kDirectSum)
    {
        return ChebyshevDirectSum<kMulAddRoute>(coeff, deg, tv);
    } else
    {
        return ClenshawSplitGathered<kMulAddRoute>(coeff, deg, tv);
    }
}

// The narrow partition's two stored forms; see ShippedCoeffTable.
template <bool kHorner>
const double* NarrowACoeffTable() noexcept {
    if constexpr (kHorner)
    {
        static_assert(kCoefficientGroupPresent<
                          DependentGroup<std::integral_constant<bool, kHorner>, NarrowMonoGroup>> ||
                          kAlwaysFalse<std::integral_constant<bool, kHorner>>,
                      "this scheme reads boys/boys_coefficients_d_narrow_mono.hpp: include that "
                      "header before boys/boys.hpp in the translation unit that names this scheme");
        return kDataOf<kNarrowAMonoCoeffs>;
    }
    if constexpr (!kHorner)
    {
        static_assert(kCoefficientGroupPresent<
                          DependentGroup<std::integral_constant<bool, kHorner>, NarrowChebGroup>> ||
                          kAlwaysFalse<std::integral_constant<bool, kHorner>>,
                      "this scheme reads boys/boys_coefficients_d_narrow_cheb.hpp: include that "
                      "header before boys/boys.hpp in the translation unit that names this scheme");
        return kDataOf<kNarrowACoeffs>;
    }
}

template <backend::MulAddRoute kMulAddRoute, OrdersScheme kScheme, class Degrees>
void NarrowOrdersBody(int nmax,
                      double x,
                      double* out,
                      std::size_t stride,
                      Degrees degrees) noexcept {
    const double* const table = NarrowACoeffTable<kScheme == OrdersScheme::kHorner>();

    int l = 0;

    if (nmax >= 3)
    {
        for (; l + 3 <= nmax; l += 4)
        {
            __m128i offsets{};
            int deg = 0;
            __m256d tv{};
            NarrowGeometry(l, x, degrees, offsets, deg, tv);
            StoreGroup(out, l, stride,
                       NarrowGroup<kMulAddRoute, kScheme>(table, offsets, deg, tv));
        }
    }

    for (; l <= nmax; ++l)
    {
        const OrderPiece& piece = FindNarrowAPiece(l, x);
        const std::size_t flat = static_cast<std::size_t>(&piece - kDataOf<kNarrowAPieces>);
        const double t = std::fma(x - piece.a, 2.0 / (piece.b - piece.a), -1.0);

        out[static_cast<std::size_t>(l) * stride] = ScalarFit<kMulAddRoute, kScheme>(
            table + piece.offset, degrees.At(flat, piece.deg), t);
    }
}

/// Whether the dispatches below name a summation for an enumerator of
/// OrdersScheme, in one place for both of them.
///
/// It exists beside those dispatches for the reason DevicePartitionName exists
/// beside the device rows: a switch whose last arm is merged with `default`
/// answers an enumerator it does not name with the body that arm holds, and the
/// body here - the certified split-Clenshaw sum - is a plausible one that
/// nothing distinguishes from the scheme the caller named. A fourth scheme
/// added to the enumeration and not named below would therefore be measured as
/// the certified scheme, silently, under its own name. The check at the end of
/// this block holds SchemeIsNamed, which is the map; what holds these dispatches
/// is gcc's and clang's -Wswitch, which fires on them because neither carries a
/// `default` arm, together with tools/check_enum_arms_covered.py, which is the
/// instrument that covers them where no such warning is emitted.
constexpr bool SchemeIsNamed(OrdersScheme scheme) noexcept {
    switch (scheme)
    {
    case OrdersScheme::kSplitClenshaw:
    case OrdersScheme::kDirectSum:
    case OrdersScheme::kHorner:
        return true;

    // The sentinel one past the last scheme, and not a scheme a caller can
    // name. It is named rather than left to a default arm: a default would
    // swallow the next scheme as quietly as it swallows this one.
    case OrdersScheme::kCount:
        break;
    }

    return false;
}

/// Whether SchemeIsNamed names every enumerator of OrdersScheme, read over the
/// enumeration's own count. A scheme added to the enumeration and not named
/// there falls through that switch's last return, this sees it, and the
/// assertion below stops the build - the omission is the error, rather than a
/// `default` arm quietly summing the certified scheme.
constexpr bool SchemesAllNamed() noexcept {
    for (int i = 0; i < static_cast<int>(OrdersScheme::kCount); ++i)
    {
        if (!SchemeIsNamed(static_cast<OrdersScheme>(i)))
        {
            return false;
        }
    }

    return true;
}

static_assert(SchemesAllNamed(),
              "an enumerator of OrdersScheme names no summation: name it in SchemeIsNamed "
              "(boys/boys_orders_lanes.hpp), in both dispatches of this file");

template <backend::MulAddRoute kMulAddRoute, bool kComposed>
void OrdersByScheme(OrdersScheme scheme, int nmax, double x, double* out, std::size_t stride) {
    const StoredDegree degrees{};

    switch (scheme)
    {
    case OrdersScheme::kDirectSum:
        OrdersBody<kMulAddRoute, OrdersScheme::kDirectSum, kComposed>(nmax, x, out, stride, degrees);
        return;

    case OrdersScheme::kHorner:
        OrdersBody<kMulAddRoute, OrdersScheme::kHorner, kComposed>(nmax, x, out, stride, degrees);
        return;

    // Named, so that a scheme added to the enumeration is this switch's
    // business rather than the fall-through's: the certified sum is what runs
    // below, and it is named here as the arm that takes it.
    case OrdersScheme::kSplitClenshaw:
        break;

    // The sentinel one past the last scheme, and not a scheme a caller can name.
    case OrdersScheme::kCount:
        break;
    }

    // The fallback: the certified split-Clenshaw sum. Every enumerator of OrdersScheme is an
    // arm above - SchemesAllNamed keeps that true - so a scheme a caller can name never arrives
    // here.
    OrdersBody<kMulAddRoute, OrdersScheme::kSplitClenshaw, kComposed>(nmax, x, out, stride, degrees);
}

// The other route's region-A fits are a numerator and a denominator Horner over the shipped
// pieces, in the same mapped argument, so the axis carries them with the shipped geometry and
// a different reading: two recurrences and one division. The mapped argument is the route's
// own form, 2(x - a)/(b - a) - 1, so every value below is the route's scalar value, bit for bit.

// The steps a lane does not take: all-ones where the lane's cut is below k.
// The cuts are small integers, so the comparison is exact in double lanes and
// the mask is a lane-sized one rather than a packed integer to be widened.
inline __m256d AboveCut(int k, __m256d cut) noexcept {
    return _mm256_cmp_pd(_mm256_set1_pd(static_cast<double>(k)), cut, _CMP_GT_OQ);
}

// The largest of four lanes' cut orders.
inline int LaneMax(const int* lanes) noexcept {
    int best = lanes[0];

    for (int j = 1; j < 4; ++j)
    {
        best = lanes[j] > best ? lanes[j] : best;
    }

    return best;
}

// Four orders' values from the stored pairs, each lane at its own cut. The mask is what
// makes one recurrence serve four different degrees: a lane's coefficients are live from its
// own cut down and zero above it, and a lane whose every step so far was masked off holds
// exactly zero. The gathers are clamped to each piece's stored degrees.
template <backend::MulAddRoute kMulAddRoute, class Pairs>
__m256d RationalGroupAt(const double* coeffs,
                        __m128i flat,
                        __m128i offset,
                        __m128i storedNum,
                        __m128i storedDen,
                        const Pairs& pairs,
                        __m256d tv) noexcept {
    const __m128i numCut = _mm_i32gather_epi32(pairs.num.data(), flat, 4);
    const __m128i denCut = _mm_i32gather_epi32(pairs.den.data(), flat, 4);
    const __m256d numCutD = _mm256_cvtepi32_pd(numCut);
    const __m256d denCutD = _mm256_cvtepi32_pd(denCut);
    int cutNum[4];
    int cutDen[4];
    _mm_storeu_si128(reinterpret_cast<__m128i*>(cutNum), numCut);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(cutDen), denCut);

    __m256d num = _mm256_setzero_pd();

    for (int k = LaneMax(cutNum); k >= 0; --k)
    {
        const __m128i idx = _mm_add_epi32(offset, _mm_min_epi32(_mm_set1_epi32(k), storedNum));
        const __m256d c = _mm256_i32gather_pd(coeffs, idx, 8);
        num = StepMulAdd<kMulAddRoute>(num, tv, _mm256_andnot_pd(AboveCut(k, numCutD), c));
    }

    // The denominator is stored above the piece's FULL numerator, so its coefficient j sits at
    // the stored numerator's degree plus j. A lane cut to no denominator at all keeps the zero
    // accumulator, which the closing multiply-add turns into exactly one.
    __m256d den = _mm256_setzero_pd();

    for (int k = LaneMax(cutDen); k >= 1; --k)
    {
        const __m128i idx = _mm_add_epi32(_mm_add_epi32(offset, storedNum),
                                         _mm_min_epi32(_mm_set1_epi32(k), storedDen));
        const __m256d c = _mm256_i32gather_pd(coeffs, idx, 8);
        den = StepMulAdd<kMulAddRoute>(den, tv, _mm256_andnot_pd(AboveCut(k, denCutD), c));
    }

    den = StepMulAdd<kMulAddRoute>(den, tv, _mm256_set1_pd(1.0));
    return _mm256_div_pd(num, den);
}

// One shipped-cover group: the four lanes' flat indices are derived from the
// group's first flat index and the table's stride.
template <backend::MulAddRoute kMulAddRoute, class Pairs>
__m256d RationalGroup(const double* coeffs,
                      std::size_t firstFlat,
                      int pieceStride,
                      int l,
                      const Pairs& pairs,
                      __m256d tv) noexcept {
    const __m128i flat = _mm_add_epi32(
        _mm_set1_epi32(static_cast<int>(firstFlat) + l * pieceStride),
        _mm_mullo_epi32(_mm_set_epi32(3, 2, 1, 0), _mm_set1_epi32(pieceStride)));

    return RationalGroupAt<kMulAddRoute>(coeffs,
                           flat,
                           _mm_i32gather_epi32(kDataOf<kRatAOffset>, flat, 4),
                           _mm_i32gather_epi32(kDataOf<kRatANumDeg>, flat, 4),
                           _mm_i32gather_epi32(kDataOf<kRatADenDeg>, flat, 4),
                           pairs,
                           tv);
}

// The rational route's region-A body: the shipped geometry and the route's own reading of
// the pairs, with the orders below their end of region A read by the shipped body's own group
// rule, so an order's value there does not depend on which route the policy names.
template <backend::MulAddRoute kMulAddRoute, EvalScheme kScheme, class Pairs, class Degrees>
void RationalOrdersBody(int nmax,
                        double x,
                        double* out,
                        std::size_t stride,
                        const Pairs& pairs,
                        Degrees degrees) noexcept {
    constexpr OrdersScheme kOrdersScheme = OrdersSchemeOf(kScheme);

    const double* const shippedTable = ShippedCoeffTable<kScheme == EvalScheme::kHorner>();
    const OrderPiece& piece = FindPiece(0, x);
    const int index = static_cast<int>(&piece - kDataOf<kPieces>) - kDataOf<kPieceStart>[0];
    const int orderStride = kDataOf<kPieces>[kDataOf<kPieceStart>[1] + index].offset - piece.offset;
    const int pieceStride = kDataOf<kPieceStart>[1] - kDataOf<kPieceStart>[0];
    const std::size_t firstFlat = static_cast<std::size_t>(kDataOf<kPieceStart>[0] + index);

    const double* const base = shippedTable + piece.offset;
    static_assert(
        kCoefficientGroupPresent<
            DependentGroup<std::integral_constant<EvalScheme, kScheme>, CoarseRatGroup>> ||
            kAlwaysFalse<std::integral_constant<EvalScheme, kScheme>>,
        "this route reads boys/boys_coefficients_d_coarse_rat.hpp: include that header "
        "in the translation unit that names this scheme");
    const double* const ratCoeffs = kDataOf<kRatACoeffs>;
    const double t = 2.0 * (x - piece.a) / (piece.b - piece.a) - 1.0;

    const __m128i step = _mm_set_epi32(3 * orderStride, 2 * orderStride, orderStride, 0);
    const __m256d tv = _mm256_set1_pd(t);

    // The order from which the route's own fits are what the lane reads: the
    // route hands an order over at that order's own end of region A, and the
    // ends are non-decreasing in the order, so the orders the route answers are
    // a prefix.
    int served = 0;

    while (served <= nmax && x >= kDataOf<kTierThresholds>[static_cast<std::size_t>(served)])
    {
        ++served;
    }

    const auto routeOrder = [&](int l) {
        const std::size_t flat = firstFlat + static_cast<std::size_t>(l) * pieceStride;
        return RationalPieceAtCut(flat, pairs.num[flat], pairs.den[flat], t);
    };

    const auto shippedOrder = [&](int l) {
        const std::size_t flat = firstFlat + static_cast<std::size_t>(l) * pieceStride;
        return ScalarFit<kMulAddRoute, kOrdersScheme>(
            base + static_cast<std::ptrdiff_t>(l) * orderStride,
            degrees.At(flat, piece.deg),
            t);
    };

    int l = 0;

    if (nmax >= 3)
    {
        for (; l + 3 <= nmax; l += 4)
        {
            const std::size_t flat = firstFlat + static_cast<std::size_t>(l) * pieceStride;

            if (l >= served)
            {
                // None of the four takes the route's fits: the whole group is
                // the shipped reading.
                StoreGroup(out,
                           l,
                           stride,
                           ShippedGroup<kMulAddRoute, kOrdersScheme, true>(
                               base,
                               l,
                               orderStride,
                               GroupDegree(degrees, flat, pieceStride, piece.deg),
                               step,
                               tv));
            } else if (l + 4 <= served)
            {
                StoreGroup(out, l, stride,
                           RationalGroup<kMulAddRoute>(
                               ratCoeffs, firstFlat, pieceStride, l, pairs, tv));
            } else
            {
                // The handover falls inside this group: one order at a time, in
                // the same two readings the whole-group rules above use.
                for (int j = 0; j < 4; ++j)
                {
                    out[static_cast<std::size_t>(l + j) * stride] =
                        (l + j < served) ? routeOrder(l + j) : shippedOrder(l + j);
                }
            }
        }
    }

    for (; l <= nmax; ++l)
    {
        out[static_cast<std::size_t>(l) * stride] =
            (l < served) ? routeOrder(l) : shippedOrder(l);
    }
}

// The same body over the narrow partition's own cover: a lane's piece, interval, coefficient
// offset and stored pair are its own piece's rather than a stride away from the group's first.
// The per-order rule is the body above's, unchanged.
template <backend::MulAddRoute kMulAddRoute, EvalScheme kScheme, class Pairs, class Degrees>
void NarrowRationalOrdersBody(int nmax,
                              double x,
                              double* out,
                              std::size_t stride,
                              const Pairs& pairs,
                              Degrees degrees) noexcept {
    constexpr OrdersScheme kOrdersScheme = OrdersSchemeOf(kScheme);

    const double* const table = NarrowACoeffTable<kScheme == EvalScheme::kHorner>();
    static_assert(
        kCoefficientGroupPresent<
            DependentGroup<std::integral_constant<EvalScheme, kScheme>, NarrowRatGroup>> ||
            kAlwaysFalse<std::integral_constant<EvalScheme, kScheme>>,
        "this route reads boys/boys_coefficients_d_narrow_rat.hpp: include that header "
        "in the translation unit that names this scheme");
    const double* const ratCoeffs = kDataOf<kNarrowRatACoeffs>;

    int served = 0;

    while (served <= nmax && x >= kDataOf<kTierThresholds>[static_cast<std::size_t>(served)])
    {
        ++served;
    }

    const auto narrowPiece = [&](int l) -> const OrderPiece& { return FindNarrowAPiece(l, x); };

    const auto routeOrder = [&](int l) {
        const OrderPiece& piece = narrowPiece(l);
        const std::size_t flat = static_cast<std::size_t>(&piece - kDataOf<kNarrowAPieces>);
        const double t = std::fma(x - piece.a, 2.0 / (piece.b - piece.a), -1.0);
        return RationalPieceNarrowAtCut(flat, pairs.num[flat], pairs.den[flat], t);
    };

    const auto partitionOrder = [&](int l) {
        const OrderPiece& piece = narrowPiece(l);
        const std::size_t flat = static_cast<std::size_t>(&piece - kDataOf<kNarrowAPieces>);
        const double t = std::fma(x - piece.a, 2.0 / (piece.b - piece.a), -1.0);
        return ScalarFit<kMulAddRoute, kOrdersScheme>(
            table + piece.offset, degrees.At(flat, piece.deg), t);
    };

    int l = 0;

    if (nmax >= 3)
    {
        for (; l + 3 <= nmax; l += 4)
        {
            if (l >= served)
            {
                // None of the four takes the route's pair: the whole group is
                // the narrow partition's own fit at the degrees the table carries.
                int deg = 0;
                __m128i offsets{};
                __m256d tv{};
                NarrowGeometry(l, x, degrees, offsets, deg, tv);
                StoreGroup(out, l, stride,
                           NarrowGroup<kMulAddRoute, kOrdersScheme>(table, offsets, deg, tv));
            } else if (l + 4 <= served)
            {
                alignas(32) int flatIdx[4];
                alignas(32) int off[4];
                alignas(32) int storedN[4];
                alignas(32) int storedD[4];
                alignas(32) double mapped[4];

                for (int j = 0; j < 4; ++j)
                {
                    const OrderPiece& piece = narrowPiece(l + j);
                    const std::size_t flat =
                        static_cast<std::size_t>(&piece - kDataOf<kNarrowAPieces>);

                    flatIdx[j] = static_cast<int>(flat);
                    off[j] = kDataOf<kNarrowRatAOffset>[flat];
                    storedN[j] = kDataOf<kNarrowRatANumDeg>[flat];
                    storedD[j] = kDataOf<kNarrowRatADenDeg>[flat];
                    mapped[j] = std::fma(x - piece.a, 2.0 / (piece.b - piece.a), -1.0);
                }

                StoreGroup(out,
                           l,
                           stride,
                           RationalGroupAt<kMulAddRoute>(
                               ratCoeffs,
                               _mm_loadu_si128(reinterpret_cast<const __m128i*>(flatIdx)),
                               _mm_loadu_si128(reinterpret_cast<const __m128i*>(off)),
                               _mm_loadu_si128(reinterpret_cast<const __m128i*>(storedN)),
                               _mm_loadu_si128(reinterpret_cast<const __m128i*>(storedD)),
                               pairs,
                               _mm256_load_pd(mapped)));
            } else
            {
                // The handover falls inside this group: one order at a time, in
                // the same two readings the whole-group rules above use.
                for (int j = 0; j < 4; ++j)
                {
                    out[static_cast<std::size_t>(l + j) * stride] =
                        (l + j < served) ? routeOrder(l + j) : partitionOrder(l + j);
                }
            }
        }
    }

    for (; l <= nmax; ++l)
    {
        out[static_cast<std::size_t>(l) * stride] =
            (l < served) ? routeOrder(l) : partitionOrder(l);
    }
}

// Whether the lane applies at this argument: inside the stored fits'
// interval, against a table that carries the lane's premise. The machine is not
// a question here: this body is reached only where the unit's flags carry it.
inline bool OrdersLaneApplies(double x) noexcept {
    return !(x >= kX0) && UniformPieces();
}

// The same question for the narrow partition's lane: the premise above's weaker
// form - the pieces need not share their edges, only their stored degree - and
// the same interval, the narrow partition tiling the same region A to kX0.
inline bool NarrowOrdersLaneApplies(double x) noexcept {
    return !(x >= kX0) && NarrowPiecesUniform();
}

// The certified scalar single lane at the policy the axis names: what the entry is outside the
// packed interval, on a host without the vector tier, and against a table that does not carry
// the lane's premise. The route, partition and form are the entry's own, so the fallback answers
// with the per-order lane's own policy.
template <EvalScheme kScheme,
          FitRoute kRoute,
          FitGranularity kGranularity,
          DivisionForm kForm>
void ScalarOrders(int nmax, double x, double* out, std::size_t stride) noexcept {
    using Policy = SeamPolicy<kRoute, kScheme, BoysBudget::kFloat, PackAxis::kArguments,
                              kGranularity, kForm>;

    // Past the fits one ladder replaces the per-order loop below: nmax steps where that loop pays
    // (nmax + 1)(nmax + 2) / 2. The join is the one the single-order lane recurses above: kFlatHi
    // on the grid and on the derived partitions alike, since the seed is re-fitted to that top.
    // Below it the orders are not one ladder, so the per-order call stands.
    const bool aboveFits = (kGranularity == FitGranularity::kUniform)
                               ? x > detail::kFlatHi
                               : x >= detail::kFlatHi;

    if (aboveFits)
    {
        BoysAllNBodyRegionC<kForm>(nmax, x, stride, out);
        return;
    }

    for (int l = 0; l <= nmax; ++l)
    {
        out[static_cast<std::size_t>(l) * stride] = BoysSingle<Policy>(l, x);
    }
}

// Eight orders to a register: every order's float region-A cover is its own - order 0 is cut
// into two pieces where order 14 is cut into three - so the offset from one lane's coefficients
// to the next is not a stride. What the eight lanes share is the degree the group is summed AT,
// and a lane cut below it reads zeros above its cut, the state its own summation would start from.

// The steps a lane does not take: all-ones where k is above the lane's own
// degree.
inline __m256 AboveDegreeF32(int k, __m256 deg) noexcept {
    return _mm256_cmp_ps(_mm256_set1_ps(static_cast<float>(k)), deg, _CMP_GT_OQ);
}

// One group of eight orders' geometry at one argument: where each lane's coefficients begin,
// the degree it is read at, and its mapped argument. A lane's base and its stored degree
// bound the fetch's index.
struct F32Group {
    const float* table;
    std::int32_t base[8];
    std::int32_t stored[8];
    // A group is a stack local, so this array lands wherever the frame puts it
    // and not necessarily on a 32-byte boundary: the load that reads it is the
    // unaligned one, as the argument member's is.
    std::int32_t degree[8];
    float t[8];
    int degMax;
    bool uniform;
};

// The coefficient bases and mapped arguments a group of eight orders is read at.
// Eight scalar piece lookups per group is the price: the double lane's shared cover
// makes its index a stride it can step, this cover does not.
template <class Degrees>
F32Group BuildF32Group(const float* table, int l, float x, Degrees degrees) noexcept {
    F32Group group{table, {}, {}, {}, {}, 0, true};

    for (int j = 0; j < 8; ++j)
    {
        const f32::OrderPiece& piece = FindPieceF32(l + j, x);
        const auto flat = static_cast<std::size_t>(&piece - kDataOf<f32::kPieces>);

        group.base[j] = piece.offset;
        group.stored[j] = piece.deg;
        group.degree[j] = degrees.At(flat, piece.deg);
        group.t[j] = 2.0f * (x - piece.a) / (piece.b - piece.a) - 1.0f;
        group.degMax = group.degree[j] > group.degMax ? group.degree[j] : group.degMax;
    }

    for (int j = 0; j < 8; ++j)
    {
        group.uniform = group.uniform && group.degree[j] == group.degMax;
    }

    return group;
}

// The float lane's narrow pieces are cut per order too, so each of the eight lanes looks its
// own piece up and the fetch has no stride to share. It needs the premise the double lane's
// narrow body states: every piece stored to the same degree.
inline bool NarrowPiecesShareDegreeF32() noexcept {
    for (const f32::OrderPiece& piece : f32::kNarrowAPiecesF32)
    {
        if (piece.deg != f32::kNarrowADegF32)
        {
            return false;
        }
    }

    return true;
}

inline bool NarrowPiecesUniformF32() noexcept {
    static const bool uniform = NarrowPiecesShareDegreeF32();
    return uniform;
}

// The same for the narrow pieces: the shipped group's own shape and its own
// eight scalar lookups, over the other piece table.
template <class Degrees>
F32Group BuildF32NarrowGroup(const float* table, int l, float x, Degrees degrees) noexcept {
    F32Group group{table, {}, {}, {}, {}, 0, true};

    for (int j = 0; j < 8; ++j)
    {
        const f32::OrderPiece& piece = FindNarrowPieceF32(l + j, x);
        const auto flat = static_cast<std::size_t>(&piece - kDataOf<f32::kNarrowAPiecesF32>);

        group.base[j] = piece.offset;
        group.stored[j] = piece.deg;
        group.degree[j] = degrees.At(flat, piece.deg);
        group.t[j] = 2.0f * (x - piece.a) / (piece.b - piece.a) - 1.0f;
        group.degMax = group.degree[j] > group.degMax ? group.degree[j] : group.degMax;
    }

    for (int j = 0; j < 8; ++j)
    {
        group.uniform = group.uniform && group.degree[j] == group.degMax;
    }

    return group;
}

// The eight orders' k-th coefficients, each lane read at the lower of k and its own stored
// degree so a lane already cut off cannot read past its piece, and zeroed where k is above the
// degree it is read at. Two ways to fetch, for the reason the double lane's give.
template <bool kComposed>
__m256 F32Coefficients(const F32Group& group, int k) noexcept {
    if (group.uniform)
    {
        if constexpr (kComposed)
        {
            return _mm256_set_ps(group.table[group.base[7] + k],
                                 group.table[group.base[6] + k],
                                 group.table[group.base[5] + k],
                                 group.table[group.base[4] + k],
                                 group.table[group.base[3] + k],
                                 group.table[group.base[2] + k],
                                 group.table[group.base[1] + k],
                                 group.table[group.base[0] + k]);
        } else
        {
            return _mm256_i32gather_ps(
                group.table,
                _mm256_set_epi32(group.base[7] + k,
                                 group.base[6] + k,
                                 group.base[5] + k,
                                 group.base[4] + k,
                                 group.base[3] + k,
                                 group.base[2] + k,
                                 group.base[1] + k,
                                 group.base[0] + k),
                4);
        }
    }

    alignas(32) std::int32_t index[8];

    for (int j = 0; j < 8; ++j)
    {
        index[j] = group.base[j] + (k < group.stored[j] ? k : group.stored[j]);
    }

    const __m256 c =
        kComposed ? _mm256_set_ps(group.table[index[7]],
                                  group.table[index[6]],
                                  group.table[index[5]],
                                  group.table[index[4]],
                                  group.table[index[3]],
                                  group.table[index[2]],
                                  group.table[index[1]],
                                  group.table[index[0]])
                  : _mm256_i32gather_ps(group.table,
                                        _mm256_load_si256(reinterpret_cast<const __m256i*>(index)),
                                        4);
    const __m256 deg = _mm256_cvtepi32_ps(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(group.degree)));

    return _mm256_andnot_ps(AboveDegreeF32(k, deg), c);
}

// The same fetch for the scalar tail, where the eight lanes are one order: the
// tail runs the vector body rather than the library's scalar one, so its values
// are this lane's at whatever degree it was handed.
struct BroadcastCoefficientsF32 {
    const float* table;
    int base;

    __m256 operator()(int k) const noexcept { return _mm256_set1_ps(table[base + k]); }
};

// Split Clenshaw, transcribed from boys_impl.hpp's ClenshawSplit onto per-lane
// coefficients: same steps, same order, same fused operations, so a lane's
// value is that order's single-precision value at the same degree, bit for bit.
template <backend::MulAddRoute kMulAddRoute, class C>
__m256 ClenshawSplitF32(C coeff, int deg, __m256 t) noexcept {
    if (deg == 0)
    {
        return coeff(0);
    }

    if (deg == 1)
    {
        return StepMulAdd<kMulAddRoute>(t, coeff(1), coeff(0));
    }

    const __m256 v =
        StepMulAdd<kMulAddRoute>(_mm256_set1_ps(2.0f), _mm256_mul_ps(t, t), _mm256_set1_ps(-1.0f));
    const __m256 twoV = _mm256_add_ps(v, v);

    if (deg == 2)
    {
        return StepMulAdd<kMulAddRoute>(t, coeff(1),
                                        StepMulAdd<kMulAddRoute>(v, coeff(2), coeff(0)));
    }

    assert(deg >= 4);

    const int m = deg / 2;
    const int mo = (deg + 1) / 2;
    __m256 b1 = coeff(2 * m);
    __m256 b2 = _mm256_setzero_ps();

    for (int k = m - 1; k >= 1; --k)
    {
        const __m256 b0 = StepMulAdd<kMulAddRoute>(twoV, b1, _mm256_sub_ps(coeff(2 * k), b2));
        b2 = b1;
        b1 = b0;
    }

    const __m256 even = StepMulAdd<kMulAddRoute>(v, b1, _mm256_sub_ps(coeff(0), b2));

    __m256 o1 = coeff(2 * mo - 1);
    __m256 o2 = _mm256_setzero_ps();

    for (int k = mo - 2; k >= 1; --k)
    {
        const __m256 o0 = StepMulAdd<kMulAddRoute>(twoV, o1, _mm256_sub_ps(coeff(2 * k + 1), o2));
        o2 = o1;
        o1 = o0;
    }

    const __m256 odd = StepMulAdd<kMulAddRoute>(
        _mm256_sub_ps(twoV, _mm256_set1_ps(1.0f)), o1, _mm256_sub_ps(coeff(1), o2));
    return StepMulAdd<kMulAddRoute>(t, odd, even);
}

// The direct sum; see ChebyshevDirectSum for what it is and why the shape suits
// this axis.
template <backend::MulAddRoute kMulAddRoute, class C>
__m256 ChebyshevDirectSumF32(C coeff, int deg, __m256 t) noexcept {
    if (deg == 0)
    {
        return coeff(0);
    }

    __m256 sum = StepMulAdd<kMulAddRoute>(t, coeff(1), coeff(0));

    if (deg == 1)
    {
        return sum;
    }

    const __m256 twoT = _mm256_add_ps(t, t);
    __m256 prev = _mm256_set1_ps(1.0f); // T_0
    __m256 cur = t; // T_1

    for (int k = 2; k <= deg; ++k)
    {
        const __m256 next = StepMulSub<kMulAddRoute>(twoT, cur, prev);
        sum = StepMulAdd<kMulAddRoute>(coeff(k), next, sum);
        prev = cur;
        cur = next;
    }

    return sum;
}

// Horner over the monomial form of the fit, transcribed from HornerMono onto
// per-lane coefficients.
template <backend::MulAddRoute kMulAddRoute, class C>
__m256 HornerGatheredF32(C coeff, int deg, __m256 t) noexcept {
    __m256 acc = coeff(deg);

    for (int k = deg - 1; k >= 0; --k)
    {
        acc = StepMulAdd<kMulAddRoute>(acc, t, coeff(k));
    }

    return acc;
}

// One order's fit at one argument, in the group's own arithmetic: the body the
// scalar tail runs so that its values are the vector's.
template <backend::MulAddRoute kMulAddRoute, OrdersScheme kScheme>
float F32ScalarFit(const float* table, int base, int deg, float t) noexcept {
    const BroadcastCoefficientsF32 coeff{table, base};
    const __m256 tv = _mm256_set1_ps(t);
    alignas(32) float lanes[8];

    if constexpr (kScheme == OrdersScheme::kHorner)
    {
        _mm256_store_ps(lanes, HornerGatheredF32<kMulAddRoute>(coeff, deg, tv));
    } else if constexpr (kScheme == OrdersScheme::kDirectSum)
    {
        _mm256_store_ps(lanes, ChebyshevDirectSumF32<kMulAddRoute>(coeff, deg, tv));
    } else
    {
        _mm256_store_ps(lanes, ClenshawSplitF32<kMulAddRoute>(coeff, deg, tv));
    }

    return lanes[0];
}

// One vector of eight orders' values from a polynomial table, at the group's
// largest degree, every lane masked to its own.
template <backend::MulAddRoute kMulAddRoute, OrdersScheme kScheme, bool kComposed>
__m256 F32ShippedGroup(const F32Group& group) noexcept {
    const auto coeff = [&](int k) { return F32Coefficients<kComposed>(group, k); };
    const __m256 tv = _mm256_loadu_ps(group.t);

    if constexpr (kScheme == OrdersScheme::kHorner)
    {
        return HornerGatheredF32<kMulAddRoute>(coeff, group.degMax, tv);
    } else if constexpr (kScheme == OrdersScheme::kDirectSum)
    {
        return ChebyshevDirectSumF32<kMulAddRoute>(coeff, group.degMax, tv);
    } else
    {
        return ClenshawSplitF32<kMulAddRoute>(coeff, group.degMax, tv);
    }
}

// The reference reading: every stored fit at its own stored degree.
struct F32StoredDegree {
    static int At(std::size_t, int stored) noexcept { return stored; }
};

// A stored reading: every stored fit at the degree the truncation criterion
// certifies for that fit's piece, flat over the float lane's piece table.
template <typename Table>
struct F32RungDegree {
    const Table& table;

    int At(std::size_t flat, int stored) const noexcept {
        static_cast<void>(stored);
        return table[flat];
    }
};

// The float partition's two stored forms; see ShippedCoeffTable.
template <bool kHorner>
const float* F32ShippedCoeffTable() noexcept {
    if constexpr (kHorner)
    {
        static_assert(
            kCoefficientGroupPresent<
                DependentGroup<std::integral_constant<bool, kHorner>, F32CoarseMonoGroup>> ||
                kAlwaysFalse<std::integral_constant<bool, kHorner>>,
            "this scheme reads boys/boys_coefficients_f32_coarse_mono.hpp: include that "
            "header before boys/boys.hpp in the translation unit that names this scheme");
        return kDataOf<f32::kMonoCoeffs>;
    }
    if constexpr (!kHorner)
    {
        static_assert(
            kCoefficientGroupPresent<
                DependentGroup<std::integral_constant<bool, kHorner>, F32CoarseChebGroup>> ||
                kAlwaysFalse<std::integral_constant<bool, kHorner>>,
            "this scheme reads boys/boys_coefficients_f32_coarse_cheb.hpp: include that "
            "header before boys/boys.hpp in the translation unit that names this scheme");
        return kDataOf<f32::kCoeffs>;
    }
}

template <bool kHorner>
const float* F32NarrowACoeffTable() noexcept {
    if constexpr (kHorner)
    {
        static_assert(
            kCoefficientGroupPresent<
                DependentGroup<std::integral_constant<bool, kHorner>, F32NarrowMonoGroup>> ||
                kAlwaysFalse<std::integral_constant<bool, kHorner>>,
            "this scheme reads boys/boys_coefficients_f32_narrow_mono.hpp: include that "
            "header before boys/boys.hpp in the translation unit that names this scheme");
        return kDataOf<f32::kNarrowAMonoCoeffsF32>;
    }
    if constexpr (!kHorner)
    {
        static_assert(
            kCoefficientGroupPresent<
                DependentGroup<std::integral_constant<bool, kHorner>, F32NarrowChebGroup>> ||
                kAlwaysFalse<std::integral_constant<bool, kHorner>>,
            "this scheme reads boys/boys_coefficients_f32_narrow_cheb.hpp: include that "
            "header before boys/boys.hpp in the translation unit that names this scheme");
        return kDataOf<f32::kNarrowACoeffsF32>;
    }
}

template <backend::MulAddRoute kMulAddRoute, OrdersScheme kScheme, bool kComposed, class Degrees>
void F32OrdersBody(int nmax, float x, float* out, Degrees degrees) noexcept {
    const float* const table = F32ShippedCoeffTable<kScheme == OrdersScheme::kHorner>();

    int l = 0;

    for (; l + 8 <= nmax + 1; l += 8)
    {
        _mm256_storeu_ps(
            out + l,
            F32ShippedGroup<kMulAddRoute, kScheme, kComposed>(BuildF32Group(table, l, x, degrees)));
    }

    for (; l <= nmax; ++l)
    {
        const f32::OrderPiece& piece = FindPieceF32(l, x);
        const auto flat = static_cast<std::size_t>(&piece - kDataOf<f32::kPieces>);

        out[l] = F32ScalarFit<kMulAddRoute, kScheme>(
            table, piece.offset, degrees.At(flat, piece.deg),
            2.0f * (x - piece.a) / (piece.b - piece.a) - 1.0f);
    }
}

// The shipped body's shape over the narrow pieces, whose fit is the narrow table's
// rather than the shipped one's. The degrees are this partition's own table for the
// same reason: a cut degree is certified against the coefficients it is cut from.
template <backend::MulAddRoute kMulAddRoute, OrdersScheme kScheme, bool kComposed, class Degrees>
void F32NarrowOrdersBody(int nmax, float x, float* out, Degrees degrees) noexcept {
    const float* const table =
        F32NarrowACoeffTable<kScheme == OrdersScheme::kHorner>();

    int l = 0;

    for (; l + 8 <= nmax + 1; l += 8)
    {
        _mm256_storeu_ps(
            out + l,
            F32ShippedGroup<kMulAddRoute, kScheme, kComposed>(
                BuildF32NarrowGroup(table, l, x, degrees)));
    }

    for (; l <= nmax; ++l)
    {
        const f32::OrderPiece& piece = FindNarrowPieceF32(l, x);
        const auto flat = static_cast<std::size_t>(&piece - kDataOf<f32::kNarrowAPiecesF32>);

        out[l] = F32ScalarFit<kMulAddRoute, kScheme>(
            table, piece.offset, degrees.At(flat, piece.deg),
            2.0f * (x - piece.a) / (piece.b - piece.a) - 1.0f);
    }
}

// The route's float region-A fits are a numerator and a denominator over the route's own
// pieces, read by Horner in the route's mapped argument. Over the whole of this lane's region A
// every order is the route's own value - no per-order handover. The denominator sits above the
// piece's FULL numerator, so a lane's index is its own numerator degree plus j.

// One group of eight orders' rational geometry at one argument.
struct F32RatGroup {
    std::int32_t base[8];
    std::int32_t storednum[8];
    std::int32_t numdeg[8];
    std::int32_t dendeg[8];
    float t[8];
    int numMax;
    int denMax;
};

// The pair a lane reads: the stored degrees - every stored fit read whole.
struct F32StoredPairs {
    static int Num(std::size_t, int stored) noexcept { return stored; }
    static int Den(std::size_t, int stored) noexcept { return stored; }
};

// A stored reading: the pair the pair criterion certifies for that piece, flat over
// the rational cover's piece table.
template <typename Pairs>
struct F32RungPairs {
    const Pairs& pairs;

    int Num(std::size_t flat, int /*stored*/) const noexcept { return pairs.num[flat]; }
    int Den(std::size_t flat, int /*stored*/) const noexcept { return pairs.den[flat]; }
};

template <class CutPairs>
F32RatGroup BuildF32RatGroup(int l, float x, CutPairs cuts) noexcept {
    F32RatGroup group{{}, {}, {}, {}, {}, 0, 0};

    for (int j = 0; j < 8; ++j)
    {
        const f32::RatPiece& piece = FindRatPieceF32(l + j, x);
        const std::size_t flat = static_cast<std::size_t>(&piece - kDataOf<f32::kRatAPieces>);

        group.base[j] = piece.offset;
        group.storednum[j] = piece.numdeg;

        // The cut keeps the low-order terms of both parts. The numerator's array begins at zero, so a
        // lane's top coefficient is its cut's own; the denominator's begins at the piece's FULL
        // numerator, so its top coefficient is the smaller of the cut and the stored denominator degree.
        const int numDeg = cuts.Num(flat, piece.numdeg);
        const int denDeg = cuts.Den(flat, piece.dendeg);

        group.numdeg[j] = numDeg;
        group.dendeg[j] = denDeg < piece.dendeg ? denDeg : piece.dendeg;
        group.t[j] = 2.0f * (x - piece.a) / (piece.b - piece.a) - 1.0f;
        group.numMax = numDeg > group.numMax ? numDeg : group.numMax;
        group.denMax = group.dendeg[j] > group.denMax ? group.dendeg[j] : group.denMax;
    }

    return group;
}

// The same group over the narrow cover: the lookup and offsets are the narrow table's, the
// degrees and mapped arguments the shipped group's. The cut is this partition's own, read
// from the pair table the per-order lane reads for it, so both lanes answer a piece at the same
// pair.
template <class CutPairs>
F32RatGroup BuildF32NarrowRatGroup(int l, float x, CutPairs cuts) noexcept {
    F32RatGroup group{{}, {}, {}, {}, {}, 0, 0};

    for (int j = 0; j < 8; ++j)
    {
        const f32::RatPiece& piece = FindNarrowRatPieceF32(l + j, x);
        const std::size_t flat =
            static_cast<std::size_t>(&piece - kDataOf<f32::kNarrowRatAPiecesF32>);

        group.base[j] = piece.offset;
        group.storednum[j] = piece.numdeg;

        // The cut keeps the low-order terms of both parts, as over the shipped cover: the numerator's
        // array begins at zero and the denominator's at the piece's FULL numerator, so its top
        // coefficient is the smaller of the cut and the stored denominator degree.
        const int numDeg = cuts.Num(flat, piece.numdeg);
        const int denDeg = cuts.Den(flat, piece.dendeg);

        group.numdeg[j] = numDeg;
        group.dendeg[j] = denDeg < piece.dendeg ? denDeg : piece.dendeg;
        group.t[j] = 2.0f * (x - piece.a) / (piece.b - piece.a) - 1.0f;
        group.numMax = numDeg > group.numMax ? numDeg : group.numMax;
        group.denMax = group.dendeg[j] > group.denMax ? group.dendeg[j] : group.denMax;
    }

    return group;
}

// The eight orders' k-th coefficient of one part of the pair, read as a Horner array that begins
// at each lane's own `shift` into its piece: the index is clamped to the lane's stored degree so a
// masked lane stays inside its piece, and the value is zeroed above the degree it is read at.
// Inline like every body on this path: each unit carries its own copy, and the link would see two.
inline __m256 F32RatCoefficients(const float* coeffs,
                          const std::int32_t* base,
                          const std::int32_t* shift,
                          const std::int32_t* stored,
                          int k) noexcept {
    alignas(32) float c[8];

    for (int j = 0; j < 8; ++j)
    {
        const int m = k < stored[j] ? k : stored[j];
        c[j] = (k > stored[j]) ? 0.0f : coeffs[base[j] + shift[j] + m];
    }

    return _mm256_load_ps(c);
}

// Eight orders' values from the stored pairs, each lane at its own degrees. The mask is what
// makes one recurrence serve eight different pairs: a lane's coefficients are live down to its
// own degree and zero above it, and a lane whose every step was masked off still holds exactly
// zero.
template <backend::MulAddRoute kMulAddRoute>
__m256 F32RationalGroup(const F32RatGroup& group, const float* coeffs) noexcept {
    const __m256 tv = _mm256_loadu_ps(group.t);
    const std::int32_t kNumShift[8] = {};

    __m256 num = _mm256_setzero_ps();

    for (int k = group.numMax; k >= 0; --k)
    {
        num = StepMulAdd<kMulAddRoute>(
            num, tv, F32RatCoefficients(coeffs, group.base, kNumShift, group.numdeg, k));
    }

    // The denominator is stored above the piece's full numerator, so its
    // Horner array begins at the lane's own numerator degree plus one and runs
    // to its own denominator degree less one.
    alignas(32) std::int32_t denShift[8];
    alignas(32) std::int32_t denStored[8];

    for (int j = 0; j < 8; ++j)
    {
        denShift[j] = group.storednum[j] + 1;
        denStored[j] = group.dendeg[j] - 1;
    }

    __m256 den = _mm256_setzero_ps();

    for (int k = group.denMax - 1; k >= 0; --k)
    {
        den = StepMulAdd<kMulAddRoute>(
            den, tv, F32RatCoefficients(coeffs, group.base, denShift, denStored, k));
    }

    den = StepMulAdd<kMulAddRoute>(den, tv, _mm256_set1_ps(1.0f));
    return _mm256_div_ps(num, den);
}

// The route's region-A body on this axis: eight orders to a vector and a scalar
// tail in the group's own arithmetic - the route's own cut reading, so the
// tail's value is the vector's for the lane it stands for.
template <backend::MulAddRoute kMulAddRoute, class CutPairs>
void F32RationalBody(int nmax, float x, float* out, CutPairs cuts) noexcept {
    static_assert(kCoefficientGroupPresent<DependentGroup<CutPairs, F32CoarseRatGroup>> ||
                      kAlwaysFalse<CutPairs>,
                  "this route reads boys/boys_coefficients_f32_coarse_rat.hpp: include that "
                  "header before boys/boys.hpp in the translation unit that names this route");
    int l = 0;

    for (; l + 8 <= nmax + 1; l += 8)
    {
        _mm256_storeu_ps(
            out + l,
            F32RationalGroup<kMulAddRoute>(BuildF32RatGroup(l, x, cuts), kDataOf<f32::kRatACoeffs>));
    }

    for (; l <= nmax; ++l)
    {
        const f32::RatPiece& piece = FindRatPieceF32(l, x);
        const std::size_t index = static_cast<std::size_t>(&piece - kDataOf<f32::kRatAPieces>);
        const float t = 2.0f * (x - piece.a) / (piece.b - piece.a) - 1.0f;

        // The partition is the one this body's table is: the tail reads the
        // piece the shipped lookup above returned, out of the array the group
        // loop hands the vector reader.
        out[l] = RationalPieceF32AtCut<FitGranularity::kCoarsest>(
            index, cuts.Num(index, piece.numdeg), cuts.Den(index, piece.dendeg), t);
    }
}

// The shipped body above, reading the family's own cover: what changes is which piece
// table the lanes look their piece up in, which coefficient array the offsets index and
// which pair table the cut is read from. The tail is the shipped body's too, at
// this partition's own table, so its value is the group reader's for the same lane.
template <backend::MulAddRoute kMulAddRoute, class CutPairs>
void F32NarrowRationalBody(int nmax, float x, float* out, CutPairs cuts) noexcept {
    static_assert(kCoefficientGroupPresent<DependentGroup<CutPairs, F32NarrowRatGroup>> ||
                      kAlwaysFalse<CutPairs>,
                  "this route reads boys/boys_coefficients_f32_narrow_rat.hpp: include that "
                  "header before boys/boys.hpp in the translation unit that names this route");
    int l = 0;

    for (; l + 8 <= nmax + 1; l += 8)
    {
        _mm256_storeu_ps(out + l,
                         F32RationalGroup<kMulAddRoute>(BuildF32NarrowRatGroup(l, x, cuts),
                                                        kDataOf<f32::kNarrowRatACoeffsF32>));
    }

    for (; l <= nmax; ++l)
    {
        const f32::RatPiece& piece = FindNarrowRatPieceF32(l, x);
        const std::size_t index =
            static_cast<std::size_t>(&piece - kDataOf<f32::kNarrowRatAPiecesF32>);
        const float t = 2.0f * (x - piece.a) / (piece.b - piece.a) - 1.0f;

        out[l] = RationalPieceF32AtCut<FitGranularity::kNarrow>(
            index, cuts.Num(index, piece.numdeg), cuts.Den(index, piece.dendeg), t);
    }
}

// Whether the lane applies at this argument: inside the stored fits' interval.
// The double lane's third condition - a table whose pieces share their shape -
// is the premise this lane does not need.
inline bool F32OrdersLaneApplies(float x) noexcept {
    return !(x >= static_cast<float>(kX0));
}

// The certified scalar single lane at the default policy: what the measurement entries
// answer outside the packed interval and on a host without the vector tier.
inline void F32ScalarOrdersDefault(int nmax, float x, float* out) noexcept {
    for (int l = 0; l <= nmax; ++l)
    {
        out[l] = BoysSingleF32<>(l, x);
    }
}

// The certified scalar single lane at the policy the axis names: what the public entry answers
// outside its own interval and on a host without the vector tier. The division form is the
// entry's own, because the across-orders body divides nowhere and the form reaches this lane.
template <EvalScheme kScheme, FitRoute kRoute, BoysBudget kBudget,
          FitGranularity kGranularity = kDefaultFitGranularity,
          DivisionForm kForm = kDefaultDivisionForm>
void F32ScalarOrders(int nmax, float x, float* out) noexcept {
    using Policy =
        SeamPolicy<kRoute, kScheme, kBudget, PackAxis::kArguments, kGranularity, kForm>;

    for (int l = 0; l <= nmax; ++l)
    {
        out[l] = BoysSingleF32<Policy>(l, x);
    }
}

// The zero the library states in closed form, and the fallback outside the
// lane's domain, for the measurement entries: both are shared by the two fetch
// entries above.
inline bool F32OrdersShortcut(int nmax, float x, float* out) noexcept {
    assert(nmax >= 0 && nmax <= kMaxBoysOrder);
    assert(x >= 0.0f);

    if (x == 0.0f)
    {
        for (int l = 0; l <= nmax; ++l)
        {
            out[l] = 1.0f / (2.0f * static_cast<float>(l) + 1.0f);
        }

        return true;
    }

    if (!F32OrdersLaneApplies(x))
    {
        F32ScalarOrdersDefault(nmax, x, out);
        return true;
    }

    return false;
}

template <backend::MulAddRoute kMulAddRoute, bool kComposed>
void F32OrdersByRoute(OrdersScheme scheme, FitRoute route, int nmax, float x, float* out) noexcept {
    if (route == FitRoute::kRationalMinimax)
    {
        F32RationalBody<kMulAddRoute>(nmax, x, out, F32StoredPairs{});
        return;
    }

    switch (scheme)
    {
    case OrdersScheme::kDirectSum:
        F32OrdersBody<kMulAddRoute, OrdersScheme::kDirectSum, kComposed>(nmax, x, out,
                                                                        F32StoredDegree{});
        return;

    case OrdersScheme::kHorner:
        F32OrdersBody<kMulAddRoute, OrdersScheme::kHorner, kComposed>(nmax, x, out,
                                                                     F32StoredDegree{});
        return;

    // Named, so that a scheme added to the enumeration is this switch's
    // business rather than the fall-through's: the certified sum is what runs
    // below, and it is named here as the arm that takes it.
    case OrdersScheme::kSplitClenshaw:
        break;

    // The sentinel one past the last scheme, and not a scheme a caller can name.
    case OrdersScheme::kCount:
        break;
    }

    // The fallback: the certified split-Clenshaw sum of this lane's own width. Every enumerator of
    // OrdersScheme is an arm above - SchemesAllNamed keeps that true - so a scheme a caller can
    // name never arrives here.
    F32OrdersBody<kMulAddRoute, OrdersScheme::kSplitClenshaw, kComposed>(nmax, x, out,
                                                                        F32StoredDegree{});
}

// The float engines' entry on the orders axis (boys_impl.hpp): scheme, route, budget,
// partition and division form, each a template argument. The division form selects
// nothing this body evaluates, so it is threaded to the scalar single lane the fallbacks hand
// their orders to. kF32Composed picks the fetch, the two being the same lane value for value.
constexpr bool kF32Composed = false;

template <EvalScheme kScheme, FitRoute kRoute, BoysBudget kBudget,
          FitGranularity kGranularity, DivisionForm kForm>
void BoysAllOrdersF32Packed(int nmax, float x, float* out) noexcept {
    static_assert(kRoute == FitRoute::kChebyshev || kRoute == FitRoute::kRationalMinimax,
                  "a policy naming a route outside the FitRoute enumeration is not one this "
                  "library serves: name FitRoute::kChebyshev or FitRoute::kRationalMinimax");
    assert(nmax >= 0 && nmax <= kMaxBoysOrder);
    assert(x >= 0.0f);
    assert(out != nullptr);

    if constexpr (kGranularity == FitGranularity::kUniform)
    {
        // The fixed grid: its cells are fitted per order with no recurrence to enter and no stride for
        // a gather to step, so the ladder this lane carries is the scalar body the arguments axis reads.
        // No stored table is read here and the route picks the fit rather than the lane. Branches of
        // one `if constexpr`, not an early return: this build refuses the unreachable-code warning.
        if constexpr (kRoute == FitRoute::kRationalMinimax)
        {
            F32ScalarOrders<kScheme, kRoute, kBudget, kGranularity, kForm>(
                nmax, x, out);

            return;
        }
        else
        {
            if (x == 0.0f)
            {
                for (int l = 0; l <= nmax; ++l)
                {
                    out[l] = 1.0f / (2.0f * static_cast<float>(l) + 1.0f);
                }

                return;
            }

            if (x >= detail::f32::kFlatHiF32)
            {
                // Past the grid. This lane's join is inside region B rather than above
                // it, so what answers here is the entry's own region path at the
                // partition the caller named - the region-B seed and, past kX1, the
                // asymptotic - not a second fit under the uniform name.
                F32ScalarOrders<kScheme, kRoute, kBudget, kGranularity, kForm>(nmax, x, out);

                return;
            }

            UniformAllOrdersF32<boys::SeamPolicy<kRoute, kScheme, kBudget, PackAxis::kOrders,
                                                 kGranularity, kForm>>(nmax, x, out);

            return;
        }
    } else if constexpr (kRoute == FitRoute::kChebyshev &&
                         kGranularity == FitGranularity::kCoarsest)
    {
        // The shipped route on the shipped partition has a body of its own: the same body the
        // measurement entries above run, the budget inert because the region-A seed is the double
        // lane's. The partition is in the condition because this body reads the shipped table.
        if (x == 0.0f)
        {
            for (int l = 0; l <= nmax; ++l)
            {
                out[l] = 1.0f / (2.0f * static_cast<float>(l) + 1.0f);
            }

            return;
        }

        // Past the interval, and on a host without the vector tier, the entry is the
        // certified scalar single lane at the scheme, route, budget and partition the
        // caller named, one order at a time. The partition is spelled and not left to
        // the default: this branch is the shipped partition's.
        if (!F32OrdersLaneApplies(x))
        {
            F32ScalarOrders<kScheme, kRoute, kBudget, kGranularity, kForm>(nmax, x,
                                                                                         out);
            return;
        }

        F32OrdersBody<backend::detail::kSelectedRoute, OrdersSchemeOf(kScheme), kF32Composed>(
            nmax, x, out, F32StoredDegree{});
    } else
    {
        if (x == 0.0f)
        {
            for (int l = 0; l <= nmax; ++l)
            {
                out[l] = 1.0f / (2.0f * static_cast<float>(l) + 1.0f);
            }

            return;
        }

        // The lane's premise is the partition's: both covers are cut per order, so each is looked up
        // per order, and the narrow one carries one condition more - every piece stored to the same
        // degree. Past the interval, and where the condition fails, the entry is the certified scalar
        // single lane at the policy the caller named.
        const bool laneApplies = (kGranularity == FitGranularity::kCoarsest)
                                     ? F32OrdersLaneApplies(x)
                                     : (!(x >= static_cast<float>(kX0)) &&
                                        NarrowPiecesUniformF32());

        if (!laneApplies)
        {
            F32ScalarOrders<kScheme, kRoute, kBudget, kGranularity, kForm>(nmax, x,
                                                                                        out);
            return;
        }

        // The degrees the fits are read at: each family's own table, cut from the coefficients that
        // family stores and read in the basis the scheme sums. The lane evaluates each order
        // independently, so the role is the single-order one and the budget picks the bar.
        constexpr BoysRole kRole = (kBudget == BoysBudget::kFloat) ? BoysRole::kF32Single
                                                                   : BoysRole::kF32Fp16Single;

        if constexpr (kGranularity == FitGranularity::kCoarsest)
        {
            static constexpr auto kDegreesA =
                RegionADegrees<kRole, SchemeTailBasis<kScheme>()>();

            if constexpr (kRoute == FitRoute::kRationalMinimax)
            {
                static constexpr auto kPairsA =
                    RationalRegionAF32Degrees<kRole, decltype(kDegreesA)>();

                F32RationalBody<backend::detail::kSelectedRoute>(
                    nmax, x, out, F32RungPairs<decltype(kPairsA)>{kPairsA});
            } else
            {
                F32OrdersBody<backend::detail::kSelectedRoute, OrdersSchemeOf(kScheme),
                              kF32Composed>(
                    nmax, x, out, F32RungDegree<decltype(kDegreesA)>{kDegreesA});
            }
        } else
        {
            // The basis is the table this scheme's summation reads, as above: the two
            // stored forms of one fit hold different numbers.
            static constexpr auto kDegreesA =
                detail::NarrowRegionADegrees<kRole,
                                             SchemeTailBasis<kScheme>()>();

            if constexpr (kRoute == FitRoute::kRationalMinimax)
            {
                // The stored pairs, cut from the narrow partition's coefficients at the
                // role's stored degrees - the table the scalar lane reads, so the two
                // answer a piece with the same values.
                static constexpr auto kPairsA =
                    NarrowRationalRegionAF32Degrees<kRole, decltype(kDegreesA)>();

                F32NarrowRationalBody<backend::detail::kSelectedRoute>(
                    nmax, x, out, F32RungPairs<decltype(kPairsA)>{kPairsA});
            } else
            {
                F32NarrowOrdersBody<backend::detail::kSelectedRoute, OrdersSchemeOf(kScheme),
                                    kF32Composed>(
                    nmax, x, out, F32RungDegree<decltype(kDegreesA)>{kDegreesA});
            }
        }
    }
}

// The entry above at the region-A lane's two boundaries: the zero, which the library states in
// closed form, and the arguments past the stored fits' interval, which are the certified scalar
// lanes one order at a time. The public entry calls through here, so a cell of the public axis
// reaches neither the zero nor the scalar lane from out of line.

// The zero the library states in closed form, and the fallback outside the lane's domain - past
// the stored fits' interval, off the vector tier, or against a table without the lane's premise:
// the entry is then the certified scalar lanes, one order at a time. The division form is a
// parameter because the lane above divides nowhere and the scalar lane it falls to does.
template <EvalScheme kScheme,
          FitRoute kRoute,
          DivisionForm kForm>
bool OrdersShortcut(int nmax, double x, double* out, std::size_t stride) noexcept {
    assert(nmax >= 0 && nmax <= kMaxBoysOrder);
    assert(x >= 0.0);

    if (x == 0.0)
    {
        for (int l = 0; l <= nmax; ++l)
        {
            out[static_cast<std::size_t>(l) * stride] = 1.0 / (2.0 * l + 1.0);
        }

        return true;
    }

    if (!OrdersLaneApplies(x))
    {
        ScalarOrders<kScheme, kRoute, FitGranularity::kCoarsest, kForm>(
            nmax, x, out, stride);
        return true;
    }

    return false;
}

// The shortcut above at a scheme the caller selected at run time: the scheme this
// entry's signature carries is a run-time choice while the shortcut is a compile-time
// dispatch, so the two are joined by the same two-way branch the entries below take.
template <DivisionForm kForm>
bool BoysAllOrdersSimdShortcut(
    OrdersScheme scheme, int nmax, double x, double* out, std::size_t stride) noexcept {
    return scheme == OrdersScheme::kHorner
               ? OrdersShortcut<EvalScheme::kHorner,
                                FitRoute::kChebyshev, kForm>(nmax, x, out, stride)
               : OrdersShortcut<EvalScheme::kSplitClenshaw,
                                FitRoute::kChebyshev, kForm>(nmax, x, out, stride);
}

// The lane at a division form, with the two coefficient fetches as its template
// argument. The region-A body divides nowhere and is the same at every form; the
// fallback past the interval divides at each of its steps, so the form reaches the
// lane's caller through here rather than being fixed at the default.
template <bool kComposed, DivisionForm kForm>
void BoysAllOrdersSimdAtForm(
    OrdersScheme scheme, int nmax, double x, double* out, std::size_t stride) noexcept {
    assert(out != nullptr);
    assert(stride >= 1);

    // The shortcut is the shipped partition's and the scheme is the caller's: answering
    // the reference scheme's fallback to a caller naming the other would mix two
    // summations in one answer.
    if (BoysAllOrdersSimdShortcut<kForm>(scheme, nmax, x, out, stride))
    {
        return;
    }

    OrdersByScheme<backend::detail::kSelectedRoute, kComposed>(scheme, nmax, x, out, stride);
}

// The entry the public surface's orders axis dispatches to (boys_impl.hpp). The partition picks
// the table a fit is read from, and every stored fit is read at the degree that table holds;
// the division form selects nothing here. The stored fit is summed from the transposed twin
// where the partition carries one, one coefficient index at a time, lane value for value.
template <EvalScheme kScheme,
          FitRoute kRoute,
          FitGranularity kGranularity,
          DivisionForm kForm>
void BoysAllOrdersPacked(int nmax, double x, double* out) noexcept {
    static_assert(kRoute == FitRoute::kChebyshev || kRoute == FitRoute::kRationalMinimax,
                  "a policy naming a route outside the FitRoute enumeration is not one this "
                  "library serves: name FitRoute::kChebyshev or FitRoute::kRationalMinimax");
    assert(nmax >= 0 && nmax <= kMaxBoysOrder);
    assert(x >= 0.0);
    assert(out != nullptr);

    if constexpr (kGranularity == FitGranularity::kUniform)
    {
        // The fixed grid, which the lane reads as the one contiguous ladder it is: an interval's
        // coefficients are one block, its own degree + 1 per order in the interval-major form and one
        // coefficient index across kMaxOrder + 1 orders in the transposed one, and the argument's
        // interval is one multiply and a truncation rather than a scan of piece edges.

        if (x == 0.0)
        {
            for (int l = 0; l <= nmax; ++l)
            {
                out[l] = 1.0 / (2.0 * l + 1.0);
            }

            return;
        }

        // The rational member's rows are per interval and not one stride, so there is no packed fetch to
        // make of them: the axis is served by the certified scalar orders lane, which reads the same
        // member one order at a time. Branches of one `if constexpr`, not an early return: this build
        // refuses the unreachable-code warning.
        if constexpr (kRoute == FitRoute::kRationalMinimax)
        {
            ScalarOrders<kScheme, kRoute, kGranularity, kForm>(nmax, x, out,
                                                                                   1);
        }
        else
        {
            // Past the grid the entry is the certified scalar single lane at the policy the caller
            // named, one order at a time. The grid's last interval closes on kFlatHi itself - the
            // locator maps it to that interval's right end - so only an argument past kFlatHi is
            // past the grid.
            if (x > detail::kFlatHi)
            {
                ScalarOrders<kScheme, kRoute, kGranularity, kForm>(nmax, x,
                                                                                       out, 1);
                return;
            }

            // The near grid's low orders are hoisted the way the far ones are: below nmax = 3
            // the body computes its classification and one ScalarFit per order and nothing else,
            // so its frame and its loop are the whole difference. The fits below are that body's
            // own call - same table, order stride, degree and scheme - so the values are its own.
            if (nmax <= 2)
            {
                const FlatPoint at = FlatLocate(x);
                const double* const rows =
                    FlatCoeffTable<OrdersSchemeOf(kScheme) == OrdersScheme::kHorner>() + at.block;

                out[0] = ScalarFit<backend::detail::kSelectedRoute, OrdersSchemeOf(kScheme),
                                   kFlatDeg>(rows, kFlatDeg, at.t);

                if (nmax >= 1)
                {
                    out[1] = ScalarFit<backend::detail::kSelectedRoute, OrdersSchemeOf(kScheme),
                                       kFlatDeg>(rows + kFlatDeg + 1, kFlatDeg, at.t);
                }

                if (nmax >= 2)
                {
                    out[2] = ScalarFit<backend::detail::kSelectedRoute, OrdersSchemeOf(kScheme),
                                       kFlatDeg>(rows + 2 * (kFlatDeg + 1), kFlatDeg, at.t);
                }

                return;
            }

            UniformOrdersBody<backend::detail::kSelectedRoute, OrdersSchemeOf(kScheme)>(
                nmax, x, out, 1);
        }

        return;
    } else if constexpr (kRoute == FitRoute::kChebyshev &&
                         kGranularity == FitGranularity::kCoarsest)
    {
        // The shipped route on the shipped partition has a body of its own, at the form the caller
        // named: the same body and tables. The form is passed through rather than defaulted because
        // the fallback past the interval is where the two forms part.
        BoysAllOrdersSimdAtForm<true, kForm>(OrdersSchemeOf(kScheme), nmax, x, out, 1);
        return;
    } else
    {
        if (x == 0.0)
        {
            for (int l = 0; l <= nmax; ++l)
            {
                out[l] = 1.0 / (2.0 * l + 1.0);
            }

            return;
        }

        if constexpr (kGranularity == FitGranularity::kCoarsest)
        {
            if (!OrdersLaneApplies(x))
            {
                ScalarOrders<kScheme, kRoute, kGranularity, kForm>(
                    nmax, x, out, 1);
                return;
            }
        } else
        {
            if (!NarrowOrdersLaneApplies(x))
            {
                ScalarOrders<kScheme, kRoute, kGranularity, kForm>(
                    nmax, x, out, 1);
                return;
            }
        }

        // The degrees this partition's fits are read at. Every stored fit is read at its stored
        // degree, so the one table covers every cell the entry serves. The form is named in the
        // policy because this body reads one policy and not one policy's table.
        static constexpr auto kDegrees =
            RegionADegreeTableOf<
                                 SeamPolicy<kRoute, kScheme, BoysBudget::kFloat,
                                            PackAxis::kOrders, kGranularity, kForm>,
                                 BoysRole::kDoubleSingle>();

        if constexpr (kGranularity != FitGranularity::kCoarsest)
        {
            // The narrow partition is a partition of the shipped route's own region-A
            // fits, read with the per-order rule the route's per-argument body applies:
            // below an order's own end of region A the partition's fit answers at that stored
            // degree, at and above it the route's pair at the pair's own cut.
            if constexpr (kRoute == FitRoute::kRationalMinimax)
            {
                static constexpr auto kPairs =
                    RationalRegionANarrowDegrees<decltype(kDegrees)>();

                NarrowRationalOrdersBody<backend::detail::kSelectedRoute, kScheme>(
                    nmax, x, out, 1, kPairs, RungDegree<decltype(kDegrees)>{kDegrees});
            }
            else
            {
                NarrowOrdersBody<backend::detail::kSelectedRoute, OrdersSchemeOf(kScheme)>(
                    nmax, x, out, 1, RungDegree<decltype(kDegrees)>{kDegrees});
            }
        } else if constexpr (kRoute == FitRoute::kRationalMinimax)
        {
            static constexpr auto kPairs = RationalRegionADegrees<decltype(kDegrees)>();

            RationalOrdersBody<backend::detail::kSelectedRoute, kScheme>(
                nmax, x, out, 1, kPairs, RungDegree<decltype(kDegrees)>{kDegrees});
        } else
        {
            OrdersBody<backend::detail::kSelectedRoute, OrdersSchemeOf(kScheme), true>(
                nmax, x, out, 1, RungDegree<decltype(kDegrees)>{kDegrees});
        }
    }
}

} // namespace kernel

} // namespace BOYS_DETAIL_ISA_NAMESPACE

} // namespace boys

#else // BOYS_ISA_AVX2_FMA

// The scalar tier: the same two entries, defined against the certified scalar single lane. There
// is no vector engine in this translation unit to hand an order to and no closure to walk, so a
// cell here is the reference reading of the lane, one order at a time.

namespace boys {

inline namespace BOYS_DETAIL_ISA_NAMESPACE {

namespace kernel {

/// The orders axis's float entry on a target without the vector tier: the same certified
/// scalar single lane the packed bodies fall back to, at the policy the axis names. The
/// partition and the division form are part of the policy and not only of the body that
/// reads it, so both are parameters here as on the vector tier's entry.
///
/// \param nmax highest order, 0..kMaxBoysOrder
/// \param x    the argument
/// \param out  receives \c nmax + 1 values, one per order
template <EvalScheme kScheme, FitRoute kRoute, BoysBudget kBudget,
          FitGranularity kGranularity, DivisionForm kForm>
void BoysAllOrdersF32Packed(int nmax, float x, float* out) noexcept {
    using Policy =
        SeamPolicy<kRoute, kScheme, kBudget, PackAxis::kArguments, kGranularity, kForm>;

    for (int l = 0; l <= nmax; ++l)
    {
        out[l] = BoysSingleF32<Policy>(l, x);
    }
}

/// The orders axis's double entry on a target without the vector tier: the same
/// certified scalar single lane the packed bodies fall back to, at the policy
/// the axis names.
///
/// \param nmax highest order, 0..kMaxBoysOrder
/// \param x    the argument
/// \param out  receives \c nmax + 1 values, one per order
template <EvalScheme kScheme,
          FitRoute kRoute,
          FitGranularity kGranularity,
          DivisionForm kForm>
void BoysAllOrdersPacked(int nmax, double x, double* out) noexcept {
    using Policy = SeamPolicy<kRoute, kScheme, BoysBudget::kFloat, PackAxis::kArguments,
                              kGranularity, kForm>;

    for (int l = 0; l <= nmax; ++l)
    {
        out[l] = BoysSingle<Policy>(l, x);
    }
}

} // namespace kernel

} // namespace BOYS_DETAIL_ISA_NAMESPACE

} // namespace boys

#endif // BOYS_ISA_AVX2_FMA
