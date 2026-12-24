#pragma once

/// \file
/// Vector registers under one set of names: \c Four holds four doubles on every processor, and
/// \c Wide is the widest register the library computes with, eight doubles where the compiler may
/// use AVX-512 and \c Four elsewhere. Support for another processor is one more version of \c Two
/// or of \c Four here; nothing else in the library names an instruction set.

#include "boys/platform.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>

/// \cond
namespace boys {
inline namespace BOYS_ISA {
namespace vec {

#if !BOYS_AVX2

// Two doubles: SSE2, NEON or plain C++. Four is made of two of them.
#if BOYS_SSE2
struct Two {
    __m128d v;
};

BOYS_FORCE_INLINE Two Set2(double a) noexcept {
    return {_mm_set1_pd(a)};
}

BOYS_FORCE_INLINE Two Load2(const double* p) noexcept {
    return {_mm_loadu_pd(p)};
}

BOYS_FORCE_INLINE Two Load2(const float* p) noexcept {
    return {_mm_cvtps_pd(_mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))))};
}

BOYS_FORCE_INLINE void Store2(double* p, Two a) noexcept {
    _mm_storeu_pd(p, a.v);
}

BOYS_FORCE_INLINE void Store2(float* p, Two a) noexcept {
    _mm_storel_epi64(reinterpret_cast<__m128i*>(p), _mm_castps_si128(_mm_cvtpd_ps(a.v)));
}

BOYS_FORCE_INLINE Two Add2(Two a, Two b) noexcept {
    return {_mm_add_pd(a.v, b.v)};
}

BOYS_FORCE_INLINE Two Sub2(Two a, Two b) noexcept {
    return {_mm_sub_pd(a.v, b.v)};
}

BOYS_FORCE_INLINE Two Mul2(Two a, Two b) noexcept {
    return {_mm_mul_pd(a.v, b.v)};
}

BOYS_FORCE_INLINE Two Div2(Two a, Two b) noexcept {
    return {_mm_div_pd(a.v, b.v)};
}
#if BOYS_FUSED
BOYS_FORCE_INLINE Two MulAdd2(Two a, Two b, Two c) noexcept {
    return {_mm_fmadd_pd(a.v, b.v, c.v)};
}
#else
BOYS_FORCE_INLINE Two MulAdd2(Two a, Two b, Two c) noexcept {
    return Add2(Mul2(a, b), c);
}
#endif
// 1/sqrt(a), computed in single precision.
BOYS_FORCE_INLINE Two InverseRoot2(Two a) noexcept {
    const __m128 single = _mm_cvtpd_ps(a.v);
    const __m128 root = _mm_sqrt_ps(_mm_movelh_ps(single, single));
    return {_mm_cvtps_pd(_mm_div_ps(_mm_set1_ps(1.0f), root))};
}

BOYS_FORCE_INLINE Two Pair2(double a, double b) noexcept {
    return {_mm_unpacklo_pd(_mm_set_sd(a), _mm_set_sd(b))};
}

BOYS_FORCE_INLINE Two First2(Two a, Two b) noexcept {
    return {_mm_unpacklo_pd(a.v, b.v)};
}

BOYS_FORCE_INLINE Two Second2(Two a, Two b) noexcept {
    return {_mm_unpackhi_pd(a.v, b.v)};
}
#elif BOYS_NEON
struct Two {
    float64x2_t v;
};

BOYS_FORCE_INLINE Two Set2(double a) noexcept {
    return {vdupq_n_f64(a)};
}

BOYS_FORCE_INLINE Two Load2(const double* p) noexcept {
    return {vld1q_f64(p)};
}

BOYS_FORCE_INLINE Two Load2(const float* p) noexcept {
    return {vcvt_f64_f32(vld1_f32(p))};
}

BOYS_FORCE_INLINE void Store2(double* p, Two a) noexcept {
    vst1q_f64(p, a.v);
}

BOYS_FORCE_INLINE void Store2(float* p, Two a) noexcept {
    vst1_f32(p, vcvt_f32_f64(a.v));
}

BOYS_FORCE_INLINE Two Add2(Two a, Two b) noexcept {
    return {vaddq_f64(a.v, b.v)};
}

BOYS_FORCE_INLINE Two Sub2(Two a, Two b) noexcept {
    return {vsubq_f64(a.v, b.v)};
}

BOYS_FORCE_INLINE Two Mul2(Two a, Two b) noexcept {
    return {vmulq_f64(a.v, b.v)};
}

BOYS_FORCE_INLINE Two Div2(Two a, Two b) noexcept {
    return {vdivq_f64(a.v, b.v)};
}

BOYS_FORCE_INLINE Two MulAdd2(Two a, Two b, Two c) noexcept {
    return {vfmaq_f64(c.v, a.v, b.v)};
}

BOYS_FORCE_INLINE Two InverseRoot2(Two a) noexcept {
    return {vcvt_f64_f32(vdiv_f32(vdup_n_f32(1.0f), vsqrt_f32(vcvt_f32_f64(a.v))))};
}

BOYS_FORCE_INLINE Two Pair2(double a, double b) noexcept {
    return {vsetq_lane_f64(b, vdupq_n_f64(a), 1)};
}

BOYS_FORCE_INLINE Two First2(Two a, Two b) noexcept {
    return {vzip1q_f64(a.v, b.v)};
}

BOYS_FORCE_INLINE Two Second2(Two a, Two b) noexcept {
    return {vzip2q_f64(a.v, b.v)};
}
#else
struct Two {
    double v[2];
};

BOYS_FORCE_INLINE double MulAdd1(double a, double b, double c) noexcept {
#if BOYS_FUSED
    return std::fma(a, b, c);
#else
    return a * b + c;
#endif
}

BOYS_FORCE_INLINE Two Set2(double a) noexcept {
    return {{a, a}};
}

template <typename T> BOYS_FORCE_INLINE Two Load2(const T* p) noexcept {
    return {{static_cast<double>(p[0]), static_cast<double>(p[1])}};
}

template <typename T> BOYS_FORCE_INLINE void Store2(T* p, Two a) noexcept {
    p[0] = static_cast<T>(a.v[0]);
    p[1] = static_cast<T>(a.v[1]);
}

BOYS_FORCE_INLINE Two Add2(Two a, Two b) noexcept {
    return {{a.v[0] + b.v[0], a.v[1] + b.v[1]}};
}

BOYS_FORCE_INLINE Two Sub2(Two a, Two b) noexcept {
    return {{a.v[0] - b.v[0], a.v[1] - b.v[1]}};
}

BOYS_FORCE_INLINE Two Mul2(Two a, Two b) noexcept {
    return {{a.v[0] * b.v[0], a.v[1] * b.v[1]}};
}

BOYS_FORCE_INLINE Two Div2(Two a, Two b) noexcept {
    return {{a.v[0] / b.v[0], a.v[1] / b.v[1]}};
}

BOYS_FORCE_INLINE Two MulAdd2(Two a, Two b, Two c) noexcept {
    return {{MulAdd1(a.v[0], b.v[0], c.v[0]), MulAdd1(a.v[1], b.v[1], c.v[1])}};
}

BOYS_FORCE_INLINE Two InverseRoot2(Two a) noexcept {
    return {{static_cast<double>(1.0f / std::sqrt(static_cast<float>(a.v[0]))),
             static_cast<double>(1.0f / std::sqrt(static_cast<float>(a.v[1])))}};
}

BOYS_FORCE_INLINE Two Pair2(double a, double b) noexcept {
    return {{a, b}};
}

BOYS_FORCE_INLINE Two First2(Two a, Two b) noexcept {
    return {{a.v[0], b.v[0]}};
}

BOYS_FORCE_INLINE Two Second2(Two a, Two b) noexcept {
    return {{a.v[1], b.v[1]}};
}
#endif

struct Four {
    struct Value {
        Two low, high;
    };

    struct Index {
        int v[4];
    };

    using Real = double;
    static constexpr int kWidth = 4;

    static BOYS_FORCE_INLINE Value Of(double a, double b, double c, double d) noexcept {
        return {Pair2(a, b), Pair2(c, d)};
    }

    static BOYS_FORCE_INLINE Value Set(double a) noexcept {
        return {Set2(a), Set2(a)};
    }

    template <typename T> static BOYS_FORCE_INLINE Value Load(const T* p) noexcept {
        return {Load2(p), Load2(p + 2)};
    }

    template <typename T> static BOYS_FORCE_INLINE void Store(T* p, Value a) noexcept {
        Store2(p, a.low);
        Store2(p + 2, a.high);
    }

    template <typename T>
    static BOYS_FORCE_INLINE void StoreFirst(T* p, int count, Value a) noexcept {
        double v[4];
        Store(v, a);

        for (int i = 0; i < count; ++i)
        {
            p[i] = static_cast<T>(v[i]);
        }
    }

    static BOYS_FORCE_INLINE Value Add(Value a, Value b) noexcept {
        return {Add2(a.low, b.low), Add2(a.high, b.high)};
    }

    static BOYS_FORCE_INLINE Value Sub(Value a, Value b) noexcept {
        return {Sub2(a.low, b.low), Sub2(a.high, b.high)};
    }

    static BOYS_FORCE_INLINE Value Mul(Value a, Value b) noexcept {
        return {Mul2(a.low, b.low), Mul2(a.high, b.high)};
    }

    static BOYS_FORCE_INLINE Value Div(Value a, Value b) noexcept {
        return {Div2(a.low, b.low), Div2(a.high, b.high)};
    }

    static BOYS_FORCE_INLINE Value MulAdd(Value a, Value b, Value c) noexcept {
        return {MulAdd2(a.low, b.low, c.low), MulAdd2(a.high, b.high, c.high)};
    }

    static BOYS_FORCE_INLINE Value InverseRoot(Value a) noexcept {
        return {InverseRoot2(a.low), InverseRoot2(a.high)};
    }

    static BOYS_FORCE_INLINE bool AllBelow(Value a, double end) noexcept {
        double v[4];
        Store(v, a);
        return v[0] < end && v[1] < end && v[2] < end && v[3] < end;
    }

    static BOYS_FORCE_INLINE bool NoneBelow(Value a, double start) noexcept {
        double v[4];
        Store(v, a);
        return !(v[0] < start || v[1] < start || v[2] < start || v[3] < start);
    }

    static BOYS_FORCE_INLINE Index Truncate(Value a) noexcept {
        double v[4];
        Store(v, a);
        return {{static_cast<int>(v[0]),
                 static_cast<int>(v[1]),
                 static_cast<int>(v[2]),
                 static_cast<int>(v[3])}};
    }

    static BOYS_FORCE_INLINE Value ToReal(Index i) noexcept {
        const double v[4] = {static_cast<double>(i.v[0]),
                             static_cast<double>(i.v[1]),
                             static_cast<double>(i.v[2]),
                             static_cast<double>(i.v[3])};
        return Load(v);
    }

    static BOYS_FORCE_INLINE Index Times(Index i, int by) noexcept {
        return {{i.v[0] * by, i.v[1] * by, i.v[2] * by, i.v[3] * by}};
    }

    using Apart = Index;

    static BOYS_FORCE_INLINE Apart TakeApart(Index i) noexcept {
        return i;
    }

    template <typename T> static BOYS_FORCE_INLINE Value Gather(const T* p, Index i) noexcept {
        const double v[4] = {static_cast<double>(p[i.v[0]]),
                             static_cast<double>(p[i.v[1]]),
                             static_cast<double>(p[i.v[2]]),
                             static_cast<double>(p[i.v[3]])};
        return Load(v);
    }

    // a where n < first[i], and b elsewhere.
    static BOYS_FORCE_INLINE Value
    Choose(int n, const int* first, Index i, Value a, Value b) noexcept {
        double va[4];
        double vb[4];
        Store(va, a);
        Store(vb, b);

        for (int j = 0; j < 4; ++j)
        {
            va[j] = n < first[i.v[j]] ? va[j] : vb[j];
        }

        return Load(va);
    }

    // One value for each of the orders n to n + 3: a below first, and b from there on.
    static BOYS_FORCE_INLINE Value ChooseFrom(int n, int first, double a, double b) noexcept {
        const double v[4] = {
            n < first ? a : b, n + 1 < first ? a : b, n + 2 < first ? a : b, n + 3 < first ? a : b};
        return Load(v);
    }

    static BOYS_FORCE_INLINE void Transpose(Value& a, Value& b, Value& c, Value& d) noexcept {
        const Value r0{First2(a.low, b.low), First2(c.low, d.low)};
        const Value r1{Second2(a.low, b.low), Second2(c.low, d.low)};
        const Value r2{First2(a.high, b.high), First2(c.high, d.high)};
        const Value r3{Second2(a.high, b.high), Second2(c.high, d.high)};
        a = r0;
        b = r1;
        c = r2;
        d = r3;
    }

    // Four neighbouring numbers of each of four rows, p + i, turned: out[k] has p[i + k].
    template <typename T>
    static BOYS_FORCE_INLINE void LoadColumns(const T* p, Index i, Value* out) noexcept {
        out[0] = Load(p + i.v[0]);
        out[1] = Load(p + i.v[1]);
        out[2] = Load(p + i.v[2]);
        out[3] = Load(p + i.v[3]);
        Transpose(out[0], out[1], out[2], out[3]);
    }
};

#else

struct Four {
    using Value = __m256d;
    using Index = __m128i;
    using Real = double;
    static constexpr int kWidth = 4;

    static BOYS_FORCE_INLINE Value Of(double a, double b, double c, double d) noexcept {
        return _mm256_setr_pd(a, b, c, d);
    }

    static BOYS_FORCE_INLINE Value Set(double a) noexcept {
        return _mm256_set1_pd(a);
    }

    static BOYS_FORCE_INLINE Value Load(const double* p) noexcept {
        return _mm256_loadu_pd(p);
    }

    static BOYS_FORCE_INLINE Value Load(const float* p) noexcept {
        return _mm256_cvtps_pd(_mm_loadu_ps(p));
    }

    static BOYS_FORCE_INLINE void Store(double* p, Value a) noexcept {
        _mm256_storeu_pd(p, a);
    }

    static BOYS_FORCE_INLINE void Store(float* p, Value a) noexcept {
        _mm_storeu_ps(p, _mm256_cvtpd_ps(a));
    }

    static BOYS_FORCE_INLINE void StoreFirst(double* p, int count, Value a) noexcept {
        const __m128d low = _mm256_castpd256_pd128(a);

        switch (count)
        {
        case 1:
            _mm_store_sd(p, low);
            break;
        case 2:
            _mm_storeu_pd(p, low);
            break;
        case 3:
            _mm_storeu_pd(p, low);
            _mm_store_sd(p + 2, _mm256_extractf128_pd(a, 1));
            break;
        default:
            _mm256_storeu_pd(p, a);
        }
    }

    static BOYS_FORCE_INLINE void StoreFirst(float* p, int count, Value a) noexcept {
        alignas(16) float v[4];
        _mm_store_ps(v, _mm256_cvtpd_ps(a));

        for (int i = 0; i < count; ++i)
        {
            p[i] = v[i];
        }
    }

    static BOYS_FORCE_INLINE Value Add(Value a, Value b) noexcept {
        return _mm256_add_pd(a, b);
    }

    static BOYS_FORCE_INLINE Value Sub(Value a, Value b) noexcept {
        return _mm256_sub_pd(a, b);
    }

    static BOYS_FORCE_INLINE Value Mul(Value a, Value b) noexcept {
        return _mm256_mul_pd(a, b);
    }

    static BOYS_FORCE_INLINE Value Div(Value a, Value b) noexcept {
        return _mm256_div_pd(a, b);
    }

    static BOYS_FORCE_INLINE Value MulAdd(Value a, Value b, Value c) noexcept {
        return _mm256_fmadd_pd(a, b, c);
    }

    // 1/sqrt(a), computed in single precision.
    static BOYS_FORCE_INLINE Value InverseRoot(Value a) noexcept {
        return _mm256_cvtps_pd(_mm_div_ps(_mm_set1_ps(1.0f), _mm_sqrt_ps(_mm256_cvtpd_ps(a))));
    }

    static BOYS_FORCE_INLINE bool AllBelow(Value a, double end) noexcept {
        return _mm256_movemask_pd(_mm256_cmp_pd(a, _mm256_set1_pd(end), _CMP_LT_OQ)) == 15;
    }

    static BOYS_FORCE_INLINE bool NoneBelow(Value a, double start) noexcept {
        return _mm256_movemask_pd(_mm256_cmp_pd(a, _mm256_set1_pd(start), _CMP_LT_OQ)) == 0;
    }

    static BOYS_FORCE_INLINE Index Truncate(Value a) noexcept {
        return _mm256_cvttpd_epi32(a);
    }

    static BOYS_FORCE_INLINE Value ToReal(Index i) noexcept {
        return _mm256_cvtepi32_pd(i);
    }

    static BOYS_FORCE_INLINE Index Times(Index i, int by) noexcept {
        return _mm_mullo_epi32(i, _mm_set1_epi32(by));
    }

    // The four numbers of an index in registers of the processor's integer part.
    struct Apart {
        std::int64_t v[4];
    };

    static BOYS_FORCE_INLINE Apart TakeApart(Index i) noexcept {
        const std::int64_t low = _mm_cvtsi128_si64(i);
        const std::int64_t high = _mm_extract_epi64(i, 1);
        return {{static_cast<std::int32_t>(low),
                 low >> 32,
                 static_cast<std::int32_t>(high),
                 high >> 32}};
    }

    // One load for each value. The gather instruction does the same, but on many processors with
    // AVX2 it takes far longer than these loads.
    static BOYS_FORCE_INLINE Value Gather(const double* p, const Apart& i) noexcept {
        const __m128d low = _mm_loadh_pd(_mm_load_sd(p + i.v[0]), p + i.v[1]);
        const __m128d high = _mm_loadh_pd(_mm_load_sd(p + i.v[2]), p + i.v[3]);
        return _mm256_insertf128_pd(_mm256_castpd128_pd256(low), high, 1);
    }

    static BOYS_FORCE_INLINE Value Gather(const float* p, const Apart& i) noexcept {
        return _mm256_cvtps_pd(_mm_setr_ps(p[i.v[0]], p[i.v[1]], p[i.v[2]], p[i.v[3]]));
    }

    // a where n < first[i], and b elsewhere.
    static BOYS_FORCE_INLINE Value
    Choose(int n, const int* first, const Apart& i, Value a, Value b) noexcept {
        const __m128i limits =
            _mm_setr_epi32(first[i.v[0]], first[i.v[1]], first[i.v[2]], first[i.v[3]]);
        const __m128i below = _mm_cmpgt_epi32(limits, _mm_set1_epi32(n));
        return _mm256_blendv_pd(b, a, _mm256_castsi256_pd(_mm256_cvtepi32_epi64(below)));
    }

    static BOYS_FORCE_INLINE Value ChooseFrom(int n, int first, double a, double b) noexcept {
        const __m128i orders = _mm_add_epi32(_mm_set1_epi32(n), _mm_setr_epi32(0, 1, 2, 3));
        const __m128i below = _mm_cmpgt_epi32(_mm_set1_epi32(first), orders);
        return _mm256_blendv_pd(_mm256_set1_pd(b),
                                _mm256_set1_pd(a),
                                _mm256_castsi256_pd(_mm256_cvtepi32_epi64(below)));
    }

    static BOYS_FORCE_INLINE void Transpose(Value& a, Value& b, Value& c, Value& d) noexcept {
        const __m256d ab0 = _mm256_unpacklo_pd(a, b);
        const __m256d ab1 = _mm256_unpackhi_pd(a, b);
        const __m256d cd0 = _mm256_unpacklo_pd(c, d);
        const __m256d cd1 = _mm256_unpackhi_pd(c, d);
        a = _mm256_permute2f128_pd(ab0, cd0, 0x20);
        b = _mm256_permute2f128_pd(ab1, cd1, 0x20);
        c = _mm256_permute2f128_pd(ab0, cd0, 0x31);
        d = _mm256_permute2f128_pd(ab1, cd1, 0x31);
    }

    // Four neighbouring numbers of each of four rows, p + i, turned: out[k] has p[i + k].
    static BOYS_FORCE_INLINE void LoadColumns(const double* p,
                                              const Apart& i,
                                              Value* out) noexcept {
        const auto two = [&](const double* first, const double* second) {
            return _mm256_insertf128_pd(
                _mm256_castpd128_pd256(_mm_loadu_pd(first)), _mm_loadu_pd(second), 1);
        };
        const __m256d ac0 = two(p + i.v[0], p + i.v[2]);
        const __m256d bd0 = two(p + i.v[1], p + i.v[3]);
        const __m256d ac2 = two(p + i.v[0] + 2, p + i.v[2] + 2);
        const __m256d bd2 = two(p + i.v[1] + 2, p + i.v[3] + 2);
        out[0] = _mm256_unpacklo_pd(ac0, bd0);
        out[1] = _mm256_unpackhi_pd(ac0, bd0);
        out[2] = _mm256_unpacklo_pd(ac2, bd2);
        out[3] = _mm256_unpackhi_pd(ac2, bd2);
    }

    static BOYS_FORCE_INLINE void LoadColumns(const float* p, const Apart& i, Value* out) noexcept {
        for (int j = 0; j < 4; ++j)
        {
            out[j] = Load(p + i.v[j]);
        }

        Transpose(out[0], out[1], out[2], out[3]);
    }
};

#endif

#if BOYS_AVX512

struct Eight {
    using Value = __m512d;
    using Index = __m256i;
    using Real = double;
    static constexpr int kWidth = 8;

    static BOYS_FORCE_INLINE Value Set(double a) noexcept {
        return _mm512_set1_pd(a);
    }

    static BOYS_FORCE_INLINE Value Load(const double* p) noexcept {
        return _mm512_loadu_pd(p);
    }

    static BOYS_FORCE_INLINE Value Load(const float* p) noexcept {
        return _mm512_cvtps_pd(_mm256_loadu_ps(p));
    }

    static BOYS_FORCE_INLINE void Store(double* p, Value a) noexcept {
        _mm512_storeu_pd(p, a);
    }

    static BOYS_FORCE_INLINE void Store(float* p, Value a) noexcept {
        _mm256_storeu_ps(p, _mm512_cvtpd_ps(a));
    }

    static BOYS_FORCE_INLINE void StoreFirst(double* p, int count, Value a) noexcept {
        _mm512_mask_storeu_pd(p, static_cast<__mmask8>((1u << count) - 1u), a);
    }

    static BOYS_FORCE_INLINE void StoreFirst(float* p, int count, Value a) noexcept {
        _mm256_mask_storeu_ps(p, static_cast<__mmask8>((1u << count) - 1u), _mm512_cvtpd_ps(a));
    }

    static BOYS_FORCE_INLINE Value Add(Value a, Value b) noexcept {
        return _mm512_add_pd(a, b);
    }

    static BOYS_FORCE_INLINE Value Sub(Value a, Value b) noexcept {
        return _mm512_sub_pd(a, b);
    }

    static BOYS_FORCE_INLINE Value Mul(Value a, Value b) noexcept {
        return _mm512_mul_pd(a, b);
    }

    static BOYS_FORCE_INLINE Value Div(Value a, Value b) noexcept {
        return _mm512_div_pd(a, b);
    }

    static BOYS_FORCE_INLINE Value MulAdd(Value a, Value b, Value c) noexcept {
        return _mm512_fmadd_pd(a, b, c);
    }

    static BOYS_FORCE_INLINE Value InverseRoot(Value a) noexcept {
        return _mm512_cvtps_pd(
            _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_sqrt_ps(_mm512_cvtpd_ps(a))));
    }

    static BOYS_FORCE_INLINE bool AllBelow(Value a, double end) noexcept {
        return _mm512_cmp_pd_mask(a, _mm512_set1_pd(end), _CMP_LT_OQ) == 0xff;
    }

    static BOYS_FORCE_INLINE bool NoneBelow(Value a, double start) noexcept {
        return _mm512_cmp_pd_mask(a, _mm512_set1_pd(start), _CMP_LT_OQ) == 0;
    }

    static BOYS_FORCE_INLINE Index Truncate(Value a) noexcept {
        return _mm512_cvttpd_epi32(a);
    }

    static BOYS_FORCE_INLINE Value ToReal(Index i) noexcept {
        return _mm512_cvtepi32_pd(i);
    }

    static BOYS_FORCE_INLINE Index Times(Index i, int by) noexcept {
        return _mm256_mullo_epi32(i, _mm256_set1_epi32(by));
    }

    using Apart = Index;

    static BOYS_FORCE_INLINE Apart TakeApart(Index i) noexcept {
        return i;
    }

    // With eight values the instruction is faster than separate loads.
    static BOYS_FORCE_INLINE Value Gather(const double* p, Index i) noexcept {
        return _mm512_i32gather_pd(i, p, 8);
    }

    static BOYS_FORCE_INLINE Value Gather(const float* p, Index i) noexcept {
        return _mm512_cvtps_pd(_mm256_i32gather_ps(p, i, 4));
    }

    // a where n < first[i], and b elsewhere.
    static BOYS_FORCE_INLINE Value
    Choose(int n, const int* first, Index i, Value a, Value b) noexcept {
        const __mmask8 below =
            _mm256_cmpgt_epi32_mask(_mm256_i32gather_epi32(first, i, 4), _mm256_set1_epi32(n));
        return _mm512_mask_blend_pd(below, b, a);
    }

    static BOYS_FORCE_INLINE Value ChooseFrom(int n, int first, double a, double b) noexcept {
        const __m256i orders =
            _mm256_add_epi32(_mm256_set1_epi32(n), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
        return _mm512_mask_blend_pd(_mm256_cmpgt_epi32_mask(_mm256_set1_epi32(first), orders),
                                    _mm512_set1_pd(b),
                                    _mm512_set1_pd(a));
    }

    // Eight neighbouring numbers of each of eight rows, p + i, turned: out[k] has p[i + k].
    template <typename T>
    static BOYS_FORCE_INLINE void LoadColumns(const T* p, Index i, Value* out) noexcept {
        alignas(32) int at[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(at), i);

        for (int from = 0; from < 8; from += 4)
        {
            const auto two = [&](int first, int second) {
                return Join(Four::Load(p + at[first] + from), Four::Load(p + at[second] + from));
            };
            const __m512d ae = two(0, 4);
            const __m512d bf = two(1, 5);
            const __m512d cg = two(2, 6);
            const __m512d dh = two(3, 7);
            const __m512d ab0 = _mm512_unpacklo_pd(ae, bf);
            const __m512d ab1 = _mm512_unpackhi_pd(ae, bf);
            const __m512d cd0 = _mm512_unpacklo_pd(cg, dh);
            const __m512d cd1 = _mm512_unpackhi_pd(cg, dh);
            const __m512i low = _mm512_setr_epi64(0, 1, 8, 9, 4, 5, 12, 13);
            const __m512i high = _mm512_setr_epi64(2, 3, 10, 11, 6, 7, 14, 15);
            out[from] = _mm512_permutex2var_pd(ab0, low, cd0);
            out[from + 1] = _mm512_permutex2var_pd(ab1, low, cd1);
            out[from + 2] = _mm512_permutex2var_pd(ab0, high, cd0);
            out[from + 3] = _mm512_permutex2var_pd(ab1, high, cd1);
        }
    }

private:
    static BOYS_FORCE_INLINE Value Join(__m256d low, __m256d high) noexcept {
        return _mm512_insertf64x4(_mm512_castpd256_pd512(low), high, 1);
    }
};

using Wide = Eight;

#else

using Wide = Four;

#endif

// Computes groups of kWidth neighbouring orders, value(n) for the orders from n on, and stores the
// orders 0 to nmax. The last group overlaps the one before it.
template <typename V, typename Out, typename At>
BOYS_FORCE_INLINE void StoreOrders(int nmax, Out* out, const At& value) noexcept {
    constexpr int kWidth = V::kWidth;

    if (nmax + 1 < kWidth)
    {
        V::StoreFirst(out, nmax + 1, value(0));
        return;
    }

    for (int n = 0; n + kWidth <= nmax; n += kWidth)
    {
        V::Store(out + n, value(n));
    }

    V::Store(out + nmax + 1 - kWidth, value(nmax + 1 - kWidth));
}

} // namespace vec
} // namespace BOYS_ISA
} // namespace boys

/// \endcond
