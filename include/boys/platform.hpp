#pragma once

/// \file
/// What the library asks of the compiler. Nothing here is for a user of the library.

/// \cond
// The instruction sets the compiler may use for the processor. BOYS_NO_AVX512 keeps a program that
// is compiled for AVX-512 at AVX2 inside this library, which can be faster on some processors.
// While nvcc compiles for a device none of them applies.
#if !defined(__CUDA_ARCH__) && defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#define BOYS_AVX2 1
#else
#define BOYS_AVX2 0
#endif

#if BOYS_AVX2 && defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512DQ__) &&         \
    !defined(BOYS_NO_AVX512)
#define BOYS_AVX512 1
#else
#define BOYS_AVX512 0
#endif

#if !BOYS_AVX2 && (defined(__x86_64__) || defined(_M_X64)) && !defined(__CUDA_ARCH__)
#define BOYS_SSE2 1
#else
#define BOYS_SSE2 0
#endif

#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDA_ARCH__)
#define BOYS_NEON 1
#if defined(_MSC_VER) && !defined(__clang__)
#include <arm64_neon.h>
#else
#include <arm_neon.h>
#endif
#else
#define BOYS_NEON 0
#endif

#if BOYS_AVX2 || BOYS_SSE2
#include <immintrin.h>
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define BOYS_FORCE_INLINE __forceinline
#define BOYS_NOINLINE __declspec(noinline)
#define BOYS_INLINE_LAMBDA
#else
#define BOYS_FORCE_INLINE __attribute__((always_inline)) inline
#define BOYS_NOINLINE __attribute__((noinline))
// After the parameters of a lambda in an inner loop. GCC otherwise makes a function of one that is
// used in several places, and every call of it costs time.
#define BOYS_INLINE_LAMBDA __attribute__((always_inline))
#endif

// The arithmetic on one value also runs on a CUDA device.
#if defined(__CUDACC__)
#define BOYS_BOTH_SIDES __host__ __device__ BOYS_FORCE_INLINE
#else
#define BOYS_BOTH_SIDES BOYS_FORCE_INLINE
#endif

// Before a function for both sides that calls a user's function, which may be there for the device
// alone. nvcc then does not warn.
#if defined(__CUDACC__) && !defined(__clang__)
#define BOYS_CALLS_A_USER _Pragma("nv_exec_check_disable")
#else
#define BOYS_CALLS_A_USER
#endif

// 1 where the processor has a multiply-add with one rounding. Elsewhere the product is rounded too;
// the bounds hold either way.
#if BOYS_AVX2 || defined(__FMA__) || defined(__CUDA_ARCH__) || defined(__ARM_FEATURE_FMA) ||       \
    defined(__aarch64__) || defined(_M_ARM64)
#define BOYS_FUSED 1
#else
#define BOYS_FUSED 0
#endif

// The code for each instruction set has different names, so that one program can contain files
// compiled for different processors, and the linker does not mix them.
#if BOYS_AVX512
#define BOYS_ISA isa_avx512
#elif BOYS_AVX2 && defined(__AVX512F__)
#define BOYS_ISA isa_avx2_in_avx512
#elif BOYS_AVX2
#define BOYS_ISA isa_avx2
#elif BOYS_FUSED
#define BOYS_ISA isa_fused
#elif defined(__AVX__)
#define BOYS_ISA isa_avx
#else
#define BOYS_ISA isa_baseline
#endif
/// \endcond
