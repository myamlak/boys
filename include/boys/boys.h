#ifndef BOYS_BOYS_H
#define BOYS_BOYS_H

/** \file
 * The library for C and for languages that can call C. Link the compiled library (boys::compiled).
 *
 * F_n(x) is the integral of t^(2 n) exp(-x t^2) over t from 0 to 1. Every function checks what it
 * is given, returns one of the codes below and, unless the code is \c BOYS_OK, writes nothing. The
 * names with `_f` compute in single precision. The first call finds out what the processor
 * supports.
 */

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BOYS_OK 0 /**< the values are written */
#define BOYS_BAD_ORDER 1 /**< an order is below 0 or above \c BOYS_MAX_ORDER */
#define BOYS_BAD_ARGUMENT 2 /**< an argument is negative or not a number */
#define BOYS_BAD_ARRAY 3 /**< an array is missing */
#define BOYS_BAD_STRIDE 4 /**< a stride is too small for the values */

#define BOYS_MAX_ORDER 32 /**< the highest order */

/** `*out = F_n(x)`. */
int boys_single(int n, double x, double* out);
/** The same in single precision. */
int boys_single_f(int n, float x, float* out);

/** `out[n] = F_n(x)` for n from 0 to \p nmax. */
int boys_all_orders(int nmax, double x, double* out);
/** The same in single precision. */
int boys_all_orders_f(int nmax, float x, float* out);

/** `out[i * stride] = F_n(x[i])` for \p count arguments. */
int boys_fixed_n(int n, const double* x, double* out, size_t count, size_t stride);
/** The same in single precision. */
int boys_fixed_n_f(int n, const float* x, float* out, size_t count, size_t stride);

/** `out[n * count + i] = F_n(x[i])` for n from 0 to \p nmax: the values of one order together. */
int boys_all_n_by_order(int nmax, const double* x, double* out, size_t count);
/** The same in single precision. */
int boys_all_n_by_order_f(int nmax, const float* x, float* out, size_t count);

/** `out[i * stride + n] = F_n(x[i])` for n from 0 to \p nmax: the values of one argument together.
 * \p stride is at least `nmax + 1`. */
int boys_all_n_by_argument(int nmax, const double* x, double* out, size_t count, size_t stride);
/** The same in single precision. */
int boys_all_n_by_argument_f(int nmax, const float* x, float* out, size_t count, size_t stride);

/** The version, such as "6.0.0". */
const char* boys_version(void);

/** The instruction set in use: "AVX-512", "AVX2" or "baseline". */
const char* boys_instruction_set(void);

#ifdef __cplusplus
}
#endif

#endif
