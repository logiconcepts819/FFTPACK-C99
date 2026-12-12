/****************************************************************************
 *                                                                          *
 * THIS FILE IS PART OF THE FFTPACK-C99 LIBRARY SOURCE CODE.                *
 *                                                                          *
 ****************************************************************************

  file: fftpack_c99.h
  function: Public interface for standalone C99 FFTPACK routines
  notes: Based on Paul N. Swarztrauber's public-domain NCAR FFTPACK
         and Christopher "Monty" Montgomery's 1996 OggSquish C port,
         extended with O(n log n) hybrid 5-smooth Rader and Bluestein
         dispatch for large prime factors (>= 29 with AVX, >= 31 with
         128-bit SIMD, >= 47 in scalar mode)

 ****************************************************************************/

#ifndef FFTPACK_C99_H
#define FFTPACK_C99_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Cross-platform symbol export/import macro:
 *   - Define FFTPACK_BUILD_DLL when compiling the shared library
 *     (.dll/.so/.dylib)
 *   - Define FFTPACK_USE_DLL when linking against the Windows DLL
 *   - Leave both undefined when building or linking the static library
 */
#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(FFTPACK_BUILD_DLL)
#    define FFTPACK_API __declspec(dllexport)
#  elif defined(FFTPACK_USE_DLL)
#    define FFTPACK_API __declspec(dllimport)
#  else
#    define FFTPACK_API
#  endif
#elif defined(__GNUC__) && __GNUC__ >= 4
#  if defined(FFTPACK_BUILD_DLL)
#    define FFTPACK_API __attribute__((visibility("default")))
#  else
#    define FFTPACK_API
#  endif
#else
#  define FFTPACK_API
#endif

/*
 * Maximum supported transform length n without signed 32-bit int index
 * overflow, size_t * sizeof(float) byte-count overflow, or ifac overflow
 * (both bounds apply regardless of FFTPACK_NO_BLUESTEIN so ABI limits stay
 * uniform):
 *   - 64-bit: 7 * 11 * 13 * 17 * 19 * 23 * 29 - 1 = 215,656,440 (ensures at
 *     most 6 distinct Bluestein primes >= 7 fit in FFTPACK_IFAC_LEN = 140,
 *     and stays well below the 2 * next_smooth5(2 * p - 1) + 1 <= INT32_MAX
 *     signed-index ceiling of 531,441,000).
 *   - 32-bit: bounded so fftpack_dsinti_wsave_len(n) * sizeof(float) <=
 *     SIZE_MAX for all n <= FFTPACK_MAX_N - 1 (n = 64,800,036 would require
 *     prime n + 1 = 64,800,037; worst valid case is n = 64,799,952 with prime
 *     n + 1 = 64,799,953, yielding 1,069,199,897 floats <= UINT32_MAX / 4).
 *   - Note: single-precision float accumulation precision degrades above ~2^24.
 */
#if SIZE_MAX < 0xFFFFFFFFFFFFFFFFULL
#define FFTPACK_MAX_N 64800036
#else
#define FFTPACK_MAX_N 215656440
#endif

/*
 * Required length of the integer prime-factorization buffer (ifac):
 *   20 entries for the primary factorization of n (2 header entries + up to
 *   17 prime/radix factors at indices 2..18, plus cached m_max at index 19)
 *   + up to 6 * 20 = 120 entries caching the 5-smooth factorizations ifac_m
 *   (2 header entries + up to 18 factors at indices 2..19) for each distinct
 *   Bluestein prime factor dividing n. At most 5 distinct primes >= 29 (and
 *   at most 6 distinct primes >= 7, since 7*11*13*17*19*23*29 > 215,656,440)
 *   can divide n <= FFTPACK_MAX_N, so 140 covers all default AVX/SIMD/scalar
 *   thresholds and any custom -DBLUESTEIN_MIN_PRIME >= 7 override.
 */
#define FFTPACK_IFAC_LEN 140

/*
 * Workspace Size Queries (in floats) for Exact Buffer Allocation:
 *   - All transforms use portions of wsave as per-call scratch memory during
 *     execution, so concurrent threads must use separate wsave buffers (ifac
 *     is read-only after *i() and safe to share).
 *   - When all prime factors of the underlying transform length are below
 *     BLUESTEIN_MIN_PRIME (29 with AVX, 31 with 128-bit SIMD, 47 in scalar
 *     mode), these return the classic FFTPACK sizes.
 *   - When Rader/Bluestein dispatch is active, these include the precomputed
 *     Rader or Bluestein tables plus convolution scratch space (as low as
 *     ~4.5*n for RFFT and ~7.5*n for CFFT on 5-smooth-(p-1) Rader primes).
 */
FFTPACK_API size_t fftpack_drffti_wsave_len(int n);
FFTPACK_API size_t fftpack_dcosqi_wsave_len(int n);
FFTPACK_API size_t fftpack_cffti_wsave_len(int n);
FFTPACK_API size_t fftpack_dsinqi_wsave_len(int n);
FFTPACK_API size_t fftpack_dcosti_wsave_len(int n);
FFTPACK_API size_t fftpack_dsinti_wsave_len(int n);
FFTPACK_API size_t fftpack_ezffti_wsave_len(int n);

/*
 * Buffer Sizing Requirements (for transform length n):
 *   (When Bluestein dispatch is active, worst-case bounds below apply across
 *   all 1 <= n <= FFTPACK_MAX_N; at most float[19 * n] overall.)
 *
 *   Real FFT (fftpack_drffti / fftpack_drfftf / fftpack_drfftb):
 *     - wsave: float[fftpack_drffti_wsave_len(n)]
 *              (equals float[2 * n] when Bluestein dispatch is inactive;
 *               at most float[17 * n] when Bluestein dispatch is active)
 *     - ifac:  int[FFTPACK_IFAC_LEN]  (supports n up to FFTPACK_MAX_N via
 *                                      prime factorization)
 *
 *   Quarter-Wave Cosine Transform (fftpack_dcosqi / fftpack_dcosqf /
 *                                  fftpack_dcosqb):
 *     - wsave: float[fftpack_dcosqi_wsave_len(n)]
 *              (equals float[3 * n] when Bluestein dispatch is inactive;
 *               at most float[18 * n] when Bluestein dispatch is active)
 *     - ifac:  int[FFTPACK_IFAC_LEN]
 */

/* Real-valued FFT initialization, forward, and backward transforms */
FFTPACK_API void fftpack_drffti(int n, float *wsave, int *ifac);
FFTPACK_API void fftpack_drfftf(int n, float *r, float *wsave, int *ifac);
FFTPACK_API void fftpack_drfftb(int n, float *r, float *wsave, int *ifac);

/* Quarter-wave discrete cosine initialization, forward, and backward
   transforms */
FFTPACK_API void fftpack_dcosqi(int n, float *wsave, int *ifac);
FFTPACK_API void fftpack_dcosqf(int n, float *x, float *wsave, int *ifac);
FFTPACK_API void fftpack_dcosqb(int n, float *x, float *wsave, int *ifac);

/*
 *   Complex FFT (fftpack_cffti / fftpack_cfftf / fftpack_cfftb):
 *     - c:     float[2 * n] (interleaved real/imaginary pairs)
 *     - wsave: float[fftpack_cffti_wsave_len(n)]
 *              (equals float[4 * n] when Bluestein dispatch is inactive;
 *               at most float[17 * n] when Bluestein dispatch is active)
 *     - ifac:  int[FFTPACK_IFAC_LEN]
 */
FFTPACK_API void fftpack_cffti(int n, float *wsave, int *ifac);
FFTPACK_API void fftpack_cfftf(int n, float *c, float *wsave, int *ifac);
FFTPACK_API void fftpack_cfftb(int n, float *c, float *wsave, int *ifac);

/*
 * Additional FFTPACK Transforms Buffer Sizing:
 *
 *   Quarter-Wave Sine (fftpack_dsinqi / fftpack_dsinqf / fftpack_dsinqb):
 *     - wsave: float[fftpack_dsinqi_wsave_len(n)]
 *              (equals float[3 * n] when Bluestein dispatch is inactive;
 *               at most float[18 * n] when Bluestein dispatch is active)
 *     - ifac:  int[FFTPACK_IFAC_LEN]
 *
 *   Even Discrete Cosine (fftpack_dcosti / fftpack_dcost):
 *     - wsave: float[fftpack_dcosti_wsave_len(n)]
 *              (equals float[3 * n] when Bluestein dispatch is inactive for
 *               n - 1; at most float[18 * n] when active)
 *     - ifac:  int[FFTPACK_IFAC_LEN]
 *
 *   Odd Discrete Sine (fftpack_dsinti / fftpack_dsint):
 *     - n:     1 <= n <= FFTPACK_MAX_N - 1 (uses internal length-(n + 1) RFFT)
 *     - wsave: float[fftpack_dsinti_wsave_len(n)]
 *              (equals float[(7 * n) / 2 + 3] when Bluestein dispatch is
 *               inactive for n + 1; at most float[19 * n] when active)
 *     - ifac:  int[FFTPACK_IFAC_LEN]
 *
 *   Simplified Real FFT (fftpack_ezffti / fftpack_ezfftf / fftpack_ezfftb):
 *     - a, b:  float[n / 2 + 1]
 *     - wsave: float[fftpack_ezffti_wsave_len(n)]
 *              (equals float[3 * n] when Bluestein dispatch is inactive;
 *               at most float[18 * n] when Bluestein dispatch is active)
 *     - ifac:  int[FFTPACK_IFAC_LEN]
 */

/* Quarter-wave discrete sine initialization, forward, and backward
   transforms */
FFTPACK_API void fftpack_dsinqi(int n, float *wsave, int *ifac);
FFTPACK_API void fftpack_dsinqf(int n, float *x, float *wsave, int *ifac);
FFTPACK_API void fftpack_dsinqb(int n, float *x, float *wsave, int *ifac);

/* Discrete cosine transform of a real even sequence */
FFTPACK_API void fftpack_dcosti(int n, float *wsave, int *ifac);
FFTPACK_API void fftpack_dcost(int n, float *x, float *wsave, int *ifac);

/* Discrete sine transform of a real odd sequence */
FFTPACK_API void fftpack_dsinti(int n, float *wsave, int *ifac);
FFTPACK_API void fftpack_dsint(int n, float *x, float *wsave, int *ifac);

/* Simplified real periodic Fourier transforms (explicit azero, a[], b[]
   arrays) */
FFTPACK_API void fftpack_ezffti(int n, float *wsave, int *ifac);
FFTPACK_API void fftpack_ezfftf(int n, const float *r, float *azero,
                                float *a, float *b, float *wsave, int *ifac);
FFTPACK_API void fftpack_ezfftb(int n, float *r, float azero,
                                const float *a, const float *b,
                                float *wsave, int *ifac);

#ifdef __cplusplus
}
#endif

#endif /* FFTPACK_C99_H */
