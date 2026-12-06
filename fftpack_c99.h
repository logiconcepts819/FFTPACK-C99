/****************************************************************************
 *                                                                          *
 * THIS FILE IS PART OF THE FFTPACK-C99 LIBRARY SOURCE CODE.                *
 *                                                                          *
 ****************************************************************************

  file: fftpack_c99.h
  function: Public interface for standalone C99 FFTPACK routines
  notes: Based on Paul N. Swarztrauber's public-domain NCAR FFTPACK
         and Christopher "Monty" Montgomery's 1996 OggSquish C port,
         extended with O(n log n) 5-smooth Bluestein dispatch for prime
         factors >= 47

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
 * Maximum supported transform length n without signed 32-bit int index overflow
 * or size_t * sizeof(float) byte-count overflow (both bounds apply regardless
 * of whether FFTPACK_NO_BLUESTEIN is defined so ABI limits stay uniform):
 *   - 64-bit: bounded by 2 * p + 4 * next_smooth5(2 * p - 1) <= INT32_MAX
 *     for the smallest prime p > n (in fftpack_cffti_wsave_len).
 *   - 32-bit: bounded so fftpack_dsinti_wsave_len(n) * sizeof(float) <=
 *     SIZE_MAX for all n <= FFTPACK_MAX_N - 1 (n = 43,740,006 would require
 *     prime n + 1 = 43,740,007; worst valid case is n = 43,739,952 with prime
 *     n + 1 = 43,739,953, yielding 1,071,629,599 floats <= UINT32_MAX / 4).
 *   - Note: single-precision float accumulation precision degrades above ~2^24.
 */
#if SIZE_MAX < 0xFFFFFFFFFFFFFFFFULL
#define FFTPACK_MAX_N 43740006
#else
#define FFTPACK_MAX_N 213778462
#endif

/*
 * Required length of the integer prime-factorization buffer (ifac):
 *   20 entries for the primary factorization of n (2 header entries + up to
 *   18 prime/radix factors, plus cached m_max at index 19) + up to 4 * 20 = 80
 *   entries caching the 5-smooth convolution factorizations ifac_m for each
 *   distinct Bluestein prime factor p >= 47 dividing n (at most 4 distinct
 *   primes >= 47 can divide n <= FFTPACK_MAX_N, since 47*53*59*61*67 >
 *   213,778,462).
 */
#define FFTPACK_IFAC_LEN 100

/*
 * Workspace Size Queries (in floats) for Exact Buffer Allocation:
 *   - All transforms use the front portion of wsave as per-call scratch
 *     memory during execution, so concurrent threads must use separate
 *     wsave buffers (ifac is read-only after *i() and safe to share).
 *   - When all prime factors of the underlying transform length are <= 43
 *     (or <= 73 for odd composite real transforms), these return the classic
 *     FFTPACK sizes.
 *   - When Bluestein dispatch is active (prime factors >= 47 for cfft, odd
 *     prime rfft, and even rfft; prime factors >= 79 for odd composite rfft),
 *     these include the precomputed chirp/kernel tables plus Bluestein
 *     scratch space.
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
 *   all 1 <= n <= FFTPACK_MAX_N; at most float[27 * n] overall.)
 *
 *   Real FFT (fftpack_drffti / fftpack_drfftf / fftpack_drfftb):
 *     - wsave: float[fftpack_drffti_wsave_len(n)]
 *              (equals float[2 * n] when all prime factors of n are <= 43,
 *               or <= 73 for odd composite n; at most float[24 * n] when
 *               Bluestein dispatch is active)
 *     - ifac:  int[FFTPACK_IFAC_LEN]  (supports n up to FFTPACK_IFAC_LEN via
 *                                      prime factorization)
 *
 *   Quarter-Wave Cosine Transform (fftpack_dcosqi / fftpack_dcosqf /
 *                                  fftpack_dcosqb):
 *     - wsave: float[fftpack_dcosqi_wsave_len(n)]
 *              (equals float[3 * n] when all prime factors of n are <= 43;
 *               at most float[25 * n] when prime factors >= 47 are present)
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
 *              (equals float[4 * n] when all prime factors of n are <= 43;
 *               at most float[24 * n] when prime factors >= 47 are present)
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
 *              (equals float[3 * n] when all prime factors of n are <= 43;
 *               at most float[25 * n] when prime factors >= 47 are present)
 *     - ifac:  int[FFTPACK_IFAC_LEN]
 *
 *   Even Discrete Cosine (fftpack_dcosti / fftpack_dcost):
 *     - wsave: float[fftpack_dcosti_wsave_len(n)]
 *              (equals float[3 * n] when all prime factors of n - 1 are <= 43;
 *               at most float[25 * n] when prime factors >= 47 are present)
 *     - ifac:  int[FFTPACK_IFAC_LEN]
 *
 *   Odd Discrete Sine (fftpack_dsinti / fftpack_dsint):
 *     - wsave: float[fftpack_dsinti_wsave_len(n)]
 *              (equals float[(9 * n) / 2 + 4] when all prime factors of n + 1
 *               are <= 43; at most float[27 * n] when prime factors >= 47 are
 *               present)
 *     - ifac:  int[FFTPACK_IFAC_LEN]
 *
 *   Simplified Real FFT (fftpack_ezffti / fftpack_ezfftf / fftpack_ezfftb):
 *     - a, b:  float[n / 2 + 1]
 *     - wsave: float[fftpack_ezffti_wsave_len(n)]
 *              (equals float[3 * n] when all prime factors of n are <= 43;
 *               at most float[25 * n] when prime factors >= 47 are present)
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
