/****************************************************************************
 *                                                                          *
 * THIS FILE IS PART OF THE FFTPACK-C99 LIBRARY SOURCE CODE.                *
 *                                                                          *
 ****************************************************************************

  file: fftpack_c99.h
  function: Public interface for standalone C99 FFTPACK routines
  notes: Based on Paul N. Swarztrauber's public-domain NCAR FFTPACK
         and Christopher "Monty" Montgomery's 1996 OggSquish C port,
         modernized with opaque arena-allocated plans, thread-safe const
         external-work execution, and O(n log n) hybrid 5-smooth Rader and
         Bluestein dispatch (>= 29 with AVX, >= 31 with 128-bit SIMD,
         >= 47 in scalar mode)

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
 * overflow or size_t arena byte-count overflow (uniform across build modes):
 *   - 64-bit: 215,656,440 (well below the 531,441,000 signed 32-bit internal
 *     Bluestein index ceiling).
 *   - 32-bit: 64,800,036 (bounded so fftpack_dsint_plan_bytes(n) <= SIZE_MAX
 *     for all valid 1 <= n <= FFTPACK_MAX_N - 1 within a 4 GiB address space).
 *   - Note: single-precision float accumulation precision degrades above ~2^24.
 */
#if SIZE_MAX < 0xFFFFFFFFFFFFFFFFULL
#define FFTPACK_MAX_N 64800036
#else
#define FFTPACK_MAX_N 215656440
#endif

/*
 * Opaque per-family plan types (caller-allocated, zero internal malloc):
 *
 *   1. Single-allocation path (embedded scratch buffer):
 *        size_t bytes = fftpack_drfft_plan_bytes(n);
 *        if (!bytes) return;
 *        fftpack_drfft_plan *plan = fftpack_drffti(n, malloc(bytes));
 *        if (!plan) return;
 *        fftpack_drfftf(plan, data);
 *        fftpack_drfftb(plan, data);
 *        free(plan);  // plan == mem when mem is pointer-aligned
 *
 *   2. Multi-threaded shared-plan path (const plan + per-thread work):
 *        size_t pbytes = fftpack_drfft_plan_bytes_no_work(n);
 *        if (!pbytes) return;
 *        const fftpack_drfft_plan *plan =
 *            fftpack_drffti_no_work(n, malloc(pbytes));
 *        if (!plan) return;
 *        size_t wlen = fftpack_drfft_work_len(plan); // floats per thread
 *        // In each worker thread:
 *        float *work = malloc(wlen * sizeof(float));
 *        fftpack_drfftf_work(plan, thread_data, work);
 *
 *   - `mem` passed to *i() / *i_no_work() must be at least pointer-aligned
 *     (e.g., from malloc() or an aligned byte buffer); internal SIMD tables
 *     and scratch slices are aligned to 32 bytes automatically.
 *   - *_plan_bytes*(n) returns 0 on out-of-range n; *i*() returns NULL on
 *     out-of-range n, NULL mem, or misaligned mem.
 */
typedef struct fftpack_drfft_plan fftpack_drfft_plan;
typedef struct fftpack_cfft_plan  fftpack_cfft_plan;
typedef struct fftpack_dcosq_plan fftpack_dcosq_plan;
typedef struct fftpack_dsinq_plan fftpack_dsinq_plan;
typedef struct fftpack_dcost_plan fftpack_dcost_plan;
typedef struct fftpack_dsint_plan fftpack_dsint_plan;
typedef struct fftpack_ezfft_plan fftpack_ezfft_plan;

/* ==========================================================================
 * 1. Real Periodic FFT (drfft: 1 <= n <= FFTPACK_MAX_N, unnormalized / n)
 * ========================================================================== */
FFTPACK_API size_t fftpack_drfft_plan_bytes(int n);
FFTPACK_API size_t fftpack_drfft_plan_bytes_no_work(int n);
FFTPACK_API size_t fftpack_drfft_work_len(const fftpack_drfft_plan *plan);

FFTPACK_API fftpack_drfft_plan *fftpack_drffti(int n, void *mem);
FFTPACK_API fftpack_drfft_plan *fftpack_drffti_no_work(int n, void *mem);

FFTPACK_API void fftpack_drfftf(fftpack_drfft_plan *plan, float *r);
FFTPACK_API void fftpack_drfftb(fftpack_drfft_plan *plan, float *r);
FFTPACK_API void fftpack_drfftf_work(const fftpack_drfft_plan *plan,
                                     float *r, float *work);
FFTPACK_API void fftpack_drfftb_work(const fftpack_drfft_plan *plan,
                                     float *r, float *work);

/* ==========================================================================
 * 2. Complex FFT (cfft: 1 <= n <= FFTPACK_MAX_N, c[2*n], unnormalized / n)
 * ========================================================================== */
FFTPACK_API size_t fftpack_cfft_plan_bytes(int n);
FFTPACK_API size_t fftpack_cfft_plan_bytes_no_work(int n);
FFTPACK_API size_t fftpack_cfft_work_len(const fftpack_cfft_plan *plan);

FFTPACK_API fftpack_cfft_plan *fftpack_cffti(int n, void *mem);
FFTPACK_API fftpack_cfft_plan *fftpack_cffti_no_work(int n, void *mem);

FFTPACK_API void fftpack_cfftf(fftpack_cfft_plan *plan, float *c);
FFTPACK_API void fftpack_cfftb(fftpack_cfft_plan *plan, float *c);
FFTPACK_API void fftpack_cfftf_work(const fftpack_cfft_plan *plan,
                                    float *c, float *work);
FFTPACK_API void fftpack_cfftb_work(const fftpack_cfft_plan *plan,
                                    float *c, float *work);

/* ==========================================================================
 * 3. Quarter-Wave Cosine Transform (dcosq: 1 <= n <= FFTPACK_MAX_N, / 4n)
 * ========================================================================== */
FFTPACK_API size_t fftpack_dcosq_plan_bytes(int n);
FFTPACK_API size_t fftpack_dcosq_plan_bytes_no_work(int n);
FFTPACK_API size_t fftpack_dcosq_work_len(const fftpack_dcosq_plan *plan);

FFTPACK_API fftpack_dcosq_plan *fftpack_dcosqi(int n, void *mem);
FFTPACK_API fftpack_dcosq_plan *fftpack_dcosqi_no_work(int n, void *mem);

FFTPACK_API void fftpack_dcosqf(fftpack_dcosq_plan *plan, float *x);
FFTPACK_API void fftpack_dcosqb(fftpack_dcosq_plan *plan, float *x);
FFTPACK_API void fftpack_dcosqf_work(const fftpack_dcosq_plan *plan,
                                     float *x, float *work);
FFTPACK_API void fftpack_dcosqb_work(const fftpack_dcosq_plan *plan,
                                     float *x, float *work);

/* ==========================================================================
 * 4. Quarter-Wave Sine Transform (dsinq: 1 <= n <= FFTPACK_MAX_N, / 4n)
 * ========================================================================== */
FFTPACK_API size_t fftpack_dsinq_plan_bytes(int n);
FFTPACK_API size_t fftpack_dsinq_plan_bytes_no_work(int n);
FFTPACK_API size_t fftpack_dsinq_work_len(const fftpack_dsinq_plan *plan);

FFTPACK_API fftpack_dsinq_plan *fftpack_dsinqi(int n, void *mem);
FFTPACK_API fftpack_dsinq_plan *fftpack_dsinqi_no_work(int n, void *mem);

FFTPACK_API void fftpack_dsinqf(fftpack_dsinq_plan *plan, float *x);
FFTPACK_API void fftpack_dsinqb(fftpack_dsinq_plan *plan, float *x);
FFTPACK_API void fftpack_dsinqf_work(const fftpack_dsinq_plan *plan,
                                     float *x, float *work);
FFTPACK_API void fftpack_dsinqb_work(const fftpack_dsinq_plan *plan,
                                     float *x, float *work);

/* ==========================================================================
 * 5. Even Discrete Cosine Transform (dcost: 1 <= n <= FFTPACK_MAX_N, / 2(n-1))
 * ========================================================================== */
FFTPACK_API size_t fftpack_dcost_plan_bytes(int n);
FFTPACK_API size_t fftpack_dcost_plan_bytes_no_work(int n);
FFTPACK_API size_t fftpack_dcost_work_len(const fftpack_dcost_plan *plan);

FFTPACK_API fftpack_dcost_plan *fftpack_dcosti(int n, void *mem);
FFTPACK_API fftpack_dcost_plan *fftpack_dcosti_no_work(int n, void *mem);

FFTPACK_API void fftpack_dcost(fftpack_dcost_plan *plan, float *x);
FFTPACK_API void fftpack_dcost_work(const fftpack_dcost_plan *plan,
                                    float *x, float *work);

/* ==========================================================================
 * 6. Odd Discrete Sine Transform (dsint: 1 <= n <= FFTPACK_MAX_N - 1, / 2(n+1))
 * ========================================================================== */
FFTPACK_API size_t fftpack_dsint_plan_bytes(int n);
FFTPACK_API size_t fftpack_dsint_plan_bytes_no_work(int n);
FFTPACK_API size_t fftpack_dsint_work_len(const fftpack_dsint_plan *plan);

FFTPACK_API fftpack_dsint_plan *fftpack_dsinti(int n, void *mem);
FFTPACK_API fftpack_dsint_plan *fftpack_dsinti_no_work(int n, void *mem);

FFTPACK_API void fftpack_dsint(fftpack_dsint_plan *plan, float *x);
FFTPACK_API void fftpack_dsint_work(const fftpack_dsint_plan *plan,
                                    float *x, float *work);

/* ==========================================================================
 * 7. Simplified Real Periodic FFT (ezfft: 1 <= n <= FFTPACK_MAX_N, a,b[n/2+1])
 * ========================================================================== */
FFTPACK_API size_t fftpack_ezfft_plan_bytes(int n);
FFTPACK_API size_t fftpack_ezfft_plan_bytes_no_work(int n);
FFTPACK_API size_t fftpack_ezfft_work_len(const fftpack_ezfft_plan *plan);

FFTPACK_API fftpack_ezfft_plan *fftpack_ezffti(int n, void *mem);
FFTPACK_API fftpack_ezfft_plan *fftpack_ezffti_no_work(int n, void *mem);

FFTPACK_API void fftpack_ezfftf(fftpack_ezfft_plan *plan, const float *r,
                                float *azero, float *a, float *b);
FFTPACK_API void fftpack_ezfftb(fftpack_ezfft_plan *plan, float *r,
                                float azero, const float *a, const float *b);
FFTPACK_API void fftpack_ezfftf_work(const fftpack_ezfft_plan *plan,
                                     const float *r, float *azero,
                                     float *a, float *b, float *work);
FFTPACK_API void fftpack_ezfftb_work(const fftpack_ezfft_plan *plan,
                                     float *r, float azero,
                                     const float *a, const float *b,
                                     float *work);

#ifdef __cplusplus
}
#endif

#endif /* FFTPACK_C99_H */
