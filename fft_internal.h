/****************************************************************************
 *                                                                          *
 * THIS FILE IS PART OF THE FFTPACK-C99 LIBRARY SOURCE CODE.                *
 *                                                                          *
 ****************************************************************************

  file: fft_internal.h
  function: Internal declarations and shared helpers for FFTPACK-C99
  notes: Private header shared across translation units (not installed)

 ****************************************************************************/

#ifndef FFTPACK_INTERNAL_H
#define FFTPACK_INTERNAL_H

#include "fftpack_c99.h"
#include "fft_simd.h"

/* Portable restrict qualifier (MSVC /TC requires __restrict) */
#ifndef FFTPACK_RESTRICT
#  if defined(_MSC_VER)
#    define FFTPACK_RESTRICT __restrict
#  elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 199901L
#    define FFTPACK_RESTRICT restrict
#  else
#    define FFTPACK_RESTRICT
#  endif
#endif

/* Shared Netlib FFTPACK prime/radix factorization helper */
static inline void fftpack_factor(int n, int *ifac, const int ntryh[4]) {
  int nl = n, nf = 0, j = -1, ntry = 0;

  while (nl != 1) {
    j++;
    ntry = (j < 4) ? ntryh[j] : (ntry + 2);

    for (;;) {
      int nq = nl / ntry;
      int nr = nl - ntry * nq;
      if (nr != 0)
        break;

      nf++;
      ifac[nf + 1] = ntry;
      nl = nq;
      if (ntry == 2 && nf != 1) {
        for (int i = 1; i < nf; i++) {
          int ib = nf - i + 1;
          ifac[ib + 1] = ifac[ib];
        }
        ifac[2] = 2;
      }

      if (nl == 1)
        break;
    }
  }

  ifac[0] = n;
  ifac[1] = nf;
}

/*
 * Vectorized paired SAXPY helpers shared by general-prime passes
 * (passg, dradfg, dradbg):
 *   init:  y1[i] = base[i] + a1 * x1[i];  y2[i] = a2 * x2[i]
 *   fmadd: y1[i] += a1 * x1[i];           y2[i] += a2 * x2[i]
 */
static inline void fftpack_vec_init_pair(
    float * FFTPACK_RESTRICT y1, float * FFTPACK_RESTRICT y2,
    const float * FFTPACK_RESTRICT base,
    const float * FFTPACK_RESTRICT x1, const float * FFTPACK_RESTRICT x2,
    float a1, float a2, int len) {
  int i = 0;
#ifdef FFTPACK_HAS_AVX
  {
    v8f va1 = v8f_set1(a1);
    v8f va2 = v8f_set1(a2);
    for (; i <= len - 8; i += 8) {
      v8f_storeu(y1 + i, v8f_fmadd(va1, v8f_loadu(x1 + i),
                                   v8f_loadu(base + i)));
      v8f_storeu(y2 + i, v8f_mul(va2, v8f_loadu(x2 + i)));
    }
  }
#endif
#ifdef FFTPACK_HAS_SIMD
  {
    v4f va1 = v4f_set1(a1);
    v4f va2 = v4f_set1(a2);
    for (; i <= len - 4; i += 4) {
      v4f_storeu(y1 + i, v4f_fmadd(va1, v4f_loadu(x1 + i),
                                   v4f_loadu(base + i)));
      v4f_storeu(y2 + i, v4f_mul(va2, v4f_loadu(x2 + i)));
    }
  }
#endif
  for (; i < len; i++) {
    y1[i] = base[i] + a1 * x1[i];
    y2[i] = a2 * x2[i];
  }
}

static inline void fftpack_vec_fmadd_pair(
    float * FFTPACK_RESTRICT y1, float * FFTPACK_RESTRICT y2,
    const float * FFTPACK_RESTRICT x1, const float * FFTPACK_RESTRICT x2,
    float a1, float a2, int len) {
  int i = 0;
#ifdef FFTPACK_HAS_AVX
  {
    v8f va1 = v8f_set1(a1);
    v8f va2 = v8f_set1(a2);
    for (; i <= len - 8; i += 8) {
      v8f_storeu(y1 + i, v8f_fmadd(va1, v8f_loadu(x1 + i),
                                   v8f_loadu(y1 + i)));
      v8f_storeu(y2 + i, v8f_fmadd(va2, v8f_loadu(x2 + i),
                                   v8f_loadu(y2 + i)));
    }
  }
#endif
#ifdef FFTPACK_HAS_SIMD
  {
    v4f va1 = v4f_set1(a1);
    v4f va2 = v4f_set1(a2);
    for (; i <= len - 4; i += 4) {
      v4f_storeu(y1 + i, v4f_fmadd(va1, v4f_loadu(x1 + i),
                                   v4f_loadu(y1 + i)));
      v4f_storeu(y2 + i, v4f_fmadd(va2, v4f_loadu(x2 + i),
                                   v4f_loadu(y2 + i)));
    }
  }
#endif
  for (; i < len; i++) {
    y1[i] += a1 * x1[i];
    y2[i] += a2 * x2[i];
  }
}

/* O(nf) workspace length query using an already-initialized drffti ifac */
size_t fftpack_drffti_wsave_len_ifac(int n, const int *ifac);

/* Base ifac block size (2 header entries + up to 18 factors) and m_max slot */
#define FFTPACK_IFAC_STRIDE      20
#define FFTPACK_IFAC_MMAX_SLOT   (FFTPACK_IFAC_STRIDE - 1)
#define FFTPACK_IFAC_SUB(ifac, idx) ((ifac) + FFTPACK_IFAC_STRIDE * (idx))

#ifndef FFTPACK_NO_BLUESTEIN
/*
 * Prime crossover thresholds between O(p^2) generic passg/dradfg
 * and O(p log p) 5-smooth Bluestein convolution.
 * Can be overridden at compile time via -DBLUESTEIN_MIN_PRIME=...
 * and -DRFFT_COMPOSITE_MIN_PRIME=... when benchmarking new architectures.
 */
#  ifdef FFTPACK_HAS_AVX
#    ifndef BLUESTEIN_MIN_PRIME
#      define BLUESTEIN_MIN_PRIME 29
#    endif
#    ifndef RFFT_COMPOSITE_MIN_PRIME
#      define RFFT_COMPOSITE_MIN_PRIME 47
#    endif
#  elif defined(FFTPACK_HAS_SIMD)
#    ifndef BLUESTEIN_MIN_PRIME
#      define BLUESTEIN_MIN_PRIME 37
#    endif
#    ifndef RFFT_COMPOSITE_MIN_PRIME
#      define RFFT_COMPOSITE_MIN_PRIME 59
#    endif
#  else
#    ifndef BLUESTEIN_MIN_PRIME
#      define BLUESTEIN_MIN_PRIME 47
#    endif
#    ifndef RFFT_COMPOSITE_MIN_PRIME
#      define RFFT_COMPOSITE_MIN_PRIME 79
#    endif
#  endif

#  if BLUESTEIN_MIN_PRIME < 7
#    error "BLUESTEIN_MIN_PRIME must be >= 7 (radices 2, 3, 4, 5 are built-in)"
#  endif

void fftpack_cfftf_real_prime(int n, float * FFTPACK_RESTRICT r,
                              float * FFTPACK_RESTRICT wsave,
                              const int * FFTPACK_RESTRICT ifac);
void fftpack_cfftb_real_prime(int n, float * FFTPACK_RESTRICT r,
                              float * FFTPACK_RESTRICT wsave,
                              const int * FFTPACK_RESTRICT ifac);
#endif

#endif /* FFTPACK_INTERNAL_H */
