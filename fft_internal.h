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
