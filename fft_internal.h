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
      if (nr != 0) {
        if (j >= 4 && nq < ntry) {
          nf++;
          ifac[nf + 1] = nl;
          nl = 1;
        }
        break;
      }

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

/* Base ifac block size: 2 header entries + up to 17 factors + m_max at slot 19
   in primary ifac (or 2 header + up to 18 factors in 5-smooth ifac_m) */
#define FFTPACK_IFAC_STRIDE      20
#define FFTPACK_IFAC_MMAX_SLOT   (FFTPACK_IFAC_STRIDE - 1)
#define FFTPACK_IFAC_SUB(ifac, idx) ((ifac) + FFTPACK_IFAC_STRIDE * (idx))

#ifndef FFTPACK_NO_BLUESTEIN
/*
 * Prime crossover threshold between O(p^2) generic passg/dradfg
 * and O(p log p) 5-smooth Bluestein convolution (applies uniformly to both
 * complex and real transforms). Overridable via -DBLUESTEIN_MIN_PRIME=...
 */
#  ifdef FFTPACK_HAS_AVX
#    ifndef BLUESTEIN_MIN_PRIME
#      define BLUESTEIN_MIN_PRIME 29
#    endif
#  elif defined(FFTPACK_HAS_SIMD)
#    ifndef BLUESTEIN_MIN_PRIME
#      define BLUESTEIN_MIN_PRIME 37
#    endif
#  else
#    ifndef BLUESTEIN_MIN_PRIME
#      define BLUESTEIN_MIN_PRIME 47
#    endif
#  endif

#  if BLUESTEIN_MIN_PRIME < 7
#    error "BLUESTEIN_MIN_PRIME must be >= 7 (radices 2, 3, 4, 5 are built-in)"
#  endif

/* Smallest 5-smooth integer (2^a * 3^b * 5^c) >= target */
static inline int fftpack_next_smooth5(int target) {
  if (target <= 1)
    return 1;

  int best = 0;
  for (int p5 = 1; ; p5 *= 5) {
    for (int p3 = p5; ; p3 *= 3) {
      int m = p3;
      while (m < target) {
        if (m > INT32_MAX / 2)
          break;
        m <<= 1;
      }
      if (m >= target && (best == 0 || m < best))
        best = m;
      if (p3 >= target || p3 > INT32_MAX / 3)
        break;
    }
    if (p5 >= target || p5 > INT32_MAX / 5)
      break;
  }
  return best;
}

/* Largest prime factor >= BLUESTEIN_MIN_PRIME in ifac (primes >= 7 sit in
   ascending order at the end of ifac, so ifac[nf + 1] is largest), or 0 */
static inline int fftpack_bluestein_max_prime(const int *ifac) {
  int nf = ifac[1];
  if (nf <= 0)
    return 0;
  int last_ip = ifac[nf + 1];
  return (last_ip >= BLUESTEIN_MIN_PRIME) ? last_ip : 0;
}

/* Rounds a float count up to a multiple of 8 (32 bytes) for SIMD alignment */
static inline size_t fftpack_round8(size_t count) {
  return (count + 7u) & ~(size_t)7u;
}

/* Advances p by 0..7 floats to a 32-byte boundary (requires +8 float slack) */
static inline float *fftpack_align32(float *p) {
  uintptr_t rem = (uintptr_t)p & 31u;
  size_t pad = (rem == 0u) ? 0u : ((32u - rem) / sizeof(float));
  return p + pad;
}

/* Scratch floats for Bluestein (a_buf + inner_ch + 32-byte alignment slack) */
static inline size_t fftpack_blue_scratch_floats(int m_max) {
  return 4u * (size_t)m_max + 8u;
}

/* Per-prime Bluestein table size (wa_m + half-kernel_fft + half-chirp),
   rounded up to a multiple of 8 floats (32 bytes) to preserve SIMD alignment */
static inline size_t fftpack_blue_prime_floats(int ip, int m) {
  size_t raw = 2u * (size_t)m + 2u * (size_t)(m / 2 + 1) + (size_t)(ip + 1);
  return fftpack_round8(raw);
}

/* Scans odd prime factors >= 7 of nl (after 2, 3, 5 are stripped), sets
   *p_max_out to the largest prime >= BLUESTEIN_MIN_PRIME (or 0), and returns
   total per-prime Bluestein table floats. */
static inline size_t fftpack_blue_scan_primes(int nl, int *p_max_out) {
  int p_max = 0;
  size_t per_prime = 0;
  for (int d = 7; nl > 1; d += 2) {
    if (d > nl / d)
      d = nl;
    if (nl % d == 0) {
      if (d >= BLUESTEIN_MIN_PRIME) {
        int m = fftpack_next_smooth5(2 * d - 1);
        if (d > p_max)
          p_max = d;
        per_prime += fftpack_blue_prime_floats(d, m);
      }
      while (nl % d == 0)
        nl /= d;
    }
  }
  *p_max_out = p_max;
  return per_prime;
}

/* Sums per-prime Bluestein table floats from an initialized ifac */
static inline size_t fftpack_blue_tables_floats_ifac(const int *ifac) {
  int nf = ifac[1];
  size_t per_prime = 0;
  int prev_ip = 0;
  int blue_idx = 0;
  for (int k = 0; k < nf; k++) {
    int ip = ifac[k + 2];
    if (ip >= BLUESTEIN_MIN_PRIME && ip != prev_ip) {
      blue_idx++;
      int m = FFTPACK_IFAC_SUB(ifac, blue_idx)[0];
      per_prime += fftpack_blue_prime_floats(ip, m);
      prev_ip = ip;
    }
  }
  return per_prime;
}

void fftpack_blue_init_tables(int *ifac, float *blue_scratch,
                              float *prime_tables);
void fftpack_blue_exec_inplace(int ip, float *a_buf, float *inner_ch,
                               const float *chirp, const float *kernel_fft,
                               float *wa_m, const int *ifac_m, float isign);
void fftpack_cfftf_real_prime(int n, float * FFTPACK_RESTRICT r,
                              float * FFTPACK_RESTRICT wsave,
                              const int * FFTPACK_RESTRICT ifac);
void fftpack_cfftb_real_prime(int n, float * FFTPACK_RESTRICT r,
                              float * FFTPACK_RESTRICT wsave,
                              const int * FFTPACK_RESTRICT ifac);
#endif

#endif /* FFTPACK_INTERNAL_H */
