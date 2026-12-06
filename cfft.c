/****************************************************************************
 *                                                                          *
 * THIS FILE IS PART OF THE FFTPACK-C99 LIBRARY SOURCE CODE.                *
 *                                                                          *
 ****************************************************************************

  file: cfft.c
  function: Complex fast discrete Fourier transforms and inverses
  notes: Goto-free C99 translation of Netlib FFTPACK cfft routines, extended
         with O(n log n) 5-smooth Bluestein dispatch for prime factors >= 47

 ****************************************************************************/

/* These Fourier routines are based on the routines of the same names from the
   NETLIB fftpack fortran library developed by Paul N. Swarztrauber at the
   National Center for Atmospheric Research in Boulder, CO USA.  They have been
   translated into standalone, goto-free C99 for FFTPACK-C99 and extended with
   O(n log n) 5-smooth Bluestein support for prime factors >= 47. */

/* As the original fortran library is public domain, the C routines in this file
   are hereby released into the public domain as well. */

#include <math.h>
#include "fft_internal.h"

static inline void cfftf1(int n, float *c, float *ch, float *wa,
                          const int *ifac, float isign);

#ifndef FFTPACK_NO_BLUESTEIN
/* Smallest 5-smooth integer (2^a * 3^b * 5^c) >= target */
static int next_smooth5(int target) {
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

/* Largest prime factor >= BLUESTEIN_MIN_PRIME in sorted ifac, or 0 if none */
static inline int bluestein_max_prime(const int *ifac) {
  int nf = ifac[1];
  if (nf <= 0)
    return 0;
  int last_ip = ifac[nf + 1];
  return (last_ip >= BLUESTEIN_MIN_PRIME) ? last_ip : 0;
}
#endif

static void cffti1(int n, float *wa, int *ifac) {
  static const int ntryh[4] = { 3, 4, 2, 5 };
  static const float tpi = 6.28318530717958647692528676655900577f;
  int k1, l1, l2, ld, ii, ip, i, j, ido, ipm, nfm1, nf;
  float argh, argld, fi, arg;

  fftpack_factor(n, ifac, ntryh);

  nf = ifac[1];
  argh = tpi / (float)n;
  i = 0;
  nfm1 = nf - 1;
  l1 = 1;

  if (nfm1 == 0)
    return;

  for (k1 = 0; k1 < nfm1; k1++) {
    ip = ifac[k1 + 2];
    ld = 0;
    l2 = l1 * ip;
    ido = n / l2;
    ipm = ip - 1;

    for (j = 0; j < ipm; j++) {
      ld += l1;
      argld = (float)ld * argh;
      fi = 0.0f;
      for (ii = 0; ii < ido; ii++) {
        arg = fi * argld;
        wa[i++] = cosf(arg);
        wa[i++] = sinf(arg);
        fi += 1.0f;
      }
    }
    l1 = l2;
  }
}

FFTPACK_API size_t fftpack_cffti_wsave_len(int n) {
  if (n <= 0 || n > FFTPACK_MAX_N) return 0;
#ifdef FFTPACK_NO_BLUESTEIN
  return (size_t)(4 * n);
#else
  if (n == 1)
    return 4;

  int nl = n;
  int p_max = 0;
  size_t per_prime_floats = 0;

  while (nl % 2 == 0) nl /= 2;
  while (nl % 3 == 0) nl /= 3;
  while (nl % 5 == 0) nl /= 5;

  for (int d = 7; nl > 1; d += 2) {
    if (d * d > nl)
      d = nl;
    if (nl % d == 0) {
      if (d >= BLUESTEIN_MIN_PRIME) {
        int m = next_smooth5(2 * d - 1);
        if (d > p_max)
          p_max = d;
        per_prime_floats += (size_t)(2 * d + 4 * m);
      }
      while (nl % d == 0)
        nl /= d;
    }
  }

  if (p_max == 0)
    return (size_t)(4 * n);

  int m_max = next_smooth5(2 * p_max - 1);
  return (size_t)(4 * n) + (size_t)(4 * m_max) + per_prime_floats;
#endif
}

#ifndef FFTPACK_NO_BLUESTEIN
static void bluestein_init_prime(int ip, int m, float *chirp, float *kernel_fft,
                                 float *scratch_ch, float *wa_pow2,
                                 const int *ifac_pow2) {
  static const double pi = 3.14159265358979323846264338327950288;
  uint64_t two_p = 2ULL * (uint64_t)ip;

  for (int k = 0; k < ip; k++) {
    uint64_t rem = ((uint64_t)k * (uint64_t)k) % two_p;
    double angle = -pi * (double)rem / (double)ip;
    chirp[2 * k]     = (float)cos(angle);
    chirp[2 * k + 1] = (float)sin(angle);
  }

  for (int k = 0; k < 2 * m; k++) {
    kernel_fft[k] = 0.0f;
  }
  kernel_fft[0] = chirp[0];
  kernel_fft[1] = -chirp[1];
  for (int k = 1; k < ip; k++) {
    float re = chirp[2 * k];
    float im = -chirp[2 * k + 1];
    kernel_fft[2 * k]           = re;
    kernel_fft[2 * k + 1]       = im;
    kernel_fft[2 * (m - k)]     = re;
    kernel_fft[2 * (m - k) + 1] = im;
  }

  cfftf1(m, kernel_fft, scratch_ch, wa_pow2, ifac_pow2, -1.0f);
}
#endif

FFTPACK_API void fftpack_cffti(int n, float *wsave, int *ifac) {
  if (n <= 1 || n > FFTPACK_MAX_N)
    return;

  float *wa = wsave + 2 * n;
  cffti1(n, wa, ifac);

#ifndef FFTPACK_NO_BLUESTEIN
  int p_max = bluestein_max_prime(ifac);
  if (p_max == 0)
    return;

  int nf = ifac[1];
  int m_max = next_smooth5(2 * p_max - 1);
  ifac[FFTPACK_IFAC_MMAX_SLOT] = m_max;

  float *blue_scratch = wsave + 4 * n;
  float *prime_tables = blue_scratch + 4 * m_max;

  size_t offset = 0;
  int prev_ip = 0;
  int blue_idx = 0;
  for (int k = 0; k < nf; k++) {
    int ip = ifac[k + 2];
    if (ip >= BLUESTEIN_MIN_PRIME && ip != prev_ip) {
      int m = next_smooth5(2 * ip - 1);
      blue_idx++;
      int *ifac_m = FFTPACK_IFAC_SUB(ifac, blue_idx);

      float *chirp      = prime_tables + offset;
      float *kernel_fft = chirp + 2 * ip;
      float *wa_m       = kernel_fft + 2 * m;

      cffti1(m, wa_m, ifac_m);
      bluestein_init_prime(ip, m, chirp, kernel_fft, blue_scratch, wa_m,
                           ifac_m);

      offset += (size_t)(2 * ip + 4 * m);
      prev_ip = ip;
    }
  }
#endif
}

/* CC(ido, 2, l1), CH(ido, l1, 2) */
static inline void pass2(int ido, int l1, const float *cc, float *ch,
                         const float *wa1, float isign) {
  int i, k;
  int t0 = l1 * ido;
  int c_step = 2 * ido;
  int h_step = ido;

  if (ido <= 2) {
    for (k = 0; k < l1; k++) {
      const float *c0 = cc + k * c_step;
      const float *c1 = c0 + ido;
      float *h0 = ch + k * h_step;
      float *h1 = h0 + t0;
      h0[0] = c0[0] + c1[0];
      h1[0] = c0[0] - c1[0];
      h0[1] = c0[1] + c1[1];
      h1[1] = c0[1] - c1[1];
    }
    return;
  }

  for (k = 0; k < l1; k++) {
    const float *c0 = cc + k * c_step;
    const float *c1 = c0 + ido;
    float *h0 = ch + k * h_step;
    float *h1 = h0 + t0;
    for (i = 0; i < ido; i += 2) {
      float tr2 = c0[i] - c1[i];
      float ti2 = c0[i + 1] - c1[i + 1];
      h0[i]     = c0[i] + c1[i];
      h0[i + 1] = c0[i + 1] + c1[i + 1];
      h1[i]     = wa1[i] * tr2 - isign * wa1[i + 1] * ti2;
      h1[i + 1] = wa1[i] * ti2 + isign * wa1[i + 1] * tr2;
    }
  }
}

/* CC(ido, 3, l1), CH(ido, l1, 3) */
static inline void pass3(int ido, int l1, const float *cc, float *ch,
                         const float *wa1, const float *wa2, float isign) {
  static const float taur = -0.5f;
  const float taui = isign * 0.86602540378443864676372317075293618f;
  int i, k;
  int t0 = l1 * ido;
  int c_step = 3 * ido;
  int h_step = ido;

  if (ido == 2) {
    for (k = 0; k < l1; k++) {
      const float *c0 = cc + k * c_step;
      const float *c1 = c0 + ido;
      const float *c2 = c1 + ido;
      float *h0 = ch + k * h_step;
      float *h1 = h0 + t0;
      float *h2 = h1 + t0;
      float tr2 = c1[0] + c2[0];
      float cr2 = c0[0] + taur * tr2;
      float ti2 = c1[1] + c2[1];
      float ci2 = c0[1] + taur * ti2;
      float cr3 = taui * (c1[0] - c2[0]);
      float ci3 = taui * (c1[1] - c2[1]);
      h0[0] = c0[0] + tr2;
      h0[1] = c0[1] + ti2;
      h1[0] = cr2 - ci3;
      h1[1] = ci2 + cr3;
      h2[0] = cr2 + ci3;
      h2[1] = ci2 - cr3;
    }
    return;
  }

  for (k = 0; k < l1; k++) {
    const float *c0 = cc + k * c_step;
    const float *c1 = c0 + ido;
    const float *c2 = c1 + ido;
    float *h0 = ch + k * h_step;
    float *h1 = h0 + t0;
    float *h2 = h1 + t0;
    for (i = 0; i < ido; i += 2) {
      float tr2 = c1[i] + c2[i];
      float cr2 = c0[i] + taur * tr2;
      float ti2 = c1[i + 1] + c2[i + 1];
      float ci2 = c0[i + 1] + taur * ti2;
      float cr3 = taui * (c1[i] - c2[i]);
      float ci3 = taui * (c1[i + 1] - c2[i + 1]);
      float dr2 = cr2 - ci3;
      float dr3 = cr2 + ci3;
      float di2 = ci2 + cr3;
      float di3 = ci2 - cr3;
      h0[i]     = c0[i] + tr2;
      h0[i + 1] = c0[i + 1] + ti2;
      h1[i]     = wa1[i] * dr2 - isign * wa1[i + 1] * di2;
      h1[i + 1] = wa1[i] * di2 + isign * wa1[i + 1] * dr2;
      h2[i]     = wa2[i] * dr3 - isign * wa2[i + 1] * di3;
      h2[i + 1] = wa2[i] * di3 + isign * wa2[i + 1] * dr3;
    }
  }
}

/* CC(ido, 4, l1), CH(ido, l1, 4) */
static inline void pass4(int ido, int l1, const float *cc, float *ch,
                         const float *wa1, const float *wa2, const float *wa3,
                         float isign) {
  int i, k;
  int t0 = l1 * ido;
  int c_step = 4 * ido;
  int h_step = ido;

  if (ido == 2) {
    for (k = 0; k < l1; k++) {
      const float *c0 = cc + k * c_step;
      const float *c1 = c0 + ido;
      const float *c2 = c1 + ido;
      const float *c3 = c2 + ido;
      float *h0 = ch + k * h_step;
      float *h1 = h0 + t0;
      float *h2 = h1 + t0;
      float *h3 = h2 + t0;
      float ti1 = c0[1] - c2[1];
      float ti2 = c0[1] + c2[1];
      float tr4 = isign * (c3[1] - c1[1]);
      float ti3 = c1[1] + c3[1];
      float tr1 = c0[0] - c2[0];
      float tr2 = c0[0] + c2[0];
      float ti4 = isign * (c1[0] - c3[0]);
      float tr3 = c1[0] + c3[0];
      h0[0] = tr2 + tr3;
      h2[0] = tr2 - tr3;
      h0[1] = ti2 + ti3;
      h2[1] = ti2 - ti3;
      h1[0] = tr1 + tr4;
      h3[0] = tr1 - tr4;
      h1[1] = ti1 + ti4;
      h3[1] = ti1 - ti4;
    }
    return;
  }

  for (k = 0; k < l1; k++) {
    const float *c0 = cc + k * c_step;
    const float *c1 = c0 + ido;
    const float *c2 = c1 + ido;
    const float *c3 = c2 + ido;
    float *h0 = ch + k * h_step;
    float *h1 = h0 + t0;
    float *h2 = h1 + t0;
    float *h3 = h2 + t0;
    for (i = 0; i < ido; i += 2) {
      float ti1 = c0[i + 1] - c2[i + 1];
      float ti2 = c0[i + 1] + c2[i + 1];
      float ti3 = c1[i + 1] + c3[i + 1];
      float tr4 = isign * (c3[i + 1] - c1[i + 1]);
      float tr1 = c0[i] - c2[i];
      float tr2 = c0[i] + c2[i];
      float ti4 = isign * (c1[i] - c3[i]);
      float tr3 = c1[i] + c3[i];
      float cr3 = tr2 - tr3;
      float ci3 = ti2 - ti3;
      float cr2 = tr1 + tr4;
      float cr4 = tr1 - tr4;
      float ci2 = ti1 + ti4;
      float ci4 = ti1 - ti4;
      h0[i]     = tr2 + tr3;
      h0[i + 1] = ti2 + ti3;
      h1[i]     = wa1[i] * cr2 - isign * wa1[i + 1] * ci2;
      h1[i + 1] = wa1[i] * ci2 + isign * wa1[i + 1] * cr2;
      h2[i]     = wa2[i] * cr3 - isign * wa2[i + 1] * ci3;
      h2[i + 1] = wa2[i] * ci3 + isign * wa2[i + 1] * cr3;
      h3[i]     = wa3[i] * cr4 - isign * wa3[i + 1] * ci4;
      h3[i + 1] = wa3[i] * ci4 + isign * wa3[i + 1] * cr4;
    }
  }
}

/* CC(ido, 5, l1), CH(ido, l1, 5) */
static inline void pass5(int ido, int l1, const float *cc, float *ch,
                         const float *wa1, const float *wa2, const float *wa3,
                         const float *wa4, float isign) {
  static const float tr11 = 0.30901699437494742410229341718281906f;
  const float ti11 = isign * 0.95105651629515357211643933337938214f;
  static const float tr12 = -0.80901699437494742410229341718281906f;
  const float ti12 = isign * 0.58778525229247312916870595463907277f;
  int i, k;
  int t0 = l1 * ido;
  int c_step = 5 * ido;
  int h_step = ido;

  if (ido == 2) {
    for (k = 0; k < l1; k++) {
      const float *c0 = cc + k * c_step;
      const float *c1 = c0 + ido;
      const float *c2 = c1 + ido;
      const float *c3 = c2 + ido;
      const float *c4 = c3 + ido;
      float *h0 = ch + k * h_step;
      float *h1 = h0 + t0;
      float *h2 = h1 + t0;
      float *h3 = h2 + t0;
      float *h4 = h3 + t0;
      float ti5 = c1[1] - c4[1];
      float ti2 = c1[1] + c4[1];
      float ti4 = c2[1] - c3[1];
      float ti3 = c2[1] + c3[1];
      float tr5 = c1[0] - c4[0];
      float tr2 = c1[0] + c4[0];
      float tr4 = c2[0] - c3[0];
      float tr3 = c2[0] + c3[0];
      float cr2 = c0[0] + tr11 * tr2 + tr12 * tr3;
      float ci2 = c0[1] + tr11 * ti2 + tr12 * ti3;
      float cr3 = c0[0] + tr12 * tr2 + tr11 * tr3;
      float ci3 = c0[1] + tr12 * ti2 + tr11 * ti3;
      float cr5 = ti11 * tr5 + ti12 * tr4;
      float ci5 = ti11 * ti5 + ti12 * ti4;
      float cr4 = ti12 * tr5 - ti11 * tr4;
      float ci4 = ti12 * ti5 - ti11 * ti4;
      h0[0] = c0[0] + tr2 + tr3;
      h0[1] = c0[1] + ti2 + ti3;
      h1[0] = cr2 - ci5;
      h1[1] = ci2 + cr5;
      h2[0] = cr3 - ci4;
      h2[1] = ci3 + cr4;
      h3[0] = cr3 + ci4;
      h3[1] = ci3 - cr4;
      h4[0] = cr2 + ci5;
      h4[1] = ci2 - cr5;
    }
    return;
  }

  for (k = 0; k < l1; k++) {
    const float *c0 = cc + k * c_step;
    const float *c1 = c0 + ido;
    const float *c2 = c1 + ido;
    const float *c3 = c2 + ido;
    const float *c4 = c3 + ido;
    float *h0 = ch + k * h_step;
    float *h1 = h0 + t0;
    float *h2 = h1 + t0;
    float *h3 = h2 + t0;
    float *h4 = h3 + t0;
    for (i = 0; i < ido; i += 2) {
      float ti5 = c1[i + 1] - c4[i + 1];
      float ti2 = c1[i + 1] + c4[i + 1];
      float ti4 = c2[i + 1] - c3[i + 1];
      float ti3 = c2[i + 1] + c3[i + 1];
      float tr5 = c1[i] - c4[i];
      float tr2 = c1[i] + c4[i];
      float tr4 = c2[i] - c3[i];
      float tr3 = c2[i] + c3[i];
      float cr2 = c0[i] + tr11 * tr2 + tr12 * tr3;
      float ci2 = c0[i + 1] + tr11 * ti2 + tr12 * ti3;
      float cr3 = c0[i] + tr12 * tr2 + tr11 * tr3;
      float ci3 = c0[i + 1] + tr12 * ti2 + tr11 * ti3;
      float cr5 = ti11 * tr5 + ti12 * tr4;
      float ci5 = ti11 * ti5 + ti12 * ti4;
      float cr4 = ti12 * tr5 - ti11 * tr4;
      float ci4 = ti12 * ti5 - ti11 * ti4;
      float dr3 = cr3 - ci4;
      float dr4 = cr3 + ci4;
      float di3 = ci3 + cr4;
      float di4 = ci3 - cr4;
      float dr5 = cr2 + ci5;
      float dr2 = cr2 - ci5;
      float di5 = ci2 - cr5;
      float di2 = ci2 + cr5;
      h0[i]     = c0[i] + tr2 + tr3;
      h0[i + 1] = c0[i + 1] + ti2 + ti3;
      h1[i]     = wa1[i] * dr2 - isign * wa1[i + 1] * di2;
      h1[i + 1] = wa1[i] * di2 + isign * wa1[i + 1] * dr2;
      h2[i]     = wa2[i] * dr3 - isign * wa2[i + 1] * di3;
      h2[i + 1] = wa2[i] * di3 + isign * wa2[i + 1] * dr3;
      h3[i]     = wa3[i] * dr4 - isign * wa3[i + 1] * di4;
      h3[i + 1] = wa3[i] * di4 + isign * wa3[i + 1] * dr4;
      h4[i]     = wa4[i] * dr5 - isign * wa4[i + 1] * di5;
      h4[i + 1] = wa4[i] * di5 + isign * wa4[i + 1] * dr5;
    }
  }
}

/* CC(ido, ip, l1), CH(ido, l1, ip), C1(ido, l1, ip), C2(idl1, ip),
   CH2(idl1, ip) */
static inline void passg(int *nac, int ido, int ip, int l1, int idl1,
                         float *cc, float *c1, float *c2, float *ch, float *ch2,
                         const float *wa, float isign) {
  static const float tpi = 6.28318530717958647692528676655900577f;
  int idot = ido / 2;
  int ipph = (ip + 1) / 2;
  int i, j, k, l, ik, idij, idj;
  float arg = isign * tpi / (float)ip;
  float dcp = cosf(arg);
  float dsp = sinf(arg);

  if (ido >= l1) {
    for (j = 1; j < ipph; j++) {
      int jc = ip - j;
      for (k = 0; k < l1; k++) {
        for (i = 0; i < ido; i++) {
          ch[(i + k * ido) + j * idl1] =
              cc[i + (j + k * ip) * ido] + cc[i + (jc + k * ip) * ido];
          ch[(i + k * ido) + jc * idl1] =
              cc[i + (j + k * ip) * ido] - cc[i + (jc + k * ip) * ido];
        }
      }
    }
    for (k = 0; k < l1; k++) {
      for (i = 0; i < ido; i++) {
        ch[i + k * ido] = cc[i + k * ip * ido];
      }
    }
  } else {
    for (j = 1; j < ipph; j++) {
      int jc = ip - j;
      for (i = 0; i < ido; i++) {
        for (k = 0; k < l1; k++) {
          ch[(i + k * ido) + j * idl1] =
              cc[i + (j + k * ip) * ido] + cc[i + (jc + k * ip) * ido];
          ch[(i + k * ido) + jc * idl1] =
              cc[i + (j + k * ip) * ido] - cc[i + (jc + k * ip) * ido];
        }
      }
    }
    for (i = 0; i < ido; i++) {
      for (k = 0; k < l1; k++) {
        ch[i + k * ido] = cc[i + k * ip * ido];
      }
    }
  }

  float ar1 = 1.0f, ai1 = 0.0f;
  for (l = 1; l < ipph; l++) {
    int lc = ip - l;
    float ar1h = dcp * ar1 - dsp * ai1;
    ai1 = dcp * ai1 + dsp * ar1;
    ar1 = ar1h;
    for (ik = 0; ik < idl1; ik++) {
      c2[ik + l * idl1]  = ch2[ik] + ar1 * ch2[ik + idl1];
      c2[ik + lc * idl1] = ai1 * ch2[ik + (ip - 1) * idl1];
    }
    float dc2 = ar1, ds2 = ai1;
    float ar2 = ar1, ai2 = ai1;
    for (j = 2; j < ipph; j++) {
      int jc = ip - j;
      float ar2h = dc2 * ar2 - ds2 * ai2;
      ai2 = dc2 * ai2 + ds2 * ar2;
      ar2 = ar2h;
      for (ik = 0; ik < idl1; ik++) {
        c2[ik + l * idl1]  += ar2 * ch2[ik + j * idl1];
        c2[ik + lc * idl1] += ai2 * ch2[ik + jc * idl1];
      }
    }
  }

  for (j = 1; j < ipph; j++) {
    for (ik = 0; ik < idl1; ik++) {
      ch2[ik] += ch2[ik + j * idl1];
    }
  }

  for (j = 1; j < ipph; j++) {
    int jc = ip - j;
    for (ik = 1; ik < idl1; ik += 2) {
      ch2[ik - 1 + j * idl1]  = c2[ik - 1 + j * idl1] - c2[ik + jc * idl1];
      ch2[ik - 1 + jc * idl1] = c2[ik - 1 + j * idl1] + c2[ik + jc * idl1];
      ch2[ik + j * idl1]      = c2[ik + j * idl1] + c2[ik - 1 + jc * idl1];
      ch2[ik + jc * idl1]     = c2[ik + j * idl1] - c2[ik - 1 + jc * idl1];
    }
  }

  *nac = 1;
  if (ido == 2)
    return;
  *nac = 0;

  for (ik = 0; ik < idl1; ik++) {
    c2[ik] = ch2[ik];
  }
  for (j = 1; j < ip; j++) {
    for (k = 0; k < l1; k++) {
      c1[(k * ido) + j * idl1]     = ch[(k * ido) + j * idl1];
      c1[1 + (k * ido) + j * idl1] = ch[1 + (k * ido) + j * idl1];
    }
  }

  if (idot <= l1) {
    idij = 0;
    for (j = 1; j < ip; j++) {
      idij += 2;
      for (i = 3; i < ido; i += 2) {
        idij += 2;
        for (k = 0; k < l1; k++) {
          c1[i - 1 + (k * ido) + j * idl1] =
              wa[idij - 2] * ch[i - 1 + (k * ido) + j * idl1] -
              isign * wa[idij - 1] * ch[i + (k * ido) + j * idl1];
          c1[i + (k * ido) + j * idl1] =
              wa[idij - 2] * ch[i + (k * ido) + j * idl1] +
              isign * wa[idij - 1] * ch[i - 1 + (k * ido) + j * idl1];
        }
      }
    }
  } else {
    idj = 2 - ido;
    for (j = 1; j < ip; j++) {
      idj += ido;
      for (k = 0; k < l1; k++) {
        idij = idj;
        for (i = 3; i < ido; i += 2) {
          idij += 2;
          c1[i - 1 + (k * ido) + j * idl1] =
              wa[idij - 2] * ch[i - 1 + (k * ido) + j * idl1] -
              isign * wa[idij - 1] * ch[i + (k * ido) + j * idl1];
          c1[i + (k * ido) + j * idl1] =
              wa[idij - 2] * ch[i + (k * ido) + j * idl1] +
              isign * wa[idij - 1] * ch[i - 1 + (k * ido) + j * idl1];
        }
      }
    }
  }
}

#ifndef FFTPACK_NO_BLUESTEIN
/* O(ip log ip) Bluestein replacement for passg when
   ip >= BLUESTEIN_MIN_PRIME */
static inline void passg_bluestein(int *nac, int ido, int ip, int l1, int idl1,
                                   const float *cc, float *ch,
                                   const float *wa_stage, const float *chirp,
                                   const float *kernel_fft, float *blue_scratch,
                                   float *wa_m, const int *ifac_m,
                                   float isign) {
  int idot = ido / 2;
  int m = ifac_m[0];

  float *a_buf    = blue_scratch;
  float *inner_ch = blue_scratch + 2 * m;
  float inv_m     = 1.0f / (float)m;

  for (int k = 0; k < l1; k++) {
    for (int i = 0; i < idot; i++) {
      int idx_re = 2 * i;

      for (int j = 0; j < ip; j++) {
        const float *c_in = cc + idx_re + (j + k * ip) * ido;
        float xr = c_in[0];
        float xi = c_in[1];
        float wr = chirp[2 * j];
        float wi = -isign * chirp[2 * j + 1];
        a_buf[2 * j]     = xr * wr - xi * wi;
        a_buf[2 * j + 1] = xr * wi + xi * wr;
      }
      for (int j = ip; j < m; j++) {
        a_buf[2 * j]     = 0.0f;
        a_buf[2 * j + 1] = 0.0f;
      }

      cfftf1(m, a_buf, inner_ch, wa_m, ifac_m, -1.0f);

      for (int j = 0; j < m; j++) {
        float ar = a_buf[2 * j];
        float ai = a_buf[2 * j + 1];
        float br = kernel_fft[2 * j];
        float bi = -isign * kernel_fft[2 * j + 1];
        a_buf[2 * j]     = ar * br - ai * bi;
        a_buf[2 * j + 1] = ar * bi + ai * br;
      }

      cfftf1(m, a_buf, inner_ch, wa_m, ifac_m, +1.0f);

      for (int j = 0; j < ip; j++) {
        float ar = a_buf[2 * j] * inv_m;
        float ai = a_buf[2 * j + 1] * inv_m;
        float wr = chirp[2 * j];
        float wi = -isign * chirp[2 * j + 1];
        float dr = ar * wr - ai * wi;
        float di = ar * wi + ai * wr;

        float *h_out = ch + idx_re + (k * ido) + j * idl1;
        if (j == 0 || ido == 2) {
          h_out[0] = dr;
          h_out[1] = di;
        } else {
          int tw_idx = (j - 1) * ido + idx_re;
          float tr = wa_stage[tw_idx];
          float ti = wa_stage[tw_idx + 1];
          h_out[0] = tr * dr - isign * ti * di;
          h_out[1] = tr * di + isign * ti * dr;
        }
      }
    }
  }

  *nac = 1;
}
#endif

static inline void cfftf1(int n, float *c, float *ch, float *wa,
                          const int *ifac, float isign) {
  int nf = ifac[1];
  int na = 0;
  int l1 = 1;
  int iw = 1;
  int i, k1, l2, ip, ido, idot, idl1, ix2, ix3, ix4, nac;

#ifndef FFTPACK_NO_BLUESTEIN
  int p_max = bluestein_max_prime(ifac);
  float *blue_scratch = NULL;
  float *prime_tables = NULL;
  size_t prime_offset = 0;
  size_t prev_table_len = 0;
  int prev_blue_ip = 0;
  int blue_idx = 0;
  if (p_max > 0) {
    int m_max    = ifac[FFTPACK_IFAC_MMAX_SLOT];
    blue_scratch = wa + 2 * n;
    prime_tables = blue_scratch + 4 * m_max;
  }
#endif

  for (k1 = 0; k1 < nf; k1++) {
    ip = ifac[k1 + 2];
    l2 = ip * l1;
    ido = n / l2;
    idot = ido + ido;
    idl1 = idot * l1;

    switch (ip) {
    case 4:
      ix2 = iw + idot;
      ix3 = ix2 + idot;
      if (na != 0)
        pass4(idot, l1, ch, c, wa + iw - 1, wa + ix2 - 1, wa + ix3 - 1, isign);
      else
        pass4(idot, l1, c, ch, wa + iw - 1, wa + ix2 - 1, wa + ix3 - 1, isign);
      na = 1 - na;
      break;

    case 2:
      if (na != 0)
        pass2(idot, l1, ch, c, wa + iw - 1, isign);
      else
        pass2(idot, l1, c, ch, wa + iw - 1, isign);
      na = 1 - na;
      break;

    case 3:
      ix2 = iw + idot;
      if (na != 0)
        pass3(idot, l1, ch, c, wa + iw - 1, wa + ix2 - 1, isign);
      else
        pass3(idot, l1, c, ch, wa + iw - 1, wa + ix2 - 1, isign);
      na = 1 - na;
      break;

    case 5:
      ix2 = iw + idot;
      ix3 = ix2 + idot;
      ix4 = ix3 + idot;
      if (na != 0)
        pass5(idot, l1, ch, c, wa + iw - 1, wa + ix2 - 1, wa + ix3 - 1,
              wa + ix4 - 1, isign);
      else
        pass5(idot, l1, c, ch, wa + iw - 1, wa + ix2 - 1, wa + ix3 - 1,
              wa + ix4 - 1, isign);
      na = 1 - na;
      break;

    default:
#ifndef FFTPACK_NO_BLUESTEIN
      if (ip >= BLUESTEIN_MIN_PRIME) {
        if (ip != prev_blue_ip) {
          prime_offset += prev_table_len;
          prev_blue_ip = ip;
          blue_idx++;
        }
        const int *ifac_m       = FFTPACK_IFAC_SUB(ifac, blue_idx);
        int m                   = ifac_m[0];
        prev_table_len          = (size_t)(2 * ip + 4 * m);
        const float *chirp      = prime_tables + prime_offset;
        const float *kernel_fft = chirp + 2 * ip;
        float *wa_m             = (float *)(kernel_fft + 2 * m);

        if (na != 0)
          passg_bluestein(&nac, idot, ip, l1, idl1, ch, c, wa + iw - 1,
                          chirp, kernel_fft, blue_scratch, wa_m, ifac_m, isign);
        else
          passg_bluestein(&nac, idot, ip, l1, idl1, c, ch, wa + iw - 1,
                          chirp, kernel_fft, blue_scratch, wa_m, ifac_m, isign);
        na = 1 - na;
      } else {
#endif
        if (na != 0)
          passg(&nac, idot, ip, l1, idl1, ch, ch, ch, c, c, wa + iw - 1, isign);
        else
          passg(&nac, idot, ip, l1, idl1, c, c, c, ch, ch, wa + iw - 1, isign);
        if (nac != 0)
          na = 1 - na;
#ifndef FFTPACK_NO_BLUESTEIN
      }
#endif
      break;
    }

    l1 = l2;
    iw += (ip - 1) * idot;
  }

  if (na == 0)
    return;

  for (i = 0; i < 2 * n; i++)
    c[i] = ch[i];
}

FFTPACK_API void fftpack_cfftf(int n, float *c, float *wsave, int *ifac) {
  if (n <= 1 || n > FFTPACK_MAX_N)
    return;
  cfftf1(n, c, wsave, wsave + 2 * n, ifac, -1.0f);
}

FFTPACK_API void fftpack_cfftb(int n, float *c, float *wsave, int *ifac) {
  if (n <= 1 || n > FFTPACK_MAX_N)
    return;
  cfftf1(n, c, wsave, wsave + 2 * n, ifac, +1.0f);
}

#ifndef FFTPACK_NO_BLUESTEIN
/*
 * In-place Bluestein helpers for odd prime n >= BLUESTEIN_MIN_PRIME
 * (ifac[1] == 1):  Eliminates the 2*n complex staging buffer in rfft by
 * reading/writing r[0..n-1] directly and using wsave[0..2*n-1] as the complex
 * scratch buffer.
 */
void fftpack_cfftf_real_prime(int n, float *r, float *wsave, const int *ifac) {
  const int *ifac_m       = FFTPACK_IFAC_SUB(ifac, 1);
  int m                   = ifac_m[0];
  float *blue_scratch     = wsave + 4 * n;
  float *prime_tables     = blue_scratch + 4 * m;
  const float *chirp      = prime_tables;
  const float *kernel_fft = chirp + 2 * n;
  float *wa_m             = (float *)(kernel_fft + 2 * m);

  float *a_buf    = blue_scratch;
  float *inner_ch = blue_scratch + 2 * m;
  float inv_m     = 1.0f / (float)m;

  /* 1. Pre-multiply real input r[j] by chirp[j] directly into a_buf */
  for (int j = 0; j < n; j++) {
    float xr = r[j];
    a_buf[2 * j]     = xr * chirp[2 * j];
    a_buf[2 * j + 1] = xr * chirp[2 * j + 1];
  }
  for (int j = n; j < m; j++) {
    a_buf[2 * j]     = 0.0f;
    a_buf[2 * j + 1] = 0.0f;
  }

  /* 2. Forward length-m FFT, pointwise kernel multiply, inverse length-m FFT */
  cfftf1(m, a_buf, inner_ch, wa_m, ifac_m, -1.0f);
  for (int j = 0; j < m; j++) {
    float ar = a_buf[2 * j];
    float ai = a_buf[2 * j + 1];
    float br = kernel_fft[2 * j];
    float bi = kernel_fft[2 * j + 1];
    a_buf[2 * j]     = ar * br - ai * bi;
    a_buf[2 * j + 1] = ar * bi + ai * br;
  }
  cfftf1(m, a_buf, inner_ch, wa_m, ifac_m, +1.0f);

  /* 3. Post-multiply by chirp and pack directly into FFTPACK half-complex
     r[0..n-1] */
  r[0] = (a_buf[0] * chirp[0] - a_buf[1] * chirp[1]) * inv_m;
  int half = (n - 1) / 2;
  for (int k = 1; k <= half; k++) {
    float ar = a_buf[2 * k] * inv_m;
    float ai = a_buf[2 * k + 1] * inv_m;
    float wr = chirp[2 * k];
    float wi = chirp[2 * k + 1];
    r[2 * k - 1] = ar * wr - ai * wi;
    r[2 * k]     = ar * wi + ai * wr;
  }
}

void fftpack_cfftb_real_prime(int n, float *r, float *wsave, const int *ifac) {
  const int *ifac_m       = FFTPACK_IFAC_SUB(ifac, 1);
  int m                   = ifac_m[0];
  float *blue_scratch     = wsave + 4 * n;
  float *prime_tables     = blue_scratch + 4 * m;
  const float *chirp      = prime_tables;
  const float *kernel_fft = chirp + 2 * n;
  float *wa_m             = (float *)(kernel_fft + 2 * m);

  float *a_buf    = blue_scratch;
  float *inner_ch = blue_scratch + 2 * m;
  float inv_m     = 1.0f / (float)m;

  /* 1. Unpack Hermitian half-complex r[0..n-1] and pre-multiply by conj(chirp)
     into a_buf */
  a_buf[0] = r[0] * chirp[0];
  a_buf[1] = -r[0] * chirp[1];
  int half = (n - 1) / 2;
  for (int k = 1; k <= half; k++) {
    float re = r[2 * k - 1];
    float im = r[2 * k];

    /* Bin k: (re + i*im) * (wr - i*wi) */
    float wr1 = chirp[2 * k];
    float wi1 = -chirp[2 * k + 1];
    a_buf[2 * k]     = re * wr1 - im * wi1;
    a_buf[2 * k + 1] = re * wi1 + im * wr1;

    /* Conjugate bin n - k: (re - i*im) * (wr_c - i*wi_c) */
    int kc = n - k;
    float wr2 = chirp[2 * kc];
    float wi2 = -chirp[2 * kc + 1];
    a_buf[2 * kc]     = re * wr2 + im * wi2;
    a_buf[2 * kc + 1] = re * wi2 - im * wr2;
  }
  for (int j = n; j < m; j++) {
    a_buf[2 * j]     = 0.0f;
    a_buf[2 * j + 1] = 0.0f;
  }

  /* 2. Forward length-m FFT, pointwise conjugate kernel multiply, inverse
     length-m FFT */
  cfftf1(m, a_buf, inner_ch, wa_m, ifac_m, -1.0f);
  for (int j = 0; j < m; j++) {
    float ar = a_buf[2 * j];
    float ai = a_buf[2 * j + 1];
    float br = kernel_fft[2 * j];
    float bi = -kernel_fft[2 * j + 1];
    a_buf[2 * j]     = ar * br - ai * bi;
    a_buf[2 * j + 1] = ar * bi + ai * br;
  }
  cfftf1(m, a_buf, inner_ch, wa_m, ifac_m, +1.0f);

  /* 3. Post-multiply by conj(chirp) and write real outputs directly into
     r[0..n-1] */
  for (int j = 0; j < n; j++) {
    float ar = a_buf[2 * j] * inv_m;
    float ai = a_buf[2 * j + 1] * inv_m;
    float wr = chirp[2 * j];
    float wi = -chirp[2 * j + 1];
    r[j] = ar * wr - ai * wi;
  }
}
#endif
