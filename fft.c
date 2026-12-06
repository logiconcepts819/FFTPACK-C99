/****************************************************************************
 *                                                                          *
 * THIS FILE IS PART OF THE FFTPACK-C99 LIBRARY SOURCE CODE.                *
 *                                                                          *
 ****************************************************************************

  file: fft.c
  function: Fast discrete Fourier and cosine transforms and inverses
  author: Monty <xiphmont@mit.edu>
  modifications by: Monty (refactored to remove gotos and mutable statics)
  original modification date: Jul 1 1996

 ****************************************************************************/

/* These Fourier routines were originally based on the Fourier routines of the
   same names from the NETLIB bihar and fftpack fortran libraries developed by
   Paul N. Swarztrauber at the National Center for Atmospheric Research in
   Boulder, CO USA.  They were reimplemented in C and optimized in a few ways
   for OggSquish, and subsequently expanded in FFTPACK-C99 to cover all seven
   FFTPACK transform families with O(n log n) 5-smooth Bluestein support. */

/* As the original fortran libraries are public domain, the C Fourier routines
   in this file are hereby released to the public domain as well.  The C
   routines here produce output equivalent to the original fortran routines and
   work on arbitrary length vectors that need not be powers of two in length. */

#include "fft_internal.h"
#include <math.h>

#ifndef FFTPACK_NO_BLUESTEIN

typedef enum {
  RFFT_MODE_CLASSIC = 0,     /* Classic FFTPACK (no Bluestein) */
  RFFT_MODE_EVEN_BLUESTEIN,  /* Even n: half-length complex FFT of n / 2 */
  RFFT_MODE_ODD_PRIME,       /* Odd prime n >= 47: zero-buffer in-place path */
  RFFT_MODE_ODD_COMPOSITE    /* Odd composite n w/factor >= 79: length-n cfft */
} rfft_bluestein_mode_t;

static rfft_bluestein_mode_t rfft_bluestein_mode(int n) {
  if (n <= 1 || n > FFTPACK_MAX_N)
    return RFFT_MODE_CLASSIC;

  if (n % 2 == 0) {
    int nl = n / 2;
    while (nl % 2 == 0) nl /= 2;
    while (nl % 3 == 0) nl /= 3;
    while (nl % 5 == 0) nl /= 5;
    for (int d = 7; nl > 1; d += 2) {
      if (d * d > nl)
        d = nl;
      if (nl % d == 0) {
        if (d >= BLUESTEIN_MIN_PRIME)
          return RFFT_MODE_EVEN_BLUESTEIN;
        while (nl % d == 0)
          nl /= d;
      }
    }
    return RFFT_MODE_CLASSIC;
  }

  if (n < BLUESTEIN_MIN_PRIME)
    return RFFT_MODE_CLASSIC;

  int nl = n;
  int is_composite = 0;
  while (nl % 3 == 0) { nl /= 3; is_composite = 1; }
  while (nl % 5 == 0) { nl /= 5; is_composite = 1; }

  for (int d = 7; nl > 1; d += 2) {
    if (d * d > nl) {
      if (!is_composite)
        return (nl >= BLUESTEIN_MIN_PRIME) ? RFFT_MODE_ODD_PRIME
                                           : RFFT_MODE_CLASSIC;
      d = nl;
    }
    if (nl % d == 0) {
      if (d < nl)
        is_composite = 1;
      int min_p = is_composite ? RFFT_COMPOSITE_MIN_PRIME : BLUESTEIN_MIN_PRIME;
      if (d >= min_p)
        return is_composite ? RFFT_MODE_ODD_COMPOSITE : RFFT_MODE_ODD_PRIME;
      while (nl % d == 0)
        nl /= d;
    }
  }
  return RFFT_MODE_CLASSIC;
}

static inline rfft_bluestein_mode_t rfft_bluestein_mode_ifac(int n,
                                                             const int *ifac) {
  if (n % 2 == 0) {
    return (ifac[0] == n / 2) ? RFFT_MODE_EVEN_BLUESTEIN : RFFT_MODE_CLASSIC;
  }
  int nf = ifac[1];
  if (nf == 1) {
    return (n >= BLUESTEIN_MIN_PRIME) ? RFFT_MODE_ODD_PRIME : RFFT_MODE_CLASSIC;
  }
  if (nf > 1 && ifac[nf + 1] >= RFFT_COMPOSITE_MIN_PRIME) {
    return RFFT_MODE_ODD_COMPOSITE;
  }
  return RFFT_MODE_CLASSIC;
}
#endif

static void drfti1(int n, float *wa, int *ifac) {
  static const int ntryh[4] = { 4, 2, 3, 5 };
  static const float tpi = 6.28318530717958647692528676655900577f;
  float arg, argh, argld, fi;
  int i, j, k1, l1, l2, ld, ii, ip, is, ido, ipm, nfm1, nf;

  fftpack_factor(n, ifac, ntryh);

  nf = ifac[1];
  argh = tpi / n;
  is = 0;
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
      i = is;
      argld = (float)ld * argh;
      fi = 0.0f;
      for (ii = 2; ii < ido; ii += 2) {
        fi += 1.0f;
        arg = fi * argld;
        wa[i++] = cosf(arg);
        wa[i++] = sinf(arg);
      }
      is += ido;
    }
    l1 = l2;
  }
}

FFTPACK_API size_t fftpack_drffti_wsave_len(int n) {
  if (n <= 0 || n > FFTPACK_MAX_N) return 0;
  if (n == 1) return 2;
#ifndef FFTPACK_NO_BLUESTEIN
  switch (rfft_bluestein_mode(n)) {
  case RFFT_MODE_EVEN_BLUESTEIN:
    return (size_t)(2 * n) + fftpack_cffti_wsave_len(n / 2);
  case RFFT_MODE_ODD_PRIME:
    return fftpack_cffti_wsave_len(n);
  case RFFT_MODE_ODD_COMPOSITE:
    return (size_t)(2 * n) + fftpack_cffti_wsave_len(n);
  case RFFT_MODE_CLASSIC:
    break;
  }
#endif
  return (size_t)(2 * n);
}

FFTPACK_API void fftpack_drffti(int n, float *wsave, int *ifac) {
  if (n <= 1 || n > FFTPACK_MAX_N)
    return;
#ifndef FFTPACK_NO_BLUESTEIN
  switch (rfft_bluestein_mode(n)) {
  case RFFT_MODE_EVEN_BLUESTEIN: {
    static const double pi = 3.14159265358979323846264338327950288;
    int k = n / 2;
    float *wa_half = wsave + n;
    for (int m = 0; m < k; m++) {
      double angle = pi * (double)m / (double)k;
      wa_half[2 * m]     = (float)cos(angle);
      wa_half[2 * m + 1] = (float)sin(angle);
    }
    fftpack_cffti(k, wsave + 2 * n, ifac);
    return;
  }
  case RFFT_MODE_ODD_PRIME:
    fftpack_cffti(n, wsave, ifac);
    return;
  case RFFT_MODE_ODD_COMPOSITE:
    fftpack_cffti(n, wsave + 2 * n, ifac);
    return;
  case RFFT_MODE_CLASSIC:
    break;
  }
#endif
  drfti1(n, wsave + n, ifac);
}

FFTPACK_API size_t fftpack_dcosqi_wsave_len(int n) {
  if (n <= 0 || n > FFTPACK_MAX_N) return 0;
  if (n == 1) return 3;
  return (size_t)n + fftpack_drffti_wsave_len(n);
}

FFTPACK_API void fftpack_dcosqi(int n, float *wsave, int *ifac) {
  if (n <= 1 || n > FFTPACK_MAX_N)
    return;

  static const float pih = 1.57079632679489661923132169163975f;
  int k;
  float fk, dt;

  dt = pih / n;
  fk = 0.0f;
  for (k = 0; k < n; k++) {
    fk += 1.0f;
    wsave[k] = cosf(fk * dt);
  }

  fftpack_drffti(n, wsave + n, ifac);
}

static inline void dradf2(int ido, int l1, float *cc, float *ch, float *wa1) {
  int i, k;
  float ti2, tr2;
  int t0, t1, t2, t3, t4, t5, t6;

  t1 = 0;
  t0 = (t2 = l1 * ido);
  t3 = ido << 1;
  for (k = 0; k < l1; k++) {
    ch[t1 << 1] = cc[t1] + cc[t2];
    ch[(t1 << 1) + t3 - 1] = cc[t1] - cc[t2];
    t1 += ido;
    t2 += ido;
  }

  if (ido < 2)
    return;

  if (ido > 2) {
    t1 = 0;
    t2 = t0;
    for (k = 0; k < l1; k++) {
      t3 = t2;
      t4 = (t1 << 1) + (ido << 1);
      t5 = t1;
      t6 = t1 + t1;
      for (i = 2; i < ido; i += 2) {
        t3 += 2;
        t4 -= 2;
        t5 += 2;
        t6 += 2;
        tr2 = wa1[i - 2] * cc[t3 - 1] + wa1[i - 1] * cc[t3];
        ti2 = wa1[i - 2] * cc[t3] - wa1[i - 1] * cc[t3 - 1];
        ch[t6] = cc[t5] + ti2;
        ch[t4] = ti2 - cc[t5];
        ch[t6 - 1] = cc[t5 - 1] + tr2;
        ch[t4 - 1] = cc[t5 - 1] - tr2;
      }
      t1 += ido;
      t2 += ido;
    }
  }

  if (ido % 2 == 0) {
    t3 = (t2 = (t1 = ido) - 1);
    t2 += t0;
    for (k = 0; k < l1; k++) {
      ch[t1] = -cc[t2];
      ch[t1 - 1] = cc[t3];
      t1 += ido << 1;
      t2 += ido;
      t3 += ido;
    }
  }
}

static inline void dradf3(int ido, int l1, float *cc, float *ch, float *wa1,
                          float *wa2) {
  static const float taur = -0.5f;
  static const float taui = 0.86602540378443864676372317075293618f;
  int i, k, ic;
  float ci2, di2, di3, cr2, dr2, dr3, ti2, ti3, tr2, tr3;
  int t0 = l1 * ido;
  int t1 = 0, t2 = t0, t3 = t0 << 1;
  int t4 = 0, t5 = ido << 1, t6 = ido * 3;

  for (k = 0; k < l1; k++) {
    cr2 = cc[t2] + cc[t3];
    ch[t4] = cc[t1] + cr2;
    ch[t5] = taui * (cc[t3] - cc[t2]);
    ch[t5 - 1] = cc[t1] + taur * cr2;
    t1 += ido;
    t2 += ido;
    t3 += ido;
    t4 += t6;
    t5 += t6;
  }

  if (ido == 1)
    return;

  t1 = 0;
  t2 = t0;
  t3 = t0 << 1;
  t4 = 0;
  for (k = 0; k < l1; k++) {
    for (i = 2; i < ido; i += 2) {
      ic = ido - i;
      dr2 = wa1[i - 2] * cc[t2 + i - 1] + wa1[i - 1] * cc[t2 + i];
      di2 = wa1[i - 2] * cc[t2 + i] - wa1[i - 1] * cc[t2 + i - 1];
      dr3 = wa2[i - 2] * cc[t3 + i - 1] + wa2[i - 1] * cc[t3 + i];
      di3 = wa2[i - 2] * cc[t3 + i] - wa2[i - 1] * cc[t3 + i - 1];
      cr2 = dr2 + dr3;
      ci2 = di2 + di3;
      ch[t4 + i - 1] = cc[t1 + i - 1] + cr2;
      ch[t4 + i] = cc[t1 + i] + ci2;
      tr2 = cc[t1 + i - 1] + taur * cr2;
      ti2 = cc[t1 + i] + taur * ci2;
      tr3 = taui * (di2 - di3);
      ti3 = taui * (dr3 - dr2);
      ch[t4 + (ido << 1) + i - 1] = tr2 + tr3;
      ch[t4 + ido + ic - 1] = tr2 - tr3;
      ch[t4 + (ido << 1) + i] = ti2 + ti3;
      ch[t4 + ido + ic] = ti3 - ti2;
    }
    t1 += ido;
    t2 += ido;
    t3 += ido;
    t4 += t6;
  }
}

static inline void dradf4(int ido, int l1, float *cc, float *ch, float *wa1,
                          float *wa2, float *wa3) {
  static const float hsqt2 = 0.70710678118654752440084436210485f;
  int i, k, t0, t1, t2, t3, t4, t5, t6;
  float ci2, ci3, ci4, cr2, cr3, cr4, ti1, ti2, ti3, ti4, tr1, tr2, tr3, tr4;
  t0 = l1 * ido;

  t1 = t0;
  t4 = t1 << 1;
  t2 = t1 + (t1 << 1);
  t3 = 0;

  for (k = 0; k < l1; k++) {
    tr1 = cc[t1] + cc[t2];
    tr2 = cc[t3] + cc[t4];
    ch[t5 = t3 << 2] = tr1 + tr2;
    ch[(ido << 2) + t5 - 1] = tr2 - tr1;
    ch[(t5 += (ido << 1)) - 1] = cc[t3] - cc[t4];
    ch[t5] = cc[t2] - cc[t1];

    t1 += ido;
    t2 += ido;
    t3 += ido;
    t4 += ido;
  }

  if (ido < 2)
    return;

  if (ido > 2) {
    t1 = 0;
    for (k = 0; k < l1; k++) {
      t2 = t1;
      t4 = t1 << 2;
      t5 = (t6 = ido << 1) + t4;
      for (i = 2; i < ido; i += 2) {
        t3 = (t2 += 2);
        t4 += 2;
        t5 -= 2;

        t3 += t0;
        cr2 = wa1[i - 2] * cc[t3 - 1] + wa1[i - 1] * cc[t3];
        ci2 = wa1[i - 2] * cc[t3] - wa1[i - 1] * cc[t3 - 1];
        t3 += t0;
        cr3 = wa2[i - 2] * cc[t3 - 1] + wa2[i - 1] * cc[t3];
        ci3 = wa2[i - 2] * cc[t3] - wa2[i - 1] * cc[t3 - 1];
        t3 += t0;
        cr4 = wa3[i - 2] * cc[t3 - 1] + wa3[i - 1] * cc[t3];
        ci4 = wa3[i - 2] * cc[t3] - wa3[i - 1] * cc[t3 - 1];

        tr1 = cr2 + cr4;
        tr4 = cr4 - cr2;
        ti1 = ci2 + ci4;
        ti4 = ci2 - ci4;
        ti2 = cc[t2] + ci3;
        ti3 = cc[t2] - ci3;
        tr2 = cc[t2 - 1] + cr3;
        tr3 = cc[t2 - 1] - cr3;

        ch[t4 - 1] = tr1 + tr2;
        ch[t4] = ti1 + ti2;

        ch[t5 - 1] = tr3 - ti4;
        ch[t5] = tr4 - ti3;

        ch[t4 + t6 - 1] = ti4 + tr3;
        ch[t4 + t6] = tr4 + ti3;

        ch[t5 + t6 - 1] = tr2 - tr1;
        ch[t5 + t6] = ti1 - ti2;
      }
      t1 += ido;
    }
  }

  if (ido % 2 == 0) {
    t2 = (t1 = t0 + ido - 1) + (t0 << 1);
    t3 = ido << 2;
    t4 = ido;
    t5 = ido << 1;
    t6 = ido;

    for (k = 0; k < l1; k++) {
      ti1 = -hsqt2 * (cc[t1] + cc[t2]);
      tr1 = hsqt2 * (cc[t1] - cc[t2]);
      ch[t4 - 1] = tr1 + cc[t6 - 1];
      ch[t4 + t5 - 1] = cc[t6 - 1] - tr1;
      ch[t4] = ti1 - cc[t1 + t0];
      ch[t4 + t5] = ti1 + cc[t1 + t0];
      t1 += ido;
      t2 += ido;
      t4 += t3;
      t6 += ido;
    }
  }
}

static inline void dradf5(int ido, int l1, float *cc, float *ch, float *wa1,
                          float *wa2, float *wa3, float *wa4) {
  static const float tr11 = 0.30901699437494742410229341718281906f;
  static const float ti11 = 0.95105651629515357211643933337938214f;
  static const float tr12 = -0.80901699437494742410229341718281906f;
  static const float ti12 = 0.58778525229247312916870595463907277f;
  int i, k, ic;
  float ci2, di2, ci4, ci5, di3, di4, di5, ci3, cr2, cr3, dr2, dr3, dr4, dr5;
  float cr5, cr4, ti2, ti3, ti5, ti4, tr2, tr3, tr4, tr5;
  int t0 = l1 * ido;
  int t1 = 0, t2 = t0, t3 = t0 * 2, t4 = t0 * 3, t5 = t0 * 4;
  int c0 = 0, step = ido * 5;

  for (k = 0; k < l1; k++) {
    cr2 = cc[t5] + cc[t2];
    ci5 = cc[t5] - cc[t2];
    cr3 = cc[t4] + cc[t3];
    ci4 = cc[t4] - cc[t3];
    ch[c0] = cc[t1] + cr2 + cr3;
    ch[c0 + (ido << 1) - 1] = cc[t1] + tr11 * cr2 + tr12 * cr3;
    ch[c0 + (ido << 1)] = ti11 * ci5 + ti12 * ci4;
    ch[c0 + (ido << 2) - 1] = cc[t1] + tr12 * cr2 + tr11 * cr3;
    ch[c0 + (ido << 2)] = ti12 * ci5 - ti11 * ci4;
    t1 += ido;
    t2 += ido;
    t3 += ido;
    t4 += ido;
    t5 += ido;
    c0 += step;
  }

  if (ido == 1)
    return;

  t1 = 0;
  t2 = t0;
  t3 = t0 * 2;
  t4 = t0 * 3;
  t5 = t0 * 4;
  c0 = 0;
  for (k = 0; k < l1; k++) {
    for (i = 2; i < ido; i += 2) {
      ic = ido - i;
      dr2 = wa1[i - 2] * cc[t2 + i - 1] + wa1[i - 1] * cc[t2 + i];
      di2 = wa1[i - 2] * cc[t2 + i] - wa1[i - 1] * cc[t2 + i - 1];
      dr3 = wa2[i - 2] * cc[t3 + i - 1] + wa2[i - 1] * cc[t3 + i];
      di3 = wa2[i - 2] * cc[t3 + i] - wa2[i - 1] * cc[t3 + i - 1];
      dr4 = wa3[i - 2] * cc[t4 + i - 1] + wa3[i - 1] * cc[t4 + i];
      di4 = wa3[i - 2] * cc[t4 + i] - wa3[i - 1] * cc[t4 + i - 1];
      dr5 = wa4[i - 2] * cc[t5 + i - 1] + wa4[i - 1] * cc[t5 + i];
      di5 = wa4[i - 2] * cc[t5 + i] - wa4[i - 1] * cc[t5 + i - 1];
      cr2 = dr2 + dr5;
      ci5 = dr5 - dr2;
      cr5 = di2 - di5;
      ci2 = di2 + di5;
      cr3 = dr3 + dr4;
      ci4 = dr4 - dr3;
      cr4 = di3 - di4;
      ci3 = di3 + di4;
      ch[c0 + i - 1] = cc[t1 + i - 1] + cr2 + cr3;
      ch[c0 + i] = cc[t1 + i] + ci2 + ci3;
      tr2 = cc[t1 + i - 1] + tr11 * cr2 + tr12 * cr3;
      ti2 = cc[t1 + i] + tr11 * ci2 + tr12 * ci3;
      tr3 = cc[t1 + i - 1] + tr12 * cr2 + tr11 * cr3;
      ti3 = cc[t1 + i] + tr12 * ci2 + tr11 * ci3;
      tr5 = ti11 * cr5 + ti12 * cr4;
      ti5 = ti11 * ci5 + ti12 * ci4;
      tr4 = ti12 * cr5 - ti11 * cr4;
      ti4 = ti12 * ci5 - ti11 * ci4;
      ch[c0 + (ido << 1) + i - 1] = tr2 + tr5;
      ch[c0 + ido + ic - 1] = tr2 - tr5;
      ch[c0 + (ido << 1) + i] = ti2 + ti5;
      ch[c0 + ido + ic] = ti5 - ti2;
      ch[c0 + (ido << 2) + i - 1] = tr3 + tr4;
      ch[c0 + ido * 3 + ic - 1] = tr3 - tr4;
      ch[c0 + (ido << 2) + i] = ti3 + ti4;
      ch[c0 + ido * 3 + ic] = ti4 - ti3;
    }
    t1 += ido;
    t2 += ido;
    t3 += ido;
    t4 += ido;
    t5 += ido;
    c0 += step;
  }
}

static inline void dradfg(int ido, int ip, int l1, int idl1, float *cc,
                          float *c1, float *c2, float *ch, float *ch2,
                          float *wa) {
  static const float tpi = 6.28318530717958647692528676655900577f;
  int idij, ipph, i, j, k, l, ic, ik, is;
  int t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10;
  float dc2, ai1, ai2, ar1, ar2, ds2;
  int nbd;
  float dcp, arg, dsp, ar1h, ar2h;
  int idp2, ipp2;

  arg = tpi / (float)ip;
  dcp = cosf(arg);
  dsp = sinf(arg);
  ipph = (ip + 1) >> 1;
  ipp2 = ip;
  idp2 = ido;
  nbd = (ido - 1) >> 1;
  t0 = l1 * ido;
  t10 = ip * ido;

  if (ido != 1) {
    for (ik = 0; ik < idl1; ik++)
      ch2[ik] = c2[ik];

    t1 = 0;
    for (j = 1; j < ip; j++) {
      t1 += t0;
      t2 = t1;
      for (k = 0; k < l1; k++) {
        ch[t2] = c1[t2];
        t2 += ido;
      }
    }

    is = -ido;
    t1 = 0;
    if (nbd > l1) {
      for (j = 1; j < ip; j++) {
        t1 += t0;
        is += ido;
        t2 = -ido + t1;
        for (k = 0; k < l1; k++) {
          idij = is - 1;
          t2 += ido;
          t3 = t2;
          for (i = 2; i < ido; i += 2) {
            idij += 2;
            t3 += 2;
            ch[t3 - 1] = wa[idij - 1] * c1[t3 - 1] + wa[idij] * c1[t3];
            ch[t3] = wa[idij - 1] * c1[t3] - wa[idij] * c1[t3 - 1];
          }
        }
      }
    } else {
      for (j = 1; j < ip; j++) {
        is += ido;
        idij = is - 1;
        t1 += t0;
        t2 = t1;
        for (i = 2; i < ido; i += 2) {
          idij += 2;
          t2 += 2;
          t3 = t2;
          for (k = 0; k < l1; k++) {
            ch[t3 - 1] = wa[idij - 1] * c1[t3 - 1] + wa[idij] * c1[t3];
            ch[t3] = wa[idij - 1] * c1[t3] - wa[idij] * c1[t3 - 1];
            t3 += ido;
          }
        }
      }
    }

    t1 = 0;
    t2 = ipp2 * t0;
    if (nbd < l1) {
      for (j = 1; j < ipph; j++) {
        t1 += t0;
        t2 -= t0;
        t3 = t1;
        t4 = t2;
        for (i = 2; i < ido; i += 2) {
          t3 += 2;
          t4 += 2;
          t5 = t3 - ido;
          t6 = t4 - ido;
          for (k = 0; k < l1; k++) {
            t5 += ido;
            t6 += ido;
            c1[t5 - 1] = ch[t5 - 1] + ch[t6 - 1];
            c1[t6 - 1] = ch[t5] - ch[t6];
            c1[t5] = ch[t5] + ch[t6];
            c1[t6] = ch[t6 - 1] - ch[t5 - 1];
          }
        }
      }
    } else {
      for (j = 1; j < ipph; j++) {
        t1 += t0;
        t2 -= t0;
        t3 = t1;
        t4 = t2;
        for (k = 0; k < l1; k++) {
          t5 = t3;
          t6 = t4;
          for (i = 2; i < ido; i += 2) {
            t5 += 2;
            t6 += 2;
            c1[t5 - 1] = ch[t5 - 1] + ch[t6 - 1];
            c1[t6 - 1] = ch[t5] - ch[t6];
            c1[t5] = ch[t5] + ch[t6];
            c1[t6] = ch[t6 - 1] - ch[t5 - 1];
          }
          t3 += ido;
          t4 += ido;
        }
      }
    }
  }

  for (ik = 0; ik < idl1; ik++)
    c2[ik] = ch2[ik];

  t1 = 0;
  t2 = ipp2 * idl1;
  for (j = 1; j < ipph; j++) {
    t1 += t0;
    t2 -= t0;
    t3 = t1 - ido;
    t4 = t2 - ido;
    for (k = 0; k < l1; k++) {
      t3 += ido;
      t4 += ido;
      c1[t3] = ch[t3] + ch[t4];
      c1[t4] = ch[t4] - ch[t3];
    }
  }

  ar1 = 1.0f;
  ai1 = 0.0f;
  t1 = 0;
  t2 = ipp2 * idl1;
  t3 = (ip - 1) * idl1;
  for (l = 1; l < ipph; l++) {
    t1 += idl1;
    t2 -= idl1;
    ar1h = dcp * ar1 - dsp * ai1;
    ai1 = dcp * ai1 + dsp * ar1;
    ar1 = ar1h;
    t4 = t1;
    t5 = t2;
    t6 = t3;
    t7 = idl1;

    for (ik = 0; ik < idl1; ik++) {
      ch2[t4++] = c2[ik] + ar1 * c2[t7++];
      ch2[t5++] = ai1 * c2[t6++];
    }

    dc2 = ar1;
    ds2 = ai1;
    ar2 = ar1;
    ai2 = ai1;

    t4 = idl1;
    t5 = (ipp2 - 1) * idl1;
    for (j = 2; j < ipph; j++) {
      t4 += idl1;
      t5 -= idl1;

      ar2h = dc2 * ar2 - ds2 * ai2;
      ai2 = dc2 * ai2 + ds2 * ar2;
      ar2 = ar2h;

      t6 = t1;
      t7 = t2;
      t8 = t4;
      t9 = t5;
      for (ik = 0; ik < idl1; ik++) {
        ch2[t6++] += ar2 * c2[t8++];
        ch2[t7++] += ai2 * c2[t9++];
      }
    }
  }

  t1 = 0;
  for (j = 1; j < ipph; j++) {
    t1 += idl1;
    t2 = t1;
    for (ik = 0; ik < idl1; ik++)
      ch2[ik] += c2[t2++];
  }

  if (ido >= l1) {
    t1 = 0;
    t2 = 0;
    for (k = 0; k < l1; k++) {
      t3 = t1;
      t4 = t2;
      for (i = 0; i < ido; i++)
        cc[t4++] = ch[t3++];
      t1 += ido;
      t2 += t10;
    }
  } else {
    for (i = 0; i < ido; i++) {
      t1 = i;
      t2 = i;
      for (k = 0; k < l1; k++) {
        cc[t2] = ch[t1];
        t1 += ido;
        t2 += t10;
      }
    }
  }

  t1 = 0;
  t2 = ido << 1;
  t3 = 0;
  t4 = ipp2 * t0;
  for (j = 1; j < ipph; j++) {
    t1 += t2;
    t3 += t0;
    t4 -= t0;

    t5 = t1;
    t6 = t3;
    t7 = t4;

    for (k = 0; k < l1; k++) {
      cc[t5 - 1] = ch[t6];
      cc[t5] = ch[t7];
      t5 += t10;
      t6 += ido;
      t7 += ido;
    }
  }

  if (ido == 1)
    return;

  if (nbd >= l1) {
    t1 = -ido;
    t3 = 0;
    t4 = 0;
    t5 = ipp2 * t0;
    for (j = 1; j < ipph; j++) {
      t1 += t2;
      t3 += t2;
      t4 += t0;
      t5 -= t0;
      t6 = t1;
      t7 = t3;
      t8 = t4;
      t9 = t5;
      for (k = 0; k < l1; k++) {
        for (i = 2; i < ido; i += 2) {
          ic = idp2 - i;
          cc[i + t7 - 1] = ch[i + t8 - 1] + ch[i + t9 - 1];
          cc[ic + t6 - 1] = ch[i + t8 - 1] - ch[i + t9 - 1];
          cc[i + t7] = ch[i + t8] + ch[i + t9];
          cc[ic + t6] = ch[i + t9] - ch[i + t8];
        }
        t6 += t10;
        t7 += t10;
        t8 += ido;
        t9 += ido;
      }
    }
  } else {
    t1 = -ido;
    t3 = 0;
    t4 = 0;
    t5 = ipp2 * t0;
    for (j = 1; j < ipph; j++) {
      t1 += t2;
      t3 += t2;
      t4 += t0;
      t5 -= t0;
      for (i = 2; i < ido; i += 2) {
        t6 = idp2 + t1 - i;
        t7 = i + t3;
        t8 = i + t4;
        t9 = i + t5;
        for (k = 0; k < l1; k++) {
          cc[t7 - 1] = ch[t8 - 1] + ch[t9 - 1];
          cc[t6 - 1] = ch[t8 - 1] - ch[t9 - 1];
          cc[t7] = ch[t8] + ch[t9];
          cc[t6] = ch[t9] - ch[t8];
          t6 += t10;
          t7 += t10;
          t8 += ido;
          t9 += ido;
        }
      }
    }
  }
}

static inline void drftf1(int n, float *c, float *ch, float *wa, int *ifac) {
  int i, k1, l1, l2;
  int na, kh, nf;
  int ip, iw, ido, idl1, ix2, ix3, ix4;

  nf = ifac[1];
  na = 1;
  l2 = n;
  iw = n;

  for (k1 = 0; k1 < nf; k1++) {
    kh = nf - k1;
    ip = ifac[kh + 1];
    l1 = l2 / ip;
    ido = n / l2;
    idl1 = ido * l1;
    iw -= (ip - 1) * ido;
    na = 1 - na;

    switch (ip) {
    case 4:
      ix2 = iw + ido;
      ix3 = ix2 + ido;
      if (na != 0)
        dradf4(ido, l1, ch, c, wa + iw - 1, wa + ix2 - 1, wa + ix3 - 1);
      else
        dradf4(ido, l1, c, ch, wa + iw - 1, wa + ix2 - 1, wa + ix3 - 1);
      break;

    case 2:
      if (na != 0)
        dradf2(ido, l1, ch, c, wa + iw - 1);
      else
        dradf2(ido, l1, c, ch, wa + iw - 1);
      break;

    case 3:
      ix2 = iw + ido;
      if (na != 0)
        dradf3(ido, l1, ch, c, wa + iw - 1, wa + ix2 - 1);
      else
        dradf3(ido, l1, c, ch, wa + iw - 1, wa + ix2 - 1);
      break;

    case 5:
      ix2 = iw + ido;
      ix3 = ix2 + ido;
      ix4 = ix3 + ido;
      if (na != 0)
        dradf5(ido, l1, ch, c, wa + iw - 1, wa + ix2 - 1, wa + ix3 - 1,
               wa + ix4 - 1);
      else
        dradf5(ido, l1, c, ch, wa + iw - 1, wa + ix2 - 1, wa + ix3 - 1,
               wa + ix4 - 1);
      break;

    default:
      if (ido == 1)
        na = 1 - na;
      if (na != 0) {
        dradfg(ido, ip, l1, idl1, ch, ch, ch, c, c, wa + iw - 1);
        na = 0;
      } else {
        dradfg(ido, ip, l1, idl1, c, c, c, ch, ch, wa + iw - 1);
        na = 1;
      }
      break;
    }

    l2 = l1;
  }

  if (na == 1)
    return;

  for (i = 0; i < n; i++)
    c[i] = ch[i];
}

FFTPACK_API void fftpack_drfftf(int n, float *r, float *wsave, int *ifac) {
  if (n <= 1 || n > FFTPACK_MAX_N)
    return;
#ifndef FFTPACK_NO_BLUESTEIN
  switch (rfft_bluestein_mode_ifac(n, ifac)) {
  case RFFT_MODE_EVEN_BLUESTEIN: {
    int k = n / 2;
    float *c       = wsave;
    float *wa_half = wsave + n;
    for (int j = 0; j < k; j++) {
      c[2 * j]     = r[2 * j];
      c[2 * j + 1] = r[2 * j + 1];
    }
    fftpack_cfftf(k, c, wsave + 2 * n, ifac);

    float z0_re = c[0], z0_im = c[1];
    r[0]     = z0_re + z0_im;
    r[n - 1] = z0_re - z0_im;

    int half_k = k / 2;
    for (int m = 1; m <= half_k; m++) {
      int mc = k - m;
      float a_re = c[2 * m],  a_im = c[2 * m + 1];
      float b_re = c[2 * mc], b_im = c[2 * mc + 1];

      float sum_re  = 0.5f * (a_re + b_re);
      float sum_im  = 0.5f * (a_im + b_im);
      float diff_re = 0.5f * (a_re - b_re);
      float diff_im = 0.5f * (a_im - b_im);

      float wr = wa_half[2 * m];
      float wi = wa_half[2 * m + 1];
      float tw_re = wr * sum_im  - wi * diff_re;
      float tw_im = -wr * diff_re - wi * sum_im;

      r[2 * m - 1] = sum_re + tw_re;
      r[2 * m]     = diff_im + tw_im;

      if (m < mc) {
        r[2 * mc - 1] = sum_re - tw_re;
        r[2 * mc]     = -diff_im + tw_im;
      }
    }
    return;
  }
  case RFFT_MODE_ODD_PRIME:
    fftpack_cfftf_real_prime(n, r, wsave, ifac);
    return;
  case RFFT_MODE_ODD_COMPOSITE: {
    float *c = wsave;
    for (int j = 0; j < n; j++) {
      c[2 * j]     = r[j];
      c[2 * j + 1] = 0.0f;
    }
    fftpack_cfftf(n, c, wsave + 2 * n, ifac);

    r[0] = c[0];
    int half = (n - 1) / 2;
    for (int k = 1; k <= half; k++) {
      r[2 * k - 1] = c[2 * k];
      r[2 * k]     = c[2 * k + 1];
    }
    return;
  }
  case RFFT_MODE_CLASSIC:
    break;
  }
#endif
  drftf1(n, r, wsave, wsave + n, ifac);
}

static inline void dcsqf1(int n, float *x, float *w, float *xh, int *ifac) {
  int modn, i, k, kc;
  int np2, ns2;
  float xim1;

  ns2 = (n + 1) >> 1;
  np2 = n;

  kc = np2;
  for (k = 1; k < ns2; k++) {
    kc--;
    xh[k] = x[k] + x[kc];
    xh[kc] = x[k] - x[kc];
  }

  modn = n % 2;
  if (modn == 0)
    xh[ns2] = x[ns2] + x[ns2];

  for (k = 1; k < ns2; k++) {
    kc = np2 - k;
    x[k] = w[k - 1] * xh[kc] + w[kc - 1] * xh[k];
    x[kc] = w[k - 1] * xh[k] - w[kc - 1] * xh[kc];
  }

  if (modn == 0)
    x[ns2] = w[ns2 - 1] * xh[ns2];

  fftpack_drfftf(n, x, xh, ifac);

  for (i = 2; i < n; i += 2) {
    xim1 = x[i - 1] - x[i];
    x[i] = x[i - 1] + x[i];
    x[i - 1] = xim1;
  }
}

FFTPACK_API void fftpack_dcosqf(int n, float *x, float *wsave, int *ifac) {
  if (n <= 1 || n > FFTPACK_MAX_N)
    return;

  static const float sqrt2 = 1.4142135623730950488016887242097f;
  float tsqx;

  switch (n) {
  case 2:
    tsqx = sqrt2 * x[1];
    x[1] = x[0] - tsqx;
    x[0] += tsqx;
    return;
  default:
    dcsqf1(n, x, wsave, wsave + n, ifac);
    return;
  }
}

static inline void dradb2(int ido, int l1, float *cc, float *ch, float *wa1) {
  int i, k, t0, t1, t2, t3, t4, t5, t6;
  float ti2, tr2;

  t0 = l1 * ido;

  t1 = 0;
  t2 = 0;
  t3 = (ido << 1) - 1;
  for (k = 0; k < l1; k++) {
    ch[t1] = cc[t2] + cc[t3 + t2];
    ch[t1 + t0] = cc[t2] - cc[t3 + t2];
    t2 = (t1 += ido) << 1;
  }

  if (ido < 2)
    return;

  if (ido > 2) {
    t1 = 0;
    t2 = 0;
    for (k = 0; k < l1; k++) {
      t3 = t1;
      t5 = (t4 = t2) + (ido << 1);
      t6 = t0 + t1;
      for (i = 2; i < ido; i += 2) {
        t3 += 2;
        t4 += 2;
        t5 -= 2;
        t6 += 2;
        ch[t3 - 1] = cc[t4 - 1] + cc[t5 - 1];
        tr2 = cc[t4 - 1] - cc[t5 - 1];
        ch[t3] = cc[t4] - cc[t5];
        ti2 = cc[t4] + cc[t5];
        ch[t6 - 1] = wa1[i - 2] * tr2 - wa1[i - 1] * ti2;
        ch[t6] = wa1[i - 2] * ti2 + wa1[i - 1] * tr2;
      }
      t2 = (t1 += ido) << 1;
    }
  }

  if (ido % 2 == 0) {
    t1 = ido - 1;
    t2 = ido - 1;
    for (k = 0; k < l1; k++) {
      ch[t1] = cc[t2] + cc[t2];
      ch[t1 + t0] = -(cc[t2 + 1] + cc[t2 + 1]);
      t1 += ido;
      t2 += ido << 1;
    }
  }
}

static inline void dradb3(int ido, int l1, float *cc, float *ch, float *wa1,
                          float *wa2) {
  static const float taur = -0.5f;
  static const float taui = 0.86602540378443864676372317075293618f;
  int i, k, t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10;
  float ci2, ci3, di2, di3, cr2, cr3, dr2, dr3, ti2, tr2;
  t0 = l1 * ido;

  t1 = 0;
  t2 = t0 << 1;
  t3 = ido << 1;
  t4 = ido + (ido << 1);
  t5 = 0;
  for (k = 0; k < l1; k++) {
    tr2 = cc[t3 - 1] + cc[t3 - 1];
    cr2 = cc[t5] + (taur * tr2);
    ch[t1] = cc[t5] + tr2;
    ci3 = taui * (cc[t3] + cc[t3]);
    ch[t1 + t0] = cr2 - ci3;
    ch[t1 + t2] = cr2 + ci3;
    t1 += ido;
    t3 += t4;
    t5 += t4;
  }

  if (ido == 1)
    return;

  t1 = 0;
  t3 = ido << 1;
  for (k = 0; k < l1; k++) {
    t7 = t1 + (t1 << 1);
    t6 = (t5 = t7 + t3);
    t8 = t1;
    t10 = (t9 = t1 + t0) + t0;

    for (i = 2; i < ido; i += 2) {
      t5 += 2;
      t6 -= 2;
      t7 += 2;
      t8 += 2;
      t9 += 2;
      t10 += 2;
      tr2 = cc[t5 - 1] + cc[t6 - 1];
      cr2 = cc[t7 - 1] + (taur * tr2);
      ch[t8 - 1] = cc[t7 - 1] + tr2;
      ti2 = cc[t5] - cc[t6];
      ci2 = cc[t7] + (taur * ti2);
      ch[t8] = cc[t7] + ti2;
      cr3 = taui * (cc[t5 - 1] - cc[t6 - 1]);
      ci3 = taui * (cc[t5] + cc[t6]);
      dr2 = cr2 - ci3;
      dr3 = cr2 + ci3;
      di2 = ci2 + cr3;
      di3 = ci2 - cr3;
      ch[t9 - 1] = wa1[i - 2] * dr2 - wa1[i - 1] * di2;
      ch[t9] = wa1[i - 2] * di2 + wa1[i - 1] * dr2;
      ch[t10 - 1] = wa2[i - 2] * dr3 - wa2[i - 1] * di3;
      ch[t10] = wa2[i - 2] * di3 + wa2[i - 1] * dr3;
    }
    t1 += ido;
  }
}

static inline void dradb4(int ido, int l1, float *cc, float *ch, float *wa1,
                          float *wa2, float *wa3) {
  static const float sqrt2 = 1.4142135623730950488016887242097f;
  int i, k, t0, t1, t2, t3, t4, t5, t6, t7, t8;
  float ci2, ci3, ci4, cr2, cr3, cr4, ti1, ti2, ti3, ti4, tr1, tr2, tr3, tr4;
  t0 = l1 * ido;

  t1 = 0;
  t2 = ido << 2;
  t3 = 0;
  t6 = ido << 1;
  for (k = 0; k < l1; k++) {
    t4 = t3 + t6;
    t5 = t1;
    tr3 = cc[t4 - 1] + cc[t4 - 1];
    tr4 = cc[t4] + cc[t4];
    tr1 = cc[t3] - cc[(t4 += t6) - 1];
    tr2 = cc[t3] + cc[t4 - 1];
    ch[t5] = tr2 + tr3;
    ch[t5 += t0] = tr1 - tr4;
    ch[t5 += t0] = tr2 - tr3;
    ch[t5 += t0] = tr1 + tr4;
    t1 += ido;
    t3 += t2;
  }

  if (ido < 2)
    return;

  if (ido > 2) {
    t1 = 0;
    for (k = 0; k < l1; k++) {
      t5 = (t4 = (t3 = (t2 = t1 << 2) + t6)) + t6;
      t7 = t1;
      for (i = 2; i < ido; i += 2) {
        t2 += 2;
        t3 += 2;
        t4 -= 2;
        t5 -= 2;
        t7 += 2;
        ti1 = cc[t2] + cc[t5];
        ti2 = cc[t2] - cc[t5];
        ti3 = cc[t3] - cc[t4];
        tr4 = cc[t3] + cc[t4];
        tr1 = cc[t2 - 1] - cc[t5 - 1];
        tr2 = cc[t2 - 1] + cc[t5 - 1];
        ti4 = cc[t3 - 1] - cc[t4 - 1];
        tr3 = cc[t3 - 1] + cc[t4 - 1];
        ch[t7 - 1] = tr2 + tr3;
        cr3 = tr2 - tr3;
        ch[t7] = ti2 + ti3;
        ci3 = ti2 - ti3;
        cr2 = tr1 - tr4;
        cr4 = tr1 + tr4;
        ci2 = ti1 + ti4;
        ci4 = ti1 - ti4;

        ch[(t8 = t7 + t0) - 1] = wa1[i - 2] * cr2 - wa1[i - 1] * ci2;
        ch[t8] = wa1[i - 2] * ci2 + wa1[i - 1] * cr2;
        ch[(t8 += t0) - 1] = wa2[i - 2] * cr3 - wa2[i - 1] * ci3;
        ch[t8] = wa2[i - 2] * ci3 + wa2[i - 1] * cr3;
        ch[(t8 += t0) - 1] = wa3[i - 2] * cr4 - wa3[i - 1] * ci4;
        ch[t8] = wa3[i - 2] * ci4 + wa3[i - 1] * cr4;
      }
      t1 += ido;
    }
  }

  if (ido % 2 == 0) {
    t1 = ido;
    t2 = ido << 2;
    t3 = ido - 1;
    t4 = ido + (ido << 1);
    for (k = 0; k < l1; k++) {
      t5 = t3;
      ti1 = cc[t1] + cc[t4];
      ti2 = cc[t4] - cc[t1];
      tr1 = cc[t1 - 1] - cc[t4 - 1];
      tr2 = cc[t1 - 1] + cc[t4 - 1];
      ch[t5] = tr2 + tr2;
      ch[t5 += t0] = sqrt2 * (tr1 - ti1);
      ch[t5 += t0] = ti2 + ti2;
      ch[t5 += t0] = -sqrt2 * (tr1 + ti1);

      t3 += ido;
      t1 += t2;
      t4 += t2;
    }
  }
}

static inline void dradb5(int ido, int l1, float *cc, float *ch, float *wa1,
                          float *wa2, float *wa3, float *wa4) {
  static const float tr11 = 0.30901699437494742410229341718281906f;
  static const float ti11 = 0.95105651629515357211643933337938214f;
  static const float tr12 = -0.80901699437494742410229341718281906f;
  static const float ti12 = 0.58778525229247312916870595463907277f;
  int i, k, ic;
  float ci2, ci3, ci4, ci5, di3, di4, di5, di2, cr2, cr3, cr5, cr4;
  float ti2, ti3, ti4, ti5, dr3, dr4, dr5, dr2, tr2, tr3, tr4, tr5;
  int t0 = l1 * ido;
  int t1 = 0, t2 = t0, t3 = t0 * 2, t4 = t0 * 3, t5 = t0 * 4;
  int c0 = 0, step = ido * 5;

  for (k = 0; k < l1; k++) {
    ti5 = 2.0f * cc[c0 + (ido << 1)];
    ti4 = 2.0f * cc[c0 + (ido << 2)];
    tr2 = 2.0f * cc[c0 + (ido << 1) - 1];
    tr3 = 2.0f * cc[c0 + (ido << 2) - 1];
    ch[t1] = cc[c0] + tr2 + tr3;
    cr2 = cc[c0] + tr11 * tr2 + tr12 * tr3;
    cr3 = cc[c0] + tr12 * tr2 + tr11 * tr3;
    ci5 = ti11 * ti5 + ti12 * ti4;
    ci4 = ti12 * ti5 - ti11 * ti4;
    ch[t2] = cr2 - ci5;
    ch[t3] = cr3 - ci4;
    ch[t4] = cr3 + ci4;
    ch[t5] = cr2 + ci5;
    t1 += ido;
    t2 += ido;
    t3 += ido;
    t4 += ido;
    t5 += ido;
    c0 += step;
  }

  if (ido == 1)
    return;

  t1 = 0;
  t2 = t0;
  t3 = t0 * 2;
  t4 = t0 * 3;
  t5 = t0 * 4;
  c0 = 0;
  for (k = 0; k < l1; k++) {
    for (i = 2; i < ido; i += 2) {
      ic = ido - i;
      ti5 = cc[c0 + (ido << 1) + i] + cc[c0 + ido + ic];
      ti2 = cc[c0 + (ido << 1) + i] - cc[c0 + ido + ic];
      ti4 = cc[c0 + (ido << 2) + i] + cc[c0 + ido * 3 + ic];
      ti3 = cc[c0 + (ido << 2) + i] - cc[c0 + ido * 3 + ic];
      tr5 = cc[c0 + (ido << 1) + i - 1] - cc[c0 + ido + ic - 1];
      tr2 = cc[c0 + (ido << 1) + i - 1] + cc[c0 + ido + ic - 1];
      tr4 = cc[c0 + (ido << 2) + i - 1] - cc[c0 + ido * 3 + ic - 1];
      tr3 = cc[c0 + (ido << 2) + i - 1] + cc[c0 + ido * 3 + ic - 1];
      ch[t1 + i - 1] = cc[c0 + i - 1] + tr2 + tr3;
      ch[t1 + i] = cc[c0 + i] + ti2 + ti3;
      cr2 = cc[c0 + i - 1] + tr11 * tr2 + tr12 * tr3;
      ci2 = cc[c0 + i] + tr11 * ti2 + tr12 * ti3;
      cr3 = cc[c0 + i - 1] + tr12 * tr2 + tr11 * tr3;
      ci3 = cc[c0 + i] + tr12 * ti2 + tr11 * ti3;
      cr5 = ti11 * tr5 + ti12 * tr4;
      ci5 = ti11 * ti5 + ti12 * ti4;
      cr4 = ti12 * tr5 - ti11 * tr4;
      ci4 = ti12 * ti5 - ti11 * ti4;
      dr3 = cr3 - ci4;
      dr4 = cr3 + ci4;
      di3 = ci3 + cr4;
      di4 = ci3 - cr4;
      dr5 = cr2 + ci5;
      dr2 = cr2 - ci5;
      di5 = ci2 - cr5;
      di2 = ci2 + cr5;
      ch[t2 + i - 1] = wa1[i - 2] * dr2 - wa1[i - 1] * di2;
      ch[t2 + i] = wa1[i - 2] * di2 + wa1[i - 1] * dr2;
      ch[t3 + i - 1] = wa2[i - 2] * dr3 - wa2[i - 1] * di3;
      ch[t3 + i] = wa2[i - 2] * di3 + wa2[i - 1] * dr3;
      ch[t4 + i - 1] = wa3[i - 2] * dr4 - wa3[i - 1] * di4;
      ch[t4 + i] = wa3[i - 2] * di4 + wa3[i - 1] * dr4;
      ch[t5 + i - 1] = wa4[i - 2] * dr5 - wa4[i - 1] * di5;
      ch[t5 + i] = wa4[i - 2] * di5 + wa4[i - 1] * dr5;
    }
    t1 += ido;
    t2 += ido;
    t3 += ido;
    t4 += ido;
    t5 += ido;
    c0 += step;
  }
}

static inline void dradbg(int ido, int ip, int l1, int idl1, float *cc,
                          float *c1, float *c2, float *ch, float *ch2,
                          float *wa) {
  static const float tpi = 6.28318530717958647692528676655900577f;
  int idij, ipph, i, j, k, l, ik, is, t0, t1, t2, t3, t4, t5, t6, t7, t8, t9,
      t10, t11, t12;
  float dc2, ai1, ai2, ar1, ar2, ds2;
  int nbd;
  float dcp, arg, dsp, ar1h, ar2h;
  int ipp2;

  t10 = ip * ido;
  t0 = l1 * ido;
  arg = tpi / (float)ip;
  dcp = cosf(arg);
  dsp = sinf(arg);
  nbd = (ido - 1) >> 1;
  ipp2 = ip;
  ipph = (ip + 1) >> 1;

  if (ido >= l1) {
    t1 = 0;
    t2 = 0;
    for (k = 0; k < l1; k++) {
      t3 = t1;
      t4 = t2;
      for (i = 0; i < ido; i++) {
        ch[t3] = cc[t4];
        t3++;
        t4++;
      }
      t1 += ido;
      t2 += t10;
    }
  } else {
    t1 = 0;
    for (i = 0; i < ido; i++) {
      t2 = t1;
      t3 = t1;
      for (k = 0; k < l1; k++) {
        ch[t2] = cc[t3];
        t2 += ido;
        t3 += t10;
      }
      t1++;
    }
  }

  t1 = 0;
  t2 = ipp2 * t0;
  t7 = (t5 = ido << 1);
  for (j = 1; j < ipph; j++) {
    t1 += t0;
    t2 -= t0;
    t3 = t1;
    t4 = t2;
    t6 = t5;
    for (k = 0; k < l1; k++) {
      ch[t3] = cc[t6 - 1] + cc[t6 - 1];
      ch[t4] = cc[t6] + cc[t6];
      t3 += ido;
      t4 += ido;
      t6 += t10;
    }
    t5 += t7;
  }

  if (ido != 1) {
    if (nbd >= l1) {
      t1 = 0;
      t2 = ipp2 * t0;
      t7 = 0;
      for (j = 1; j < ipph; j++) {
        t1 += t0;
        t2 -= t0;
        t3 = t1;
        t4 = t2;

        t7 += (ido << 1);
        t8 = t7;
        for (k = 0; k < l1; k++) {
          t5 = t3;
          t6 = t4;
          t9 = t8;
          t11 = t8;
          for (i = 2; i < ido; i += 2) {
            t5 += 2;
            t6 += 2;
            t9 += 2;
            t11 -= 2;
            ch[t5 - 1] = cc[t9 - 1] + cc[t11 - 1];
            ch[t6 - 1] = cc[t9 - 1] - cc[t11 - 1];
            ch[t5] = cc[t9] - cc[t11];
            ch[t6] = cc[t9] + cc[t11];
          }
          t3 += ido;
          t4 += ido;
          t8 += t10;
        }
      }
    } else {
      t1 = 0;
      t2 = ipp2 * t0;
      t7 = 0;
      for (j = 1; j < ipph; j++) {
        t1 += t0;
        t2 -= t0;
        t3 = t1;
        t4 = t2;
        t7 += (ido << 1);
        t8 = t7;
        t9 = t7;
        for (i = 2; i < ido; i += 2) {
          t3 += 2;
          t4 += 2;
          t8 += 2;
          t9 -= 2;
          t5 = t3;
          t6 = t4;
          t11 = t8;
          t12 = t9;
          for (k = 0; k < l1; k++) {
            ch[t5 - 1] = cc[t11 - 1] + cc[t12 - 1];
            ch[t6 - 1] = cc[t11 - 1] - cc[t12 - 1];
            ch[t5] = cc[t11] - cc[t12];
            ch[t6] = cc[t11] + cc[t12];
            t5 += ido;
            t6 += ido;
            t11 += t10;
            t12 += t10;
          }
        }
      }
    }
  }

  ar1 = 1.0f;
  ai1 = 0.0f;
  t1 = 0;
  t9 = (t2 = ipp2 * idl1);
  t3 = (ip - 1) * idl1;
  for (l = 1; l < ipph; l++) {
    t1 += idl1;
    t2 -= idl1;

    ar1h = dcp * ar1 - dsp * ai1;
    ai1 = dcp * ai1 + dsp * ar1;
    ar1 = ar1h;
    t4 = t1;
    t5 = t2;
    t6 = 0;
    t7 = idl1;
    t8 = t3;
    for (ik = 0; ik < idl1; ik++) {
      c2[t4++] = ch2[t6++] + ar1 * ch2[t7++];
      c2[t5++] = ai1 * ch2[t8++];
    }
    dc2 = ar1;
    ds2 = ai1;
    ar2 = ar1;
    ai2 = ai1;

    t6 = idl1;
    t7 = t9 - idl1;
    for (j = 2; j < ipph; j++) {
      t6 += idl1;
      t7 -= idl1;
      ar2h = dc2 * ar2 - ds2 * ai2;
      ai2 = dc2 * ai2 + ds2 * ar2;
      ar2 = ar2h;
      t4 = t1;
      t5 = t2;
      t11 = t6;
      t12 = t7;
      for (ik = 0; ik < idl1; ik++) {
        c2[t4++] += ar2 * ch2[t11++];
        c2[t5++] += ai2 * ch2[t12++];
      }
    }
  }

  t1 = 0;
  for (j = 1; j < ipph; j++) {
    t1 += idl1;
    t2 = t1;
    for (ik = 0; ik < idl1; ik++)
      ch2[ik] += ch2[t2++];
  }

  t1 = 0;
  t2 = ipp2 * t0;
  for (j = 1; j < ipph; j++) {
    t1 += t0;
    t2 -= t0;
    t3 = t1;
    t4 = t2;
    for (k = 0; k < l1; k++) {
      ch[t3] = c1[t3] - c1[t4];
      ch[t4] = c1[t3] + c1[t4];
      t3 += ido;
      t4 += ido;
    }
  }

  if (ido == 1)
    return;

  if (nbd >= l1) {
    t1 = 0;
    t2 = ipp2 * t0;
    for (j = 1; j < ipph; j++) {
      t1 += t0;
      t2 -= t0;
      t3 = t1;
      t4 = t2;
      for (k = 0; k < l1; k++) {
        t5 = t3;
        t6 = t4;
        for (i = 2; i < ido; i += 2) {
          t5 += 2;
          t6 += 2;
          ch[t5 - 1] = c1[t5 - 1] - c1[t6];
          ch[t6 - 1] = c1[t5 - 1] + c1[t6];
          ch[t5] = c1[t5] + c1[t6 - 1];
          ch[t6] = c1[t5] - c1[t6 - 1];
        }
        t3 += ido;
        t4 += ido;
      }
    }
  } else {
    t1 = 0;
    t2 = ipp2 * t0;
    for (j = 1; j < ipph; j++) {
      t1 += t0;
      t2 -= t0;
      t3 = t1;
      t4 = t2;
      for (i = 2; i < ido; i += 2) {
        t3 += 2;
        t4 += 2;
        t5 = t3;
        t6 = t4;
        for (k = 0; k < l1; k++) {
          ch[t5 - 1] = c1[t5 - 1] - c1[t6];
          ch[t6 - 1] = c1[t5 - 1] + c1[t6];
          ch[t5] = c1[t5] + c1[t6 - 1];
          ch[t6] = c1[t5] - c1[t6 - 1];
          t5 += ido;
          t6 += ido;
        }
      }
    }
  }

  for (ik = 0; ik < idl1; ik++)
    c2[ik] = ch2[ik];

  t1 = 0;
  for (j = 1; j < ip; j++) {
    t2 = (t1 += t0);
    for (k = 0; k < l1; k++) {
      c1[t2] = ch[t2];
      t2 += ido;
    }
  }

  if (nbd <= l1) {
    is = -ido - 1;
    t1 = 0;
    for (j = 1; j < ip; j++) {
      is += ido;
      t1 += t0;
      idij = is;
      t2 = t1;
      for (i = 2; i < ido; i += 2) {
        t2 += 2;
        idij += 2;
        t3 = t2;
        for (k = 0; k < l1; k++) {
          c1[t3 - 1] = wa[idij - 1] * ch[t3 - 1] - wa[idij] * ch[t3];
          c1[t3] = wa[idij - 1] * ch[t3] + wa[idij] * ch[t3 - 1];
          t3 += ido;
        }
      }
    }
  } else {
    is = -ido - 1;
    t1 = 0;
    for (j = 1; j < ip; j++) {
      is += ido;
      t1 += t0;
      t2 = t1;
      for (k = 0; k < l1; k++) {
        idij = is;
        t3 = t2;
        for (i = 2; i < ido; i += 2) {
          idij += 2;
          t3 += 2;
          c1[t3 - 1] = wa[idij - 1] * ch[t3 - 1] - wa[idij] * ch[t3];
          c1[t3] = wa[idij - 1] * ch[t3] + wa[idij] * ch[t3 - 1];
        }
        t2 += ido;
      }
    }
  }
}

static inline void drftb1(int n, float *c, float *ch, float *wa, int *ifac) {
  int i, k1, l1, l2;
  int na;
  int nf, ip, iw, ix2, ix3, ix4, ido, idl1;

  nf = ifac[1];
  na = 0;
  l1 = 1;
  iw = 1;

  for (k1 = 0; k1 < nf; k1++) {
    ip = ifac[k1 + 2];
    l2 = ip * l1;
    ido = n / l2;
    idl1 = ido * l1;

    switch (ip) {
    case 4:
      ix2 = iw + ido;
      ix3 = ix2 + ido;
      if (na != 0)
        dradb4(ido, l1, ch, c, wa + iw - 1, wa + ix2 - 1, wa + ix3 - 1);
      else
        dradb4(ido, l1, c, ch, wa + iw - 1, wa + ix2 - 1, wa + ix3 - 1);
      na = 1 - na;
      break;

    case 2:
      if (na != 0)
        dradb2(ido, l1, ch, c, wa + iw - 1);
      else
        dradb2(ido, l1, c, ch, wa + iw - 1);
      na = 1 - na;
      break;

    case 3:
      ix2 = iw + ido;
      if (na != 0)
        dradb3(ido, l1, ch, c, wa + iw - 1, wa + ix2 - 1);
      else
        dradb3(ido, l1, c, ch, wa + iw - 1, wa + ix2 - 1);
      na = 1 - na;
      break;

    case 5:
      ix2 = iw + ido;
      ix3 = ix2 + ido;
      ix4 = ix3 + ido;
      if (na != 0)
        dradb5(ido, l1, ch, c, wa + iw - 1, wa + ix2 - 1, wa + ix3 - 1,
               wa + ix4 - 1);
      else
        dradb5(ido, l1, c, ch, wa + iw - 1, wa + ix2 - 1, wa + ix3 - 1,
               wa + ix4 - 1);
      na = 1 - na;
      break;

    default:
      if (na != 0)
        dradbg(ido, ip, l1, idl1, ch, ch, ch, c, c, wa + iw - 1);
      else
        dradbg(ido, ip, l1, idl1, c, c, c, ch, ch, wa + iw - 1);
      if (ido == 1)
        na = 1 - na;
      break;
    }

    l1 = l2;
    iw += (ip - 1) * ido;
  }

  if (na == 0)
    return;

  for (i = 0; i < n; i++)
    c[i] = ch[i];
}

FFTPACK_API void fftpack_drfftb(int n, float *r, float *wsave, int *ifac) {
  if (n <= 1 || n > FFTPACK_MAX_N)
    return;
#ifndef FFTPACK_NO_BLUESTEIN
  switch (rfft_bluestein_mode_ifac(n, ifac)) {
  case RFFT_MODE_EVEN_BLUESTEIN: {
    int k = n / 2;
    float *c       = wsave;
    float *wa_half = wsave + n;

    c[0] = r[0] + r[n - 1];
    c[1] = r[0] - r[n - 1];

    int half_k = k / 2;
    for (int m = 1; m <= half_k; m++) {
      int mc = k - m;
      float x_re  = r[2 * m - 1];
      float x_im  = r[2 * m];
      float xc_re = r[2 * mc - 1];
      float xc_im = -r[2 * mc];

      float even_re = x_re + xc_re;
      float even_im = x_im + xc_im;
      float odd_re  = x_re - xc_re;
      float odd_im  = x_im - xc_im;

      float wr = wa_half[2 * m];
      float wi = wa_half[2 * m + 1];
      float rot_re = wr * odd_re - wi * odd_im;
      float rot_im = wr * odd_im + wi * odd_re;

      c[2 * m]      = even_re - rot_im;
      c[2 * m + 1]  = even_im + rot_re;
      c[2 * mc]     = even_re + rot_im;
      c[2 * mc + 1] = -even_im + rot_re;
    }

    fftpack_cfftb(k, c, wsave + 2 * n, ifac);

    for (int j = 0; j < k; j++) {
      r[2 * j]     = c[2 * j];
      r[2 * j + 1] = c[2 * j + 1];
    }
    return;
  }
  case RFFT_MODE_ODD_PRIME:
    fftpack_cfftb_real_prime(n, r, wsave, ifac);
    return;
  case RFFT_MODE_ODD_COMPOSITE: {
    float *c = wsave;
    c[0] = r[0];
    c[1] = 0.0f;
    int half = (n - 1) / 2;
    for (int k = 1; k <= half; k++) {
      float re = r[2 * k - 1];
      float im = r[2 * k];
      c[2 * k]           = re;
      c[2 * k + 1]       = im;
      c[2 * (n - k)]     = re;
      c[2 * (n - k) + 1] = -im;
    }
    fftpack_cfftb(n, c, wsave + 2 * n, ifac);

    for (int j = 0; j < n; j++) {
      r[j] = c[2 * j];
    }
    return;
  }
  case RFFT_MODE_CLASSIC:
    break;
  }
#endif
  drftb1(n, r, wsave, wsave + n, ifac);
}

static inline void dcsqb1(int n, float *x, float *w, float *xh, int *ifac) {
  int modn, i, k, kc;
  int np2, ns2;
  float xim1;

  ns2 = (n + 1) >> 1;
  np2 = n;

  for (i = 2; i < n; i += 2) {
    xim1 = x[i - 1] + x[i];
    x[i] -= x[i - 1];
    x[i - 1] = xim1;
  }

  x[0] += x[0];
  modn = n % 2;
  if (modn == 0)
    x[n - 1] += x[n - 1];

  fftpack_drfftb(n, x, xh, ifac);

  kc = np2;
  for (k = 1; k < ns2; k++) {
    kc--;
    xh[k] = w[k - 1] * x[kc] + w[kc - 1] * x[k];
    xh[kc] = w[k - 1] * x[k] - w[kc - 1] * x[kc];
  }

  if (modn == 0)
    x[ns2] = w[ns2 - 1] * (x[ns2] + x[ns2]);

  kc = np2;
  for (k = 1; k < ns2; k++) {
    kc--;
    x[k] = xh[k] + xh[kc];
    x[kc] = xh[k] - xh[kc];
  }
  x[0] += x[0];
}

FFTPACK_API void fftpack_dcosqb(int n, float *x, float *wsave, int *ifac) {
  if (n <= 0 || n > FFTPACK_MAX_N)
    return;

  if (n == 1) {
    x[0] *= 4;
    return;
  }

  static const float tsqrt2 = 2.8284271247461900976033774484194f;
  float x1;

  if (n == 2) {
    x1 = (x[0] + x[1]) * 4;
    x[1] = tsqrt2 * (x[0] - x[1]);
    x[0] = x1;
    return;
  }

  dcsqb1(n, x, wsave, wsave + n, ifac);
}
