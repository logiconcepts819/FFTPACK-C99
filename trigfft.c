/****************************************************************************
 *                                                                          *
 * THIS FILE IS PART OF THE FFTPACK-C99 LIBRARY SOURCE CODE.                *
 *                                                                          *
 ****************************************************************************

  file: trigfft.c
  function: Quarter-wave sine, even cosine, odd sine, and ezfft routines
  notes: Goto-free C99 translation of Netlib FFTPACK routines

 ****************************************************************************/

/* These Fourier routines are based on the routines of the same names
   from the NETLIB fftpack fortran library developed by Paul N.
   Swarztrauber at the National Center for Atmospheric Research in
   Boulder, CO USA.  They have been translated into standalone,
   goto-free C99 for FFTPACK-C99 and extended with O(n log n)
   5-smooth Bluestein support for prime factors >= 47. */

/* As the original fortran library is public domain, the C routines
   in this file are hereby released into the public domain as well. */

#include <math.h>
#include "fftpack_c99.h"

/* ==========================================================================
 * Quarter-Wave Sine Transforms (dsinqi / dsinqf / dsinqb)
 * ========================================================================== */

FFTPACK_API size_t fftpack_dsinqi_wsave_len(int n) {
  if (n <= 0 || n > FFTPACK_MAX_N) return 0;
  if (n == 1) return 3;
  return (size_t)n + fftpack_drffti_wsave_len(n);
}

FFTPACK_API void fftpack_dsinqf(int n, float *x, float *wsave, int *ifac) {
  if (n <= 1 || n > FFTPACK_MAX_N)
    return;

  int k, kc;
  int ns2 = n / 2;

  for (k = 0; k < ns2; k++) {
    kc = n - k - 1;
    float xhold = x[k];
    x[k] = x[kc];
    x[kc] = xhold;
  }

  fftpack_dcosqf(n, x, wsave, ifac);

  for (k = 1; k < n; k += 2) {
    x[k] = -x[k];
  }
}

FFTPACK_API void fftpack_dsinqb(int n, float *x, float *wsave, int *ifac) {
  if (n <= 0 || n > FFTPACK_MAX_N)
    return;

  if (n == 1) {
    x[0] *= 4.0f;
    return;
  }

  int k, kc;
  int ns2 = n / 2;

  for (k = 1; k < n; k += 2) {
    x[k] = -x[k];
  }

  fftpack_dcosqb(n, x, wsave, ifac);

  for (k = 0; k < ns2; k++) {
    kc = n - k - 1;
    float xhold = x[k];
    x[k] = x[kc];
    x[kc] = xhold;
  }
}

/* ==========================================================================
 * Discrete Cosine Transform of Real Even Sequence (costi.f / cost.f)
 * ========================================================================== */

FFTPACK_API size_t fftpack_dcosti_wsave_len(int n) {
  if (n <= 0 || n > FFTPACK_MAX_N) return 0;
  if (n <= 3) return (size_t)(3 * n);
  return (size_t)n + fftpack_drffti_wsave_len(n - 1);
}

FFTPACK_API void fftpack_dcosti(int n, float *wsave, int *ifac) {
  if (n <= 3 || n > FFTPACK_MAX_N)
    return;

  static const float pi = 3.14159265358979323846264338327950288f;
  int k, kc;
  int nm1 = n - 1;
  int ns2 = n / 2;
  float dt;

  dt = pi / (float)nm1;
  for (k = 1; k < ns2; k++) {
    kc = n - k - 1;
    wsave[k] = 2.0f * sinf((float)k * dt);
    wsave[kc] = 2.0f * cosf((float)k * dt);
  }

  fftpack_drffti(nm1, wsave + n, ifac);
}

FFTPACK_API void fftpack_dcost(int n, float *x, float *wsave, int *ifac) {
  if (n <= 1 || n > FFTPACK_MAX_N)
    return;

  int i, k, kc;
  int nm1 = n - 1;
  int ns2 = n / 2;
  int modn = n % 2;
  float x1h, x1p3, tx2, c1, t1, t2, xim2;

  if (n == 2) {
    x1h = x[0] + x[1];
    x[1] = x[0] - x[1];
    x[0] = x1h;
    return;
  }

  if (n == 3) {
    x1p3 = x[0] + x[2];
    tx2 = x[1] + x[1];
    x[1] = x[0] - x[2];
    x[0] = x1p3 + tx2;
    x[2] = x1p3 - tx2;
    return;
  }

  c1 = x[0] - x[n - 1];
  x[0] += x[n - 1];
  for (k = 1; k < ns2; k++) {
    kc = n - k - 1;
    t1 = x[k] + x[kc];
    t2 = x[k] - x[kc];
    c1 += wsave[kc] * t2;
    t2 = wsave[k] * t2;
    x[k] = t1 - t2;
    x[kc] = t1 + t2;
  }

  if (modn != 0)
    x[ns2] += x[ns2];

  fftpack_drfftf(nm1, x, wsave + n, ifac);

  xim2 = x[1];
  x[1] = c1;
  for (i = 3; i < n; i += 2) {
    float xi = x[i];
    x[i] = x[i - 2] - x[i - 1];
    x[i - 1] = xim2;
    xim2 = xi;
  }
  if (modn != 0)
    x[n - 1] = xim2;
}

/* ==========================================================================
 * Discrete Sine Transform of Real Odd Sequence (sinti.f / sint1.f / sint.f)
 * ========================================================================== */

FFTPACK_API size_t fftpack_dsinti_wsave_len(int n) {
  if (n <= 0 || n > FFTPACK_MAX_N - 1) return 0;
  if (n == 1) return 9;
  int np1 = n + 1;
  int ns2 = n / 2;
  return (size_t)ns2 + fftpack_drffti_wsave_len(np1) + (size_t)(2 * n + 1);
}

FFTPACK_API void fftpack_dsinqi(int n, float *wsave, int *ifac) {
  fftpack_dcosqi(n, wsave, ifac);
}

FFTPACK_API void fftpack_dsinti(int n, float *wsave, int *ifac) {
  if (n <= 1 || n > FFTPACK_MAX_N - 1)
    return;

  static const float pi = 3.14159265358979323846264338327950288f;
  int k;
  int np1 = n + 1;
  int ns2 = n / 2;
  float dt;

  dt = pi / (float)np1;
  for (k = 0; k < ns2; k++) {
    wsave[k] = 2.0f * sinf((float)(k + 1) * dt);
  }

  fftpack_drffti(np1, wsave + ns2, ifac);
}

static inline void sint1(int n, float *war, const float *was, float *xh,
                         float *x, float *wsave_rfft, int *ifac) {
  static const float sqrt3 = 1.73205080756887729352744634150587237f;
  int i, k, kc;
  int np1 = n + 1;
  int ns2 = n / 2;
  int modn = n % 2;
  float xhold, t1, t2;

  for (i = 0; i < n; i++) {
    xh[i] = war[i];
  }

  if (n < 2) {
    xh[0] = xh[0] + xh[0];
  } else if (n == 2) {
    xhold = sqrt3 * (xh[0] + xh[1]);
    xh[1] = sqrt3 * (xh[0] - xh[1]);
    xh[0] = xhold;
  } else {
    x[0] = 0.0f;
    for (k = 0; k < ns2; k++) {
      kc = n - k - 1;
      t1 = xh[k] - xh[kc];
      t2 = was[k] * (xh[k] + xh[kc]);
      x[k + 1] = t1 + t2;
      x[kc + 1] = t2 - t1;
    }
    if (modn != 0)
      x[ns2 + 1] = 4.0f * xh[ns2];

    fftpack_drfftf(np1, x, wsave_rfft, ifac);

    xh[0] = 0.5f * x[0];
    for (i = 2; i < n; i += 2) {
      xh[i - 1] = -x[i];
      xh[i] = xh[i - 2] + x[i - 1];
    }
    if (modn == 0)
      xh[n - 1] = -x[n];
  }

  for (i = 0; i < n; i++) {
    war[i] = xh[i];
  }
}

FFTPACK_API void fftpack_dsint(int n, float *x, float *wsave, int *ifac) {
  if (n <= 0 || n > FFTPACK_MAX_N - 1)
    return;

  int np1 = n + 1;
  int ns2 = n / 2;
  float *wsave_rfft = wsave + ns2;
  float *xh         = wsave_rfft + fftpack_drffti_wsave_len(np1);
  float *x_scratch  = xh + n;

  sint1(n, x, wsave, xh, x_scratch, wsave_rfft, ifac);
}

/* ==========================================================================
 * Simplified Real Fourier Transforms (ezffti / ezfftf / ezfftb)
 * ========================================================================== */

FFTPACK_API size_t fftpack_ezffti_wsave_len(int n) {
  if (n <= 0 || n > FFTPACK_MAX_N) return 0;
  if (n == 1) return 3;
  return (size_t)n + fftpack_drffti_wsave_len(n);
}

FFTPACK_API void fftpack_ezffti(int n, float *wsave, int *ifac) {
  fftpack_drffti(n, wsave + n, ifac);
}

FFTPACK_API void fftpack_ezfftf(int n, const float *r, float *azero,
                                float *a, float *b, float *wsave, int *ifac) {
  if (n <= 0 || n > FFTPACK_MAX_N)
    return;

  if (n == 1) {
    *azero = r[0];
    return;
  }

  int i;
  int ns2 = (n + 1) / 2;
  int ns2m = ns2 - 1;
  float cf = 2.0f / (float)n;
  float cfm = -cf;

  if (n == 2) {
    *azero = 0.5f * (r[0] + r[1]);
    a[0] = 0.5f * (r[0] - r[1]);
    return;
  }

  for (i = 0; i < n; i++) {
    wsave[i] = r[i];
  }

  fftpack_drfftf(n, wsave, wsave + n, ifac);

  *azero = 0.5f * cf * wsave[0];
  for (i = 0; i < ns2m; i++) {
    a[i] = cf * wsave[2 * i + 1];
    b[i] = cfm * wsave[2 * i + 2];
  }

  if (n % 2 == 1)
    return;

  a[ns2 - 1] = 0.5f * cf * wsave[n - 1];
  b[ns2 - 1] = 0.0f;
}

FFTPACK_API void fftpack_ezfftb(int n, float *r, float azero,
                                const float *a, const float *b,
                                float *wsave, int *ifac) {
  if (n <= 0 || n > FFTPACK_MAX_N)
    return;

  int i;
  int ns2 = (n - 1) / 2;

  if (n == 1) {
    r[0] = azero;
    return;
  }

  if (n == 2) {
    r[0] = azero + a[0];
    r[1] = azero - a[0];
    return;
  }

  for (i = 0; i < ns2; i++) {
    r[2 * i + 1] = 0.5f * a[i];
    r[2 * i + 2] = -0.5f * b[i];
  }

  r[0] = azero;
  if (n % 2 == 0)
    r[n - 1] = a[ns2];

  fftpack_drfftb(n, r, wsave + n, ifac);
}
