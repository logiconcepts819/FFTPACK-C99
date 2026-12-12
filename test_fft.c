#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "fftpack_c99.h"

#define PI 3.14159265358979323846264338327950288
#define DIRECT_VERIFY_MAX_N 257

typedef enum {
  SIG_TRIG = 0,
  SIG_IMPULSE,
  SIG_CONST,
  SIG_NYQUIST,
  SIG_COUNT
} signal_kind_t;

/* ==========================================================================
 * Independent double-precision O(N log N) reference DFT (radix-2 + Bluestein)
 * Shares no code, radices, or real-pack logic with FFTPACK.
 * ========================================================================== */

static void ref_fft_pow2(int m, double *re, double *im, int isign) {
  int i, j, bit, len, half;

  for (i = 1, j = 0; i < m; i++) {
    bit = m >> 1;
    while (j & bit) {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;
    if (i < j) {
      double tr = re[i], ti = im[i];
      re[i] = re[j]; im[i] = im[j];
      re[j] = tr;    im[j] = ti;
    }
  }

  for (len = 2; len <= m; len <<= 1) {
    half = len >> 1;
    double step = (double)isign * 2.0 * PI / (double)len;
    for (j = 0; j < half; j++) {
      double ang = step * (double)j;
      double wr = cos(ang), wi = sin(ang);
      for (i = j; i < m; i += len) {
        int i2 = i + half;
        double ur = re[i], ui = im[i];
        double vr = re[i2] * wr - im[i2] * wi;
        double vi = re[i2] * wi + im[i2] * wr;
        re[i]  = ur + vr; im[i]  = ui + vi;
        re[i2] = ur - vr; im[i2] = ui - vi;
      }
    }
  }
}

/* Forward double DFT: X[k] = sum_{j=0}^{n-1} x[j] * e^{-2pi i k j / n} */
static void ref_dft_double(int n, const double *in_re, const double *in_im,
                           double *out_re, double *out_im) {
  int k, m;
  if (n <= 0)
    return;
  if (n == 1) {
    out_re[0] = in_re[0];
    out_im[0] = in_im[0];
    return;
  }
  if ((n & (n - 1)) == 0) {
    memcpy(out_re, in_re, (size_t)n * sizeof(double));
    memcpy(out_im, in_im, (size_t)n * sizeof(double));
    ref_fft_pow2(n, out_re, out_im, -1);
    return;
  }

  m = 1;
  while (m < 2 * n - 1)
    m <<= 1;

  size_t sn = (size_t)n * sizeof(double);
  double *ar = (double *)calloc((size_t)m, sizeof(double));
  double *ai = (double *)calloc((size_t)m, sizeof(double));
  double *br = (double *)calloc((size_t)m, sizeof(double));
  double *bi = (double *)calloc((size_t)m, sizeof(double));
  double *wr = (double *)malloc(sn);
  double *wi = (double *)malloc(sn);

  long long two_n = 2LL * (long long)n;
  for (k = 0; k < n; k++) {
    long long kk = ((long long)k * (long long)k) % two_n;
    double ang = PI * (double)kk / (double)n;
    wr[k] = cos(ang);
    wi[k] = -sin(ang);
    ar[k] = in_re[k] * wr[k] - in_im[k] * wi[k];
    ai[k] = in_re[k] * wi[k] + in_im[k] * wr[k];
  }

  br[0] = 1.0;
  bi[0] = 0.0;
  for (k = 1; k < n; k++) {
    br[k] = br[m - k] = wr[k];
    bi[k] = bi[m - k] = -wi[k];
  }

  ref_fft_pow2(m, ar, ai, -1);
  ref_fft_pow2(m, br, bi, -1);
  for (k = 0; k < m; k++) {
    double tr = ar[k] * br[k] - ai[k] * bi[k];
    double ti = ar[k] * bi[k] + ai[k] * br[k];
    ar[k] = tr;
    ai[k] = ti;
  }
  ref_fft_pow2(m, ar, ai, +1);

  double inv_m = 1.0 / (double)m;
  for (k = 0; k < n; k++) {
    double cr = ar[k] * inv_m;
    double ci = ai[k] * inv_m;
    out_re[k] = cr * wr[k] - ci * wi[k];
    out_im[k] = cr * wi[k] + ci * wr[k];
  }

  free(ar); free(ai); free(br); free(bi); free(wr); free(wi);
}

/* 1. Real FFT reference (FFTPACK packed half-complex layout) */
static void ref_rfftf_d(int n, const float *in, double *out) {
  int k;
  size_t sn = (size_t)n * sizeof(double);
  double *in_re  = (double *)malloc(sn);
  double *in_im  = (double *)calloc((size_t)n, sizeof(double));
  double *out_re = (double *)malloc(sn);
  double *out_im = (double *)malloc(sn);
  for (k = 0; k < n; k++)
    in_re[k] = (double)in[k];

  ref_dft_double(n, in_re, in_im, out_re, out_im);

  out[0] = out_re[0];
  for (k = 1; k <= (n - 1) / 2; k++) {
    out[2 * k - 1] = out_re[k];
    out[2 * k]     = out_im[k];
  }
  if (n % 2 == 0)
    out[n - 1] = out_re[n / 2];

  free(in_re); free(in_im); free(out_re); free(out_im);
}

/* 2. Quarter-Wave Cosine Transform reference (cosqf) */
static void ref_cosqf_d(int n, const float *in, double *out) {
  int j, k, len = 2 * n;
  double *in_re  = (double *)calloc((size_t)len, sizeof(double));
  double *in_im  = (double *)calloc((size_t)len, sizeof(double));
  double *out_re = (double *)malloc((size_t)len * sizeof(double));
  double *out_im = (double *)malloc((size_t)len * sizeof(double));

  in_re[0] = (double)in[0];
  for (j = 1; j < n; j++) {
    double ang = PI * (double)j / (double)(2 * n);
    double v = 2.0 * (double)in[j];
    in_re[j] = v * cos(ang);
    in_im[j] = -v * sin(ang);
  }

  ref_dft_double(len, in_re, in_im, out_re, out_im);
  for (k = 0; k < n; k++)
    out[k] = out_re[k];

  free(in_re); free(in_im); free(out_re); free(out_im);
}

/* 3. Quarter-Wave Sine Transform reference (sinqf) */
static void ref_sinqf_d(int n, const float *in, double *out) {
  int j, k, len = 2 * n;
  double *in_re  = (double *)calloc((size_t)len, sizeof(double));
  double *in_im  = (double *)calloc((size_t)len, sizeof(double));
  double *out_re = (double *)malloc((size_t)len * sizeof(double));
  double *out_im = (double *)malloc((size_t)len * sizeof(double));

  for (j = 0; j < n - 1; j++) {
    int m = j + 1;
    double ang = PI * (double)m / (double)(2 * n);
    double v = 2.0 * (double)in[j];
    in_re[m] = v * cos(ang);
    in_im[m] = -v * sin(ang);
  }
  in_im[n] = -(double)in[n - 1];

  ref_dft_double(len, in_re, in_im, out_re, out_im);
  for (k = 0; k < n; k++)
    out[k] = -out_im[k];

  free(in_re); free(in_im); free(out_re); free(out_im);
}

/* 4. Discrete Cosine Transform of Real Even Sequence reference (cost/DCT-I) */
static void ref_cost_d(int n, const float *in, double *out) {
  int j, k;
  if (n < 2) {
    out[0] = (double)in[0];
    return;
  }
  int len = 2 * (n - 1);
  double *in_re  = (double *)calloc((size_t)len, sizeof(double));
  double *in_im  = (double *)calloc((size_t)len, sizeof(double));
  double *out_re = (double *)malloc((size_t)len * sizeof(double));
  double *out_im = (double *)malloc((size_t)len * sizeof(double));

  in_re[0] = (double)in[0];
  in_re[n - 1] = (double)in[n - 1];
  for (j = 1; j < n - 1; j++) {
    in_re[j] = (double)in[j];
    in_re[len - j] = (double)in[j];
  }

  ref_dft_double(len, in_re, in_im, out_re, out_im);
  for (k = 0; k < n; k++)
    out[k] = out_re[k];

  free(in_re); free(in_im); free(out_re); free(out_im);
}

/* 5. Discrete Sine Transform of Real Odd Sequence reference (sint/DST-I) */
static void ref_sint_d(int n, const float *in, double *out) {
  int j, k, len = 2 * (n + 1);
  double *in_re  = (double *)calloc((size_t)len, sizeof(double));
  double *in_im  = (double *)calloc((size_t)len, sizeof(double));
  double *out_re = (double *)malloc((size_t)len * sizeof(double));
  double *out_im = (double *)malloc((size_t)len * sizeof(double));

  for (j = 0; j < n; j++) {
    in_re[j + 1] = (double)in[j];
    in_re[len - (j + 1)] = -(double)in[j];
  }

  ref_dft_double(len, in_re, in_im, out_re, out_im);
  for (k = 0; k < n; k++)
    out[k] = -out_im[k + 1];

  free(in_re); free(in_im); free(out_re); free(out_im);
}

/* 6. Complex DFT reference (cfftf, interleaved real/imag pairs) */
static void ref_cfftf_d(int n, const float *in, double *out) {
  int k;
  size_t sn = (size_t)n * sizeof(double);
  double *in_re  = (double *)malloc(sn);
  double *in_im  = (double *)malloc(sn);
  double *out_re = (double *)malloc(sn);
  double *out_im = (double *)malloc(sn);
  for (k = 0; k < n; k++) {
    in_re[k] = (double)in[2 * k];
    in_im[k] = (double)in[2 * k + 1];
  }

  ref_dft_double(n, in_re, in_im, out_re, out_im);
  for (k = 0; k < n; k++) {
    out[2 * k]     = out_re[k];
    out[2 * k + 1] = out_im[k];
  }

  free(in_re); free(in_im); free(out_re); free(out_im);
}

/* ==========================================================================
 * Textbook O(N^2) direct definitions used to self-verify the O(N log N)
 * double-precision oracle on all lengths n <= DIRECT_VERIFY_MAX_N.
 * ========================================================================== */

static void direct_rfftf_d(int n, const float *in, double *out) {
  int k, j;
  double sum = 0.0;
  for (j = 0; j < n; j++)
    sum += (double)in[j];
  out[0] = sum;
  for (k = 1; k <= (n - 1) / 2; k++) {
    double re = 0.0, im = 0.0;
    for (j = 0; j < n; j++) {
      double angle = 2.0 * PI * (double)k * (double)j / (double)n;
      re += (double)in[j] * cos(angle);
      im -= (double)in[j] * sin(angle);
    }
    out[2 * k - 1] = re;
    out[2 * k]     = im;
  }
  if (n % 2 == 0) {
    double nyq = 0.0;
    for (j = 0; j < n; j++)
      nyq += (j % 2 == 0) ? (double)in[j] : -(double)in[j];
    out[n - 1] = nyq;
  }
}

static void direct_cosqf_d(int n, const float *in, double *out) {
  int k, j;
  for (k = 0; k < n; k++) {
    double sum = (double)in[0];
    for (j = 1; j < n; j++) {
      double angle = PI * (double)(2 * k + 1) * (double)j / (double)(2 * n);
      sum += 2.0 * (double)in[j] * cos(angle);
    }
    out[k] = sum;
  }
}

static void direct_sinqf_d(int n, const float *in, double *out) {
  int k, j;
  for (k = 0; k < n; k++) {
    double sum = 0.0;
    for (j = 0; j < n - 1; j++) {
      double angle =
          PI * (double)(2 * k + 1) * (double)(j + 1) / (double)(2 * n);
      sum += 2.0 * (double)in[j] * sin(angle);
    }
    double sign = (k % 2 == 0) ? 1.0 : -1.0;
    out[k] = sum + sign * (double)in[n - 1];
  }
}

static void direct_cost_d(int n, const float *in, double *out) {
  int k, j;
  if (n < 2) {
    out[0] = (double)in[0];
    return;
  }
  for (k = 0; k < n; k++) {
    double sign = (k % 2 == 0) ? 1.0 : -1.0;
    double sum = (double)in[0] + sign * (double)in[n - 1];
    for (j = 1; j < n - 1; j++) {
      double angle = PI * (double)k * (double)j / (double)(n - 1);
      sum += 2.0 * (double)in[j] * cos(angle);
    }
    out[k] = sum;
  }
}

static void direct_sint_d(int n, const float *in, double *out) {
  int k, j;
  for (k = 0; k < n; k++) {
    double sum = 0.0;
    for (j = 0; j < n; j++) {
      double angle = PI * (double)(k + 1) * (double)(j + 1) / (double)(n + 1);
      sum += 2.0 * (double)in[j] * sin(angle);
    }
    out[k] = sum;
  }
}

static void direct_cfftf_d(int n, const float *in, double *out) {
  int k, j;
  for (k = 0; k < n; k++) {
    double re = 0.0, im = 0.0;
    for (j = 0; j < n; j++) {
      double angle = 2.0 * PI * (double)k * (double)j / (double)n;
      double c = cos(angle), s = sin(angle);
      double xr = (double)in[2 * j], xi = (double)in[2 * j + 1];
      re += xr * c + xi * s;
      im += xi * c - xr * s;
    }
    out[2 * k]     = re;
    out[2 * k + 1] = im;
  }
}

static double max_abs_err_d(int n, const double *a, const double *b) {
  double err = 0.0;
  int i;
  for (i = 0; i < n; i++) {
    double d = fabs(a[i] - b[i]);
    if (d > err)
      err = d;
  }
  return err;
}

static int verify_oracle_direct(int n, const float *orig, const float *corig,
                                const double *r_rfft, const double *r_cosq,
                                const double *r_sinq, const double *r_cost,
                                const double *r_sint, const double *r_cfft) {
  double *d_ref  = (double *)malloc((size_t)n * sizeof(double));
  double *d_cref = (double *)malloc((size_t)(2 * n) * sizeof(double));
  double tol = 1e-10 * (double)n;
  int ok = 1;

  direct_rfftf_d(n, orig, d_ref);
  if (max_abs_err_d(n, r_rfft, d_ref) > tol) ok = 0;
  direct_cosqf_d(n, orig, d_ref);
  if (max_abs_err_d(n, r_cosq, d_ref) > tol) ok = 0;
  direct_sinqf_d(n, orig, d_ref);
  if (max_abs_err_d(n, r_sinq, d_ref) > tol) ok = 0;
  direct_cost_d(n, orig, d_ref);
  if (max_abs_err_d(n, r_cost, d_ref) > tol) ok = 0;
  direct_sint_d(n, orig, d_ref);
  if (max_abs_err_d(n, r_sint, d_ref) > tol) ok = 0;
  direct_cfftf_d(n, corig, d_cref);
  if (max_abs_err_d(2 * n, r_cfft, d_cref) > tol) ok = 0;

  if (!ok)
    fprintf(stderr, "Oracle direct O(N^2) self-check FAILED at n=%d\n", n);

  free(d_ref);
  free(d_cref);
  return ok;
}

static float max_abs_err(int n, const float *a, const float *b) {
  float err = 0.0f;
  int i;
  for (i = 0; i < n; i++) {
    float d = fabsf(a[i] - b[i]);
    if (d > err)
      err = d;
  }
  return err;
}

static float max_abs_err_fd(int n, const float *a, const double *b) {
  float err = 0.0f;
  int i;
  for (i = 0; i < n; i++) {
    float d = fabsf(a[i] - (float)b[i]);
    if (d > err)
      err = d;
  }
  return err;
}

static void fill_signal(int n, signal_kind_t kind, float *real_sig,
                        float *cplx_sig) {
  int i;
  for (i = 0; i < n; i++) {
    switch (kind) {
    case SIG_TRIG:
      real_sig[i] = sinf(0.37f * (float)(i + 1)) +
                    0.5f * cosf(1.13f * (float)i);
      cplx_sig[2 * i]     = real_sig[i];
      cplx_sig[2 * i + 1] = cosf(0.29f * (float)(i + 2)) -
                            0.4f * sinf(0.83f * (float)i);
      break;
    case SIG_IMPULSE:
      real_sig[i]         = (i == 0) ? 1.0f : 0.0f;
      cplx_sig[2 * i]     = (i == 0) ? 1.0f : 0.0f;
      cplx_sig[2 * i + 1] = (i == 1 % n) ? -0.75f : 0.0f;
      break;
    case SIG_CONST:
      real_sig[i]         = 1.25f;
      cplx_sig[2 * i]     = 1.25f;
      cplx_sig[2 * i + 1] = -0.85f;
      break;
    case SIG_NYQUIST:
    default:
      real_sig[i]         = (i % 2 == 0) ? 1.0f : -1.0f;
      cplx_sig[2 * i]     = (i % 2 == 0) ? 1.0f : -1.0f;
      cplx_sig[2 * i + 1] = (i % 2 == 0) ? -0.5f : 0.5f;
      break;
    }
  }
}

static int check_wsave_bounds(int n) {
  size_t sn = (size_t)n;
  size_t len_rfft = fftpack_drffti_wsave_len(n);
  size_t len_cosq = fftpack_dcosqi_wsave_len(n);
  size_t len_sinq = fftpack_dsinqi_wsave_len(n);
  size_t len_cost = fftpack_dcosti_wsave_len(n);
  size_t len_sint = fftpack_dsinti_wsave_len(n);
  size_t len_ez   = fftpack_ezffti_wsave_len(n);
  size_t len_cfft = fftpack_cffti_wsave_len(n);

  int ok = 1;
  if (len_cfft == 0 || len_cfft > 17 * sn) ok = 0;
  if (len_rfft == 0 || len_rfft > 17 * sn) ok = 0;
  if (len_cosq == 0 || len_cosq > 18 * sn) ok = 0;
  if (len_sinq == 0 || len_sinq > 18 * sn) ok = 0;
  if (len_cost == 0 || len_cost > 18 * sn) ok = 0;
  if (len_ez   == 0 || len_ez   > 18 * sn) ok = 0;
  if (len_sint == 0 || len_sint > 19 * sn) ok = 0;

  if (!ok) {
    fprintf(stderr,
            "wsave bound exceeded at n=%d: "
            "cfft=%zu rfft=%zu cosq=%zu sinq=%zu cost=%zu ez=%zu sint=%zu\n",
            n, len_cfft, len_rfft, len_cosq, len_sinq, len_cost, len_ez,
            len_sint);
  }
  return ok;
}

static int test_length(int n, const char *desc) {
  size_t sz_n   = (size_t)n * sizeof(float);
  size_t sz_2n  = (size_t)(2 * n) * sizeof(float);
  size_t sz_dn  = (size_t)n * sizeof(double);
  size_t sz_d2n = (size_t)(2 * n) * sizeof(double);
  float  *orig     = (float *)malloc(sz_n);
  float  *work     = (float *)malloc(sz_n);
  float  *corig    = (float *)malloc(sz_2n);
  float  *cwork    = (float *)malloc(sz_2n);
  float  *a        = (float *)malloc((size_t)(n / 2 + 1) * sizeof(float));
  float  *b        = (float *)malloc((size_t)(n / 2 + 1) * sizeof(float));
  double *ref_rfft = (double *)malloc(sz_dn);
  double *ref_cosq = (double *)malloc(sz_dn);
  double *ref_sinq = (double *)malloc(sz_dn);
  double *ref_cost = (double *)malloc(sz_dn);
  double *ref_sint = (double *)malloc(sz_dn);
  double *ref_cfft = (double *)malloc(sz_d2n);

  /* Exact documented minimum workspace sizes to verify bounds under ASan */
  float *w_rfft = (float *)malloc(fftpack_drffti_wsave_len(n) * sizeof(float));
  float *w_cosq = (float *)malloc(fftpack_dcosqi_wsave_len(n) * sizeof(float));
  float *w_sinq = (float *)malloc(fftpack_dsinqi_wsave_len(n) * sizeof(float));
  float *w_cost = (float *)malloc(fftpack_dcosti_wsave_len(n) * sizeof(float));
  float *w_sint = (float *)malloc(fftpack_dsinti_wsave_len(n) * sizeof(float));
  float *w_ez   = (float *)malloc(fftpack_ezffti_wsave_len(n) * sizeof(float));
  float *w_cfft = (float *)malloc(fftpack_cffti_wsave_len(n) * sizeof(float));

  /* Initialize once per length and reuse across all 4 profiles to verify
     that repeated transforms never corrupt read-only tables in wsave. */
  int ifac_rfft[FFTPACK_IFAC_LEN];
  int ifac_cosq[FFTPACK_IFAC_LEN];
  int ifac_sinq[FFTPACK_IFAC_LEN];
  int ifac_cost[FFTPACK_IFAC_LEN];
  int ifac_sint[FFTPACK_IFAC_LEN];
  int ifac_ez[FFTPACK_IFAC_LEN];
  int ifac_cfft[FFTPACK_IFAC_LEN];

  fftpack_drffti(n, w_rfft, ifac_rfft);
  fftpack_dcosqi(n, w_cosq, ifac_cosq);
  fftpack_dsinqi(n, w_sinq, ifac_sinq);
  fftpack_dcosti(n, w_cost, ifac_cost);
  fftpack_dsinti(n, w_sint, ifac_sint);
  fftpack_ezffti(n, w_ez,   ifac_ez);
  fftpack_cffti(n,  w_cfft, ifac_cfft);

  int i, sig, ok = check_wsave_bounds(n);
  float tol = 1e-4f * (float)n;
  float max_rfft = 0.0f, max_cosq = 0.0f, max_sinq = 0.0f;
  float max_cost = 0.0f, max_sint = 0.0f, max_ez = 0.0f, max_cfft = 0.0f;

  for (sig = 0; sig < SIG_COUNT; sig++) {
    fill_signal(n, (signal_kind_t)sig, orig, corig);

    ref_rfftf_d(n, orig, ref_rfft);
    ref_cosqf_d(n, orig, ref_cosq);
    ref_sinqf_d(n, orig, ref_sinq);
    ref_cost_d(n,  orig, ref_cost);
    ref_sint_d(n,  orig, ref_sint);
    ref_cfftf_d(n, corig, ref_cfft);

    if (sig == SIG_TRIG && n <= DIRECT_VERIFY_MAX_N) {
      if (!verify_oracle_direct(n, orig, corig, ref_rfft, ref_cosq,
                                ref_sinq, ref_cost, ref_sint, ref_cfft))
        ok = 0;
    }

    /* 1. RFFT */
    memcpy(work, orig, sz_n);
    fftpack_drfftf(n, work, w_rfft, ifac_rfft);
    float e_rfft = max_abs_err_fd(n, work, ref_rfft);
    fftpack_drfftb(n, work, w_rfft, ifac_rfft);
    for (i = 0; i < n; i++) work[i] /= (float)n;
    float e_rfft_inv = max_abs_err(n, work, orig);

    /* 2. COSQ */
    memcpy(work, orig, sz_n);
    fftpack_dcosqf(n, work, w_cosq, ifac_cosq);
    float e_cosq = max_abs_err_fd(n, work, ref_cosq);
    fftpack_dcosqb(n, work, w_cosq, ifac_cosq);
    for (i = 0; i < n; i++) work[i] /= (float)(4 * n);
    float e_cosq_inv = max_abs_err(n, work, orig);

    /* 3. SINQ */
    memcpy(work, orig, sz_n);
    fftpack_dsinqf(n, work, w_sinq, ifac_sinq);
    float e_sinq = max_abs_err_fd(n, work, ref_sinq);
    fftpack_dsinqb(n, work, w_sinq, ifac_sinq);
    for (i = 0; i < n; i++) work[i] /= (float)(4 * n);
    float e_sinq_inv = max_abs_err(n, work, orig);

    /* 4. COST (self-inverse up to scale 2*(n-1) for n >= 2) */
    memcpy(work, orig, sz_n);
    fftpack_dcost(n, work, w_cost, ifac_cost);
    float e_cost = max_abs_err_fd(n, work, ref_cost);
    fftpack_dcost(n, work, w_cost, ifac_cost);
    if (n >= 2) {
      for (i = 0; i < n; i++) work[i] /= (float)(2 * (n - 1));
    }
    float e_cost_inv = max_abs_err(n, work, orig);

    /* 5. SINT (self-inverse up to scale 2*(n+1)) */
    memcpy(work, orig, sz_n);
    fftpack_dsint(n, work, w_sint, ifac_sint);
    float e_sint = max_abs_err_fd(n, work, ref_sint);
    fftpack_dsint(n, work, w_sint, ifac_sint);
    for (i = 0; i < n; i++) work[i] /= (float)(2 * (n + 1));
    float e_sint_inv = max_abs_err(n, work, orig);

    /* 6. EZFFT (reuses ref_rfft for direct forward azero/a/b check) */
    float azero = 0.0f;
    if (n >= 2 && n % 2 == 0)
      b[n / 2 - 1] = 123.0f;
    fftpack_ezfftf(n, orig, &azero, a, b, w_ez, ifac_ez);

    float cf = 2.0f / (float)n;
    float e_ezfft_fwd = fabsf(azero - (float)ref_rfft[0] / (float)n);
    int nhalf = (n - 1) / 2;
    for (i = 0; i < nhalf; i++) {
      float da = fabsf(a[i] - cf * (float)ref_rfft[2 * i + 1]);
      float db = fabsf(b[i] + cf * (float)ref_rfft[2 * i + 2]);
      if (da > e_ezfft_fwd) e_ezfft_fwd = da;
      if (db > e_ezfft_fwd) e_ezfft_fwd = db;
    }
    if (n >= 2 && n % 2 == 0) {
      float da_nyq = fabsf(a[n / 2 - 1] - (float)ref_rfft[n - 1] / (float)n);
      float db_nyq = fabsf(b[n / 2 - 1]);
      if (da_nyq > e_ezfft_fwd) e_ezfft_fwd = da_nyq;
      if (db_nyq > e_ezfft_fwd) e_ezfft_fwd = db_nyq;
    }

    fftpack_ezfftb(n, work, azero, a, b, w_ez, ifac_ez);
    float e_ezfft_inv = max_abs_err(n, work, orig);
    float e_ezfft = (e_ezfft_fwd > e_ezfft_inv) ? e_ezfft_fwd : e_ezfft_inv;

    /* 7. CFFT */
    memcpy(cwork, corig, sz_2n);
    fftpack_cfftf(n, cwork, w_cfft, ifac_cfft);
    float e_cfft = max_abs_err_fd(2 * n, cwork, ref_cfft);
    fftpack_cfftb(n, cwork, w_cfft, ifac_cfft);
    for (i = 0; i < 2 * n; i++) cwork[i] /= (float)n;
    float e_cfft_inv = max_abs_err(2 * n, cwork, corig);

    float errs[13] = {
      e_rfft, e_rfft_inv, e_cosq, e_cosq_inv, e_sinq, e_sinq_inv,
      e_cost, e_cost_inv, e_sint, e_sint_inv, e_ezfft, e_cfft, e_cfft_inv
    };
    for (i = 0; i < 13; i++) {
      if (errs[i] > tol) ok = 0;
    }

    if (e_rfft > max_rfft) max_rfft = e_rfft;
    if (e_cosq > max_cosq) max_cosq = e_cosq;
    if (e_sinq > max_sinq) max_sinq = e_sinq;
    if (e_cost > max_cost) max_cost = e_cost;
    if (e_sint > max_sint) max_sint = e_sint;
    if (e_ezfft > max_ez)  max_ez   = e_ezfft;
    if (e_cfft > max_cfft) max_cfft = e_cfft;
  }

  printf("n=%-4d %-22s | rfft=%.1e cosq=%.1e sinq=%.1e cost=%.1e "
         "sint=%.1e ez=%.1e cfft=%.1e | %s\n",
         n, desc, max_rfft, max_cosq, max_sinq, max_cost, max_sint,
         max_ez, max_cfft, ok ? "PASS" : "FAIL");

  free(orig); free(work); free(corig); free(cwork);
  free(a); free(b);
  free(ref_rfft); free(ref_cosq); free(ref_sinq);
  free(ref_cost); free(ref_sint); free(ref_cfft);
  free(w_rfft); free(w_cosq); free(w_sinq);
  free(w_cost); free(w_sint); free(w_ez); free(w_cfft);
  return ok;
}

/* Verifies invalid-n guards (no pointer-overflow UB on NULL buffers) and
   O(sqrt(n)) prime factorization / workspace queries on large primes. */
static int test_api_edges(void) {
  int bad_ns[3] = { -5, 0, FFTPACK_MAX_N + 1 };
  int ok = 1;
  int i;

  for (i = 0; i < 3; i++) {
    int n = bad_ns[i];
    if (fftpack_drffti_wsave_len(n) != 0) ok = 0;
    if (fftpack_cffti_wsave_len(n)  != 0) ok = 0;
    if (fftpack_dcosqi_wsave_len(n) != 0) ok = 0;
    if (fftpack_dsinqi_wsave_len(n) != 0) ok = 0;
    if (fftpack_dcosti_wsave_len(n) != 0) ok = 0;
    if (fftpack_dsinti_wsave_len(n) != 0) ok = 0;
    if (fftpack_ezffti_wsave_len(n) != 0) ok = 0;

    fftpack_drffti(n, NULL, NULL);
    fftpack_drfftf(n, NULL, NULL, NULL);
    fftpack_drfftb(n, NULL, NULL, NULL);
    fftpack_cffti(n, NULL, NULL);
    fftpack_cfftf(n, NULL, NULL, NULL);
    fftpack_cfftb(n, NULL, NULL, NULL);
    fftpack_dcosqi(n, NULL, NULL);
    fftpack_dcosqf(n, NULL, NULL, NULL);
    fftpack_dcosqb(n, NULL, NULL, NULL);
    fftpack_dsinqi(n, NULL, NULL);
    fftpack_dsinqf(n, NULL, NULL, NULL);
    fftpack_dsinqb(n, NULL, NULL, NULL);
    fftpack_dcosti(n, NULL, NULL);
    fftpack_dcost(n, NULL, NULL, NULL);
    fftpack_dsinti(n, NULL, NULL);
    fftpack_dsint(n, NULL, NULL, NULL);
    fftpack_ezffti(n, NULL, NULL);
    fftpack_ezfftf(n, NULL, NULL, NULL, NULL, NULL, NULL);
    fftpack_ezfftb(n, NULL, 0.0f, NULL, NULL, NULL, NULL);
  }

  /* dsint domain ceiling is FFTPACK_MAX_N - 1 */
  if (fftpack_dsinti_wsave_len(FFTPACK_MAX_N) != 0) ok = 0;
  fftpack_dsinti(FFTPACK_MAX_N, NULL, NULL);
  fftpack_dsint(FFTPACK_MAX_N, NULL, NULL, NULL);

  /* Near-max 32-bit/64-bit prime wsave query + O(sqrt(n)) factor init */
  if (!check_wsave_bounds(64799952)) ok = 0;
  if (fftpack_cffti_wsave_len(64799953) == 0) ok = 0;
  {
    int p = 131071; /* Mersenne prime 2^17 - 1 (Bluestein) */
    size_t wl = fftpack_drffti_wsave_len(p);
    float *w = (float *)malloc(wl * sizeof(float));
    int ifac[FFTPACK_IFAC_LEN];
    if (w != NULL) {
      fftpack_drffti(p, w, ifac);
      if (ifac[0] != p || ifac[1] != 1 || ifac[2] != p)
        ok = 0;
      free(w);
    } else {
      ok = 0;
    }
  }
#ifndef FFTPACK_NO_BLUESTEIN
  {
    int p = 65537; /* Fermat prime 2^16 + 1 (5-smooth Rader) */
    size_t wr = fftpack_drffti_wsave_len(p);
    size_t wc = fftpack_cffti_wsave_len(p);
    if (wr == 0 || wr > 5u * (size_t)p) ok = 0;
    if (wc == 0 || wc > 8u * (size_t)p) ok = 0;
    float *w = (float *)malloc(wc * sizeof(float));
    int ifac[FFTPACK_IFAC_LEN];
    if (w != NULL) {
      fftpack_drffti(p, w, ifac);
      if (ifac[0] != p || ifac[1] != 1 || ifac[2] != p)
        ok = 0;
      free(w);
    } else {
      ok = 0;
    }
  }
#endif

  return ok;
}

int main(void) {
  struct { int n; const char *desc; } cases[] = {
    {    1, "(trivial)"              },
    {    2, "(n=2 edge)"             },
    {    3, "(n=3 / rad3)"           },
    {    4, "(n=4 / rad4)"           },
    {    5, "(n=5 / rad5)"           },
    {    6, "(2*3 mixed)"            },
    {    7, "(prime 7)"              },
    {    8, "(4*2 / shift 7,9)"      },
    {    9, "(3*3)"                  },
    {   10, "(2*5 mixed)"            },
    {   11, "(prime 11)"             },
    {   13, "(prime 13)"             },
    {   14, "(2*7 gen+rad2)"         },
    {   15, "(3*5 mixed)"            },
    {   16, "(4*4 pow2)"             },
    {   17, "(prime 17)"             },
    {   18, "(2*3*3 ido=9 rad2)"     },
    {   21, "(3*7 gen+rad3)"         },
    {   22, "(2*11 gen+rad2)"        },
    {   24, "(4*3*2)"                },
    {   25, "(5*5)"                  },
    {   27, "(3*3*3 ido=9 rad3)"     },
    {   28, "(4*7 gen+rad4)"         },
    {   29, "prime 29 avx-cross"     },
    {   30, "(2*3*5 mixed)"          },
    {   31, "prime 31 simd-cross"    },
    {   36, "(4*3*3 ido=9 rad4)"     },
    {   37, "prime 37 simd-rader"    },
    {   41, "prime 41 simd-rader"    },
    {   43, "prime 43 simd-blue"     },
    {   45, "(5*3*3 ido=9 rad5)"     },
    {   46, "sint n+1=47 blue"       },
    {   47, "prime 47 scalar-cross"  },
    {   48, "cost n-1=47 blue"       },
    {   49, "(7*7 double gen)"       },
    {   60, "(4*3*5 all)"            },
    {   77, "(7*11 double gen)"      },
    {   81, "(3^4 ido=9,27)"         },
    {   82, "(sint n+1=83 peak)"     },
    {   84, "(4*3*7 ido/l1)"         },
    {   87, "3*29 avx-comp-cross"    },
    {   91, "(7*13 double gen)"      },
    {   93, "3*31 simd-comp-cross"   },
    {   97, "(prime 97 rader)"       },
    {  105, "(3*5*7 +generic)"       },
    {  111, "3*37 simd-comp-rader"   },
    {  122, "(2*61 even rader)"      },
    {  125, "(5^3 ido=25)"           },
    {  128, "(pow2)"                 },
    {  129, "3*43 simd-comp-blue"    },
    {  141, "3*47 scalar-comp-cross" },
    {  143, "(11*13 double gen)"     },
    {  162, "(sint n+1=163 rader)"   },
    {  163, "(prime 163 rader)"      },
    {  164, "(cost n-1=163 rader)"   },
    {  177, "3*59 odd comp blue"     },
    {  183, "3*61 odd comp rader"    },
    {  210, "(2*3*5*7 full mix)"     },
    {  237, "3*79 odd comp blue"     },
    {  257, "(prime 257 rader)"      },
    {  329, "(7*47 gen+blue mix)"    },
    { 2209, "(47*47 double blue)"    },
    { 2257, "(37*61 double rader)"   },
    { 2491, "(47*53 same-M blue)"    },
    { 2867, "(47*61 blue+rader mix)" },
    { 3149, "(47*67 diff-M blue)"    },
    { 4107, "(3*37*37 l1+ido rader)" },
    { 6627, "(3*47*47 l1+ido blue)"  },
    { 8549, "(83*103 odd comp blue)" }
  };

  int num_tests = (int)(sizeof(cases) / sizeof(cases[0]));
  int i, passed = 0;

  for (i = 0; i < num_tests; i++) {
    if (test_length(cases[i].n, cases[i].desc))
      passed++;
  }

  int sweep_max = 10000;
  int sweep_ok = 1;
  for (i = 1; i <= sweep_max; i++) {
    if (!check_wsave_bounds(i)) {
      sweep_ok = 0;
      break;
    }
  }

  int edges_ok = test_api_edges();

  printf("\nPassed %d / %d full-suite tests (%d signal profiles each).\n",
         passed, num_tests, SIG_COUNT);
  printf("Workspace linear upper bounds (1 <= n <= %d): %s\n",
         sweep_max, sweep_ok ? "PASS" : "FAIL");
  printf("API boundary & large-prime checks: %s\n",
         edges_ok ? "PASS" : "FAIL");
  return (passed == num_tests && sweep_ok && edges_ok) ? 0 : 1;
}
