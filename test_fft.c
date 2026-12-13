#include <math.h>
#include <stdint.h>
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

static int check_plan_bounds(int n) {
  size_t sn = (size_t)n;
  size_t b_rfft = fftpack_drfft_plan_bytes(n);
  size_t b_cosq = fftpack_dcosq_plan_bytes(n);
  size_t b_sinq = fftpack_dsinq_plan_bytes(n);
  size_t b_cost = fftpack_dcost_plan_bytes(n);
  size_t b_sint = fftpack_dsint_plan_bytes(n);
  size_t b_ez   = fftpack_ezfft_plan_bytes(n);
  size_t b_cfft = fftpack_cfft_plan_bytes(n);

  size_t nw_rfft = fftpack_drfft_plan_bytes_no_work(n);
  size_t nw_cosq = fftpack_dcosq_plan_bytes_no_work(n);
  size_t nw_sinq = fftpack_dsinq_plan_bytes_no_work(n);
  size_t nw_cost = fftpack_dcost_plan_bytes_no_work(n);
  size_t nw_sint = fftpack_dsint_plan_bytes_no_work(n);
  size_t nw_ez   = fftpack_ezfft_plan_bytes_no_work(n);
  size_t nw_cfft = fftpack_cfft_plan_bytes_no_work(n);

  size_t ovh = 1024u;
  int ok = 1;
  if (b_cfft == 0 || b_cfft > 68u * sn + ovh) ok = 0;
  if (b_rfft == 0 || b_rfft > 68u * sn + ovh) ok = 0;
  if (b_cosq == 0 || b_cosq > 72u * sn + ovh) ok = 0;
  if (b_sinq == 0 || b_sinq > 72u * sn + ovh) ok = 0;
  if (b_cost == 0 || b_cost > 72u * sn + ovh) ok = 0;
  if (b_ez   == 0 || b_ez   > 72u * sn + ovh) ok = 0;
  if (b_sint == 0 || b_sint > 76u * sn + ovh) ok = 0;

  if (nw_cfft == 0 || nw_cfft > b_cfft) ok = 0;
  if (nw_rfft == 0 || nw_rfft > b_rfft) ok = 0;
  if (nw_cosq == 0 || nw_cosq > b_cosq) ok = 0;
  if (nw_sinq == 0 || nw_sinq > b_sinq) ok = 0;
  if (nw_cost == 0 || nw_cost > b_cost) ok = 0;
  if (nw_ez   == 0 || nw_ez   > b_ez)   ok = 0;
  if (nw_sint == 0 || nw_sint > b_sint) ok = 0;

  if (!ok) {
    fprintf(stderr,
            "plan_bytes bound exceeded at n=%d: "
            "cfft=%zu rfft=%zu cosq=%zu sinq=%zu cost=%zu ez=%zu sint=%zu\n",
            n, b_cfft, b_rfft, b_cosq, b_sinq, b_cost, b_ez, b_sint);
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

  /* Exact documented arena byte sizes to verify bounds under ASan */
  void *m_rfft = malloc(fftpack_drfft_plan_bytes(n));
  void *m_cosq = malloc(fftpack_dcosq_plan_bytes(n));
  void *m_sinq = malloc(fftpack_dsinq_plan_bytes(n));
  void *m_cost = malloc(fftpack_dcost_plan_bytes(n));
  void *m_sint = malloc(fftpack_dsint_plan_bytes(n));
  void *m_ez   = malloc(fftpack_ezfft_plan_bytes(n));
  void *m_cfft = malloc(fftpack_cfft_plan_bytes(n));

  /* Initialize once per length and reuse across all 4 profiles to verify
     that repeated transforms never corrupt read-only tables in the plan. */
  fftpack_drfft_plan *p_rfft = fftpack_drffti(n, m_rfft);
  fftpack_dcosq_plan *p_cosq = fftpack_dcosqi(n, m_cosq);
  fftpack_dsinq_plan *p_sinq = fftpack_dsinqi(n, m_sinq);
  fftpack_dcost_plan *p_cost = fftpack_dcosti(n, m_cost);
  fftpack_dsint_plan *p_sint = fftpack_dsinti(n, m_sint);
  fftpack_ezfft_plan *p_ez   = fftpack_ezffti(n, m_ez);
  fftpack_cfft_plan  *p_cfft = fftpack_cffti(n,  m_cfft);

  int i, sig, ok = check_plan_bounds(n);
  if ((void *)p_rfft != m_rfft || (void *)p_cosq != m_cosq ||
      (void *)p_sinq != m_sinq || (void *)p_cost != m_cost ||
      (void *)p_sint != m_sint || (void *)p_ez   != m_ez   ||
      (void *)p_cfft != m_cfft) {
    ok = 0;
  }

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
    fftpack_drfftf(p_rfft, work);
    float e_rfft = max_abs_err_fd(n, work, ref_rfft);
    fftpack_drfftb(p_rfft, work);
    for (i = 0; i < n; i++) work[i] /= (float)n;
    float e_rfft_inv = max_abs_err(n, work, orig);

    /* 2. COSQ */
    memcpy(work, orig, sz_n);
    fftpack_dcosqf(p_cosq, work);
    float e_cosq = max_abs_err_fd(n, work, ref_cosq);
    fftpack_dcosqb(p_cosq, work);
    for (i = 0; i < n; i++) work[i] /= (float)(4 * n);
    float e_cosq_inv = max_abs_err(n, work, orig);

    /* 3. SINQ */
    memcpy(work, orig, sz_n);
    fftpack_dsinqf(p_sinq, work);
    float e_sinq = max_abs_err_fd(n, work, ref_sinq);
    fftpack_dsinqb(p_sinq, work);
    for (i = 0; i < n; i++) work[i] /= (float)(4 * n);
    float e_sinq_inv = max_abs_err(n, work, orig);

    /* 4. COST (self-inverse up to scale 2*(n-1) for n >= 2) */
    memcpy(work, orig, sz_n);
    fftpack_dcost(p_cost, work);
    float e_cost = max_abs_err_fd(n, work, ref_cost);
    fftpack_dcost(p_cost, work);
    if (n >= 2) {
      for (i = 0; i < n; i++) work[i] /= (float)(2 * (n - 1));
    }
    float e_cost_inv = max_abs_err(n, work, orig);

    /* 5. SINT (self-inverse up to scale 2*(n+1)) */
    memcpy(work, orig, sz_n);
    fftpack_dsint(p_sint, work);
    float e_sint = max_abs_err_fd(n, work, ref_sint);
    fftpack_dsint(p_sint, work);
    for (i = 0; i < n; i++) work[i] /= (float)(2 * (n + 1));
    float e_sint_inv = max_abs_err(n, work, orig);

    /* 6. EZFFT (reuses ref_rfft for direct forward azero/a/b check) */
    float azero = 0.0f;
    if (n >= 2 && n % 2 == 0)
      b[n / 2 - 1] = 123.0f;
    fftpack_ezfftf(p_ez, orig, &azero, a, b);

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

    fftpack_ezfftb(p_ez, work, azero, a, b);
    float e_ezfft_inv = max_abs_err(n, work, orig);
    float e_ezfft = (e_ezfft_fwd > e_ezfft_inv) ? e_ezfft_fwd : e_ezfft_inv;

    /* 7. CFFT */
    memcpy(cwork, corig, sz_2n);
    fftpack_cfftf(p_cfft, cwork);
    float e_cfft = max_abs_err_fd(2 * n, cwork, ref_cfft);
    fftpack_cfftb(p_cfft, cwork);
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
  free(p_rfft); free(p_cosq); free(p_sinq);
  free(p_cost); free(p_sint); free(p_ez); free(p_cfft);
  return ok;
}

/* Returns a pointer aligned to 32 bytes plus `extra` bytes (e.g., sizeof(void*)
   to simulate 8-byte pointer-aligned malloc, or +1 for misalignment tests). */
static void *offset_from_32b(unsigned char *raw, size_t extra) {
  uintptr_t addr = (uintptr_t)raw;
  uintptr_t a32  = (addr + (uintptr_t)31u) & ~(uintptr_t)31u;
  return (void *)(a32 + (uintptr_t)extra);
}

/* Verifies _no_work shared const plans with unaligned external float *work
   buffers, _no_work no-op safety on embedded entry points, and non-32B
   pointer-aligned mem buffers (32-bit malloc alignment simulation). */
static int test_external_work_and_alignment(void) {
  static const int ns[] = { 1, 2, 3, 30, 31, 43, 62, 93, 129, 257, 509 };
  int num_ns = (int)(sizeof(ns) / sizeof(ns[0]));
  int ok = 1;

  for (int idx = 0; idx < num_ns; idx++) {
    int n = ns[idx];
    size_t sz_n  = (size_t)n * sizeof(float);
    size_t sz_2n = (size_t)(2 * n) * sizeof(float);
    float *orig  = (float *)malloc(sz_n);
    float *corig = (float *)malloc(sz_2n);
    float *out1  = (float *)malloc(sz_2n);
    float *out2  = (float *)malloc(sz_2n);
    float *guard = (float *)malloc(sz_2n);
    fill_signal(n, SIG_TRIG, orig, corig);

    /* 1. RFFT: embedded (+sizeof(void*) offset) vs _no_work (+1 float work) */
    {
      size_t pb = fftpack_drfft_plan_bytes(n);
      size_t nb = fftpack_drfft_plan_bytes_no_work(n);
      unsigned char *raw_p = (unsigned char *)malloc(pb + 64u);
      void *nw_mem = malloc(nb);
      fftpack_drfft_plan *p =
          fftpack_drffti(n, offset_from_32b(raw_p, sizeof(void *)));
      fftpack_drfft_plan *nw = fftpack_drffti_no_work(n, nw_mem);
      size_t wl = fftpack_drfft_work_len(nw);
      float *ew = (float *)malloc((wl + 1u) * sizeof(float));

      if (p == NULL || nw == NULL || wl == 0u) ok = 0;
      if (fftpack_drffti(n, offset_from_32b(raw_p, 1u)) != NULL) ok = 0;
      if (fftpack_drffti_no_work(n, offset_from_32b(raw_p, 1u)) != NULL) ok = 0;

      memcpy(guard, orig, sz_n);
      fftpack_drfftf(nw, guard);
      fftpack_drfftb(nw, guard);
      if (memcmp(guard, orig, sz_n) != 0) ok = 0;

      memcpy(out1, orig, sz_n);
      memcpy(out2, orig, sz_n);
      fftpack_drfftf(p, out1);
      fftpack_drfftf_work(nw, out2, ew + 1);
      if (max_abs_err(n, out1, out2) != 0.0f) ok = 0;
      fftpack_drfftb(p, out1);
      fftpack_drfftb_work(nw, out2, ew + 1);
      if (max_abs_err(n, out1, out2) != 0.0f) ok = 0;

      free(ew); free(nw_mem); free(raw_p);
    }

    /* 2. CFFT */
    {
      size_t pb = fftpack_cfft_plan_bytes(n);
      size_t nb = fftpack_cfft_plan_bytes_no_work(n);
      unsigned char *raw_p = (unsigned char *)malloc(pb + 64u);
      void *nw_mem = malloc(nb);
      fftpack_cfft_plan *p =
          fftpack_cffti(n, offset_from_32b(raw_p, sizeof(void *)));
      fftpack_cfft_plan *nw = fftpack_cffti_no_work(n, nw_mem);
      size_t wl = fftpack_cfft_work_len(nw);
      float *ew = (float *)malloc((wl + 1u) * sizeof(float));

      if (p == NULL || nw == NULL || wl == 0u) ok = 0;
      if (fftpack_cffti(n, offset_from_32b(raw_p, 1u)) != NULL) ok = 0;

      memcpy(guard, corig, sz_2n);
      fftpack_cfftf(nw, guard);
      fftpack_cfftb(nw, guard);
      if (memcmp(guard, corig, sz_2n) != 0) ok = 0;

      memcpy(out1, corig, sz_2n);
      memcpy(out2, corig, sz_2n);
      fftpack_cfftf(p, out1);
      fftpack_cfftf_work(nw, out2, ew + 1);
      if (max_abs_err(2 * n, out1, out2) != 0.0f) ok = 0;
      fftpack_cfftb(p, out1);
      fftpack_cfftb_work(nw, out2, ew + 1);
      if (max_abs_err(2 * n, out1, out2) != 0.0f) ok = 0;

      free(ew); free(nw_mem); free(raw_p);
    }

    /* 3. COSQ & 4. SINQ */
    {
      size_t pb_c = fftpack_dcosq_plan_bytes(n);
      size_t nb_c = fftpack_dcosq_plan_bytes_no_work(n);
      unsigned char *raw_c = (unsigned char *)malloc(pb_c + 64u);
      void *nw_cm = malloc(nb_c);
      fftpack_dcosq_plan *pc =
          fftpack_dcosqi(n, offset_from_32b(raw_c, sizeof(void *)));
      fftpack_dcosq_plan *nwc = fftpack_dcosqi_no_work(n, nw_cm);
      size_t wl_c = fftpack_dcosq_work_len(nwc);
      float *ew_c = (float *)malloc((wl_c + 1u) * sizeof(float));

      if (pc == NULL || nwc == NULL || wl_c == 0u) ok = 0;
      if (fftpack_dcosqi(n, offset_from_32b(raw_c, 1u)) != NULL) ok = 0;

      memcpy(guard, orig, sz_n);
      fftpack_dcosqf(nwc, guard);
      fftpack_dcosqb(nwc, guard);
      if (memcmp(guard, orig, sz_n) != 0) ok = 0;

      memcpy(out1, orig, sz_n);
      memcpy(out2, orig, sz_n);
      fftpack_dcosqf(pc, out1);
      fftpack_dcosqf_work(nwc, out2, ew_c + 1);
      if (max_abs_err(n, out1, out2) != 0.0f) ok = 0;
      fftpack_dcosqb(pc, out1);
      fftpack_dcosqb_work(nwc, out2, ew_c + 1);
      if (max_abs_err(n, out1, out2) != 0.0f) ok = 0;

      free(ew_c); free(nw_cm); free(raw_c);

      size_t pb_s = fftpack_dsinq_plan_bytes(n);
      size_t nb_s = fftpack_dsinq_plan_bytes_no_work(n);
      unsigned char *raw_s = (unsigned char *)malloc(pb_s + 64u);
      void *nw_sm = malloc(nb_s);
      fftpack_dsinq_plan *ps =
          fftpack_dsinqi(n, offset_from_32b(raw_s, sizeof(void *)));
      fftpack_dsinq_plan *nws = fftpack_dsinqi_no_work(n, nw_sm);
      size_t wl_s = fftpack_dsinq_work_len(nws);
      float *ew_s = (float *)malloc((wl_s + 1u) * sizeof(float));

      if (ps == NULL || nws == NULL || wl_s == 0u) ok = 0;
      if (fftpack_dsinqi(n, offset_from_32b(raw_s, 1u)) != NULL) ok = 0;

      memcpy(guard, orig, sz_n);
      fftpack_dsinqf(nws, guard);
      fftpack_dsinqb(nws, guard);
      if (memcmp(guard, orig, sz_n) != 0) ok = 0;

      memcpy(out1, orig, sz_n);
      memcpy(out2, orig, sz_n);
      fftpack_dsinqf(ps, out1);
      fftpack_dsinqf_work(nws, out2, ew_s + 1);
      if (max_abs_err(n, out1, out2) != 0.0f) ok = 0;
      fftpack_dsinqb(ps, out1);
      fftpack_dsinqb_work(nws, out2, ew_s + 1);
      if (max_abs_err(n, out1, out2) != 0.0f) ok = 0;

      free(ew_s); free(nw_sm); free(raw_s);
    }

    /* 5. COST & 6. SINT */
    {
      size_t pb_ct = fftpack_dcost_plan_bytes(n);
      size_t nb_ct = fftpack_dcost_plan_bytes_no_work(n);
      unsigned char *raw_ct = (unsigned char *)malloc(pb_ct + 64u);
      void *nw_ctm = malloc(nb_ct);
      fftpack_dcost_plan *pct =
          fftpack_dcosti(n, offset_from_32b(raw_ct, sizeof(void *)));
      fftpack_dcost_plan *nwct = fftpack_dcosti_no_work(n, nw_ctm);
      size_t wl_ct = fftpack_dcost_work_len(nwct);
      float *ew_ct = (float *)malloc((wl_ct + 1u) * sizeof(float));

      if (pct == NULL || nwct == NULL || wl_ct == 0u) ok = 0;
      if (fftpack_dcosti(n, offset_from_32b(raw_ct, 1u)) != NULL) ok = 0;

      memcpy(guard, orig, sz_n);
      fftpack_dcost(nwct, guard);
      if (memcmp(guard, orig, sz_n) != 0) ok = 0;

      memcpy(out1, orig, sz_n);
      memcpy(out2, orig, sz_n);
      fftpack_dcost(pct, out1);
      fftpack_dcost_work(nwct, out2, ew_ct + 1);
      if (max_abs_err(n, out1, out2) != 0.0f) ok = 0;

      free(ew_ct); free(nw_ctm); free(raw_ct);

      size_t pb_st = fftpack_dsint_plan_bytes(n);
      size_t nb_st = fftpack_dsint_plan_bytes_no_work(n);
      unsigned char *raw_st = (unsigned char *)malloc(pb_st + 64u);
      void *nw_stm = malloc(nb_st);
      fftpack_dsint_plan *pst =
          fftpack_dsinti(n, offset_from_32b(raw_st, sizeof(void *)));
      fftpack_dsint_plan *nwst = fftpack_dsinti_no_work(n, nw_stm);
      size_t wl_st = fftpack_dsint_work_len(nwst);
      float *ew_st = (float *)malloc((wl_st + 1u) * sizeof(float));

      if (pst == NULL || nwst == NULL || wl_st == 0u) ok = 0;
      if (fftpack_dsinti(n, offset_from_32b(raw_st, 1u)) != NULL) ok = 0;

      memcpy(guard, orig, sz_n);
      fftpack_dsint(nwst, guard);
      if (memcmp(guard, orig, sz_n) != 0) ok = 0;

      memcpy(out1, orig, sz_n);
      memcpy(out2, orig, sz_n);
      fftpack_dsint(pst, out1);
      fftpack_dsint_work(nwst, out2, ew_st + 1);
      if (max_abs_err(n, out1, out2) != 0.0f) ok = 0;

      free(ew_st); free(nw_stm); free(raw_st);
    }

    /* 7. EZFFT */
    {
      size_t pb_ez = fftpack_ezfft_plan_bytes(n);
      size_t nb_ez = fftpack_ezfft_plan_bytes_no_work(n);
      unsigned char *raw_ez = (unsigned char *)malloc(pb_ez + 64u);
      void *nw_ezm = malloc(nb_ez);
      fftpack_ezfft_plan *pez =
          fftpack_ezffti(n, offset_from_32b(raw_ez, sizeof(void *)));
      fftpack_ezfft_plan *nwez = fftpack_ezffti_no_work(n, nw_ezm);
      size_t wl_ez = fftpack_ezfft_work_len(nwez);
      float *ew_ez = (float *)malloc((wl_ez + 1u) * sizeof(float));
      size_t ab_sz = (size_t)(n / 2 + 1) * sizeof(float);
      float *a1 = (float *)calloc((size_t)(n / 2 + 1), sizeof(float));
      float *b1 = (float *)calloc((size_t)(n / 2 + 1), sizeof(float));
      float *a2 = (float *)calloc((size_t)(n / 2 + 1), sizeof(float));
      float *b2 = (float *)calloc((size_t)(n / 2 + 1), sizeof(float));
      float az1 = 0.0f, az2 = -77.0f;

      if (pez == NULL || nwez == NULL || wl_ez == 0u) ok = 0;
      if (fftpack_ezffti(n, offset_from_32b(raw_ez, 1u)) != NULL) ok = 0;

      memcpy(guard, orig, sz_n);
      fftpack_ezfftf(nwez, orig, &az2, a2, b2);
      fftpack_ezfftb(nwez, guard, 1.0f, a2, b2);
      if (az2 != -77.0f || memcmp(guard, orig, sz_n) != 0) ok = 0;

      az2 = 0.0f;
      fftpack_ezfftf(pez, orig, &az1, a1, b1);
      fftpack_ezfftf_work(nwez, orig, &az2, a2, b2, ew_ez + 1);
      if (az1 != az2 || memcmp(a1, a2, ab_sz) != 0 ||
          memcmp(b1, b2, ab_sz) != 0) ok = 0;

      fftpack_ezfftb(pez, out1, az1, a1, b1);
      fftpack_ezfftb_work(nwez, out2, az2, a2, b2, ew_ez + 1);
      if (max_abs_err(n, out1, out2) != 0.0f) ok = 0;

      free(a1); free(b1); free(a2); free(b2);
      free(ew_ez); free(nw_ezm); free(raw_ez);
    }

    free(orig); free(corig); free(out1); free(out2); free(guard);
  }

  return ok;
}

/* Verifies invalid-n / NULL guards (no pointer-overflow UB on NULL buffers)
   and O(sqrt(n)) prime factorization / arena queries on large primes. */
static int test_api_edges(void) {
  int bad_ns[3] = { -5, 0, FFTPACK_MAX_N + 1 };
  double aligned_dummy = 0.0;
  int ok = 1;
  int i;

  for (i = 0; i < 3; i++) {
    int n = bad_ns[i];
    if (fftpack_drfft_plan_bytes(n) != 0) ok = 0;
    if (fftpack_cfft_plan_bytes(n)  != 0) ok = 0;
    if (fftpack_dcosq_plan_bytes(n) != 0) ok = 0;
    if (fftpack_dsinq_plan_bytes(n) != 0) ok = 0;
    if (fftpack_dcost_plan_bytes(n) != 0) ok = 0;
    if (fftpack_dsint_plan_bytes(n) != 0) ok = 0;
    if (fftpack_ezfft_plan_bytes(n) != 0) ok = 0;

    if (fftpack_drfft_plan_bytes_no_work(n) != 0) ok = 0;
    if (fftpack_cfft_plan_bytes_no_work(n)  != 0) ok = 0;
    if (fftpack_dcosq_plan_bytes_no_work(n) != 0) ok = 0;
    if (fftpack_dsinq_plan_bytes_no_work(n) != 0) ok = 0;
    if (fftpack_dcost_plan_bytes_no_work(n) != 0) ok = 0;
    if (fftpack_dsint_plan_bytes_no_work(n) != 0) ok = 0;
    if (fftpack_ezfft_plan_bytes_no_work(n) != 0) ok = 0;

    if (fftpack_drffti(n, &aligned_dummy) != NULL) ok = 0;
    if (fftpack_cffti(n,  &aligned_dummy) != NULL) ok = 0;
    if (fftpack_dcosqi(n, &aligned_dummy) != NULL) ok = 0;
    if (fftpack_dsinqi(n, &aligned_dummy) != NULL) ok = 0;
    if (fftpack_dcosti(n, &aligned_dummy) != NULL) ok = 0;
    if (fftpack_dsinti(n, &aligned_dummy) != NULL) ok = 0;
    if (fftpack_ezffti(n, &aligned_dummy) != NULL) ok = 0;
  }

  /* NULL mem and NULL plan / data / work guards */
  if (fftpack_drffti(16, NULL) != NULL) ok = 0;
  if (fftpack_cffti(16,  NULL) != NULL) ok = 0;
  if (fftpack_drfft_work_len(NULL) != 0) ok = 0;
  if (fftpack_cfft_work_len(NULL)  != 0) ok = 0;
  if (fftpack_dcosq_work_len(NULL) != 0) ok = 0;
  if (fftpack_dsinq_work_len(NULL) != 0) ok = 0;
  if (fftpack_dcost_work_len(NULL) != 0) ok = 0;
  if (fftpack_dsint_work_len(NULL) != 0) ok = 0;
  if (fftpack_ezfft_work_len(NULL) != 0) ok = 0;

  fftpack_drfftf(NULL, NULL);
  fftpack_drfftb(NULL, NULL);
  fftpack_drfftf_work(NULL, NULL, NULL);
  fftpack_drfftb_work(NULL, NULL, NULL);
  fftpack_cfftf(NULL, NULL);
  fftpack_cfftb(NULL, NULL);
  fftpack_cfftf_work(NULL, NULL, NULL);
  fftpack_cfftb_work(NULL, NULL, NULL);
  fftpack_dcosqf(NULL, NULL);
  fftpack_dcosqb(NULL, NULL);
  fftpack_dcosqf_work(NULL, NULL, NULL);
  fftpack_dcosqb_work(NULL, NULL, NULL);
  fftpack_dsinqf(NULL, NULL);
  fftpack_dsinqb(NULL, NULL);
  fftpack_dsinqf_work(NULL, NULL, NULL);
  fftpack_dsinqb_work(NULL, NULL, NULL);
  fftpack_dcost(NULL, NULL);
  fftpack_dcost_work(NULL, NULL, NULL);
  fftpack_dsint(NULL, NULL);
  fftpack_dsint_work(NULL, NULL, NULL);
  fftpack_ezfftf(NULL, NULL, NULL, NULL, NULL);
  fftpack_ezfftb(NULL, NULL, 0.0f, NULL, NULL);
  fftpack_ezfftf_work(NULL, NULL, NULL, NULL, NULL, NULL);
  fftpack_ezfftb_work(NULL, NULL, 0.0f, NULL, NULL, NULL);

  /* dsint domain ceiling is FFTPACK_MAX_N - 1 */
  if (fftpack_dsint_plan_bytes(FFTPACK_MAX_N) != 0) ok = 0;
  if (fftpack_dsint_plan_bytes_no_work(FFTPACK_MAX_N) != 0) ok = 0;
  if (fftpack_dsinti(FFTPACK_MAX_N, &aligned_dummy) != NULL) ok = 0;

  /* Near-max 32-bit/64-bit prime arena query + O(sqrt(n)) factor init */
  if (!check_plan_bounds(64799952)) ok = 0;
  if (fftpack_cfft_plan_bytes(64799953) == 0) ok = 0;
  {
    int p = 131071; /* Mersenne prime 2^17 - 1 (Bluestein) */
    size_t pb = fftpack_drfft_plan_bytes(p);
    void *mem = malloc(pb);
    if (mem != NULL) {
      fftpack_drfft_plan *plan = fftpack_drffti(p, mem);
      if (plan == NULL || fftpack_drfft_work_len(plan) == 0)
        ok = 0;
      free(plan);
    } else {
      ok = 0;
    }
  }
#ifndef FFTPACK_NO_BLUESTEIN
  {
    int p = 65537; /* Fermat prime 2^16 + 1 (5-smooth Rader) */
    size_t br = fftpack_drfft_plan_bytes(p);
    size_t bc = fftpack_cfft_plan_bytes(p);
    size_t nwr = fftpack_drfft_plan_bytes_no_work(p);
    if (br == 0 || br > 20u * (size_t)p) ok = 0;
    if (bc == 0 || bc > 32u * (size_t)p) ok = 0;
    if (nwr == 0 || nwr >= br) ok = 0;
    void *mem = malloc(br);
    if (mem != NULL) {
      fftpack_drfft_plan *plan = fftpack_drffti(p, mem);
      if (plan == NULL || fftpack_drfft_work_len(plan) == 0)
        ok = 0;
      free(plan);
    } else {
      ok = 0;
    }

    /* Prime > 2^20 with 5-smooth p - 1 = 2^3 * 3^2 * 5^6 (uncapped Rader) */
    int p_big = 1125001;
    size_t br_big = fftpack_drfft_plan_bytes(p_big);
    size_t bc_big = fftpack_cfft_plan_bytes(p_big);
    if (br_big == 0 || br_big > 20u * (size_t)p_big) ok = 0;
    if (bc_big == 0 || bc_big > 32u * (size_t)p_big) ok = 0;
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
    if (!check_plan_bounds(i)) {
      sweep_ok = 0;
      break;
    }
  }

  int ext_ok   = test_external_work_and_alignment();
  int edges_ok = test_api_edges();

  printf("\nPassed %d / %d full-suite tests (%d signal profiles each).\n",
         passed, num_tests, SIG_COUNT);
  printf("Plan arena linear upper bounds (1 <= n <= %d): %s\n",
         sweep_max, sweep_ok ? "PASS" : "FAIL");
  printf("External-work, _no_work & alignment checks: %s\n",
         ext_ok ? "PASS" : "FAIL");
  printf("API boundary & large-prime checks: %s\n",
         edges_ok ? "PASS" : "FAIL");
  return (passed == num_tests && sweep_ok && ext_ok && edges_ok) ? 0 : 1;
}
