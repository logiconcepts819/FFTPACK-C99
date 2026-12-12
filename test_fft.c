#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "fftpack_c99.h"

#define PI 3.14159265358979323846

typedef enum {
  SIG_TRIG = 0,
  SIG_IMPULSE,
  SIG_CONST,
  SIG_NYQUIST,
  SIG_COUNT
} signal_kind_t;

/* 1. Real FFT reference (FFTPACK packed half-complex layout) */
static void ref_rfftf(int n, const float *in, float *out) {
  int k, j;
  double sum = 0.0;
  for (j = 0; j < n; j++)
    sum += (double)in[j];
  out[0] = (float)sum;

  for (k = 1; k <= (n - 1) / 2; k++) {
    double re = 0.0, im = 0.0;
    for (j = 0; j < n; j++) {
      double angle = 2.0 * PI * (double)k * (double)j / (double)n;
      re += (double)in[j] * cos(angle);
      im -= (double)in[j] * sin(angle);
    }
    out[2 * k - 1] = (float)re;
    out[2 * k]     = (float)im;
  }

  if (n % 2 == 0) {
    double nyq = 0.0;
    for (j = 0; j < n; j++)
      nyq += (j % 2 == 0) ? (double)in[j] : -(double)in[j];
    out[n - 1] = (float)nyq;
  }
}

/* 2. Quarter-Wave Cosine Transform reference (cosqf) */
static void ref_cosqf(int n, const float *in, float *out) {
  int k, j;
  for (k = 0; k < n; k++) {
    double sum = (double)in[0];
    for (j = 1; j < n; j++) {
      double angle = PI * (double)(2 * k + 1) * (double)j / (double)(2 * n);
      sum += 2.0 * (double)in[j] * cos(angle);
    }
    out[k] = (float)sum;
  }
}

/* 3. Quarter-Wave Sine Transform reference (sinqf) */
static void ref_sinqf(int n, const float *in, float *out) {
  int k, j;
  for (k = 0; k < n; k++) {
    double sum = 0.0;
    for (j = 0; j < n - 1; j++) {
      double angle =
          PI * (double)(2 * k + 1) * (double)(j + 1) / (double)(2 * n);
      sum += 2.0 * (double)in[j] * sin(angle);
    }
    double sign = (k % 2 == 0) ? 1.0 : -1.0;
    sum += sign * (double)in[n - 1];
    out[k] = (float)sum;
  }
}

/* 4. Discrete Cosine Transform of Real Even Sequence reference
      (cost / DCT-I) */
static void ref_cost(int n, const float *in, float *out) {
  int k, j;
  if (n < 2) {
    out[0] = in[0];
    return;
  }
  for (k = 0; k < n; k++) {
    double sign = (k % 2 == 0) ? 1.0 : -1.0;
    double sum = (double)in[0] + sign * (double)in[n - 1];
    for (j = 1; j < n - 1; j++) {
      double angle = PI * (double)k * (double)j / (double)(n - 1);
      sum += 2.0 * (double)in[j] * cos(angle);
    }
    out[k] = (float)sum;
  }
}

/* 5. Discrete Sine Transform of Real Odd Sequence reference (sint / DST-I) */
static void ref_sint(int n, const float *in, float *out) {
  int k, j;
  for (k = 0; k < n; k++) {
    double sum = 0.0;
    for (j = 0; j < n; j++) {
      double angle = PI * (double)(k + 1) * (double)(j + 1) / (double)(n + 1);
      sum += 2.0 * (double)in[j] * sin(angle);
    }
    out[k] = (float)sum;
  }
}

/* 6. Complex DFT reference (cfftf, interleaved real/imag pairs) */
static void ref_cfftf(int n, const float *in, float *out) {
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
    out[2 * k]     = (float)re;
    out[2 * k + 1] = (float)im;
  }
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
  size_t sz_n  = (size_t)n * sizeof(float);
  size_t sz_2n = (size_t)(2 * n) * sizeof(float);
  float *orig  = (float *)malloc(sz_n);
  float *work  = (float *)malloc(sz_n);
  float *ref   = (float *)malloc(sz_n);
  float *corig = (float *)malloc(sz_2n);
  float *cwork = (float *)malloc(sz_2n);
  float *cref  = (float *)malloc(sz_2n);
  float *a     = (float *)malloc((size_t)(n / 2 + 1) * sizeof(float));
  float *b     = (float *)malloc((size_t)(n / 2 + 1) * sizeof(float));

  /* Exact documented minimum workspace sizes to verify bounds under ASan */
  float *w_rfft = (float *)malloc(fftpack_drffti_wsave_len(n) * sizeof(float));
  float *w_cosq = (float *)malloc(fftpack_dcosqi_wsave_len(n) * sizeof(float));
  float *w_sinq = (float *)malloc(fftpack_dsinqi_wsave_len(n) * sizeof(float));
  float *w_cost = (float *)malloc(fftpack_dcosti_wsave_len(n) * sizeof(float));
  float *w_sint = (float *)malloc(fftpack_dsinti_wsave_len(n) * sizeof(float));
  float *w_ez   = (float *)malloc(fftpack_ezffti_wsave_len(n) * sizeof(float));
  float *w_cfft = (float *)malloc(fftpack_cffti_wsave_len(n) * sizeof(float));

  int ifac[FFTPACK_IFAC_LEN];
  int i, sig, ok = check_wsave_bounds(n);
  float tol = 1e-4f * (float)n;
  float max_rfft = 0.0f, max_cosq = 0.0f, max_sinq = 0.0f;
  float max_cost = 0.0f, max_sint = 0.0f, max_ez = 0.0f, max_cfft = 0.0f;

  for (sig = 0; sig < SIG_COUNT; sig++) {
    fill_signal(n, (signal_kind_t)sig, orig, corig);

    /* 1. RFFT */
    for (i = 0; i < n; i++) work[i] = orig[i];
    fftpack_drffti(n, w_rfft, ifac);
    ref_rfftf(n, orig, ref);
    fftpack_drfftf(n, work, w_rfft, ifac);
    float e_rfft = max_abs_err(n, work, ref);
    fftpack_drfftb(n, work, w_rfft, ifac);
    for (i = 0; i < n; i++) work[i] /= (float)n;
    float e_rfft_inv = max_abs_err(n, work, orig);

    /* 2. COSQ */
    for (i = 0; i < n; i++) work[i] = orig[i];
    fftpack_dcosqi(n, w_cosq, ifac);
    ref_cosqf(n, orig, ref);
    fftpack_dcosqf(n, work, w_cosq, ifac);
    float e_cosq = max_abs_err(n, work, ref);
    fftpack_dcosqb(n, work, w_cosq, ifac);
    for (i = 0; i < n; i++) work[i] /= (float)(4 * n);
    float e_cosq_inv = max_abs_err(n, work, orig);

    /* 3. SINQ */
    for (i = 0; i < n; i++) work[i] = orig[i];
    fftpack_dsinqi(n, w_sinq, ifac);
    ref_sinqf(n, orig, ref);
    fftpack_dsinqf(n, work, w_sinq, ifac);
    float e_sinq = max_abs_err(n, work, ref);
    fftpack_dsinqb(n, work, w_sinq, ifac);
    for (i = 0; i < n; i++) work[i] /= (float)(4 * n);
    float e_sinq_inv = max_abs_err(n, work, orig);

    /* 4. COST (self-inverse up to scale 2*(n-1) for n >= 2) */
    for (i = 0; i < n; i++) work[i] = orig[i];
    fftpack_dcosti(n, w_cost, ifac);
    ref_cost(n, orig, ref);
    fftpack_dcost(n, work, w_cost, ifac);
    float e_cost = max_abs_err(n, work, ref);
    fftpack_dcost(n, work, w_cost, ifac);
    if (n >= 2) {
      for (i = 0; i < n; i++) work[i] /= (float)(2 * (n - 1));
    }
    float e_cost_inv = max_abs_err(n, work, orig);

    /* 5. SINT (self-inverse up to scale 2*(n+1)) */
    for (i = 0; i < n; i++) work[i] = orig[i];
    fftpack_dsinti(n, w_sint, ifac);
    ref_sint(n, orig, ref);
    fftpack_dsint(n, work, w_sint, ifac);
    float e_sint = max_abs_err(n, work, ref);
    fftpack_dsint(n, work, w_sint, ifac);
    for (i = 0; i < n; i++) work[i] /= (float)(2 * (n + 1));
    float e_sint_inv = max_abs_err(n, work, orig);

    /* 6. EZFFT (direct forward azero/a/b check + inverse synthesis) */
    float azero = 0.0f;
    fftpack_ezffti(n, w_ez, ifac);
    fftpack_ezfftf(n, orig, &azero, a, b, w_ez, ifac);

    ref_rfftf(n, orig, ref);
    float cf = 2.0f / (float)n;
    float e_ezfft_fwd = fabsf(azero - ref[0] / (float)n);
    int nhalf = (n - 1) / 2;
    for (i = 0; i < nhalf; i++) {
      float da = fabsf(a[i] - cf * ref[2 * i + 1]);
      float db = fabsf(b[i] + cf * ref[2 * i + 2]);
      if (da > e_ezfft_fwd) e_ezfft_fwd = da;
      if (db > e_ezfft_fwd) e_ezfft_fwd = db;
    }
    if (n >= 2 && n % 2 == 0) {
      float da_nyq = fabsf(a[n / 2 - 1] - ref[n - 1] / (float)n);
      if (da_nyq > e_ezfft_fwd) e_ezfft_fwd = da_nyq;
      if (n > 2) {
        float db_nyq = fabsf(b[n / 2 - 1]);
        if (db_nyq > e_ezfft_fwd) e_ezfft_fwd = db_nyq;
      }
    }

    fftpack_ezfftb(n, work, azero, a, b, w_ez, ifac);
    float e_ezfft_inv = max_abs_err(n, work, orig);
    float e_ezfft = (e_ezfft_fwd > e_ezfft_inv) ? e_ezfft_fwd : e_ezfft_inv;

    /* 7. CFFT */
    for (i = 0; i < 2 * n; i++) cwork[i] = corig[i];
    fftpack_cffti(n, w_cfft, ifac);
    ref_cfftf(n, corig, cref);
    fftpack_cfftf(n, cwork, w_cfft, ifac);
    float e_cfft = max_abs_err(2 * n, cwork, cref);
    fftpack_cfftb(n, cwork, w_cfft, ifac);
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

  free(orig); free(work); free(ref);
  free(corig); free(cwork); free(cref);
  free(a); free(b);
  free(w_rfft); free(w_cosq); free(w_sinq);
  free(w_cost); free(w_sint); free(w_ez); free(w_cfft);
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
    {   31, "prime 31 avx-blue"      },
    {   36, "(4*3*3 ido=9 rad4)"     },
    {   37, "prime 37 simd-cross"    },
    {   41, "prime 41 simd-blue"     },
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
    {   97, "(prime 97 bluestein)"   },
    {  105, "(3*5*7 +generic)"       },
    {  111, "3*37 simd-comp-cross"   },
    {  125, "(5^3 ido=25)"           },
    {  128, "(pow2)"                 },
    {  129, "3*43 simd-comp-blue"    },
    {  141, "3*47 scalar-comp-cross" },
    {  143, "(11*13 double gen)"     },
    {  162, "(sint n+1=163 peak)"    },
    {  163, "(prime 163 peak)"       },
    {  164, "(cost n-1=163 peak)"    },
    {  177, "3*59 odd comp blue"     },
    {  183, "3*61 odd comp blue"     },
    {  210, "(2*3*5*7 full mix)"     },
    {  237, "3*79 odd comp blue"     },
    {  257, "(prime 257 bluestein)"  },
    { 2209, "(47*47 double blue)"    },
    { 2491, "(47*53 same-M blue)"    },
    { 3149, "(47*67 diff-M blue)"    },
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

  printf("\nPassed %d / %d full-suite tests (%d signal profiles each).\n",
         passed, num_tests, SIG_COUNT);
  printf("Workspace linear upper bounds (1 <= n <= %d): %s\n",
         sweep_max, sweep_ok ? "PASS" : "FAIL");
  return (passed == num_tests && sweep_ok) ? 0 : 1;
}
