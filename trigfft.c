/****************************************************************************
 *                                                                          *
 * THIS FILE IS PART OF THE FFTPACK-C99 LIBRARY SOURCE CODE.                *
 *                                                                          *
 ****************************************************************************

  file: trigfft.c
  function: Quarter-wave sine, even cosine, odd sine, and ezfft routines
  notes: Goto-free C99 translation of Netlib FFTPACK routines with opaque
         arena-allocated plans and thread-safe external-work execution

 ****************************************************************************/

/* These Fourier routines are based on the routines of the same names
   from the NETLIB fftpack fortran library developed by Paul N.
   Swarztrauber at the National Center for Atmospheric Research in
   Boulder, CO USA.  They have been translated into standalone,
   goto-free C99 for FFTPACK-C99 and extended with O(n log n)
   5-smooth Rader and Bluestein support for large prime factors. */

/* As the original fortran library is public domain, the C routines
   in this file are hereby released into the public domain as well. */

#include <math.h>
#include <string.h>
#include "fft_internal.h"

/* ==========================================================================
 * Quarter-Wave Sine Transforms (dsinq)
 * ========================================================================== */

struct fftpack_dsinq_plan {
  int n;
  int has_work;
  size_t work_floats;
  fftpack_dcosq_plan *cosq;
  float *work;
};

static fftpack_dsinq_plan *dsinq_carve(int n, fftpack_arena_t *c,
                                       size_t *raw_work_out,
                                       size_t *init_work_out) {
  fftpack_dsinq_plan *plan = (fftpack_dsinq_plan *)fftpack_arena_alloc(
      c, 1u, sizeof(fftpack_dsinq_plan), FFTPACK_PLAN_ALIGN);
  size_t c_raw = 0u, c_init = 0u;
  fftpack_dcosq_plan *cosq = fftpack_dcosq_carve(n, c, &c_raw, &c_init);
  *raw_work_out  = c_raw;
  *init_work_out = c_init;
  if (plan != NULL) {
    plan->n           = n;
    plan->has_work    = 0;
    plan->work_floats = (c_raw > 0u) ? (c_raw + 8u) : 1u;
    plan->cosq        = cosq;
    plan->work        = NULL;
  }
  return plan;
}

static size_t dsinq_plan_bytes_impl(int n, int with_work) {
  if (n <= 0 || n > FFTPACK_MAX_N)
    return 0u;
  fftpack_arena_t c;
  fftpack_arena_init(&c, NULL);
  size_t raw_work = 0u, init_work = 0u;
  (void)dsinq_carve(n, &c, &raw_work, &init_work);
  (void)fftpack_arena_carve_work(&c, with_work, raw_work, init_work, NULL);
  return c.overflow ? 0u : c.offset;
}

static fftpack_dsinq_plan *dsinqi_impl(int n, void *mem, int with_work) {
  if (n <= 0 || n > FFTPACK_MAX_N || !fftpack_mem_is_aligned(mem))
    return NULL;
  fftpack_arena_t c;
  fftpack_arena_init(&c, mem);
  size_t raw_work = 0u, init_work = 0u;
  fftpack_dsinq_plan *plan = dsinq_carve(n, &c, &raw_work, &init_work);
  float *arena_scratch = fftpack_arena_carve_work(
      &c, with_work, raw_work, init_work, &plan->work);
  if (c.overflow)
    return NULL;
  plan->has_work = with_work;

  float stack_buf[FFTPACK_INIT_STACK_FLOATS + 8];
  float *init_buf = (arena_scratch != NULL)
                        ? arena_scratch
                        : fftpack_align32(stack_buf);
  fftpack_dcosq_populate(plan->cosq, init_buf);
  return plan;
}

FFTPACK_API size_t fftpack_dsinq_plan_bytes(int n) {
  return dsinq_plan_bytes_impl(n, 1);
}

FFTPACK_API size_t fftpack_dsinq_plan_bytes_no_work(int n) {
  return dsinq_plan_bytes_impl(n, 0);
}

FFTPACK_API size_t fftpack_dsinq_work_len(const fftpack_dsinq_plan *plan) {
  return (plan != NULL) ? plan->work_floats : 0u;
}

FFTPACK_API fftpack_dsinq_plan *fftpack_dsinqi(int n, void *mem) {
  return dsinqi_impl(n, mem, 1);
}

FFTPACK_API fftpack_dsinq_plan *fftpack_dsinqi_no_work(int n, void *mem) {
  return dsinqi_impl(n, mem, 0);
}

FFTPACK_API void fftpack_dsinqf_work(const fftpack_dsinq_plan *plan,
                                     float *x, float *work) {
  if (plan == NULL || x == NULL || plan->n <= 1)
    return;
  if (plan->n > 2 && work == NULL)
    return;

  int n = plan->n;
  int ns2 = n / 2;
  for (int k = 0; k < ns2; k++) {
    int kc = n - k - 1;
    float xhold = x[k];
    x[k] = x[kc];
    x[kc] = xhold;
  }

  fftpack_dcosqf_work(plan->cosq, x, work);

  for (int k = 1; k < n; k += 2) {
    x[k] = -x[k];
  }
}

FFTPACK_API void fftpack_dsinqf(fftpack_dsinq_plan *plan, float *x) {
  if (plan == NULL || !plan->has_work)
    return;
  fftpack_dsinqf_work(plan, x, plan->work);
}

FFTPACK_API void fftpack_dsinqb_work(const fftpack_dsinq_plan *plan,
                                     float *x, float *work) {
  if (plan == NULL || x == NULL || plan->n <= 0)
    return;
  if (plan->n > 2 && work == NULL)
    return;

  int n = plan->n;
  if (n == 1) {
    x[0] *= 4.0f;
    return;
  }

  int ns2 = n / 2;
  for (int k = 1; k < n; k += 2) {
    x[k] = -x[k];
  }

  fftpack_dcosqb_work(plan->cosq, x, work);

  for (int k = 0; k < ns2; k++) {
    int kc = n - k - 1;
    float xhold = x[k];
    x[k] = x[kc];
    x[kc] = xhold;
  }
}

FFTPACK_API void fftpack_dsinqb(fftpack_dsinq_plan *plan, float *x) {
  if (plan == NULL || !plan->has_work)
    return;
  fftpack_dsinqb_work(plan, x, plan->work);
}

/* ==========================================================================
 * Discrete Cosine Transform of Real Even Sequence (dcost)
 * ========================================================================== */

struct fftpack_dcost_plan {
  int n;
  int has_work;
  size_t work_floats;
  float *cost_tab;
  fftpack_drfft_plan *rfft;
  float *work;
};

static fftpack_dcost_plan *dcost_carve(int n, fftpack_arena_t *c,
                                       size_t *raw_work_out,
                                       size_t *init_work_out) {
  fftpack_dcost_plan *plan = (fftpack_dcost_plan *)fftpack_arena_alloc(
      c, 1u, sizeof(fftpack_dcost_plan), FFTPACK_PLAN_ALIGN);
  if (n <= 3) {
    *raw_work_out  = 0u;
    *init_work_out = 0u;
    if (plan != NULL) {
      plan->n           = n;
      plan->has_work    = 0;
      plan->work_floats = 1u;
      plan->cost_tab    = NULL;
      plan->rfft        = NULL;
      plan->work        = NULL;
    }
    return plan;
  }

  size_t r_raw = 0u, r_init = 0u;
  fftpack_drfft_plan *rfft = fftpack_drfft_carve(n - 1, c, &r_raw, &r_init);
  float *cost_tab =
      (float *)fftpack_arena_alloc(c, (size_t)n, sizeof(float), 32u);
  *raw_work_out  = r_raw;
  *init_work_out = r_init;
  if (plan != NULL) {
    plan->n           = n;
    plan->has_work    = 0;
    plan->work_floats = (r_raw > 0u) ? (r_raw + 8u) : 1u;
    plan->cost_tab    = cost_tab;
    plan->rfft        = rfft;
    plan->work        = NULL;
  }
  return plan;
}

static void dcost_populate(fftpack_dcost_plan *plan, float *init_work) {
  if (plan == NULL || plan->n <= 3)
    return;

  static const double pi = 3.14159265358979323846264338327950288;
  int n = plan->n;
  int nm1 = n - 1;
  int ns2 = n / 2;
  double dt = pi / (double)nm1;

  plan->cost_tab[0] = 0.0f;
  plan->cost_tab[n - 1] = 0.0f;
  if (n % 2 != 0)
    plan->cost_tab[ns2] = 0.0f;

  for (int k = 1; k < ns2; k++) {
    int kc = n - k - 1;
    double arg = (double)k * dt;
    plan->cost_tab[k]  = (float)(2.0 * sin(arg));
    plan->cost_tab[kc] = (float)(2.0 * cos(arg));
  }

  fftpack_drfft_populate(plan->rfft, init_work);
}

static size_t dcost_plan_bytes_impl(int n, int with_work) {
  if (n <= 0 || n > FFTPACK_MAX_N)
    return 0u;
  fftpack_arena_t c;
  fftpack_arena_init(&c, NULL);
  size_t raw_work = 0u, init_work = 0u;
  (void)dcost_carve(n, &c, &raw_work, &init_work);
  (void)fftpack_arena_carve_work(&c, with_work, raw_work, init_work, NULL);
  return c.overflow ? 0u : c.offset;
}

static fftpack_dcost_plan *dcosti_impl(int n, void *mem, int with_work) {
  if (n <= 0 || n > FFTPACK_MAX_N || !fftpack_mem_is_aligned(mem))
    return NULL;
  fftpack_arena_t c;
  fftpack_arena_init(&c, mem);
  size_t raw_work = 0u, init_work = 0u;
  fftpack_dcost_plan *plan = dcost_carve(n, &c, &raw_work, &init_work);
  float *arena_scratch = fftpack_arena_carve_work(
      &c, with_work, raw_work, init_work, &plan->work);
  if (c.overflow)
    return NULL;
  plan->has_work = with_work;

  float stack_buf[FFTPACK_INIT_STACK_FLOATS + 8];
  float *init_buf = (arena_scratch != NULL)
                        ? arena_scratch
                        : fftpack_align32(stack_buf);
  dcost_populate(plan, init_buf);
  return plan;
}

FFTPACK_API size_t fftpack_dcost_plan_bytes(int n) {
  return dcost_plan_bytes_impl(n, 1);
}

FFTPACK_API size_t fftpack_dcost_plan_bytes_no_work(int n) {
  return dcost_plan_bytes_impl(n, 0);
}

FFTPACK_API size_t fftpack_dcost_work_len(const fftpack_dcost_plan *plan) {
  return (plan != NULL) ? plan->work_floats : 0u;
}

FFTPACK_API fftpack_dcost_plan *fftpack_dcosti(int n, void *mem) {
  return dcosti_impl(n, mem, 1);
}

FFTPACK_API fftpack_dcost_plan *fftpack_dcosti_no_work(int n, void *mem) {
  return dcosti_impl(n, mem, 0);
}

FFTPACK_API void fftpack_dcost_work(const fftpack_dcost_plan *plan,
                                    float *x, float *work) {
  if (plan == NULL || x == NULL || plan->n <= 1)
    return;

  int n = plan->n;
  if (n == 2) {
    float x1h = x[0] + x[1];
    x[1] = x[0] - x[1];
    x[0] = x1h;
    return;
  }

  if (n == 3) {
    float x1p3 = x[0] + x[2];
    float tx2 = x[1] + x[1];
    x[1] = x[0] - x[2];
    x[0] = x1p3 + tx2;
    x[2] = x1p3 - tx2;
    return;
  }

  if (work == NULL)
    return;

  int ns2 = n / 2;
  int modn = n % 2;
  const float *w = plan->cost_tab;

  float c1 = x[0] - x[n - 1];
  x[0] += x[n - 1];
  for (int k = 1; k < ns2; k++) {
    int kc = n - k - 1;
    float t1 = x[k] + x[kc];
    float t2 = x[k] - x[kc];
    c1 += w[kc] * t2;
    t2 = w[k] * t2;
    x[k] = t1 - t2;
    x[kc] = t1 + t2;
  }

  if (modn != 0)
    x[ns2] += x[ns2];

  fftpack_drfftf_work(plan->rfft, x, work);

  float xim2 = x[1];
  x[1] = c1;
  for (int i = 3; i < n; i += 2) {
    float xi = x[i];
    x[i] = x[i - 2] - x[i - 1];
    x[i - 1] = xim2;
    xim2 = xi;
  }
  if (modn != 0)
    x[n - 1] = xim2;
}

FFTPACK_API void fftpack_dcost(fftpack_dcost_plan *plan, float *x) {
  if (plan == NULL || !plan->has_work)
    return;
  fftpack_dcost_work(plan, x, plan->work);
}

/* ==========================================================================
 * Discrete Sine Transform of Real Odd Sequence (dsint)
 * ========================================================================== */

struct fftpack_dsint_plan {
  int n;
  int has_work;
  size_t work_floats;
  float *was;
  fftpack_drfft_plan *rfft;
  float *work;
};

static fftpack_dsint_plan *dsint_carve(int n, fftpack_arena_t *c,
                                       size_t *raw_work_out,
                                       size_t *init_work_out) {
  fftpack_dsint_plan *plan = (fftpack_dsint_plan *)fftpack_arena_alloc(
      c, 1u, sizeof(fftpack_dsint_plan), FFTPACK_PLAN_ALIGN);
  if (n <= 2) {
    *raw_work_out  = 0u;
    *init_work_out = 0u;
    if (plan != NULL) {
      plan->n           = n;
      plan->has_work    = 0;
      plan->work_floats = 1u;
      plan->was         = NULL;
      plan->rfft        = NULL;
      plan->work        = NULL;
    }
    return plan;
  }

  int np1 = n + 1;
  int ns2 = n / 2;
  size_t r_raw = 0u, r_init = 0u;
  fftpack_drfft_plan *rfft = fftpack_drfft_carve(np1, c, &r_raw, &r_init);
  float *was =
      (float *)fftpack_arena_alloc(c, (size_t)ns2, sizeof(float), 32u);
  size_t rw = fftpack_round8((size_t)np1) + r_raw;
  *raw_work_out  = rw;
  *init_work_out = r_init;
  if (plan != NULL) {
    plan->n           = n;
    plan->has_work    = 0;
    plan->work_floats = rw + 8u;
    plan->was         = was;
    plan->rfft        = rfft;
    plan->work        = NULL;
  }
  return plan;
}

static void dsint_populate(fftpack_dsint_plan *plan, float *init_work) {
  if (plan == NULL || plan->n <= 2)
    return;

  static const double pi = 3.14159265358979323846264338327950288;
  int np1 = plan->n + 1;
  int ns2 = plan->n / 2;
  double dt = pi / (double)np1;

  for (int k = 0; k < ns2; k++) {
    plan->was[k] = (float)(2.0 * sin((double)(k + 1) * dt));
  }

  fftpack_drfft_populate(plan->rfft, init_work);
}

static size_t dsint_plan_bytes_impl(int n, int with_work) {
  if (n <= 0 || n > FFTPACK_MAX_N - 1)
    return 0u;
  fftpack_arena_t c;
  fftpack_arena_init(&c, NULL);
  size_t raw_work = 0u, init_work = 0u;
  (void)dsint_carve(n, &c, &raw_work, &init_work);
  (void)fftpack_arena_carve_work(&c, with_work, raw_work, init_work, NULL);
  return c.overflow ? 0u : c.offset;
}

static fftpack_dsint_plan *dsinti_impl(int n, void *mem, int with_work) {
  if (n <= 0 || n > FFTPACK_MAX_N - 1 || !fftpack_mem_is_aligned(mem))
    return NULL;
  fftpack_arena_t c;
  fftpack_arena_init(&c, mem);
  size_t raw_work = 0u, init_work = 0u;
  fftpack_dsint_plan *plan = dsint_carve(n, &c, &raw_work, &init_work);
  float *arena_scratch = fftpack_arena_carve_work(
      &c, with_work, raw_work, init_work, &plan->work);
  if (c.overflow)
    return NULL;
  plan->has_work = with_work;

  float stack_buf[FFTPACK_INIT_STACK_FLOATS + 8];
  float *init_buf = (arena_scratch != NULL)
                        ? arena_scratch
                        : fftpack_align32(stack_buf);
  dsint_populate(plan, init_buf);
  return plan;
}

FFTPACK_API size_t fftpack_dsint_plan_bytes(int n) {
  return dsint_plan_bytes_impl(n, 1);
}

FFTPACK_API size_t fftpack_dsint_plan_bytes_no_work(int n) {
  return dsint_plan_bytes_impl(n, 0);
}

FFTPACK_API size_t fftpack_dsint_work_len(const fftpack_dsint_plan *plan) {
  return (plan != NULL) ? plan->work_floats : 0u;
}

FFTPACK_API fftpack_dsint_plan *fftpack_dsinti(int n, void *mem) {
  return dsinti_impl(n, mem, 1);
}

FFTPACK_API fftpack_dsint_plan *fftpack_dsinti_no_work(int n, void *mem) {
  return dsinti_impl(n, mem, 0);
}

static inline void sint1(int n, float *war, const float *was, float *x,
                         const fftpack_drfft_plan *rfft, float *rfft_work) {
  int ns2 = n / 2;
  int modn = n % 2;

  x[0] = 0.0f;
  for (int k = 0; k < ns2; k++) {
    int kc = n - k - 1;
    float t1 = war[k] - war[kc];
    float t2 = was[k] * (war[k] + war[kc]);
    x[k + 1]  = t1 + t2;
    x[kc + 1] = t2 - t1;
  }
  if (modn != 0)
    x[ns2 + 1] = 4.0f * war[ns2];

  fftpack_drfftf_work(rfft, x, rfft_work);

  war[0] = 0.5f * x[0];
  for (int i = 2; i < n; i += 2) {
    war[i - 1] = -x[i];
    war[i]     = war[i - 2] + x[i - 1];
  }
  if (modn == 0)
    war[n - 1] = -x[n];
}

FFTPACK_API void fftpack_dsint_work(const fftpack_dsint_plan *plan,
                                    float *x, float *work) {
  if (plan == NULL || x == NULL || plan->n <= 0)
    return;

  int n = plan->n;
  if (n == 1) {
    x[0] += x[0];
    return;
  }
  if (n == 2) {
    static const float sqrt3 = 1.73205080756887729352744634150587237f;
    float xhold = sqrt3 * (x[0] + x[1]);
    x[1] = sqrt3 * (x[0] - x[1]);
    x[0] = xhold;
    return;
  }

  if (work == NULL)
    return;
  float *w = fftpack_align32(work);
  float *rfft_work = w + fftpack_round8((size_t)(n + 1));
  sint1(n, x, plan->was, w, plan->rfft, rfft_work);
}

FFTPACK_API void fftpack_dsint(fftpack_dsint_plan *plan, float *x) {
  if (plan == NULL || !plan->has_work)
    return;
  fftpack_dsint_work(plan, x, plan->work);
}

/* ==========================================================================
 * Simplified Real Fourier Transforms (ezfft)
 * ========================================================================== */

struct fftpack_ezfft_plan {
  int n;
  int has_work;
  size_t work_floats;
  fftpack_drfft_plan *rfft;
  float *work;
};

static fftpack_ezfft_plan *ezfft_carve(int n, fftpack_arena_t *c,
                                       size_t *raw_work_out,
                                       size_t *init_work_out) {
  fftpack_ezfft_plan *plan = (fftpack_ezfft_plan *)fftpack_arena_alloc(
      c, 1u, sizeof(fftpack_ezfft_plan), FFTPACK_PLAN_ALIGN);
  if (n <= 2) {
    *raw_work_out  = 0u;
    *init_work_out = 0u;
    if (plan != NULL) {
      plan->n           = n;
      plan->has_work    = 0;
      plan->work_floats = 1u;
      plan->rfft        = NULL;
      plan->work        = NULL;
    }
    return plan;
  }

  size_t r_raw = 0u, r_init = 0u;
  fftpack_drfft_plan *rfft = fftpack_drfft_carve(n, c, &r_raw, &r_init);
  size_t rw = fftpack_round8((size_t)n) + r_raw;
  *raw_work_out  = rw;
  *init_work_out = r_init;
  if (plan != NULL) {
    plan->n           = n;
    plan->has_work    = 0;
    plan->work_floats = rw + 8u;
    plan->rfft        = rfft;
    plan->work        = NULL;
  }
  return plan;
}

static size_t ezfft_plan_bytes_impl(int n, int with_work) {
  if (n <= 0 || n > FFTPACK_MAX_N)
    return 0u;
  fftpack_arena_t c;
  fftpack_arena_init(&c, NULL);
  size_t raw_work = 0u, init_work = 0u;
  (void)ezfft_carve(n, &c, &raw_work, &init_work);
  (void)fftpack_arena_carve_work(&c, with_work, raw_work, init_work, NULL);
  return c.overflow ? 0u : c.offset;
}

static fftpack_ezfft_plan *ezffti_impl(int n, void *mem, int with_work) {
  if (n <= 0 || n > FFTPACK_MAX_N || !fftpack_mem_is_aligned(mem))
    return NULL;
  fftpack_arena_t c;
  fftpack_arena_init(&c, mem);
  size_t raw_work = 0u, init_work = 0u;
  fftpack_ezfft_plan *plan = ezfft_carve(n, &c, &raw_work, &init_work);
  float *arena_scratch = fftpack_arena_carve_work(
      &c, with_work, raw_work, init_work, &plan->work);
  if (c.overflow)
    return NULL;
  plan->has_work = with_work;

  if (n > 2) {
    float stack_buf[FFTPACK_INIT_STACK_FLOATS + 8];
    float *init_buf = (arena_scratch != NULL)
                          ? arena_scratch
                          : fftpack_align32(stack_buf);
    fftpack_drfft_populate(plan->rfft, init_buf);
  }
  return plan;
}

FFTPACK_API size_t fftpack_ezfft_plan_bytes(int n) {
  return ezfft_plan_bytes_impl(n, 1);
}

FFTPACK_API size_t fftpack_ezfft_plan_bytes_no_work(int n) {
  return ezfft_plan_bytes_impl(n, 0);
}

FFTPACK_API size_t fftpack_ezfft_work_len(const fftpack_ezfft_plan *plan) {
  return (plan != NULL) ? plan->work_floats : 0u;
}

FFTPACK_API fftpack_ezfft_plan *fftpack_ezffti(int n, void *mem) {
  return ezffti_impl(n, mem, 1);
}

FFTPACK_API fftpack_ezfft_plan *fftpack_ezffti_no_work(int n, void *mem) {
  return ezffti_impl(n, mem, 0);
}

FFTPACK_API void fftpack_ezfftf_work(const fftpack_ezfft_plan *plan,
                                     const float *r, float *azero,
                                     float *a, float *b, float *work) {
  if (plan == NULL || r == NULL || azero == NULL || plan->n <= 0)
    return;

  int n = plan->n;
  if (n == 1) {
    *azero = r[0];
    return;
  }

  if (a == NULL || b == NULL)
    return;

  if (n == 2) {
    *azero = 0.5f * (r[0] + r[1]);
    a[0] = 0.5f * (r[0] - r[1]);
    b[0] = 0.0f;
    return;
  }

  if (work == NULL)
    return;

  int ns2 = (n + 1) / 2;
  int ns2m = ns2 - 1;
  float cf = 2.0f / (float)n;
  float cfm = -cf;

  float *r_buf = fftpack_align32(work);
  float *rfft_work = r_buf + fftpack_round8((size_t)n);
  memcpy(r_buf, r, (size_t)n * sizeof(float));

  fftpack_drfftf_work(plan->rfft, r_buf, rfft_work);

  *azero = 0.5f * cf * r_buf[0];
  for (int i = 0; i < ns2m; i++) {
    a[i] = cf * r_buf[2 * i + 1];
    b[i] = cfm * r_buf[2 * i + 2];
  }

  if (n % 2 == 1)
    return;

  a[ns2 - 1] = 0.5f * cf * r_buf[n - 1];
  b[ns2 - 1] = 0.0f;
}

FFTPACK_API void fftpack_ezfftf(fftpack_ezfft_plan *plan, const float *r,
                                float *azero, float *a, float *b) {
  if (plan == NULL || !plan->has_work)
    return;
  fftpack_ezfftf_work(plan, r, azero, a, b, plan->work);
}

FFTPACK_API void fftpack_ezfftb_work(const fftpack_ezfft_plan *plan,
                                     float *r, float azero,
                                     const float *a, const float *b,
                                     float *work) {
  if (plan == NULL || r == NULL || plan->n <= 0)
    return;

  int n = plan->n;
  if (n == 1) {
    r[0] = azero;
    return;
  }

  if (a == NULL)
    return;

  if (n == 2) {
    r[0] = azero + a[0];
    r[1] = azero - a[0];
    return;
  }

  if (b == NULL || work == NULL)
    return;

  int ns2 = (n - 1) / 2;
  for (int i = 0; i < ns2; i++) {
    r[2 * i + 1] = 0.5f * a[i];
    r[2 * i + 2] = -0.5f * b[i];
  }

  r[0] = azero;
  if (n % 2 == 0)
    r[n - 1] = a[ns2];

  fftpack_drfftb_work(plan->rfft, r, fftpack_align32(work));
}

FFTPACK_API void fftpack_ezfftb(fftpack_ezfft_plan *plan, float *r,
                                float azero, const float *a, const float *b) {
  if (plan == NULL || !plan->has_work)
    return;
  fftpack_ezfftb_work(plan, r, azero, a, b, plan->work);
}
