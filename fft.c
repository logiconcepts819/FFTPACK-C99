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
   for OggSquish, and subsequently expanded in FFTPACK-C99 with opaque arena
   plans and O(n log n) 5-smooth Rader and Bluestein support across all seven
   FFTPACK transform families. */

/* As the original fortran libraries are public domain, the C Fourier routines
   in this file are hereby released to the public domain as well.  The C
   routines here produce output equivalent to the original fortran routines and
   work on arbitrary length vectors that need not be powers of two in length. */

#include "fft_internal.h"
#include <math.h>
#include <string.h>

typedef enum {
  RFFT_MODE_CLASSIC = 0
#ifndef FFTPACK_NO_BLUESTEIN
  ,
  RFFT_MODE_EVEN_CONV,  /* Even n: in-place half-length complex FFT */
  RFFT_MODE_ODD_RADER,  /* Odd prime n: single-RFFT 5-smooth Hartley Rader */
  RFFT_MODE_ODD_BLUE,   /* Odd prime n: Hermitian half-table Bluestein */
  RFFT_MODE_ODD_COMP    /* Odd composite: native dradfg/dradbg Rader/Blue */
#endif
} rfft_mode_t;

struct fftpack_drfft_plan {
  int n;
  int has_work;
  rfft_mode_t mode;
  int ifac[FFTPACK_IFAC_MAX];
  size_t work_floats;
  float *wa;
  float *work;
#ifndef FFTPACK_NO_BLUESTEIN
  fftpack_cfft_plan *sub_cfft;
  float *wa_half;
  int ifac_m[FFTPACK_IFAC_MAX];
  float *wa_m;
  float *rkern;
  uint32_t *rperm;
  int num_primes;
  int m_max;
  fftpack_prime_node_t *primes;
#endif
};

struct fftpack_dcosq_plan {
  int n;
  int has_work;
  size_t work_floats;
  float *cos_tab;
  fftpack_drfft_plan *rfft;
  float *work;
};

static const int rfft_ntryh[4] = { 4, 2, 3, 5 };

static void drfti1_twiddles(int n, float *wa, const int *ifac) {
  static const double tpi = 6.28318530717958647692528676655900577;
  int nf = ifac[1];
  int nfm1 = nf - 1;
  if (nfm1 <= 0 || wa == NULL)
    return;

  double argh = tpi / (double)n;
  int is = 0;
  int l1 = 1;
  for (int k1 = 0; k1 < nfm1; k1++) {
    int ip = ifac[k1 + 2];
    int ld = 0;
    int l2 = l1 * ip;
    int ido = n / l2;
    int ipm = ip - 1;

    for (int j = 0; j < ipm; j++) {
      ld += l1;
      int i = is;
      double argld = (double)ld * argh;
      int fi = 0;
      for (int ii = 2; ii < ido; ii += 2) {
        fi++;
        double arg = (double)fi * argld;
        wa[i++] = (float)cos(arg);
        wa[i++] = (float)sin(arg);
      }
      is += ido;
    }
    l1 = l2;
  }
}

#ifndef FFTPACK_NO_BLUESTEIN
static void drfti1(int n, float *wa, int *ifac) {
  fftpack_factor(n, ifac, rfft_ntryh);
  drfti1_twiddles(n, wa, ifac);
}

static void drffti_rader_prime(fftpack_drfft_plan *plan, float *init_work);
#endif

static void drfft_plan_defaults(fftpack_drfft_plan *plan, int n) {
  plan->n           = n;
  plan->has_work    = 0;
  plan->mode        = RFFT_MODE_CLASSIC;
  plan->ifac[0]     = n;
  plan->ifac[1]     = 0;
  plan->work_floats = 1u;
  plan->wa          = NULL;
  plan->work        = NULL;
#ifndef FFTPACK_NO_BLUESTEIN
  plan->sub_cfft    = NULL;
  plan->wa_half     = NULL;
  plan->ifac_m[0]   = 0;
  plan->ifac_m[1]   = 0;
  plan->wa_m        = NULL;
  plan->rkern       = NULL;
  plan->rperm       = NULL;
  plan->num_primes  = 0;
  plan->m_max       = 0;
  plan->primes      = NULL;
#endif
}

fftpack_drfft_plan *fftpack_drfft_carve(int n, fftpack_arena_t *c,
                                        size_t *raw_work_out,
                                        size_t *init_work_out) {
  fftpack_drfft_plan *plan = (fftpack_drfft_plan *)fftpack_arena_alloc(
      c, 1u, sizeof(fftpack_drfft_plan), FFTPACK_PLAN_ALIGN);
  if (plan != NULL)
    drfft_plan_defaults(plan, n);

  if (n == 1) {
    *raw_work_out  = 0u;
    *init_work_out = 0u;
    return plan;
  }

  int ifac_tmp[FFTPACK_IFAC_MAX];
  fftpack_factor(n, ifac_tmp, rfft_ntryh);

#ifndef FFTPACK_NO_BLUESTEIN
  int p_max = fftpack_bluestein_max_prime(ifac_tmp);
  if (p_max > 0) {
    if (n % 2 == 0) {
      int k = n / 2;
      int half_k = k / 2;
      size_t sub_raw = 0u, sub_init = 0u;
      fftpack_cfft_plan *sub_cfft =
          fftpack_cfft_carve(k, c, &sub_raw, &sub_init);
      float *wa_half = (float *)fftpack_arena_alloc(
          c, 2u * (size_t)half_k, sizeof(float), 32u);
      *raw_work_out  = sub_raw;
      *init_work_out = sub_init;
      if (plan != NULL) {
        plan->mode = RFFT_MODE_EVEN_CONV;
        memcpy(plan->ifac, ifac_tmp, sizeof(ifac_tmp));
        plan->work_floats = (sub_raw > 0u) ? (sub_raw + 8u) : 1u;
        plan->sub_cfft    = sub_cfft;
        plan->wa_half     = wa_half;
      }
      return plan;
    }

    if (ifac_tmp[1] == 1 && fftpack_is_rader_prime(n)) {
      int m = n - 1;
      int half = m / 2;
      float *wa_m =
          (float *)fftpack_arena_alloc(c, (size_t)m, sizeof(float), 32u);
      float *rkern =
          (float *)fftpack_arena_alloc(c, (size_t)m, sizeof(float), 32u);
      uint32_t *rperm = (uint32_t *)fftpack_arena_alloc(
          c, (size_t)half, sizeof(uint32_t), 16u);
      size_t rw = 2u * (size_t)m;
      *raw_work_out  = rw;
      *init_work_out = (size_t)m;
      if (plan != NULL) {
        plan->mode = RFFT_MODE_ODD_RADER;
        memcpy(plan->ifac, ifac_tmp, sizeof(ifac_tmp));
        plan->work_floats = rw + 8u;
        plan->wa_m        = wa_m;
        plan->rkern       = rkern;
        plan->rperm       = rperm;
      }
      return plan;
    }

    int m_max = 0;
    int num_primes = fftpack_count_conv_primes(ifac_tmp, &m_max);
    fftpack_prime_node_t *primes =
        fftpack_layout_prime_nodes(c, ifac_tmp, num_primes);

    if (ifac_tmp[1] == 1) {
      size_t rw = 4u * (size_t)m_max;
      *raw_work_out  = rw;
      *init_work_out = rw;
      if (plan != NULL) {
        plan->mode = RFFT_MODE_ODD_BLUE;
        memcpy(plan->ifac, ifac_tmp, sizeof(ifac_tmp));
        plan->work_floats = rw + 8u;
        plan->num_primes  = num_primes;
        plan->m_max       = m_max;
        plan->primes      = primes;
      }
      return plan;
    }

    float *wa = (float *)fftpack_arena_alloc(
        c, (size_t)(n - p_max), sizeof(float), 32u);
    size_t rw = fftpack_round8((size_t)n) + 4u * (size_t)m_max;
    size_t iw = 4u * (size_t)m_max;
    *raw_work_out  = rw;
    *init_work_out = iw;
    if (plan != NULL) {
      plan->mode = RFFT_MODE_ODD_COMP;
      memcpy(plan->ifac, ifac_tmp, sizeof(ifac_tmp));
      plan->work_floats = rw + 8u;
      plan->wa          = wa;
      plan->num_primes  = num_primes;
      plan->m_max       = m_max;
      plan->primes      = primes;
    }
    return plan;
  }
#endif

  float *wa = (float *)fftpack_arena_alloc(c, (size_t)n, sizeof(float), 32u);
  size_t rw = (size_t)n;
  *raw_work_out  = rw;
  *init_work_out = 0u;
  if (plan != NULL) {
    plan->mode = RFFT_MODE_CLASSIC;
    memcpy(plan->ifac, ifac_tmp, sizeof(ifac_tmp));
    plan->work_floats = rw + 8u;
    plan->wa          = wa;
  }
  return plan;
}

void fftpack_drfft_populate(fftpack_drfft_plan *plan, float *init_work) {
  if (plan == NULL || plan->n <= 1)
    return;

#ifndef FFTPACK_NO_BLUESTEIN
  switch (plan->mode) {
  case RFFT_MODE_EVEN_CONV: {
    static const double pi = 3.14159265358979323846264338327950288;
    int k = plan->n / 2;
    int half_k = k / 2;
    fftpack_cfft_populate(plan->sub_cfft, init_work);
    for (int m = 1; m <= half_k; m++) {
      double angle = pi * (double)m / (double)k;
      plan->wa_half[2 * (m - 1)]     = (float)cos(angle);
      plan->wa_half[2 * (m - 1) + 1] = (float)sin(angle);
    }
    return;
  }
  case RFFT_MODE_ODD_RADER:
    drffti_rader_prime(plan, init_work);
    return;
  case RFFT_MODE_ODD_BLUE:
    fftpack_init_prime_nodes(plan->primes, plan->num_primes, init_work);
    return;
  case RFFT_MODE_ODD_COMP:
    drfti1_twiddles(plan->n, plan->wa, plan->ifac);
    fftpack_init_prime_nodes(plan->primes, plan->num_primes, init_work);
    return;
  case RFFT_MODE_CLASSIC:
    break;
  }
#else
  (void)init_work;
#endif
  drfti1_twiddles(plan->n, plan->wa, plan->ifac);
}

static size_t drfft_plan_bytes_impl(int n, int with_work) {
  if (n <= 0 || n > FFTPACK_MAX_N)
    return 0u;
  fftpack_arena_t c;
  fftpack_arena_init(&c, NULL);
  size_t raw_work = 0u, init_work = 0u;
  (void)fftpack_drfft_carve(n, &c, &raw_work, &init_work);
  (void)fftpack_arena_carve_work(&c, with_work, raw_work, init_work, NULL);
  return c.overflow ? 0u : c.offset;
}

static fftpack_drfft_plan *drffti_impl(int n, void *mem, int with_work) {
  if (n <= 0 || n > FFTPACK_MAX_N || !fftpack_mem_is_aligned(mem))
    return NULL;
  fftpack_arena_t c;
  fftpack_arena_init(&c, mem);
  size_t raw_work = 0u, init_work = 0u;
  fftpack_drfft_plan *plan = fftpack_drfft_carve(n, &c, &raw_work, &init_work);
  float *arena_scratch = fftpack_arena_carve_work(
      &c, with_work, raw_work, init_work, &plan->work);
  if (c.overflow)
    return NULL;
  plan->has_work = with_work;

  float stack_buf[FFTPACK_INIT_STACK_FLOATS + 8];
  float *init_buf = (arena_scratch != NULL)
                        ? arena_scratch
                        : fftpack_align32(stack_buf);
  fftpack_drfft_populate(plan, init_buf);
  return plan;
}

FFTPACK_API size_t fftpack_drfft_plan_bytes(int n) {
  return drfft_plan_bytes_impl(n, 1);
}

FFTPACK_API size_t fftpack_drfft_plan_bytes_no_work(int n) {
  return drfft_plan_bytes_impl(n, 0);
}

FFTPACK_API size_t fftpack_drfft_work_len(const fftpack_drfft_plan *plan) {
  return (plan != NULL) ? plan->work_floats : 0u;
}

FFTPACK_API fftpack_drfft_plan *fftpack_drffti(int n, void *mem) {
  return drffti_impl(n, mem, 1);
}

FFTPACK_API fftpack_drfft_plan *fftpack_drffti_no_work(int n, void *mem) {
  return drffti_impl(n, mem, 0);
}

fftpack_dcosq_plan *fftpack_dcosq_carve(int n, fftpack_arena_t *c,
                                        size_t *raw_work_out,
                                        size_t *init_work_out) {
  fftpack_dcosq_plan *plan = (fftpack_dcosq_plan *)fftpack_arena_alloc(
      c, 1u, sizeof(fftpack_dcosq_plan), FFTPACK_PLAN_ALIGN);
  if (n <= 2) {
    *raw_work_out  = 0u;
    *init_work_out = 0u;
    if (plan != NULL) {
      plan->n           = n;
      plan->has_work    = 0;
      plan->work_floats = 1u;
      plan->cos_tab     = NULL;
      plan->rfft        = NULL;
      plan->work        = NULL;
    }
    return plan;
  }

  size_t r_raw = 0u, r_init = 0u;
  fftpack_drfft_plan *rfft = fftpack_drfft_carve(n, c, &r_raw, &r_init);
  float *cos_tab =
      (float *)fftpack_arena_alloc(c, (size_t)n, sizeof(float), 32u);
  size_t rw = (r_raw > (size_t)n) ? r_raw : (size_t)n;
  *raw_work_out  = rw;
  *init_work_out = r_init;
  if (plan != NULL) {
    plan->n           = n;
    plan->has_work    = 0;
    plan->work_floats = rw + 8u;
    plan->cos_tab     = cos_tab;
    plan->rfft        = rfft;
    plan->work        = NULL;
  }
  return plan;
}

void fftpack_dcosq_populate(fftpack_dcosq_plan *plan, float *init_work) {
  if (plan == NULL || plan->n <= 2)
    return;
  static const double pih = 1.57079632679489661923132169163975144;
  double dt = pih / (double)plan->n;
  for (int k = 0; k < plan->n; k++) {
    plan->cos_tab[k] = (float)cos((double)(k + 1) * dt);
  }
  fftpack_drfft_populate(plan->rfft, init_work);
}

static size_t dcosq_plan_bytes_impl(int n, int with_work) {
  if (n <= 0 || n > FFTPACK_MAX_N)
    return 0u;
  fftpack_arena_t c;
  fftpack_arena_init(&c, NULL);
  size_t raw_work = 0u, init_work = 0u;
  (void)fftpack_dcosq_carve(n, &c, &raw_work, &init_work);
  (void)fftpack_arena_carve_work(&c, with_work, raw_work, init_work, NULL);
  return c.overflow ? 0u : c.offset;
}

static fftpack_dcosq_plan *dcosqi_impl(int n, void *mem, int with_work) {
  if (n <= 0 || n > FFTPACK_MAX_N || !fftpack_mem_is_aligned(mem))
    return NULL;
  fftpack_arena_t c;
  fftpack_arena_init(&c, mem);
  size_t raw_work = 0u, init_work = 0u;
  fftpack_dcosq_plan *plan = fftpack_dcosq_carve(n, &c, &raw_work, &init_work);
  float *arena_scratch = fftpack_arena_carve_work(
      &c, with_work, raw_work, init_work, &plan->work);
  if (c.overflow)
    return NULL;
  plan->has_work = with_work;

  float stack_buf[FFTPACK_INIT_STACK_FLOATS + 8];
  float *init_buf = (arena_scratch != NULL)
                        ? arena_scratch
                        : fftpack_align32(stack_buf);
  fftpack_dcosq_populate(plan, init_buf);
  return plan;
}

FFTPACK_API size_t fftpack_dcosq_plan_bytes(int n) {
  return dcosq_plan_bytes_impl(n, 1);
}

FFTPACK_API size_t fftpack_dcosq_plan_bytes_no_work(int n) {
  return dcosq_plan_bytes_impl(n, 0);
}

FFTPACK_API size_t fftpack_dcosq_work_len(const fftpack_dcosq_plan *plan) {
  return (plan != NULL) ? plan->work_floats : 0u;
}

FFTPACK_API fftpack_dcosq_plan *fftpack_dcosqi(int n, void *mem) {
  return dcosqi_impl(n, mem, 1);
}

FFTPACK_API fftpack_dcosq_plan *fftpack_dcosqi_no_work(int n, void *mem) {
  return dcosqi_impl(n, mem, 0);
}

/*
 * Forward real mixed-radix passes (dradf2..dradfg):
 *   - Map C row-major cc[ip][l1][ido] -> ch[l1][ip][ido].
 *   - Each length-ido sub-block stores folded half-complex bins
 *     [DC, Re_1, Im_1, ..., (Nyquist if even ido)]; odd-indexed output
 *     sub-columns store mirror bins in reversed order (ic = ido - i).
 */
/* dradf2: cc[2][l1][ido] -> ch[l1][2][ido] */
static void dradf2(int ido, int l1, const float * FFTPACK_RESTRICT cc,
                   float * FFTPACK_RESTRICT ch,
                   const float * FFTPACK_RESTRICT wa1) {
  int i, k, ic;
  int t0 = l1 * ido;
  int c_step = ido;
  int h_step = 2 * ido;

  if (ido == 1) {
    k = 0;
#ifdef FFTPACK_HAS_AVX
    for (; k <= l1 - 8; k += 8) {
      v8f a0 = v8f_loadu(cc + k);
      v8f a1 = v8f_loadu(cc + k + l1);
      v8f_interleave_store(ch + 2 * k, v8f_add(a0, a1), v8f_sub(a0, a1));
    }
#endif
#ifdef FFTPACK_HAS_SIMD
    for (; k <= l1 - 4; k += 4) {
      v4f a0 = v4f_loadu(cc + k);
      v4f a1 = v4f_loadu(cc + k + l1);
      v4f_interleave_store(ch + 2 * k, v4f_add(a0, a1), v4f_sub(a0, a1));
    }
#endif
    for (; k < l1; k++) {
      float a0 = cc[k];
      float a1 = cc[k + l1];
      ch[2 * k]     = a0 + a1;
      ch[2 * k + 1] = a0 - a1;
    }
    return;
  }

  int even_ido = (ido % 2 == 0);
  for (k = 0; k < l1; k++) {
    const float *c0 = cc + k * c_step;
    const float *c1 = c0 + t0;
    float *h0 = ch + k * h_step;
    float *h1 = h0 + ido;

    h0[0] = c0[0] + c1[0];
    h1[ido - 1] = c0[0] - c1[0];

    if (ido > 2) {
      i = 2;
#ifdef FFTPACK_HAS_AVX
      for (; i <= ido - 15; i += 16) {
        int ic_base = ido - (i + 14);
        v8f c0_r, c0_i, c1_r, c1_i, w_r, w_i;
        v8f_deinterleave_blk(c0 + i - 1, &c0_r, &c0_i);
        v8f_deinterleave_blk(c1 + i - 1, &c1_r, &c1_i);
        v8f_deinterleave_blk(wa1 + i - 2, &w_r, &w_i);

        v8f tr2 = v8f_fmadd(w_i, c1_i, v8f_mul(w_r, c1_r));
        v8f ti2 = v8f_fnmadd(w_i, c1_r, v8f_mul(w_r, c1_i));

        v8f_interleave_store_blk(h0 + i - 1,
            v8f_add(c0_r, tr2), v8f_add(c0_i, ti2));
        v8f_interleave_store_rev_blk(h1 + ic_base - 1,
            v8f_sub(c0_r, tr2), v8f_sub(ti2, c0_i));
      }
#endif
#ifdef FFTPACK_HAS_SIMD
      for (; i <= ido - 7; i += 8) {
        int ic_base = ido - (i + 6);
        v4f c0_r, c0_i, c1_r, c1_i, w_r, w_i;
        v4f_deinterleave(c0 + i - 1, &c0_r, &c0_i);
        v4f_deinterleave(c1 + i - 1, &c1_r, &c1_i);
        v4f_deinterleave(wa1 + i - 2, &w_r, &w_i);

        v4f tr2 = v4f_fmadd(w_i, c1_i, v4f_mul(w_r, c1_r));
        v4f ti2 = v4f_fnmadd(w_i, c1_r, v4f_mul(w_r, c1_i));

        v4f_interleave_store(h0 + i - 1,
            v4f_add(c0_r, tr2), v4f_add(c0_i, ti2));
        v4f_interleave_store_rev(h1 + ic_base - 1,
            v4f_sub(c0_r, tr2), v4f_sub(ti2, c0_i));
      }
      if (i <= ido - 3) {
        v4f c0v = v4f_loadu(c0 + i - 1);
        v4f t2  = v4f_cmul_conj(v4f_loadu(c1 + i - 1), v4f_loadu(wa1 + i - 2));
        v4f_storeu(h0 + i - 1, v4f_add(c0v, t2));
        v4f_storeu(h1 + ido - i - 3,
            v4f_swap_pairs(v4f_conj(v4f_sub(c0v, t2))));
        i += 4;
      }
#endif
      for (; i < ido; i += 2) {
        ic = ido - i;
        float tr2 = wa1[i - 2] * c1[i - 1] + wa1[i - 1] * c1[i];
        float ti2 = wa1[i - 2] * c1[i] - wa1[i - 1] * c1[i - 1];
        h0[i]      = c0[i] + ti2;
        h1[ic]     = ti2 - c0[i];
        h0[i - 1]  = c0[i - 1] + tr2;
        h1[ic - 1] = c0[i - 1] - tr2;
      }
    }

    if (even_ido) {
      h1[0] = -c1[ido - 1];
      h0[ido - 1] = c0[ido - 1];
    }
  }
}

/* dradf3: cc[3][l1][ido] -> ch[l1][3][ido] */
static void dradf3(int ido, int l1, const float * FFTPACK_RESTRICT cc,
                   float * FFTPACK_RESTRICT ch,
                   const float * FFTPACK_RESTRICT wa1,
                   const float * FFTPACK_RESTRICT wa2) {
  static const float taur = -0.5f;
  static const float taui = 0.86602540378443864676372317075293618f;
  int i, k, ic;
  int idp2 = ido + 2;
  int t0 = l1 * ido;

  if (ido == 1) {
    k = 0;
#ifdef FFTPACK_HAS_SIMD
    {
      v4f vtaur = v4f_set1(taur);
      v4f vtaui = v4f_set1(taui);
      for (; k <= l1 - 4; k += 4) {
        v4f a0  = v4f_loadu(cc + k);
        v4f a1  = v4f_loadu(cc + k + t0);
        v4f a2  = v4f_loadu(cc + k + 2 * t0);
        v4f cr2 = v4f_add(a1, a2);
        v4f h0v = v4f_add(a0, cr2);
        v4f h1v = v4f_fmadd(vtaur, cr2, a0);
        v4f h2v = v4f_mul(vtaui, v4f_sub(a2, a1));
        v4f_interleave3_store(ch + 3 * k, h0v, h1v, h2v);
      }
    }
#endif
    for (; k < l1; k++) {
      int t2 = k + t0;
      int t3 = t2 + t0;
      int t4 = 3 * k;
      float cr2 = cc[t2] + cc[t3];
      ch[t4]     = cc[k] + cr2;
      ch[t4 + 1] = cc[k] + taur * cr2;
      ch[t4 + 2] = taui * (cc[t3] - cc[t2]);
    }
    return;
  }

  {
#ifdef FFTPACK_HAS_AVX
    v8f vtaur8 = v8f_set1(taur);
    v8f vtaui8 = v8f_set1(taui);
#endif
#ifdef FFTPACK_HAS_SIMD
    v4f vtaur = v4f_set1(taur);
    v4f vtaui = v4f_set1(taui);
#endif
    for (k = 0; k < l1; k++) {
      int t1 = k * ido;
      int t2 = t1 + t0;
      int t3 = t2 + t0;
      int t4 = 3 * t1;

      float cr2_0 = cc[t2] + cc[t3];
      ch[t4] = cc[t1] + cr2_0;
      ch[t4 + 2 * ido] = taui * (cc[t3] - cc[t2]);
      ch[t4 + 2 * ido - 1] = cc[t1] + taur * cr2_0;

      i = 2;
#ifdef FFTPACK_HAS_AVX
      for (; i <= ido - 15; i += 16) {
        int ic_base = ido - (i + 14);
        v8f c0_r, c0_i, c1_r, c1_i, c2_r, c2_i, w_r, w_i;

        v8f_deinterleave_blk(cc + t2 + i - 1, &c1_r, &c1_i);
        v8f_deinterleave_blk(wa1 + i - 2, &w_r, &w_i);
        v8f dr2 = v8f_fmadd(w_i, c1_i, v8f_mul(w_r, c1_r));
        v8f di2 = v8f_fnmadd(w_i, c1_r, v8f_mul(w_r, c1_i));

        v8f_deinterleave_blk(cc + t3 + i - 1, &c2_r, &c2_i);
        v8f_deinterleave_blk(wa2 + i - 2, &w_r, &w_i);
        v8f dr3 = v8f_fmadd(w_i, c2_i, v8f_mul(w_r, c2_r));
        v8f di3 = v8f_fnmadd(w_i, c2_r, v8f_mul(w_r, c2_i));

        v8f cr2 = v8f_add(dr2, dr3);
        v8f ci2 = v8f_add(di2, di3);

        v8f_deinterleave_blk(cc + t1 + i - 1, &c0_r, &c0_i);
        v8f_interleave_store_blk(ch + t4 + i - 1,
            v8f_add(c0_r, cr2), v8f_add(c0_i, ci2));

        v8f tr2 = v8f_fmadd(vtaur8, cr2, c0_r);
        v8f ti2 = v8f_fmadd(vtaur8, ci2, c0_i);
        v8f tr3 = v8f_mul(vtaui8, v8f_sub(dr2, dr3));
        v8f ti3 = v8f_mul(vtaui8, v8f_sub(di2, di3));

        v8f_interleave_store_blk(ch + t4 + 2 * ido + i - 1,
            v8f_add(tr2, ti3), v8f_sub(ti2, tr3));
        v8f_interleave_store_rev_blk(ch + t4 + ido + ic_base - 1,
            v8f_sub(tr2, ti3), v8f_neg(v8f_add(ti2, tr3)));
      }
#endif
#ifdef FFTPACK_HAS_SIMD
      for (; i <= ido - 7; i += 8) {
        int ic_base = ido - (i + 6);
        v4f c0_r, c0_i, c1_r, c1_i, c2_r, c2_i, w_r, w_i;

        v4f_deinterleave(cc + t2 + i - 1, &c1_r, &c1_i);
        v4f_deinterleave(wa1 + i - 2, &w_r, &w_i);
        v4f dr2 = v4f_fmadd(w_i, c1_i, v4f_mul(w_r, c1_r));
        v4f di2 = v4f_fnmadd(w_i, c1_r, v4f_mul(w_r, c1_i));

        v4f_deinterleave(cc + t3 + i - 1, &c2_r, &c2_i);
        v4f_deinterleave(wa2 + i - 2, &w_r, &w_i);
        v4f dr3 = v4f_fmadd(w_i, c2_i, v4f_mul(w_r, c2_r));
        v4f di3 = v4f_fnmadd(w_i, c2_r, v4f_mul(w_r, c2_i));

        v4f cr2 = v4f_add(dr2, dr3);
        v4f ci2 = v4f_add(di2, di3);

        v4f_deinterleave(cc + t1 + i - 1, &c0_r, &c0_i);
        v4f_interleave_store(ch + t4 + i - 1,
            v4f_add(c0_r, cr2), v4f_add(c0_i, ci2));

        v4f tr2 = v4f_fmadd(vtaur, cr2, c0_r);
        v4f ti2 = v4f_fmadd(vtaur, ci2, c0_i);
        v4f tr3 = v4f_mul(vtaui, v4f_sub(dr2, dr3));
        v4f ti3 = v4f_mul(vtaui, v4f_sub(di2, di3));

        v4f_interleave_store(ch + t4 + 2 * ido + i - 1,
            v4f_add(tr2, ti3), v4f_sub(ti2, tr3));
        v4f_interleave_store_rev(ch + t4 + ido + ic_base - 1,
            v4f_sub(tr2, ti3), v4f_neg(v4f_add(ti2, tr3)));
      }
#endif
      for (; i < ido; i += 2) {
        ic = idp2 - i;
        float dr2 = wa1[i - 2] * cc[t2 + i - 1] + wa1[i - 1] * cc[t2 + i];
        float di2 = wa1[i - 2] * cc[t2 + i] - wa1[i - 1] * cc[t2 + i - 1];
        float dr3 = wa2[i - 2] * cc[t3 + i - 1] + wa2[i - 1] * cc[t3 + i];
        float di3 = wa2[i - 2] * cc[t3 + i] - wa2[i - 1] * cc[t3 + i - 1];
        float cr2 = dr2 + dr3;
        float ci2 = di2 + di3;
        ch[t4 + i - 1] = cc[t1 + i - 1] + cr2;
        ch[t4 + i]     = cc[t1 + i] + ci2;
        float tr2 = cc[t1 + i - 1] + taur * cr2;
        float ti2 = cc[t1 + i] + taur * ci2;
        float tr3 = taui * (dr2 - dr3);
        float ti3 = taui * (di2 - di3);
        ch[t4 + 2 * ido + i - 1] = tr2 + ti3;
        ch[t4 + ido + ic - 3]    = tr2 - ti3;
        ch[t4 + 2 * ido + i]     = ti2 - tr3;
        ch[t4 + ido + ic - 2]    = -(ti2 + tr3);
      }
    }
  }
}

/* dradf4: cc[4][l1][ido] -> ch[l1][4][ido] */
static void dradf4(int ido, int l1, const float * FFTPACK_RESTRICT cc,
                   float * FFTPACK_RESTRICT ch,
                   const float * FFTPACK_RESTRICT wa1,
                   const float * FFTPACK_RESTRICT wa2,
                   const float * FFTPACK_RESTRICT wa3) {
  static const float hsqt2 = 0.70710678118654752440084436210484904f;
  int i, k, ic;
  int t0 = l1 * ido;
  int c_step = ido;
  int h_step = 4 * ido;

  if (ido == 1) {
    k = 0;
#ifdef FFTPACK_HAS_AVX
    for (; k <= l1 - 8; k += 8) {
      v8f a0  = v8f_loadu(cc + k);
      v8f a1  = v8f_loadu(cc + k + t0);
      v8f a2  = v8f_loadu(cc + k + 2 * t0);
      v8f a3  = v8f_loadu(cc + k + 3 * t0);
      v8f tr1 = v8f_add(a1, a3);
      v8f tr2 = v8f_add(a0, a2);
      v8f_interleave4_store(ch + 4 * k,
          v8f_add(tr1, tr2), v8f_sub(a0, a2),
          v8f_sub(a3, a1),   v8f_sub(tr2, tr1));
    }
#endif
#ifdef FFTPACK_HAS_SIMD
    for (; k <= l1 - 4; k += 4) {
      v4f a0  = v4f_loadu(cc + k);
      v4f a1  = v4f_loadu(cc + k + t0);
      v4f a2  = v4f_loadu(cc + k + 2 * t0);
      v4f a3  = v4f_loadu(cc + k + 3 * t0);
      v4f tr1 = v4f_add(a1, a3);
      v4f tr2 = v4f_add(a0, a2);
      v4f_interleave4_store(ch + 4 * k,
          v4f_add(tr1, tr2), v4f_sub(a0, a2),
          v4f_sub(a3, a1),   v4f_sub(tr2, tr1));
    }
#endif
    for (; k < l1; k++) {
      float a0 = cc[k], a1 = cc[k + t0];
      float a2 = cc[k + 2 * t0], a3 = cc[k + 3 * t0];
      float tr1 = a1 + a3;
      float tr2 = a0 + a2;
      float *h = ch + 4 * k;
      h[0] = tr1 + tr2;
      h[1] = a0 - a2;
      h[2] = a3 - a1;
      h[3] = tr2 - tr1;
    }
    return;
  }

#ifdef FFTPACK_HAS_SIMD
  if (ido == 4 && l1 >= 4) {
    v4f w1r = v4f_set1(wa1[0]), w1i = v4f_set1(wa1[1]);
    v4f w2r = v4f_set1(wa2[0]), w2i = v4f_set1(wa2[1]);
    v4f w3r = v4f_set1(wa3[0]), w3i = v4f_set1(wa3[1]);
    v4f vhsqt2 = v4f_set1(hsqt2);
    k = 0;
    for (; k <= l1 - 4; k += 4) {
      const float *p0 = cc + 4 * k;
      const float *p1 = p0 + t0;
      const float *p2 = p1 + t0;
      const float *p3 = p2 + t0;

      v4f c0_0 = v4f_loadu(p0),     c0_1 = v4f_loadu(p0 + 4);
      v4f c0_2 = v4f_loadu(p0 + 8), c0_3 = v4f_loadu(p0 + 12);
      v4f_transpose4(&c0_0, &c0_1, &c0_2, &c0_3);

      v4f c1_0 = v4f_loadu(p1),     c1_1 = v4f_loadu(p1 + 4);
      v4f c1_2 = v4f_loadu(p1 + 8), c1_3 = v4f_loadu(p1 + 12);
      v4f_transpose4(&c1_0, &c1_1, &c1_2, &c1_3);

      v4f c2_0 = v4f_loadu(p2),     c2_1 = v4f_loadu(p2 + 4);
      v4f c2_2 = v4f_loadu(p2 + 8), c2_3 = v4f_loadu(p2 + 12);
      v4f_transpose4(&c2_0, &c2_1, &c2_2, &c2_3);

      v4f c3_0 = v4f_loadu(p3),     c3_1 = v4f_loadu(p3 + 4);
      v4f c3_2 = v4f_loadu(p3 + 8), c3_3 = v4f_loadu(p3 + 12);
      v4f_transpose4(&c3_0, &c3_1, &c3_2, &c3_3);

      /* DC term (offset 0) */
      v4f d_tr1 = v4f_add(c1_0, c3_0);
      v4f d_tr2 = v4f_add(c0_0, c2_0);
      v4f h0_0  = v4f_add(d_tr1, d_tr2);
      v4f h3_3  = v4f_sub(d_tr2, d_tr1);
      v4f h1_3  = v4f_sub(c0_0, c2_0);
      v4f h2_0  = v4f_sub(c3_0, c1_0);

      /* Interior complex pair (offsets 1, 2) */
      v4f cr2 = v4f_fmadd(w1i, c1_2, v4f_mul(w1r, c1_1));
      v4f ci2 = v4f_fnmadd(w1i, c1_1, v4f_mul(w1r, c1_2));
      v4f cr3 = v4f_fmadd(w2i, c2_2, v4f_mul(w2r, c2_1));
      v4f ci3 = v4f_fnmadd(w2i, c2_1, v4f_mul(w2r, c2_2));
      v4f cr4 = v4f_fmadd(w3i, c3_2, v4f_mul(w3r, c3_1));
      v4f ci4 = v4f_fnmadd(w3i, c3_1, v4f_mul(w3r, c3_2));

      v4f tr1 = v4f_add(cr2, cr4), tr4 = v4f_sub(cr4, cr2);
      v4f ti1 = v4f_add(ci2, ci4), ti4 = v4f_sub(ci2, ci4);
      v4f tr2 = v4f_add(c0_1, cr3), tr3 = v4f_sub(c0_1, cr3);
      v4f ti2 = v4f_add(c0_2, ci3), ti3 = v4f_sub(c0_2, ci3);

      v4f h0_1 = v4f_add(tr1, tr2), h0_2 = v4f_add(ti1, ti2);
      v4f h3_1 = v4f_sub(tr2, tr1), h3_2 = v4f_sub(ti1, ti2);
      v4f h2_1 = v4f_add(ti4, tr3), h2_2 = v4f_add(tr4, ti3);
      v4f h1_1 = v4f_sub(tr3, ti4), h1_2 = v4f_sub(tr4, ti3);

      /* Nyquist term (offset 3) */
      v4f n_ti1 = v4f_neg(v4f_mul(vhsqt2, v4f_add(c1_3, c3_3)));
      v4f n_tr1 = v4f_mul(vhsqt2, v4f_sub(c1_3, c3_3));
      v4f h0_3  = v4f_add(n_tr1, c0_3);
      v4f h2_3  = v4f_sub(c0_3, n_tr1);
      v4f h1_0  = v4f_sub(n_ti1, c2_3);
      v4f h3_0  = v4f_add(n_ti1, c2_3);

      float *hp = ch + 16 * k;
      v4f_transpose4(&h0_0, &h0_1, &h0_2, &h0_3);
      v4f_storeu(hp,      h0_0);
      v4f_storeu(hp + 16, h0_1);
      v4f_storeu(hp + 32, h0_2);
      v4f_storeu(hp + 48, h0_3);

      v4f_transpose4(&h1_0, &h1_1, &h1_2, &h1_3);
      v4f_storeu(hp + 4,  h1_0);
      v4f_storeu(hp + 20, h1_1);
      v4f_storeu(hp + 36, h1_2);
      v4f_storeu(hp + 52, h1_3);

      v4f_transpose4(&h2_0, &h2_1, &h2_2, &h2_3);
      v4f_storeu(hp + 8,  h2_0);
      v4f_storeu(hp + 24, h2_1);
      v4f_storeu(hp + 40, h2_2);
      v4f_storeu(hp + 56, h2_3);

      v4f_transpose4(&h3_0, &h3_1, &h3_2, &h3_3);
      v4f_storeu(hp + 12, h3_0);
      v4f_storeu(hp + 28, h3_1);
      v4f_storeu(hp + 44, h3_2);
      v4f_storeu(hp + 60, h3_3);
    }
    for (; k < l1; k++) {
      const float *c0 = cc + k * 4, *c1 = c0 + t0, *c2 = c1 + t0, *c3 = c2 + t0;
      float *h0 = ch + k * 16, *h1 = h0 + 4, *h2 = h1 + 4, *h3 = h2 + 4;
      float d_tr1 = c1[0] + c3[0], d_tr2 = c0[0] + c2[0];
      h0[0] = d_tr1 + d_tr2; h3[3] = d_tr2 - d_tr1;
      h1[3] = c0[0] - c2[0]; h2[0] = c3[0] - c1[0];
      float cr2 = wa1[0] * c1[1] + wa1[1] * c1[2];
      float ci2 = wa1[0] * c1[2] - wa1[1] * c1[1];
      float cr3 = wa2[0] * c2[1] + wa2[1] * c2[2];
      float ci3 = wa2[0] * c2[2] - wa2[1] * c2[1];
      float cr4 = wa3[0] * c3[1] + wa3[1] * c3[2];
      float ci4 = wa3[0] * c3[2] - wa3[1] * c3[1];
      float tr1 = cr2 + cr4, tr4 = cr4 - cr2, ti1 = ci2 + ci4, ti4 = ci2 - ci4;
      float ti2 = c0[2] + ci3, ti3 = c0[2] - ci3;
      float tr2 = c0[1] + cr3, tr3 = c0[1] - cr3;
      h0[1] = tr1 + tr2; h3[1] = tr2 - tr1;
      h0[2] = ti1 + ti2; h3[2] = ti1 - ti2;
      h2[1] = ti4 + tr3; h1[1] = tr3 - ti4;
      h2[2] = tr4 + ti3; h1[2] = tr4 - ti3;
      float n_ti1 = -hsqt2 * (c1[3] + c3[3]);
      float n_tr1 = hsqt2 * (c1[3] - c3[3]);
      h0[3] = n_tr1 + c0[3]; h2[3] = c0[3] - n_tr1;
      h1[0] = n_ti1 - c2[3]; h3[0] = n_ti1 + c2[3];
    }
    return;
  }
#endif

  int even_ido = (ido % 2 == 0);
  for (k = 0; k < l1; k++) {
    const float *c0 = cc + k * c_step;
    const float *c1 = c0 + t0;
    const float *c2 = c1 + t0;
    const float *c3 = c2 + t0;
    float *h0 = ch + k * h_step;
    float *h1 = h0 + ido;
    float *h2 = h1 + ido;
    float *h3 = h2 + ido;

    float d_tr1 = c1[0] + c3[0];
    float d_tr2 = c0[0] + c2[0];
    h0[0]       = d_tr1 + d_tr2;
    h3[ido - 1] = d_tr2 - d_tr1;
    h1[ido - 1] = c0[0] - c2[0];
    h2[0]       = c3[0] - c1[0];

    if (ido > 2) {
      i = 2;
#ifdef FFTPACK_HAS_AVX
      for (; i <= ido - 15; i += 16) {
        int ic_base = ido - (i + 14);
        v8f c0_r, c0_i, c1_r, c1_i, c2_r, c2_i, c3_r, c3_i, w_r, w_i;

        v8f_deinterleave_blk(c1 + i - 1, &c1_r, &c1_i);
        v8f_deinterleave_blk(wa1 + i - 2, &w_r, &w_i);
        v8f cr2 = v8f_fmadd(w_i, c1_i, v8f_mul(w_r, c1_r));
        v8f ci2 = v8f_fnmadd(w_i, c1_r, v8f_mul(w_r, c1_i));

        v8f_deinterleave_blk(c2 + i - 1, &c2_r, &c2_i);
        v8f_deinterleave_blk(wa2 + i - 2, &w_r, &w_i);
        v8f cr3 = v8f_fmadd(w_i, c2_i, v8f_mul(w_r, c2_r));
        v8f ci3 = v8f_fnmadd(w_i, c2_r, v8f_mul(w_r, c2_i));

        v8f_deinterleave_blk(c3 + i - 1, &c3_r, &c3_i);
        v8f_deinterleave_blk(wa3 + i - 2, &w_r, &w_i);
        v8f cr4 = v8f_fmadd(w_i, c3_i, v8f_mul(w_r, c3_r));
        v8f ci4 = v8f_fnmadd(w_i, c3_r, v8f_mul(w_r, c3_i));

        v8f tr1 = v8f_add(cr2, cr4);
        v8f tr4 = v8f_sub(cr4, cr2);
        v8f ti1 = v8f_add(ci2, ci4);
        v8f ti4 = v8f_sub(ci2, ci4);

        v8f_deinterleave_blk(c0 + i - 1, &c0_r, &c0_i);
        v8f ti2 = v8f_add(c0_i, ci3);
        v8f ti3 = v8f_sub(c0_i, ci3);
        v8f tr2 = v8f_add(c0_r, cr3);
        v8f tr3 = v8f_sub(c0_r, cr3);

        v8f_interleave_store_blk(h0 + i - 1,
            v8f_add(tr1, tr2), v8f_add(ti1, ti2));
        v8f_interleave_store_rev_blk(h3 + ic_base - 1,
            v8f_sub(tr2, tr1), v8f_sub(ti1, ti2));
        v8f_interleave_store_blk(h2 + i - 1,
            v8f_add(ti4, tr3), v8f_add(tr4, ti3));
        v8f_interleave_store_rev_blk(h1 + ic_base - 1,
            v8f_sub(tr3, ti4), v8f_sub(tr4, ti3));
      }
#endif
#ifdef FFTPACK_HAS_SIMD
      for (; i <= ido - 7; i += 8) {
        int ic_base = ido - (i + 6);
        v4f c0_r, c0_i, c1_r, c1_i, c2_r, c2_i, c3_r, c3_i, w_r, w_i;

        v4f_deinterleave(c1 + i - 1, &c1_r, &c1_i);
        v4f_deinterleave(wa1 + i - 2, &w_r, &w_i);
        v4f cr2 = v4f_fmadd(w_i, c1_i, v4f_mul(w_r, c1_r));
        v4f ci2 = v4f_fnmadd(w_i, c1_r, v4f_mul(w_r, c1_i));

        v4f_deinterleave(c2 + i - 1, &c2_r, &c2_i);
        v4f_deinterleave(wa2 + i - 2, &w_r, &w_i);
        v4f cr3 = v4f_fmadd(w_i, c2_i, v4f_mul(w_r, c2_r));
        v4f ci3 = v4f_fnmadd(w_i, c2_r, v4f_mul(w_r, c2_i));

        v4f_deinterleave(c3 + i - 1, &c3_r, &c3_i);
        v4f_deinterleave(wa3 + i - 2, &w_r, &w_i);
        v4f cr4 = v4f_fmadd(w_i, c3_i, v4f_mul(w_r, c3_r));
        v4f ci4 = v4f_fnmadd(w_i, c3_r, v4f_mul(w_r, c3_i));

        v4f tr1 = v4f_add(cr2, cr4);
        v4f tr4 = v4f_sub(cr4, cr2);
        v4f ti1 = v4f_add(ci2, ci4);
        v4f ti4 = v4f_sub(ci2, ci4);

        v4f_deinterleave(c0 + i - 1, &c0_r, &c0_i);
        v4f ti2 = v4f_add(c0_i, ci3);
        v4f ti3 = v4f_sub(c0_i, ci3);
        v4f tr2 = v4f_add(c0_r, cr3);
        v4f tr3 = v4f_sub(c0_r, cr3);

        v4f_interleave_store(h0 + i - 1, v4f_add(tr1, tr2), v4f_add(ti1, ti2));
        v4f_interleave_store_rev(h3 + ic_base - 1,
            v4f_sub(tr2, tr1), v4f_sub(ti1, ti2));
        v4f_interleave_store(h2 + i - 1, v4f_add(ti4, tr3), v4f_add(tr4, ti3));
        v4f_interleave_store_rev(h1 + ic_base - 1,
            v4f_sub(tr3, ti4), v4f_sub(tr4, ti3));
      }
      if (i <= ido - 3) {
        v4f c0v = v4f_loadu(c0 + i - 1);
        v4f c2t = v4f_cmul_conj(v4f_loadu(c1 + i - 1), v4f_loadu(wa1 + i - 2));
        v4f c3t = v4f_cmul_conj(v4f_loadu(c2 + i - 1), v4f_loadu(wa2 + i - 2));
        v4f c4t = v4f_cmul_conj(v4f_loadu(c3 + i - 1), v4f_loadu(wa3 + i - 2));
        v4f t1  = v4f_add(c2t, c4t);
        v4f t4  = v4f_mul_neg_i_neg(v4f_sub(c2t, c4t));
        v4f t2  = v4f_add(c0v, c3t);
        v4f t3  = v4f_sub(c0v, c3t);
        int ic2 = ido - i - 3;
        v4f_storeu(h0 + i - 1, v4f_add(t2, t1));
        v4f_storeu(h3 + ic2,   v4f_swap_pairs(v4f_conj(v4f_sub(t2, t1))));
        v4f_storeu(h2 + i - 1, v4f_add(t3, t4));
        v4f_storeu(h1 + ic2,   v4f_swap_pairs(v4f_conj(v4f_sub(t3, t4))));
        i += 4;
      }
#endif
      for (; i < ido; i += 2) {
        ic = ido - i;
        float cr2 = wa1[i - 2] * c1[i - 1] + wa1[i - 1] * c1[i];
        float ci2 = wa1[i - 2] * c1[i] - wa1[i - 1] * c1[i - 1];
        float cr3 = wa2[i - 2] * c2[i - 1] + wa2[i - 1] * c2[i];
        float ci3 = wa2[i - 2] * c2[i] - wa2[i - 1] * c2[i - 1];
        float cr4 = wa3[i - 2] * c3[i - 1] + wa3[i - 1] * c3[i];
        float ci4 = wa3[i - 2] * c3[i] - wa3[i - 1] * c3[i - 1];
        float tr1 = cr2 + cr4;
        float tr4 = cr4 - cr2;
        float ti1 = ci2 + ci4;
        float ti4 = ci2 - ci4;
        float ti2 = c0[i] + ci3;
        float ti3 = c0[i] - ci3;
        float tr2 = c0[i - 1] + cr3;
        float tr3 = c0[i - 1] - cr3;
        h0[i - 1]  = tr1 + tr2;
        h3[ic - 1] = tr2 - tr1;
        h0[i]      = ti1 + ti2;
        h3[ic]     = ti1 - ti2;
        h2[i - 1]  = ti4 + tr3;
        h1[ic - 1] = tr3 - ti4;
        h2[i]      = tr4 + ti3;
        h1[ic]     = tr4 - ti3;
      }
    }

    if (even_ido) {
      float ti1 = -hsqt2 * (c1[ido - 1] + c3[ido - 1]);
      float tr1 = hsqt2 * (c1[ido - 1] - c3[ido - 1]);
      h0[ido - 1] = tr1 + c0[ido - 1];
      h2[ido - 1] = c0[ido - 1] - tr1;
      h1[0]       = ti1 - c2[ido - 1];
      h3[0]       = ti1 + c2[ido - 1];
    }
  }
}

/* dradf5: cc[5][l1][ido] -> ch[l1][5][ido] */
static void dradf5(int ido, int l1, const float * FFTPACK_RESTRICT cc,
                   float * FFTPACK_RESTRICT ch,
                   const float * FFTPACK_RESTRICT wa1,
                   const float * FFTPACK_RESTRICT wa2,
                   const float * FFTPACK_RESTRICT wa3,
                   const float * FFTPACK_RESTRICT wa4) {
  static const float tr11 = 0.30901699437494742410229341718281906f;
  static const float ti11 = 0.95105651629515357211643933337938214f;
  static const float tr12 = -0.80901699437494742410229341718281906f;
  static const float ti12 = 0.58778525229247312916870595463907277f;
  int i, k, ic;
  float ci2, di2, ci4, ci5, di3, di4, di5, ci3, cr2, cr3, dr2, dr3, dr4, dr5;
  float cr5, cr4, ti2, ti3, ti5, ti4, tr2, tr3, tr4, tr5;
  int t0 = l1 * ido;
  int t1, t2, t3, t4, t5, c0, step = ido * 5;

  if (ido == 1) {
    k = 0;
#ifdef FFTPACK_HAS_SIMD
    {
      v4f vtr11 = v4f_set1(tr11), vti11 = v4f_set1(ti11);
      v4f vtr12 = v4f_set1(tr12), vti12 = v4f_set1(ti12);
      for (; k <= l1 - 4; k += 4) {
        v4f a0  = v4f_loadu(cc + k);
        v4f a1  = v4f_loadu(cc + k + t0);
        v4f a2  = v4f_loadu(cc + k + 2 * t0);
        v4f a3  = v4f_loadu(cc + k + 3 * t0);
        v4f a4  = v4f_loadu(cc + k + 4 * t0);
        v4f cr2v = v4f_add(a4, a1), ci5v = v4f_sub(a4, a1);
        v4f cr3v = v4f_add(a3, a2), ci4v = v4f_sub(a3, a2);
        v4f h0v  = v4f_add(a0, v4f_add(cr2v, cr3v));
        v4f h1v  = v4f_fmadd(vtr12, cr3v, v4f_fmadd(vtr11, cr2v, a0));
        v4f h2v  = v4f_fmadd(vti12, ci4v, v4f_mul(vti11, ci5v));
        v4f h3v  = v4f_fmadd(vtr11, cr3v, v4f_fmadd(vtr12, cr2v, a0));
        v4f h4v  = v4f_fnmadd(vti11, ci4v, v4f_mul(vti12, ci5v));
        float s4[4];
        v4f_storeu(s4, h4v);
        v4f_transpose4(&h0v, &h1v, &h2v, &h3v);
        float *hp = ch + 5 * k;
        v4f_storeu(hp,      h0v); hp[4]  = s4[0];
        v4f_storeu(hp + 5,  h1v); hp[9]  = s4[1];
        v4f_storeu(hp + 10, h2v); hp[14] = s4[2];
        v4f_storeu(hp + 15, h3v); hp[19] = s4[3];
      }
    }
#endif
    for (; k < l1; k++) {
      float a0 = cc[k], a1 = cc[k + t0], a2 = cc[k + 2 * t0];
      float a3 = cc[k + 3 * t0], a4 = cc[k + 4 * t0];
      cr2 = a4 + a1; ci5 = a4 - a1;
      cr3 = a3 + a2; ci4 = a3 - a2;
      float *hp = ch + 5 * k;
      hp[0] = a0 + cr2 + cr3;
      hp[1] = a0 + tr11 * cr2 + tr12 * cr3;
      hp[2] = ti11 * ci5 + ti12 * ci4;
      hp[3] = a0 + tr12 * cr2 + tr11 * cr3;
      hp[4] = ti12 * ci5 - ti11 * ci4;
    }
    return;
  }

  t1 = 0;
  t2 = t0;
  t3 = t0 * 2;
  t4 = t0 * 3;
  t5 = t0 * 4;
  c0 = 0;
  {
#ifdef FFTPACK_HAS_AVX
    v8f vtr11_8 = v8f_set1(tr11), vti11_8 = v8f_set1(ti11);
    v8f vtr12_8 = v8f_set1(tr12), vti12_8 = v8f_set1(ti12);
#endif
#ifdef FFTPACK_HAS_SIMD
    v4f vtr11 = v4f_set1(tr11);
    v4f vti11 = v4f_set1(ti11);
    v4f vtr12 = v4f_set1(tr12);
    v4f vti12 = v4f_set1(ti12);
#endif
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

      i = 2;
#ifdef FFTPACK_HAS_AVX
      for (; i <= ido - 15; i += 16) {
        int ic_base = ido - (i + 14);
        v8f c0_r, c0_i, c1_r, c1_i, c2_r, c2_i;
        v8f c3_r, c3_i, c4_r, c4_i, w_r, w_i;

        v8f_deinterleave_blk(cc + t2 + i - 1, &c1_r, &c1_i);
        v8f_deinterleave_blk(wa1 + i - 2, &w_r, &w_i);
        v8f dr2v = v8f_fmadd(w_i, c1_i, v8f_mul(w_r, c1_r));
        v8f di2v = v8f_fnmadd(w_i, c1_r, v8f_mul(w_r, c1_i));

        v8f_deinterleave_blk(cc + t5 + i - 1, &c4_r, &c4_i);
        v8f_deinterleave_blk(wa4 + i - 2, &w_r, &w_i);
        v8f dr5v = v8f_fmadd(w_i, c4_i, v8f_mul(w_r, c4_r));
        v8f di5v = v8f_fnmadd(w_i, c4_r, v8f_mul(w_r, c4_i));

        v8f cr2v = v8f_add(dr2v, dr5v), ci5v = v8f_sub(dr5v, dr2v);
        v8f cr5v = v8f_sub(di2v, di5v), ci2v = v8f_add(di2v, di5v);

        v8f_deinterleave_blk(cc + t3 + i - 1, &c2_r, &c2_i);
        v8f_deinterleave_blk(wa2 + i - 2, &w_r, &w_i);
        v8f dr3v = v8f_fmadd(w_i, c2_i, v8f_mul(w_r, c2_r));
        v8f di3v = v8f_fnmadd(w_i, c2_r, v8f_mul(w_r, c2_i));

        v8f_deinterleave_blk(cc + t4 + i - 1, &c3_r, &c3_i);
        v8f_deinterleave_blk(wa3 + i - 2, &w_r, &w_i);
        v8f dr4v = v8f_fmadd(w_i, c3_i, v8f_mul(w_r, c3_r));
        v8f di4v = v8f_fnmadd(w_i, c3_r, v8f_mul(w_r, c3_i));

        v8f cr3v = v8f_add(dr3v, dr4v), ci4v = v8f_sub(dr4v, dr3v);
        v8f cr4v = v8f_sub(di3v, di4v), ci3v = v8f_add(di3v, di4v);

        v8f_deinterleave_blk(cc + t1 + i - 1, &c0_r, &c0_i);
        v8f_interleave_store_blk(ch + c0 + i - 1,
            v8f_add(c0_r, v8f_add(cr2v, cr3v)),
            v8f_add(c0_i, v8f_add(ci2v, ci3v)));

        v8f tr2v = v8f_fmadd(vtr12_8, cr3v, v8f_fmadd(vtr11_8, cr2v, c0_r));
        v8f ti2v = v8f_fmadd(vtr12_8, ci3v, v8f_fmadd(vtr11_8, ci2v, c0_i));
        v8f tr3v = v8f_fmadd(vtr11_8, cr3v, v8f_fmadd(vtr12_8, cr2v, c0_r));
        v8f ti3v = v8f_fmadd(vtr11_8, ci3v, v8f_fmadd(vtr12_8, ci2v, c0_i));

        v8f tr5v = v8f_fmadd(vti12_8, cr4v, v8f_mul(vti11_8, cr5v));
        v8f ti5v = v8f_fmadd(vti12_8, ci4v, v8f_mul(vti11_8, ci5v));
        v8f tr4v = v8f_fnmadd(vti11_8, cr4v, v8f_mul(vti12_8, cr5v));
        v8f ti4v = v8f_fnmadd(vti11_8, ci4v, v8f_mul(vti12_8, ci5v));

        v8f_interleave_store_blk(ch + c0 + (ido << 1) + i - 1,
            v8f_add(tr2v, tr5v), v8f_add(ti2v, ti5v));
        v8f_interleave_store_rev_blk(ch + c0 + ido + ic_base - 1,
            v8f_sub(tr2v, tr5v), v8f_sub(ti5v, ti2v));
        v8f_interleave_store_blk(ch + c0 + (ido << 2) + i - 1,
            v8f_add(tr3v, tr4v), v8f_add(ti3v, ti4v));
        v8f_interleave_store_rev_blk(ch + c0 + ido * 3 + ic_base - 1,
            v8f_sub(tr3v, tr4v), v8f_sub(ti4v, ti3v));
      }
#endif
#ifdef FFTPACK_HAS_SIMD
      for (; i <= ido - 7; i += 8) {
        int ic_base = ido - (i + 6);
        v4f c0_r, c0_i, c1_r, c1_i, c2_r, c2_i;
        v4f c3_r, c3_i, c4_r, c4_i, w_r, w_i;

        v4f_deinterleave(cc + t2 + i - 1, &c1_r, &c1_i);
        v4f_deinterleave(wa1 + i - 2, &w_r, &w_i);
        v4f dr2v = v4f_fmadd(w_i, c1_i, v4f_mul(w_r, c1_r));
        v4f di2v = v4f_fnmadd(w_i, c1_r, v4f_mul(w_r, c1_i));

        v4f_deinterleave(cc + t5 + i - 1, &c4_r, &c4_i);
        v4f_deinterleave(wa4 + i - 2, &w_r, &w_i);
        v4f dr5v = v4f_fmadd(w_i, c4_i, v4f_mul(w_r, c4_r));
        v4f di5v = v4f_fnmadd(w_i, c4_r, v4f_mul(w_r, c4_i));

        v4f cr2v = v4f_add(dr2v, dr5v);
        v4f ci5v = v4f_sub(dr5v, dr2v);
        v4f cr5v = v4f_sub(di2v, di5v);
        v4f ci2v = v4f_add(di2v, di5v);

        v4f_deinterleave(cc + t3 + i - 1, &c2_r, &c2_i);
        v4f_deinterleave(wa2 + i - 2, &w_r, &w_i);
        v4f dr3v = v4f_fmadd(w_i, c2_i, v4f_mul(w_r, c2_r));
        v4f di3v = v4f_fnmadd(w_i, c2_r, v4f_mul(w_r, c2_i));

        v4f_deinterleave(cc + t4 + i - 1, &c3_r, &c3_i);
        v4f_deinterleave(wa3 + i - 2, &w_r, &w_i);
        v4f dr4v = v4f_fmadd(w_i, c3_i, v4f_mul(w_r, c3_r));
        v4f di4v = v4f_fnmadd(w_i, c3_r, v4f_mul(w_r, c3_i));

        v4f cr3v = v4f_add(dr3v, dr4v);
        v4f ci4v = v4f_sub(dr4v, dr3v);
        v4f cr4v = v4f_sub(di3v, di4v);
        v4f ci3v = v4f_add(di3v, di4v);

        v4f_deinterleave(cc + t1 + i - 1, &c0_r, &c0_i);
        v4f_interleave_store(ch + c0 + i - 1,
            v4f_add(c0_r, v4f_add(cr2v, cr3v)),
            v4f_add(c0_i, v4f_add(ci2v, ci3v)));

        v4f tr2v = v4f_fmadd(vtr12, cr3v, v4f_fmadd(vtr11, cr2v, c0_r));
        v4f ti2v = v4f_fmadd(vtr12, ci3v, v4f_fmadd(vtr11, ci2v, c0_i));
        v4f tr3v = v4f_fmadd(vtr11, cr3v, v4f_fmadd(vtr12, cr2v, c0_r));
        v4f ti3v = v4f_fmadd(vtr11, ci3v, v4f_fmadd(vtr12, ci2v, c0_i));

        v4f tr5v = v4f_fmadd(vti12, cr4v, v4f_mul(vti11, cr5v));
        v4f ti5v = v4f_fmadd(vti12, ci4v, v4f_mul(vti11, ci5v));
        v4f tr4v = v4f_fnmadd(vti11, cr4v, v4f_mul(vti12, cr5v));
        v4f ti4v = v4f_fnmadd(vti11, ci4v, v4f_mul(vti12, ci5v));

        v4f_interleave_store(ch + c0 + (ido << 1) + i - 1,
            v4f_add(tr2v, tr5v), v4f_add(ti2v, ti5v));
        v4f_interleave_store_rev(ch + c0 + ido + ic_base - 1,
            v4f_sub(tr2v, tr5v), v4f_sub(ti5v, ti2v));
        v4f_interleave_store(ch + c0 + (ido << 2) + i - 1,
            v4f_add(tr3v, tr4v), v4f_add(ti3v, ti4v));
        v4f_interleave_store_rev(ch + c0 + ido * 3 + ic_base - 1,
            v4f_sub(tr3v, tr4v), v4f_sub(ti4v, ti3v));
      }
#endif
      for (; i < ido; i += 2) {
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
}

/* dradfg: ch[ip][l1][1] -> cc[l1][ip][1] (ido == 1), or
   cc[ip][l1][ido] -> cc[l1][ip][ido] using ch as scratch (ido > 1) */
static void dradfg(int ido, int ip, int l1, int idl1,
                   float * FFTPACK_RESTRICT cc, float * FFTPACK_RESTRICT ch,
                   const float * FFTPACK_RESTRICT wa) {
  static const double tpi = 6.28318530717958647692528676655900577;
  int idij, ipph, i, j, k, l, ic, ik, is;
  int t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10;
  double dc2, ai1, ai2, ar1, ar2, ds2, dcp, arg, dsp, ar1h, ar2h;
  int nbd;
  int idp2, ipp2;

  arg = tpi / (double)ip;
  dcp = cos(arg);
  dsp = sin(arg);
  ipph = (ip + 1) >> 1;
  ipp2 = ip;
  idp2 = ido;
  nbd = (ido - 1) >> 1;
  t0 = l1 * ido;
  t10 = ip * ido;

  if (ido != 1) {
    memcpy(ch, cc, (size_t)idl1 * sizeof(float));

    t1 = 0;
    for (j = 1; j < ip; j++) {
      t1 += t0;
      t2 = t1;
      for (k = 0; k < l1; k++) {
        ch[t2] = cc[t2];
        t2 += ido;
      }
    }

    is = -ido;
    t1 = 0;
    if (nbd > l1) {
      for (j = 1; j < ip; j++) {
        t1 += t0;
        is += ido;
        const float *waj = wa + is;
        t2 = t1;
        for (k = 0; k < l1; k++) {
          const float *cr = cc + t2;
          float *hr = ch + t2;
          i = 2;
#ifdef FFTPACK_HAS_AVX
          for (; i <= ido - 7; i += 8) {
            v8f_storeu(hr + i - 1,
                v8f_cmul_conj(v8f_loadu(cr + i - 1), v8f_loadu(waj + i - 2)));
          }
#endif
#ifdef FFTPACK_HAS_SIMD
          for (; i <= ido - 3; i += 4) {
            v4f_storeu(hr + i - 1,
                v4f_cmul_conj(v4f_loadu(cr + i - 1), v4f_loadu(waj + i - 2)));
          }
#endif
          for (; i < ido; i += 2) {
            hr[i - 1] = waj[i - 2] * cr[i - 1] + waj[i - 1] * cr[i];
            hr[i]     = waj[i - 2] * cr[i] - waj[i - 1] * cr[i - 1];
          }
          t2 += ido;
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
          float wr = wa[idij - 1], wi = wa[idij];
          for (k = 0; k < l1; k++) {
            ch[t3 - 1] = wr * cc[t3 - 1] + wi * cc[t3];
            ch[t3]     = wr * cc[t3] - wi * cc[t3 - 1];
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
            cc[t5 - 1] = ch[t5 - 1] + ch[t6 - 1];
            cc[t6 - 1] = ch[t5] - ch[t6];
            cc[t5]     = ch[t5] + ch[t6];
            cc[t6]     = ch[t6 - 1] - ch[t5 - 1];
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
            cc[t5 - 1] = ch[t5 - 1] + ch[t6 - 1];
            cc[t6 - 1] = ch[t5] - ch[t6];
            cc[t5]     = ch[t5] + ch[t6];
            cc[t6]     = ch[t6 - 1] - ch[t5 - 1];
          }
          t3 += ido;
          t4 += ido;
        }
      }
    }
  }

  memcpy(cc, ch, (size_t)idl1 * sizeof(float));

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
      cc[t3] = ch[t3] + ch[t4];
      cc[t4] = ch[t4] - ch[t3];
    }
  }

  ar1 = 1.0;
  ai1 = 0.0;
  t1 = 0;
  t2 = ipp2 * idl1;
  t3 = (ip - 1) * idl1;
  if (idl1 == 1) {
    float c0 = cc[0], c1 = cc[1], cl = cc[ip - 1];
    for (l = 1; l < ipph; l++) {
      t1++;
      t2--;
      ar1h = dcp * ar1 - dsp * ai1;
      ai1 = dcp * ai1 + dsp * ar1;
      ar1 = ar1h;
      float s = c0 + (float)ar1 * c1;
      float u = (float)ai1 * cl;
      dc2 = ar1; ds2 = ai1; ar2 = ar1; ai2 = ai1;
      t4 = 1; t5 = ipp2 - 1;
      for (j = 2; j < ipph; j++) {
        t4++; t5--;
        ar2h = dc2 * ar2 - ds2 * ai2;
        ai2 = dc2 * ai2 + ds2 * ar2;
        ar2 = ar2h;
        s += (float)ar2 * cc[t4];
        u += (float)ai2 * cc[t5];
      }
      ch[t1] = s;
      ch[t2] = u;
    }
  } else if (idl1 == 3) {
    float c00 = cc[0], c01 = cc[1], c02 = cc[2];
    float c10 = cc[3], c11 = cc[4], c12 = cc[5];
    float cl0 = cc[t3], cl1 = cc[t3 + 1], cl2 = cc[t3 + 2];
    for (l = 1; l < ipph; l++) {
      t1 += 3;
      t2 -= 3;
      ar1h = dcp * ar1 - dsp * ai1;
      ai1 = dcp * ai1 + dsp * ar1;
      ar1 = ar1h;
      float far1 = (float)ar1, fai1 = (float)ai1;
      float s0 = c00 + far1 * c10, s1 = c01 + far1 * c11, s2 = c02 + far1 * c12;
      float u0 = fai1 * cl0,       u1 = fai1 * cl1,       u2 = fai1 * cl2;
      dc2 = ar1; ds2 = ai1; ar2 = ar1; ai2 = ai1;
      t4 = 3; t5 = (ipp2 - 1) * 3;
      for (j = 2; j < ipph; j++) {
        t4 += 3; t5 -= 3;
        ar2h = dc2 * ar2 - ds2 * ai2;
        ai2 = dc2 * ai2 + ds2 * ar2;
        ar2 = ar2h;
        float far2 = (float)ar2, fai2 = (float)ai2;
        s0 += far2 * cc[t4];
        s1 += far2 * cc[t4 + 1];
        s2 += far2 * cc[t4 + 2];
        u0 += fai2 * cc[t5];
        u1 += fai2 * cc[t5 + 1];
        u2 += fai2 * cc[t5 + 2];
      }
      ch[t1] = s0; ch[t1 + 1] = s1; ch[t1 + 2] = s2;
      ch[t2] = u0; ch[t2 + 1] = u1; ch[t2 + 2] = u2;
    }
  } else {
    for (l = 1; l < ipph; l++) {
      t1 += idl1;
      t2 -= idl1;
      ar1h = dcp * ar1 - dsp * ai1;
      ai1 = dcp * ai1 + dsp * ar1;
      ar1 = ar1h;

      float *ch_l  = ch + t1;
      float *ch_lc = ch + t2;
      fftpack_vec_init_pair(ch_l, ch_lc, cc, cc + idl1, cc + t3,
                            (float)ar1, (float)ai1, idl1);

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

        fftpack_vec_fmadd_pair(ch_l, ch_lc, cc + t4, cc + t5,
                               (float)ar2, (float)ai2, idl1);
      }
    }
  }

  t1 = 0;
  for (j = 1; j < ipph; j++) {
    t1 += idl1;
    const float *c2_j = cc + t1;
    ik = 0;
#ifdef FFTPACK_HAS_AVX
    for (; ik <= idl1 - 8; ik += 8) {
      v8f_storeu(ch + ik, v8f_add(v8f_loadu(ch + ik), v8f_loadu(c2_j + ik)));
    }
#endif
#ifdef FFTPACK_HAS_SIMD
    for (; ik <= idl1 - 4; ik += 4) {
      v4f_storeu(ch + ik, v4f_add(v4f_loadu(ch + ik), v4f_loadu(c2_j + ik)));
    }
#endif
    for (; ik < idl1; ik++)
      ch[ik] += c2_j[ik];
  }

  if (ido >= l1) {
    t1 = 0;
    t2 = 0;
    for (k = 0; k < l1; k++) {
      memcpy(cc + t2, ch + t1, (size_t)ido * sizeof(float));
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

#ifndef FFTPACK_NO_BLUESTEIN
static inline const fftpack_prime_node_t *rfft_find_prime_node(
    const fftpack_prime_node_t *primes, int num_primes, int ip) {
  for (int i = 0; i < num_primes; i++) {
    if (primes[i].ip == ip)
      return &primes[i];
  }
  return &primes[0];
}

/* Native Hermitian-aware forward Rader/Bluestein stage for odd prime ip inside
   drftf1: pairs 2 real DC columns per complex FFT and transforms only the
   (ido - 1)/2 non-conjugate interior complex pairs. */
static void dradfg_bluestein(int ido, int l1,
                             const float * FFTPACK_RESTRICT in,
                             float * FFTPACK_RESTRICT out,
                             const float * FFTPACK_RESTRICT wa,
                             const fftpack_prime_node_t * FFTPACK_RESTRICT node,
                             float * FFTPACK_RESTRICT conv_work) {
  int ip   = node->ip;
  int m    = node->m;
  int idl1 = ido * l1;
  int t10  = ip * ido;
  int half = (ip - 1) / 2;
  float *a_buf    = conv_work;
  float *inner_ch = a_buf + 2 * m;

  if (node->is_rader) {
    const uint32_t * FFTPACK_RESTRICT perm = node->perm;
    int k = 0;
    for (; k <= l1 - 2; k += 2) {
      const float *in0 = in + k * ido;
      const float *in1 = in + (k + 1) * ido;
      float c0_r = in0[0], c0_i = in1[0];
      float sum_r = c0_r, sum_i = c0_i;
      for (int v = 0; v < half; v++) {
        int j  = (int)perm[v];
        int jc = ip - j;
        float r0 = in0[j * idl1],  i0 = in1[j * idl1];
        float r1 = in0[jc * idl1], i1 = in1[jc * idl1];
        sum_r += r0 + r1;
        sum_i += i0 + i1;
        a_buf[2 * v]              = r0;
        a_buf[2 * v + 1]          = i0;
        a_buf[2 * (v + half)]     = r1;
        a_buf[2 * (v + half) + 1] = i1;
      }
      fftpack_rader_conv_core(node, a_buf, inner_ch, -1.0f);
      float *o0 = out + k * t10;
      float *o1 = out + (k + 1) * t10;
      o0[0] = sum_r;
      o1[0] = sum_i;
      for (int u = 0; u < half; u++) {
        int k_raw = (u == 0) ? 1 : (ip - (int)perm[half - u]);
        int l  = (k_raw <= half) ? k_raw : (ip - k_raw);
        int s0 = (k_raw <= half) ? (2 * u) : (2 * (u + half));
        int s1 = (k_raw <= half) ? (2 * (u + half)) : (2 * u);
        float ra = c0_r + a_buf[s0], ia = c0_i + a_buf[s0 + 1];
        float rb = c0_r + a_buf[s1], ib = c0_i + a_buf[s1 + 1];
        int pos = 2 * l * ido;
        o0[pos - 1] = 0.5f * (ra + rb);
        o0[pos]     = 0.5f * (ia - ib);
        o1[pos - 1] = 0.5f * (ia + ib);
        o1[pos]     = 0.5f * (rb - ra);
      }
    }
    if (k < l1) {
      const float *in0 = in + k * ido;
      float c0_r = in0[0], sum_r = c0_r;
      for (int v = 0; v < half; v++) {
        int j  = (int)perm[v];
        int jc = ip - j;
        float r0 = in0[j * idl1], r1 = in0[jc * idl1];
        sum_r += r0 + r1;
        a_buf[2 * v]              = r0;
        a_buf[2 * v + 1]          = 0.0f;
        a_buf[2 * (v + half)]     = r1;
        a_buf[2 * (v + half) + 1] = 0.0f;
      }
      fftpack_rader_conv_core(node, a_buf, inner_ch, -1.0f);
      float *o0 = out + k * t10;
      o0[0] = sum_r;
      for (int u = 0; u < half; u++) {
        int k_raw = (u == 0) ? 1 : (ip - (int)perm[half - u]);
        int l   = (k_raw <= half) ? k_raw : (ip - k_raw);
        int src = (k_raw <= half) ? (2 * u) : (2 * (u + half));
        int pos = 2 * l * ido;
        o0[pos - 1] = c0_r + a_buf[src];
        o0[pos]     = a_buf[src + 1];
      }
    }
    if (ido == 1)
      return;

    for (k = 0; k < l1; k++) {
      const float *ik_in = in + k * ido;
      float *ok = out + k * t10;
      for (int i = 2; i < ido; i += 2) {
        int ic = ido - i;
        float c0_r = ik_in[i - 1], c0_i = ik_in[i];
        float sum_r = c0_r, sum_i = c0_i;
        for (int v = 0; v < half; v++) {
          int j  = (int)perm[v];
          int jc = ip - j;
          const float *cr0 = ik_in + i - 1 + j * idl1;
          const float *wj0 = wa + (j - 1) * ido + i - 2;
          const float *cr1 = ik_in + i - 1 + jc * idl1;
          const float *wj1 = wa + (jc - 1) * ido + i - 2;
          float r0 = cr0[0] * wj0[0] + cr0[1] * wj0[1];
          float i0 = cr0[1] * wj0[0] - cr0[0] * wj0[1];
          float r1 = cr1[0] * wj1[0] + cr1[1] * wj1[1];
          float i1 = cr1[1] * wj1[0] - cr1[0] * wj1[1];
          sum_r += r0 + r1;
          sum_i += i0 + i1;
          a_buf[2 * v]              = r0;
          a_buf[2 * v + 1]          = i0;
          a_buf[2 * (v + half)]     = r1;
          a_buf[2 * (v + half) + 1] = i1;
        }
        fftpack_rader_conv_core(node, a_buf, inner_ch, -1.0f);
        ok[i - 1] = sum_r;
        ok[i]     = sum_i;
        for (int u = 0; u < half; u++) {
          int k_raw = (u == 0) ? 1 : (ip - (int)perm[half - u]);
          int l  = (k_raw <= half) ? k_raw : (ip - k_raw);
          int s0 = (k_raw <= half) ? (2 * u) : (2 * (u + half));
          int s1 = (k_raw <= half) ? (2 * (u + half)) : (2 * u);
          ok[2 * l * ido + i - 1]        = c0_r + a_buf[s0];
          ok[2 * l * ido + i]            = c0_i + a_buf[s0 + 1];
          ok[(2 * l - 1) * ido + ic - 1] = c0_r + a_buf[s1];
          ok[(2 * l - 1) * ido + ic]     = -(c0_i + a_buf[s1 + 1]);
        }
      }
    }
    return;
  }

  /* 1. DC (i = 0): pair adjacent real columns (k, k + 1) into 1 complex FFT */
  int k = 0;
  for (; k <= l1 - 2; k += 2) {
    const float *in0 = in + k * ido;
    const float *in1 = in + (k + 1) * ido;
    for (int j = 0; j < ip; j++) {
      a_buf[2 * j]     = in0[j * idl1];
      a_buf[2 * j + 1] = in1[j * idl1];
    }
    fftpack_blue_exec_inplace(node, a_buf, inner_ch, -1.0f);
    float *o0 = out + k * t10;
    float *o1 = out + (k + 1) * t10;
    o0[0] = a_buf[0];
    o1[0] = a_buf[1];
    int l = 1;
    if (ido == 1) {
#ifdef FFTPACK_HAS_AVX
      v8f vh8 = v8f_set1(0.5f);
      for (; l <= half - 7; l += 8) {
        int lc_base = ip - l - 7;
        v8f ra, ia, rb, ib;
        v8f_deinterleave_blk(a_buf + 2 * l, &ra, &ia);
        v8f_deinterleave_rev_blk(a_buf + 2 * lc_base, &rb, &ib);
        v8f_interleave_store_blk(o0 + 2 * l - 1,
            v8f_mul(vh8, v8f_add(ra, rb)), v8f_mul(vh8, v8f_sub(ia, ib)));
        v8f_interleave_store_blk(o1 + 2 * l - 1,
            v8f_mul(vh8, v8f_add(ia, ib)), v8f_mul(vh8, v8f_sub(rb, ra)));
      }
#endif
#ifdef FFTPACK_HAS_SIMD
      v4f vh4 = v4f_set1(0.5f);
      for (; l <= half - 3; l += 4) {
        int lc_base = ip - l - 3;
        v4f ra, ia, rb, ib;
        v4f_deinterleave(a_buf + 2 * l, &ra, &ia);
        v4f_deinterleave_rev(a_buf + 2 * lc_base, &rb, &ib);
        v4f_interleave_store(o0 + 2 * l - 1,
            v4f_mul(vh4, v4f_add(ra, rb)), v4f_mul(vh4, v4f_sub(ia, ib)));
        v4f_interleave_store(o1 + 2 * l - 1,
            v4f_mul(vh4, v4f_add(ia, ib)), v4f_mul(vh4, v4f_sub(rb, ra)));
      }
#endif
    }
    for (; l <= half; l++) {
      int lc = ip - l;
      float ra = a_buf[2 * l],  ia = a_buf[2 * l + 1];
      float rb = a_buf[2 * lc], ib = a_buf[2 * lc + 1];
      int pos = 2 * l * ido;
      o0[pos - 1] = 0.5f * (ra + rb);
      o0[pos]     = 0.5f * (ia - ib);
      o1[pos - 1] = 0.5f * (ia + ib);
      o1[pos]     = 0.5f * (rb - ra);
    }
  }
  if (k < l1) {
    const float *in0 = in + k * ido;
    for (int j = 0; j < ip; j++) {
      a_buf[2 * j]     = in0[j * idl1];
      a_buf[2 * j + 1] = 0.0f;
    }
    fftpack_blue_exec_inplace(node, a_buf, inner_ch, -1.0f);
    float *o0 = out + k * t10;
    o0[0] = a_buf[0];
    if (ido == 1) {
      memcpy(o0 + 1, a_buf + 2, (size_t)(ip - 1) * sizeof(float));
    } else {
      for (int l = 1; l <= half; l++) {
        int pos = 2 * l * ido;
        o0[pos - 1] = a_buf[2 * l];
        o0[pos]     = a_buf[2 * l + 1];
      }
    }
  }

  if (ido == 1)
    return;

  /* 2. Complex interior pairs i = 2, 4, ..., ido - 1 (offsets [i - 1, i];
     ido is always odd here since n is odd, so there is no Nyquist bin) */
  for (k = 0; k < l1; k++) {
    const float *ik_in = in + k * ido;
    float *ok = out + k * t10;
    for (int i = 2; i < ido; i += 2) {
      int ic = ido - i;
      a_buf[0] = ik_in[i - 1];
      a_buf[1] = ik_in[i];
      for (int j = 1; j < ip; j++) {
        const float *cr = ik_in + i - 1 + j * idl1;
        const float *wj = wa + (j - 1) * ido + i - 2;
        a_buf[2 * j]     = cr[0] * wj[0] + cr[1] * wj[1];
        a_buf[2 * j + 1] = cr[1] * wj[0] - cr[0] * wj[1];
      }
      fftpack_blue_exec_inplace(node, a_buf, inner_ch, -1.0f);
      ok[i - 1] = a_buf[0];
      ok[i]     = a_buf[1];
      for (int l = 1; l <= half; l++) {
        int lc = ip - l;
        ok[2 * l * ido + i - 1]        = a_buf[2 * l];
        ok[2 * l * ido + i]            = a_buf[2 * l + 1];
        ok[(2 * l - 1) * ido + ic - 1] = a_buf[2 * lc];
        ok[(2 * l - 1) * ido + ic]     = -a_buf[2 * lc + 1];
      }
    }
  }
}
#endif

static inline void drftf1(int n, float * FFTPACK_RESTRICT c,
                          float * FFTPACK_RESTRICT ch,
                          const float * FFTPACK_RESTRICT wa, const int *ifac,
                          float * FFTPACK_RESTRICT conv_work,
                          const void *primes_ptr, int num_primes) {
  int k1, l1, l2;
  int na, kh, nf;
  int ip, iw, ido, idl1, ix2, ix3, ix4;

  nf = ifac[1];
  na = 1;
  l2 = n;
  iw = n;

#ifndef FFTPACK_NO_BLUESTEIN
  const fftpack_prime_node_t *primes =
      (const fftpack_prime_node_t *)primes_ptr;
#else
  (void)conv_work;
  (void)primes_ptr;
  (void)num_primes;
#endif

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
#ifndef FFTPACK_NO_BLUESTEIN
      if (ip >= BLUESTEIN_MIN_PRIME) {
        const fftpack_prime_node_t *node =
            rfft_find_prime_node(primes, num_primes, ip);
        const float *wa_s = (ido == 1) ? NULL : (wa + iw - 1);
        if (na != 0)
          dradfg_bluestein(ido, l1, ch, c, wa_s, node, conv_work);
        else
          dradfg_bluestein(ido, l1, c, ch, wa_s, node, conv_work);
      } else {
#endif
        if (ido == 1)
          na = 1 - na;
        if (na != 0) {
          dradfg(ido, ip, l1, idl1, ch, c, wa + iw - 1);
          na = 0;
        } else {
          dradfg(ido, ip, l1, idl1, c, ch, wa + iw - 1);
          na = 1;
        }
#ifndef FFTPACK_NO_BLUESTEIN
      }
#endif
      break;
    }

    l2 = l1;
  }

  if (na == 1)
    return;

  memcpy(c, ch, (size_t)n * sizeof(float));
}

#ifndef FFTPACK_NO_BLUESTEIN
/* In-place even-n Rader/Bluestein RFFT (n = 2*k): runs length-k complex FFT
   on r via sub_cfft, then unpacks real bins with wa_half. */
static void drfftf_even_bluestein(const fftpack_drfft_plan *plan, float *r,
                                  float *w) {
  int n = plan->n;
  int k = n / 2;
  int half_k = k / 2;
  const float *wa_half = plan->wa_half;
  fftpack_cfftf_work(plan->sub_cfft, r, w);

  float z0_re = r[0], z0_im = r[1];

  int m = 1;
#ifdef FFTPACK_HAS_AVX
  {
    int m_simd_max8 = (k - 1) / 2 - 7;
    v8f vhalf8 = v8f_set1(0.5f);
    for (; m <= m_simd_max8; m += 8) {
      int mc_base = k - (m + 7);
      v8f a_r, a_i, b_r, b_i, w_r, w_i;
      v8f_deinterleave_blk(r + 2 * m, &a_r, &a_i);
      v8f_deinterleave_rev_blk(r + 2 * mc_base, &b_r, &b_i);
      v8f_deinterleave_blk(wa_half + 2 * (m - 1), &w_r, &w_i);

      v8f sum_r  = v8f_mul(vhalf8, v8f_add(a_r, b_r));
      v8f sum_i  = v8f_mul(vhalf8, v8f_add(a_i, b_i));
      v8f diff_r = v8f_mul(vhalf8, v8f_sub(a_r, b_r));
      v8f diff_i = v8f_mul(vhalf8, v8f_sub(a_i, b_i));

      v8f tw_r = v8f_fnmadd(w_i, diff_r, v8f_mul(w_r, sum_i));
      v8f tw_i = v8f_neg(v8f_fmadd(w_i, sum_i, v8f_mul(w_r, diff_r)));

      v8f_interleave_store_blk(r + 2 * m - 1,
          v8f_add(sum_r, tw_r), v8f_add(diff_i, tw_i));
      v8f_interleave_store_rev_blk(r + 2 * mc_base,
          v8f_sub(sum_r, tw_r), v8f_sub(tw_i, diff_i));
    }
  }
#endif
#ifdef FFTPACK_HAS_SIMD
  {
    int m_simd_max = (k - 1) / 2 - 3;
    v4f vhalf = v4f_set1(0.5f);
    for (; m <= m_simd_max; m += 4) {
      int mc_base = k - (m + 3);
      v4f a_r, a_i, b_r, b_i, w_r, w_i;
      v4f_deinterleave(r + 2 * m, &a_r, &a_i);
      v4f_deinterleave_rev(r + 2 * mc_base, &b_r, &b_i);
      v4f_deinterleave(wa_half + 2 * (m - 1), &w_r, &w_i);

      v4f sum_r  = v4f_mul(vhalf, v4f_add(a_r, b_r));
      v4f sum_i  = v4f_mul(vhalf, v4f_add(a_i, b_i));
      v4f diff_r = v4f_mul(vhalf, v4f_sub(a_r, b_r));
      v4f diff_i = v4f_mul(vhalf, v4f_sub(a_i, b_i));

      v4f tw_r = v4f_fnmadd(w_i, diff_r, v4f_mul(w_r, sum_i));
      v4f tw_i = v4f_neg(v4f_fmadd(w_i, sum_i, v4f_mul(w_r, diff_r)));

      v4f_interleave_store(r + 2 * m - 1,
          v4f_add(sum_r, tw_r), v4f_add(diff_i, tw_i));
      v4f_interleave_store_rev(r + 2 * mc_base,
          v4f_sub(sum_r, tw_r), v4f_sub(tw_i, diff_i));
    }
  }
#endif
  for (; m <= half_k; m++) {
    int mc = k - m;
    float a_re = r[2 * m],  a_im = r[2 * m + 1];
    float b_re = r[2 * mc], b_im = r[2 * mc + 1];

    float sum_re  = 0.5f * (a_re + b_re);
    float sum_im  = 0.5f * (a_im + b_im);
    float diff_re = 0.5f * (a_re - b_re);
    float diff_im = 0.5f * (a_im - b_im);

    float wr = wa_half[2 * (m - 1)];
    float wi = wa_half[2 * (m - 1) + 1];
    float tw_re = wr * sum_im  - wi * diff_re;
    float tw_im = -wr * diff_re - wi * sum_im;

    r[2 * m - 1] = sum_re + tw_re;
    r[2 * m]     = diff_im + tw_im;

    if (m < mc) {
      r[2 * mc]     = sum_re - tw_re;
      r[2 * mc + 1] = -diff_im + tw_im;
    }
  }

  int right_start = 2 * (half_k + 1);
  int right_count = n - right_start;
  if (right_count > 0)
    memmove(r + right_start - 1, r + right_start,
            (size_t)right_count * sizeof(float));

  r[0]     = z0_re + z0_im;
  r[n - 1] = z0_re - z0_im;
}

/*
 * Single-real-RFFT Hartley Rader initialization and forward transform for odd
 * prime n >= BLUESTEIN_MIN_PRIME when m = n - 1 is 5-smooth:
 *   - rkern[0..m-1] holds (1/m)*drftf1(cos(2pi*g^{-w}/n) - sin(2pi*g^{-w}/n)),
 *     whose even bins equal K[r] and odd bins equal -i*K[r], allowing both Re
 *     and Im outputs to be evaluated in ONE length-m real RFFT pair (4x less
 *     FFT work than complex Bluestein, with native uint32_t permutations).
 */
static void drffti_rader_prime(fftpack_drfft_plan *plan, float *init_work) {
  static const double tpi = 6.28318530717958647692528676655900577;
  int n    = plan->n;
  int m    = n - 1;
  int half = m / 2;

  float *ch       = init_work;
  float *wa_m     = plan->wa_m;
  float *rkern    = plan->rkern;
  uint32_t *rperm = plan->rperm;

  drfti1(m, wa_m, plan->ifac_m);

  int g    = fftpack_primitive_root_smooth5(n);
  int ginv = fftpack_powmod(g, n - 2, n);

  int gv = 1;
  for (int v = 0; v < half; v++) {
    rperm[v] = (uint32_t)gv;
    gv = (int)(((uint64_t)gv * (uint64_t)g) % (uint64_t)n);
  }

  int gw = 1;
  for (int w = 0; w < half; w++) {
    double angle = tpi * (double)gw / (double)n;
    float cs = (float)cos(angle);
    float sn = (float)sin(angle);
    rkern[w]        = cs - sn;
    rkern[w + half] = cs + sn;
    gw = (int)(((uint64_t)gw * (uint64_t)ginv) % (uint64_t)n);
  }

  drftf1(m, rkern, ch, wa_m, plan->ifac_m, NULL, NULL, 0);

  float inv_m = 1.0f / (float)m;
  rkern[0] = -inv_m;
  for (int k = 1; k < m; k++) {
    rkern[k] *= inv_m;
  }
}

static inline void drftb1(int n, float * FFTPACK_RESTRICT c,
                          float * FFTPACK_RESTRICT ch,
                          const float * FFTPACK_RESTRICT wa, const int *ifac,
                          float * FFTPACK_RESTRICT conv_work,
                          const void *primes_ptr, int num_primes);

static void drfftf_rader_prime(const fftpack_drfft_plan *plan,
                               float * FFTPACK_RESTRICT r,
                               float * FFTPACK_RESTRICT w) {
  int n    = plan->n;
  int m    = n - 1;
  int half = m / 2;
  float *a_buf          = w;
  float *ch             = a_buf + m;
  const float *wa_m     = plan->wa_m;
  const float *rkern    = plan->rkern;
  const uint32_t *rperm = plan->rperm;

  float r0  = r[0];
  float sum = r0;
  for (int v = 0; v < half; v++) {
    int j = (int)rperm[v];
    float x0 = r[j], x1 = r[n - j];
    sum += x0 + x1;
    a_buf[v]        = x0;
    a_buf[v + half] = x1;
  }

  drftf1(m, a_buf, ch, wa_m, plan->ifac_m, NULL, NULL, 0);

  a_buf[0] *= 0.5f * rkern[0];
  int i = 1;
#ifdef FFTPACK_HAS_AVX
  v8f vh8 = v8f_set1(0.5f);
  for (; i <= m - 9; i += 8) {
    v8f_storeu(a_buf + i,
        v8f_mul(vh8, v8f_cmul(v8f_loadu(a_buf + i), v8f_loadu(rkern + i))));
  }
#endif
#ifdef FFTPACK_HAS_SIMD
  v4f vh4 = v4f_set1(0.5f);
  for (; i <= m - 5; i += 4) {
    v4f_storeu(a_buf + i,
        v4f_mul(vh4, v4f_cmul(v4f_loadu(a_buf + i), v4f_loadu(rkern + i))));
  }
#endif
  for (; i <= m - 3; i += 2) {
    float ar = a_buf[i], ai = a_buf[i + 1];
    float kr = 0.5f * rkern[i], ki = 0.5f * rkern[i + 1];
    a_buf[i]     = ar * kr - ai * ki;
    a_buf[i + 1] = ar * ki + ai * kr;
  }
  a_buf[m - 1] *= 0.5f * rkern[m - 1];

  drftb1(m, a_buf, ch, wa_m, plan->ifac_m, NULL, NULL, 0);

  r[0] = sum;
  r[1] = r0 + (a_buf[0] + a_buf[half]);
  r[2] = a_buf[0] - a_buf[half];
  for (int u = 1; u < half; u++) {
    int k_raw = n - (int)rperm[half - u];
    float zu  = a_buf[u];
    float zuh = a_buf[u + half];
    if (k_raw <= half) {
      r[2 * k_raw - 1] = r0 + (zu + zuh);
      r[2 * k_raw]     = zu - zuh;
    } else {
      int k = n - k_raw;
      r[2 * k - 1] = r0 + (zu + zuh);
      r[2 * k]     = zuh - zu;
    }
  }
}
#endif

FFTPACK_API void fftpack_drfftf_work(const fftpack_drfft_plan *plan,
                                     float *r, float *work) {
  if (plan == NULL || r == NULL || plan->n <= 1)
    return;
  if (work == NULL)
    return;

  float *w = fftpack_align32(work);
#ifndef FFTPACK_NO_BLUESTEIN
  switch (plan->mode) {
  case RFFT_MODE_EVEN_CONV:
    drfftf_even_bluestein(plan, r, w);
    return;
  case RFFT_MODE_ODD_RADER:
    drfftf_rader_prime(plan, r, w);
    return;
  case RFFT_MODE_ODD_BLUE:
    fftpack_real_blue_prime_fwd(&plan->primes[0], r, w);
    return;
  case RFFT_MODE_ODD_COMP: {
    float *conv_work = w + fftpack_round8((size_t)plan->n);
    drftf1(plan->n, r, w, plan->wa, plan->ifac, conv_work,
           plan->primes, plan->num_primes);
    return;
  }
  case RFFT_MODE_CLASSIC:
    break;
  }
#endif
  drftf1(plan->n, r, w, plan->wa, plan->ifac, NULL, NULL, 0);
}

FFTPACK_API void fftpack_drfftf(fftpack_drfft_plan *plan, float *r) {
  if (plan == NULL || !plan->has_work)
    return;
  fftpack_drfftf_work(plan, r, plan->work);
}

static inline void dcsqf1(int n, float *x, const float *w, float *xh,
                          const fftpack_drfft_plan *rfft) {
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

  fftpack_drfftf_work(rfft, x, xh);

  for (i = 2; i < n; i += 2) {
    xim1 = x[i - 1] - x[i];
    x[i] = x[i - 1] + x[i];
    x[i - 1] = xim1;
  }
}

FFTPACK_API void fftpack_dcosqf_work(const fftpack_dcosq_plan *plan,
                                     float *x, float *work) {
  if (plan == NULL || x == NULL || plan->n <= 1)
    return;

  if (plan->n == 2) {
    static const float sqrt2 = 1.4142135623730950488016887242097f;
    float tsqx = sqrt2 * x[1];
    x[1] = x[0] - tsqx;
    x[0] += tsqx;
    return;
  }

  if (work == NULL)
    return;
  float *xh = fftpack_align32(work);
  dcsqf1(plan->n, x, plan->cos_tab, xh, plan->rfft);
}

FFTPACK_API void fftpack_dcosqf(fftpack_dcosq_plan *plan, float *x) {
  if (plan == NULL || !plan->has_work)
    return;
  fftpack_dcosqf_work(plan, x, plan->work);
}

/*
 * Backward real mixed-radix passes (dradb2..dradbg):
 *   - Map C row-major cc[l1][ip][ido] -> ch[ip][l1][ido] (inverse of dradf*).
 */
/* dradb2: cc[l1][2][ido] -> ch[2][l1][ido] */
static void dradb2(int ido, int l1, const float * FFTPACK_RESTRICT cc,
                   float * FFTPACK_RESTRICT ch,
                   const float * FFTPACK_RESTRICT wa1) {
  int i, k, ic;
  int t0 = l1 * ido;
  int c_step = 2 * ido;
  int h_step = ido;

  if (ido == 1) {
    k = 0;
#ifdef FFTPACK_HAS_AVX
    for (; k <= l1 - 8; k += 8) {
      v8f c0_v, c1_v;
      v8f_deinterleave(cc + 2 * k, &c0_v, &c1_v);
      v8f_storeu(ch + k,      v8f_add(c0_v, c1_v));
      v8f_storeu(ch + k + l1, v8f_sub(c0_v, c1_v));
    }
#endif
#ifdef FFTPACK_HAS_SIMD
    for (; k <= l1 - 4; k += 4) {
      v4f c0_v, c1_v;
      v4f_deinterleave(cc + 2 * k, &c0_v, &c1_v);
      v4f_storeu(ch + k,      v4f_add(c0_v, c1_v));
      v4f_storeu(ch + k + l1, v4f_sub(c0_v, c1_v));
    }
#endif
    for (; k < l1; k++) {
      float c0 = cc[2 * k];
      float c1 = cc[2 * k + 1];
      ch[k]      = c0 + c1;
      ch[k + l1] = c0 - c1;
    }
    return;
  }

  int even_ido = (ido % 2 == 0);
  for (k = 0; k < l1; k++) {
    const float *c0 = cc + k * c_step;
    const float *c1 = c0 + ido;
    float *h0 = ch + k * h_step;
    float *h1 = h0 + t0;

    h0[0] = c0[0] + c1[ido - 1];
    h1[0] = c0[0] - c1[ido - 1];

    if (ido > 2) {
      i = 2;
#ifdef FFTPACK_HAS_AVX
      for (; i <= ido - 15; i += 16) {
        int ic_base = ido - (i + 14);
        v8f c0_r, c0_i, c1_r, c1_i, w_r, w_i;
        v8f_deinterleave_blk(c0 + i - 1, &c0_r, &c0_i);
        v8f_deinterleave_rev_blk(c1 + ic_base - 1, &c1_r, &c1_i);
        v8f_deinterleave_blk(wa1 + i - 2, &w_r, &w_i);

        v8f tr2 = v8f_sub(c0_r, c1_r);
        v8f ti2 = v8f_add(c0_i, c1_i);

        v8f h1_r = v8f_fnmadd(w_i, ti2, v8f_mul(w_r, tr2));
        v8f h1_i = v8f_fmadd(w_i, tr2, v8f_mul(w_r, ti2));

        v8f_interleave_store_blk(h0 + i - 1,
            v8f_add(c0_r, c1_r), v8f_sub(c0_i, c1_i));
        v8f_interleave_store_blk(h1 + i - 1, h1_r, h1_i);
      }
#endif
#ifdef FFTPACK_HAS_SIMD
      for (; i <= ido - 7; i += 8) {
        int ic_base = ido - (i + 6);
        v4f c0_r, c0_i, c1_r, c1_i, w_r, w_i;
        v4f_deinterleave(c0 + i - 1, &c0_r, &c0_i);
        v4f_deinterleave_rev(c1 + ic_base - 1, &c1_r, &c1_i);
        v4f_deinterleave(wa1 + i - 2, &w_r, &w_i);

        v4f tr2 = v4f_sub(c0_r, c1_r);
        v4f ti2 = v4f_add(c0_i, c1_i);

        v4f h1_r = v4f_fnmadd(w_i, ti2, v4f_mul(w_r, tr2));
        v4f h1_i = v4f_fmadd(w_i, tr2, v4f_mul(w_r, ti2));

        v4f_interleave_store(h0 + i - 1,
            v4f_add(c0_r, c1_r), v4f_sub(c0_i, c1_i));
        v4f_interleave_store(h1 + i - 1, h1_r, h1_i);
      }
      if (i <= ido - 3) {
        v4f c0v = v4f_loadu(c0 + i - 1);
        v4f c1v = v4f_conj(v4f_swap_pairs(v4f_loadu(c1 + ido - i - 3)));
        v4f_storeu(h0 + i - 1, v4f_add(c0v, c1v));
        v4f_storeu(h1 + i - 1,
            v4f_cmul(v4f_sub(c0v, c1v), v4f_loadu(wa1 + i - 2)));
        i += 4;
      }
#endif
      for (; i < ido; i += 2) {
        ic = ido - i;
        h0[i - 1] = c0[i - 1] + c1[ic - 1];
        float tr2 = c0[i - 1] - c1[ic - 1];
        h0[i]     = c0[i] - c1[ic];
        float ti2 = c0[i] + c1[ic];
        h1[i - 1] = wa1[i - 2] * tr2 - wa1[i - 1] * ti2;
        h1[i]     = wa1[i - 2] * ti2 + wa1[i - 1] * tr2;
      }
    }

    if (even_ido) {
      h0[ido - 1] = c0[ido - 1] + c0[ido - 1];
      h1[ido - 1] = -(c1[0] + c1[0]);
    }
  }
}

/* dradb3: cc[l1][3][ido] -> ch[3][l1][ido] */
static void dradb3(int ido, int l1, const float * FFTPACK_RESTRICT cc,
                   float * FFTPACK_RESTRICT ch,
                   const float * FFTPACK_RESTRICT wa1,
                   const float * FFTPACK_RESTRICT wa2) {
  static const float taur = -0.5f;
  static const float taui = 0.86602540378443864676372317075293618f;
  int i, k, t0, t1, t2, t3, t5, t6, t7, t8, t9, t10;
  float ci2, ci3, di2, di3, cr2, cr3, dr2, dr3, ti2, tr2;
  t0 = l1 * ido;
  t2 = t0 << 1;

  if (ido == 1) {
    k = 0;
#ifdef FFTPACK_HAS_SIMD
    {
      v4f vtaur = v4f_set1(taur);
      v4f vtaui = v4f_set1(taui);
      for (; k <= l1 - 4; k += 4) {
        v4f c0v, c1v, c2v;
        v4f_deinterleave3(cc + 3 * k, &c0v, &c1v, &c2v);
        v4f tr2v = v4f_add(c1v, c1v);
        v4f cr2v = v4f_fmadd(vtaur, tr2v, c0v);
        v4f ci3v = v4f_mul(vtaui, v4f_add(c2v, c2v));
        v4f_storeu(ch + k,      v4f_add(c0v, tr2v));
        v4f_storeu(ch + k + t0, v4f_sub(cr2v, ci3v));
        v4f_storeu(ch + k + t2, v4f_add(cr2v, ci3v));
      }
    }
#endif
    for (; k < l1; k++) {
      const float *cp = cc + 3 * k;
      tr2 = cp[1] + cp[1];
      cr2 = cp[0] + taur * tr2;
      ci3 = taui * (cp[2] + cp[2]);
      ch[k]      = cp[0] + tr2;
      ch[k + t0] = cr2 - ci3;
      ch[k + t2] = cr2 + ci3;
    }
    return;
  }

  t1 = 0;
  t3 = ido << 1;
  {
#ifdef FFTPACK_HAS_AVX
    v8f vtaur8 = v8f_set1(taur);
    v8f vtaui8 = v8f_set1(taui);
#endif
#ifdef FFTPACK_HAS_SIMD
    v4f vtaur = v4f_set1(taur);
    v4f vtaui = v4f_set1(taui);
#endif
    for (k = 0; k < l1; k++) {
      t7 = t1 + (t1 << 1);
      t6 = (t5 = t7 + t3);
      t8 = t1;
      t10 = (t9 = t1 + t0) + t0;

      tr2 = cc[t5 - 1] + cc[t5 - 1];
      cr2 = cc[t7] + (taur * tr2);
      ch[t1] = cc[t7] + tr2;
      ci3 = taui * (cc[t5] + cc[t5]);
      ch[t9] = cr2 - ci3;
      ch[t10] = cr2 + ci3;

      i = 2;
#ifdef FFTPACK_HAS_AVX
      for (; i <= ido - 15; i += 16) {
        v8f c0_r, c0_i, c2_r, c2_i, c1_r, c1_i, w_r, w_i;

        v8f_deinterleave_blk(cc + t7 + 1, &c0_r, &c0_i);
        v8f_deinterleave_blk(cc + t5 + 1, &c2_r, &c2_i);
        v8f_deinterleave_rev_blk(cc + t6 - 17, &c1_r, &c1_i);

        v8f tr2v = v8f_add(c2_r, c1_r);
        v8f cr2v = v8f_fmadd(vtaur8, tr2v, c0_r);
        v8f ti2v = v8f_sub(c2_i, c1_i);
        v8f ci2v = v8f_fmadd(vtaur8, ti2v, c0_i);

        v8f_interleave_store_blk(ch + t8 + 1,
            v8f_add(c0_r, tr2v), v8f_add(c0_i, ti2v));

        v8f cr3v = v8f_mul(vtaui8, v8f_sub(c2_r, c1_r));
        v8f ci3v = v8f_mul(vtaui8, v8f_add(c2_i, c1_i));

        v8f dr2v = v8f_sub(cr2v, ci3v);
        v8f dr3v = v8f_add(cr2v, ci3v);
        v8f di2v = v8f_add(ci2v, cr3v);
        v8f di3v = v8f_sub(ci2v, cr3v);

        v8f_deinterleave_blk(wa1 + i - 2, &w_r, &w_i);
        v8f_interleave_store_blk(ch + t9 + 1,
            v8f_fnmadd(w_i, di2v, v8f_mul(w_r, dr2v)),
            v8f_fmadd(w_i, dr2v, v8f_mul(w_r, di2v)));

        v8f_deinterleave_blk(wa2 + i - 2, &w_r, &w_i);
        v8f_interleave_store_blk(ch + t10 + 1,
            v8f_fnmadd(w_i, di3v, v8f_mul(w_r, dr3v)),
            v8f_fmadd(w_i, dr3v, v8f_mul(w_r, di3v)));

        t5 += 16;
        t6 -= 16;
        t7 += 16;
        t8 += 16;
        t9 += 16;
        t10 += 16;
      }
#endif
#ifdef FFTPACK_HAS_SIMD
      for (; i <= ido - 7; i += 8) {
        v4f c0_r, c0_i, c2_r, c2_i, c1_r, c1_i, w_r, w_i;

        v4f_deinterleave(cc + t7 + 1, &c0_r, &c0_i);
        v4f_deinterleave(cc + t5 + 1, &c2_r, &c2_i);
        v4f_deinterleave_rev(cc + t6 - 9, &c1_r, &c1_i);

        v4f tr2v = v4f_add(c2_r, c1_r);
        v4f cr2v = v4f_fmadd(vtaur, tr2v, c0_r);
        v4f ti2v = v4f_sub(c2_i, c1_i);
        v4f ci2v = v4f_fmadd(vtaur, ti2v, c0_i);

        v4f_interleave_store(ch + t8 + 1,
            v4f_add(c0_r, tr2v), v4f_add(c0_i, ti2v));

        v4f cr3v = v4f_mul(vtaui, v4f_sub(c2_r, c1_r));
        v4f ci3v = v4f_mul(vtaui, v4f_add(c2_i, c1_i));

        v4f dr2v = v4f_sub(cr2v, ci3v);
        v4f dr3v = v4f_add(cr2v, ci3v);
        v4f di2v = v4f_add(ci2v, cr3v);
        v4f di3v = v4f_sub(ci2v, cr3v);

        v4f_deinterleave(wa1 + i - 2, &w_r, &w_i);
        v4f_interleave_store(ch + t9 + 1,
            v4f_fnmadd(w_i, di2v, v4f_mul(w_r, dr2v)),
            v4f_fmadd(w_i, dr2v, v4f_mul(w_r, di2v)));

        v4f_deinterleave(wa2 + i - 2, &w_r, &w_i);
        v4f_interleave_store(ch + t10 + 1,
            v4f_fnmadd(w_i, di3v, v4f_mul(w_r, dr3v)),
            v4f_fmadd(w_i, dr3v, v4f_mul(w_r, di3v)));

        t5 += 8;
        t6 -= 8;
        t7 += 8;
        t8 += 8;
        t9 += 8;
        t10 += 8;
      }
#endif
      for (; i < ido; i += 2) {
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
}

/* dradb4: cc[l1][4][ido] -> ch[4][l1][ido] */
static void dradb4(int ido, int l1, const float * FFTPACK_RESTRICT cc,
                   float * FFTPACK_RESTRICT ch,
                   const float * FFTPACK_RESTRICT wa1,
                   const float * FFTPACK_RESTRICT wa2,
                   const float * FFTPACK_RESTRICT wa3) {
  static const float sqrt2 = 1.41421356237309504880168872420969808f;
  int i, k, ic;
  int t0 = l1 * ido;
  int c_step = 4 * ido;
  int h_step = ido;

  if (ido == 1) {
    k = 0;
#ifdef FFTPACK_HAS_AVX
    for (; k <= l1 - 8; k += 8) {
      v8f c0v, c1v, c2v, c3v;
      v8f_deinterleave4(cc + 4 * k, &c0v, &c1v, &c2v, &c3v);
      v8f tr1 = v8f_sub(c0v, c3v);
      v8f tr2 = v8f_add(c0v, c3v);
      v8f tr3 = v8f_add(c1v, c1v);
      v8f tr4 = v8f_add(c2v, c2v);

      v8f_storeu(ch + k,          v8f_add(tr2, tr3));
      v8f_storeu(ch + k + t0,     v8f_sub(tr1, tr4));
      v8f_storeu(ch + k + 2 * t0, v8f_sub(tr2, tr3));
      v8f_storeu(ch + k + 3 * t0, v8f_add(tr1, tr4));
    }
#endif
#ifdef FFTPACK_HAS_SIMD
    for (; k <= l1 - 4; k += 4) {
      v4f c0v, c1v, c2v, c3v;
      v4f_deinterleave4(cc + 4 * k, &c0v, &c1v, &c2v, &c3v);
      v4f tr1 = v4f_sub(c0v, c3v);
      v4f tr2 = v4f_add(c0v, c3v);
      v4f tr3 = v4f_add(c1v, c1v);
      v4f tr4 = v4f_add(c2v, c2v);

      v4f_storeu(ch + k,          v4f_add(tr2, tr3));
      v4f_storeu(ch + k + t0,     v4f_sub(tr1, tr4));
      v4f_storeu(ch + k + 2 * t0, v4f_sub(tr2, tr3));
      v4f_storeu(ch + k + 3 * t0, v4f_add(tr1, tr4));
    }
#endif
    for (; k < l1; k++) {
      const float *cp = cc + 4 * k;
      float tr1 = cp[0] - cp[3];
      float tr2 = cp[0] + cp[3];
      float tr3 = cp[1] + cp[1];
      float tr4 = cp[2] + cp[2];
      ch[k]          = tr2 + tr3;
      ch[k + t0]     = tr1 - tr4;
      ch[k + 2 * t0] = tr2 - tr3;
      ch[k + 3 * t0] = tr1 + tr4;
    }
    return;
  }

#ifdef FFTPACK_HAS_SIMD
  if (ido == 4 && l1 >= 4) {
    v4f w1r = v4f_set1(wa1[0]), w1i = v4f_set1(wa1[1]);
    v4f w2r = v4f_set1(wa2[0]), w2i = v4f_set1(wa2[1]);
    v4f w3r = v4f_set1(wa3[0]), w3i = v4f_set1(wa3[1]);
    v4f vsqrt2 = v4f_set1(sqrt2);
    k = 0;
    for (; k <= l1 - 4; k += 4) {
      const float *cp = cc + 16 * k;

      v4f c0_0 = v4f_loadu(cp),      c0_1 = v4f_loadu(cp + 16);
      v4f c0_2 = v4f_loadu(cp + 32), c0_3 = v4f_loadu(cp + 48);
      v4f_transpose4(&c0_0, &c0_1, &c0_2, &c0_3);

      v4f c1_0 = v4f_loadu(cp + 4),  c1_1 = v4f_loadu(cp + 20);
      v4f c1_2 = v4f_loadu(cp + 36), c1_3 = v4f_loadu(cp + 52);
      v4f_transpose4(&c1_0, &c1_1, &c1_2, &c1_3);

      v4f c2_0 = v4f_loadu(cp + 8),  c2_1 = v4f_loadu(cp + 24);
      v4f c2_2 = v4f_loadu(cp + 40), c2_3 = v4f_loadu(cp + 56);
      v4f_transpose4(&c2_0, &c2_1, &c2_2, &c2_3);

      v4f c3_0 = v4f_loadu(cp + 12), c3_1 = v4f_loadu(cp + 28);
      v4f c3_2 = v4f_loadu(cp + 44), c3_3 = v4f_loadu(cp + 60);
      v4f_transpose4(&c3_0, &c3_1, &c3_2, &c3_3);

      /* DC term (offset 0) */
      v4f d_tr1 = v4f_sub(c0_0, c3_3), d_tr2 = v4f_add(c0_0, c3_3);
      v4f d_tr3 = v4f_add(c1_3, c1_3), d_tr4 = v4f_add(c2_0, c2_0);
      v4f h0_0  = v4f_add(d_tr2, d_tr3);
      v4f h1_0  = v4f_sub(d_tr1, d_tr4);
      v4f h2_0  = v4f_sub(d_tr2, d_tr3);
      v4f h3_0  = v4f_add(d_tr1, d_tr4);

      /* Interior complex pair (offsets 1, 2) */
      v4f ti1 = v4f_add(c0_2, c3_2), ti2 = v4f_sub(c0_2, c3_2);
      v4f ti3 = v4f_sub(c2_2, c1_2), tr4 = v4f_add(c2_2, c1_2);
      v4f tr1 = v4f_sub(c0_1, c3_1), tr2 = v4f_add(c0_1, c3_1);
      v4f ti4 = v4f_sub(c2_1, c1_1), tr3 = v4f_add(c2_1, c1_1);

      v4f h0_1 = v4f_add(tr2, tr3), h0_2 = v4f_add(ti2, ti3);
      v4f cr3  = v4f_sub(tr2, tr3), ci3  = v4f_sub(ti2, ti3);
      v4f cr2  = v4f_sub(tr1, tr4), cr4  = v4f_add(tr1, tr4);
      v4f ci2  = v4f_add(ti1, ti4), ci4  = v4f_sub(ti1, ti4);

      v4f h1_1 = v4f_fnmadd(w1i, ci2, v4f_mul(w1r, cr2));
      v4f h1_2 = v4f_fmadd(w1i, cr2, v4f_mul(w1r, ci2));
      v4f h2_1 = v4f_fnmadd(w2i, ci3, v4f_mul(w2r, cr3));
      v4f h2_2 = v4f_fmadd(w2i, cr3, v4f_mul(w2r, ci3));
      v4f h3_1 = v4f_fnmadd(w3i, ci4, v4f_mul(w3r, cr4));
      v4f h3_2 = v4f_fmadd(w3i, cr4, v4f_mul(w3r, ci4));

      /* Nyquist term (offset 3) */
      v4f n_ti1 = v4f_add(c1_0, c3_0), n_ti2 = v4f_sub(c3_0, c1_0);
      v4f n_tr1 = v4f_sub(c0_3, c2_3), n_tr2 = v4f_add(c0_3, c2_3);
      v4f h0_3  = v4f_add(n_tr2, n_tr2);
      v4f h1_3  = v4f_mul(vsqrt2, v4f_sub(n_tr1, n_ti1));
      v4f h2_3  = v4f_add(n_ti2, n_ti2);
      v4f h3_3  = v4f_neg(v4f_mul(vsqrt2, v4f_add(n_tr1, n_ti1)));

      float *p0 = ch + 4 * k;
      float *p1 = p0 + t0;
      float *p2 = p1 + t0;
      float *p3 = p2 + t0;

      v4f_transpose4(&h0_0, &h0_1, &h0_2, &h0_3);
      v4f_storeu(p0,      h0_0); v4f_storeu(p0 + 4,  h0_1);
      v4f_storeu(p0 + 8,  h0_2); v4f_storeu(p0 + 12, h0_3);

      v4f_transpose4(&h1_0, &h1_1, &h1_2, &h1_3);
      v4f_storeu(p1,      h1_0); v4f_storeu(p1 + 4,  h1_1);
      v4f_storeu(p1 + 8,  h1_2); v4f_storeu(p1 + 12, h1_3);

      v4f_transpose4(&h2_0, &h2_1, &h2_2, &h2_3);
      v4f_storeu(p2,      h2_0); v4f_storeu(p2 + 4,  h2_1);
      v4f_storeu(p2 + 8,  h2_2); v4f_storeu(p2 + 12, h2_3);

      v4f_transpose4(&h3_0, &h3_1, &h3_2, &h3_3);
      v4f_storeu(p3,      h3_0); v4f_storeu(p3 + 4,  h3_1);
      v4f_storeu(p3 + 8,  h3_2); v4f_storeu(p3 + 12, h3_3);
    }
    for (; k < l1; k++) {
      const float *c0 = cc + k * 16, *c1 = c0 + 4, *c2 = c1 + 4, *c3 = c2 + 4;
      float *h0 = ch + k * 4, *h1 = h0 + t0, *h2 = h1 + t0, *h3 = h2 + t0;
      float d_tr1 = c0[0] - c3[3], d_tr2 = c0[0] + c3[3];
      float d_tr3 = c1[3] + c1[3], d_tr4 = c2[0] + c2[0];
      h0[0] = d_tr2 + d_tr3; h1[0] = d_tr1 - d_tr4;
      h2[0] = d_tr2 - d_tr3; h3[0] = d_tr1 + d_tr4;
      float ti1 = c0[2] + c3[2], ti2 = c0[2] - c3[2];
      float ti3 = c2[2] - c1[2], tr4 = c2[2] + c1[2];
      float tr1 = c0[1] - c3[1], tr2 = c0[1] + c3[1];
      float ti4 = c2[1] - c1[1], tr3 = c2[1] + c1[1];
      h0[1] = tr2 + tr3; h0[2] = ti2 + ti3;
      float cr3 = tr2 - tr3, ci3 = ti2 - ti3;
      float cr2 = tr1 - tr4, cr4 = tr1 + tr4;
      float ci2 = ti1 + ti4, ci4 = ti1 - ti4;
      h1[1] = wa1[0] * cr2 - wa1[1] * ci2; h1[2] = wa1[0] * ci2 + wa1[1] * cr2;
      h2[1] = wa2[0] * cr3 - wa2[1] * ci3; h2[2] = wa2[0] * ci3 + wa2[1] * cr3;
      h3[1] = wa3[0] * cr4 - wa3[1] * ci4; h3[2] = wa3[0] * ci4 + wa3[1] * cr4;
      float n_ti1 = c1[0] + c3[0], n_ti2 = c3[0] - c1[0];
      float n_tr1 = c0[3] - c2[3], n_tr2 = c0[3] + c2[3];
      h0[3] = n_tr2 + n_tr2; h1[3] = sqrt2 * (n_tr1 - n_ti1);
      h2[3] = n_ti2 + n_ti2; h3[3] = -sqrt2 * (n_tr1 + n_ti1);
    }
    return;
  }
#endif

  int even_ido = (ido % 2 == 0);
  for (k = 0; k < l1; k++) {
    const float *c0 = cc + k * c_step;
    const float *c1 = c0 + ido;
    const float *c2 = c1 + ido;
    const float *c3 = c2 + ido;
    float *h0 = ch + k * h_step;
    float *h1 = h0 + t0;
    float *h2 = h1 + t0;
    float *h3 = h2 + t0;

    float d_tr1 = c0[0] - c3[ido - 1];
    float d_tr2 = c0[0] + c3[ido - 1];
    float d_tr3 = c1[ido - 1] + c1[ido - 1];
    float d_tr4 = c2[0] + c2[0];
    h0[0] = d_tr2 + d_tr3;
    h1[0] = d_tr1 - d_tr4;
    h2[0] = d_tr2 - d_tr3;
    h3[0] = d_tr1 + d_tr4;

    if (ido > 2) {
      i = 2;
#ifdef FFTPACK_HAS_AVX
      for (; i <= ido - 15; i += 16) {
        int ic_base = ido - (i + 14);
        v8f c0_r, c0_i, c1_r, c1_i, c2_r, c2_i, c3_r, c3_i, w_r, w_i;
        v8f_deinterleave_blk(c0 + i - 1, &c0_r, &c0_i);
        v8f_deinterleave_rev_blk(c1 + ic_base - 1, &c1_r, &c1_i);
        v8f_deinterleave_blk(c2 + i - 1, &c2_r, &c2_i);
        v8f_deinterleave_rev_blk(c3 + ic_base - 1, &c3_r, &c3_i);

        v8f ti1 = v8f_add(c0_i, c3_i);
        v8f ti2 = v8f_sub(c0_i, c3_i);
        v8f ti3 = v8f_sub(c2_i, c1_i);
        v8f tr4 = v8f_add(c2_i, c1_i);

        v8f tr1 = v8f_sub(c0_r, c3_r);
        v8f tr2 = v8f_add(c0_r, c3_r);
        v8f ti4 = v8f_sub(c2_r, c1_r);
        v8f tr3 = v8f_add(c2_r, c1_r);

        v8f_interleave_store_blk(h0 + i - 1,
            v8f_add(tr2, tr3), v8f_add(ti2, ti3));

        v8f cr3 = v8f_sub(tr2, tr3), ci3 = v8f_sub(ti2, ti3);
        v8f cr2 = v8f_sub(tr1, tr4), cr4 = v8f_add(tr1, tr4);
        v8f ci2 = v8f_add(ti1, ti4), ci4 = v8f_sub(ti1, ti4);

        v8f_deinterleave_blk(wa1 + i - 2, &w_r, &w_i);
        v8f_interleave_store_blk(h1 + i - 1,
            v8f_fnmadd(w_i, ci2, v8f_mul(w_r, cr2)),
            v8f_fmadd(w_i, cr2, v8f_mul(w_r, ci2)));

        v8f_deinterleave_blk(wa2 + i - 2, &w_r, &w_i);
        v8f_interleave_store_blk(h2 + i - 1,
            v8f_fnmadd(w_i, ci3, v8f_mul(w_r, cr3)),
            v8f_fmadd(w_i, cr3, v8f_mul(w_r, ci3)));

        v8f_deinterleave_blk(wa3 + i - 2, &w_r, &w_i);
        v8f_interleave_store_blk(h3 + i - 1,
            v8f_fnmadd(w_i, ci4, v8f_mul(w_r, cr4)),
            v8f_fmadd(w_i, cr4, v8f_mul(w_r, ci4)));
      }
#endif
#ifdef FFTPACK_HAS_SIMD
      for (; i <= ido - 7; i += 8) {
        int ic_base = ido - (i + 6);
        v4f c0_r, c0_i, c1_r, c1_i, c2_r, c2_i, c3_r, c3_i, w_r, w_i;
        v4f_deinterleave(c0 + i - 1, &c0_r, &c0_i);
        v4f_deinterleave_rev(c1 + ic_base - 1, &c1_r, &c1_i);
        v4f_deinterleave(c2 + i - 1, &c2_r, &c2_i);
        v4f_deinterleave_rev(c3 + ic_base - 1, &c3_r, &c3_i);

        v4f ti1 = v4f_add(c0_i, c3_i);
        v4f ti2 = v4f_sub(c0_i, c3_i);
        v4f ti3 = v4f_sub(c2_i, c1_i);
        v4f tr4 = v4f_add(c2_i, c1_i);

        v4f tr1 = v4f_sub(c0_r, c3_r);
        v4f tr2 = v4f_add(c0_r, c3_r);
        v4f ti4 = v4f_sub(c2_r, c1_r);
        v4f tr3 = v4f_add(c2_r, c1_r);

        v4f_interleave_store(h0 + i - 1, v4f_add(tr2, tr3), v4f_add(ti2, ti3));

        v4f cr3 = v4f_sub(tr2, tr3);
        v4f ci3 = v4f_sub(ti2, ti3);
        v4f cr2 = v4f_sub(tr1, tr4);
        v4f cr4 = v4f_add(tr1, tr4);
        v4f ci2 = v4f_add(ti1, ti4);
        v4f ci4 = v4f_sub(ti1, ti4);

        v4f_deinterleave(wa1 + i - 2, &w_r, &w_i);
        v4f_interleave_store(h1 + i - 1,
            v4f_fnmadd(w_i, ci2, v4f_mul(w_r, cr2)),
            v4f_fmadd(w_i, cr2, v4f_mul(w_r, ci2)));

        v4f_deinterleave(wa2 + i - 2, &w_r, &w_i);
        v4f_interleave_store(h2 + i - 1,
            v4f_fnmadd(w_i, ci3, v4f_mul(w_r, cr3)),
            v4f_fmadd(w_i, cr3, v4f_mul(w_r, ci3)));

        v4f_deinterleave(wa3 + i - 2, &w_r, &w_i);
        v4f_interleave_store(h3 + i - 1,
            v4f_fnmadd(w_i, ci4, v4f_mul(w_r, cr4)),
            v4f_fmadd(w_i, cr4, v4f_mul(w_r, ci4)));
      }
      if (i <= ido - 3) {
        int ic2 = ido - i - 3;
        v4f c0v = v4f_loadu(c0 + i - 1);
        v4f c1v = v4f_conj(v4f_swap_pairs(v4f_loadu(c1 + ic2)));
        v4f c2v = v4f_loadu(c2 + i - 1);
        v4f c3v = v4f_conj(v4f_swap_pairs(v4f_loadu(c3 + ic2)));
        v4f t2  = v4f_add(c0v, c3v);
        v4f t1  = v4f_sub(c0v, c3v);
        v4f t3  = v4f_add(c2v, c1v);
        v4f t4  = v4f_mul_neg_i_neg(v4f_sub(c2v, c1v));
        v4f_storeu(h0 + i - 1, v4f_add(t2, t3));
        v4f_storeu(h1 + i - 1,
            v4f_cmul(v4f_sub(t1, t4), v4f_loadu(wa1 + i - 2)));
        v4f_storeu(h2 + i - 1,
            v4f_cmul(v4f_sub(t2, t3), v4f_loadu(wa2 + i - 2)));
        v4f_storeu(h3 + i - 1,
            v4f_cmul(v4f_add(t1, t4), v4f_loadu(wa3 + i - 2)));
        i += 4;
      }
#endif
      for (; i < ido; i += 2) {
        ic = ido - i;
        float ti1 = c0[i] + c3[ic];
        float ti2 = c0[i] - c3[ic];
        float ti3 = c2[i] - c1[ic];
        float tr4 = c2[i] + c1[ic];
        float tr1 = c0[i - 1] - c3[ic - 1];
        float tr2 = c0[i - 1] + c3[ic - 1];
        float ti4 = c2[i - 1] - c1[ic - 1];
        float tr3 = c2[i - 1] + c1[ic - 1];
        h0[i - 1] = tr2 + tr3;
        float cr3 = tr2 - tr3;
        h0[i]     = ti2 + ti3;
        float ci3 = ti2 - ti3;
        float cr2 = tr1 - tr4;
        float cr4 = tr1 + tr4;
        float ci2 = ti1 + ti4;
        float ci4 = ti1 - ti4;
        h1[i - 1] = wa1[i - 2] * cr2 - wa1[i - 1] * ci2;
        h1[i]     = wa1[i - 2] * ci2 + wa1[i - 1] * cr2;
        h2[i - 1] = wa2[i - 2] * cr3 - wa2[i - 1] * ci3;
        h2[i]     = wa2[i - 2] * ci3 + wa2[i - 1] * cr3;
        h3[i - 1] = wa3[i - 2] * cr4 - wa3[i - 1] * ci4;
        h3[i]     = wa3[i - 2] * ci4 + wa3[i - 1] * cr4;
      }
    }

    if (even_ido) {
      float ti1 = c1[0] + c3[0];
      float ti2 = c3[0] - c1[0];
      float tr1 = c0[ido - 1] - c2[ido - 1];
      float tr2 = c0[ido - 1] + c2[ido - 1];
      h0[ido - 1] = tr2 + tr2;
      h1[ido - 1] = sqrt2 * (tr1 - ti1);
      h2[ido - 1] = ti2 + ti2;
      h3[ido - 1] = -sqrt2 * (tr1 + ti1);
    }
  }
}

/* dradb5: cc[l1][5][ido] -> ch[5][l1][ido] */
static void dradb5(int ido, int l1, const float * FFTPACK_RESTRICT cc,
                   float * FFTPACK_RESTRICT ch,
                   const float * FFTPACK_RESTRICT wa1,
                   const float * FFTPACK_RESTRICT wa2,
                   const float * FFTPACK_RESTRICT wa3,
                   const float * FFTPACK_RESTRICT wa4) {
  static const float tr11 = 0.30901699437494742410229341718281906f;
  static const float ti11 = 0.95105651629515357211643933337938214f;
  static const float tr12 = -0.80901699437494742410229341718281906f;
  static const float ti12 = 0.58778525229247312916870595463907277f;
  int i, k, ic;
  float ci2, ci3, ci4, ci5, di3, di4, di5, di2, cr2, cr3, cr5, cr4;
  float ti2, ti3, ti4, ti5, dr3, dr4, dr5, dr2, tr2, tr3, tr4, tr5;
  int t0 = l1 * ido;
  int t1, t2, t3, t4, t5, c0, step = ido * 5;

  if (ido == 1) {
    k = 0;
#ifdef FFTPACK_HAS_SIMD
    {
      v4f vtr11 = v4f_set1(tr11), vti11 = v4f_set1(ti11);
      v4f vtr12 = v4f_set1(tr12), vti12 = v4f_set1(ti12);
      for (; k <= l1 - 4; k += 4) {
        const float *cp = cc + 5 * k;
        v4f c0v = v4f_loadu(cp),      c1v = v4f_loadu(cp + 5);
        v4f c2v = v4f_loadu(cp + 10), c3v = v4f_loadu(cp + 15);
        v4f_transpose4(&c0v, &c1v, &c2v, &c3v);
        v4f c4v = v4f_setr(cp[4], cp[9], cp[14], cp[19]);
        v4f tr2v = v4f_add(c1v, c1v), ti5v = v4f_add(c2v, c2v);
        v4f tr3v = v4f_add(c3v, c3v), ti4v = v4f_add(c4v, c4v);
        v4f cr2v = v4f_fmadd(vtr12, tr3v, v4f_fmadd(vtr11, tr2v, c0v));
        v4f cr3v = v4f_fmadd(vtr11, tr3v, v4f_fmadd(vtr12, tr2v, c0v));
        v4f ci5v = v4f_fmadd(vti12, ti4v, v4f_mul(vti11, ti5v));
        v4f ci4v = v4f_fnmadd(vti11, ti4v, v4f_mul(vti12, ti5v));
        v4f_storeu(ch + k,          v4f_add(c0v, v4f_add(tr2v, tr3v)));
        v4f_storeu(ch + k + t0,     v4f_sub(cr2v, ci5v));
        v4f_storeu(ch + k + 2 * t0, v4f_sub(cr3v, ci4v));
        v4f_storeu(ch + k + 3 * t0, v4f_add(cr3v, ci4v));
        v4f_storeu(ch + k + 4 * t0, v4f_add(cr2v, ci5v));
      }
    }
#endif
    for (; k < l1; k++) {
      const float *cp = cc + 5 * k;
      ti5 = 2.0f * cp[2];
      ti4 = 2.0f * cp[4];
      tr2 = 2.0f * cp[1];
      tr3 = 2.0f * cp[3];
      ch[k]          = cp[0] + tr2 + tr3;
      cr2 = cp[0] + tr11 * tr2 + tr12 * tr3;
      cr3 = cp[0] + tr12 * tr2 + tr11 * tr3;
      ci5 = ti11 * ti5 + ti12 * ti4;
      ci4 = ti12 * ti5 - ti11 * ti4;
      ch[k + t0]     = cr2 - ci5;
      ch[k + 2 * t0] = cr3 - ci4;
      ch[k + 3 * t0] = cr3 + ci4;
      ch[k + 4 * t0] = cr2 + ci5;
    }
    return;
  }

  t1 = 0;
  t2 = t0;
  t3 = t0 * 2;
  t4 = t0 * 3;
  t5 = t0 * 4;
  c0 = 0;
  {
#ifdef FFTPACK_HAS_AVX
    v8f vtr11_8 = v8f_set1(tr11), vti11_8 = v8f_set1(ti11);
    v8f vtr12_8 = v8f_set1(tr12), vti12_8 = v8f_set1(ti12);
#endif
#ifdef FFTPACK_HAS_SIMD
    v4f vtr11 = v4f_set1(tr11);
    v4f vti11 = v4f_set1(ti11);
    v4f vtr12 = v4f_set1(tr12);
    v4f vti12 = v4f_set1(ti12);
#endif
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

      i = 2;
#ifdef FFTPACK_HAS_AVX
      for (; i <= ido - 15; i += 16) {
        int ic_base = ido - (i + 14);
        v8f c0_r, c0_i, c1_r, c1_i, c2_r, c2_i;
        v8f c3_r, c3_i, c4_r, c4_i, w_r, w_i;

        v8f_deinterleave_blk(cc + c0 + i - 1, &c0_r, &c0_i);
        v8f_deinterleave_blk(cc + c0 + (ido << 1) + i - 1, &c1_r, &c1_i);
        v8f_deinterleave_rev_blk(cc + c0 + ido + ic_base - 1, &c2_r, &c2_i);

        v8f_deinterleave_blk(cc + c0 + (ido << 2) + i - 1, &c3_r, &c3_i);
        v8f_deinterleave_rev_blk(cc + c0 + ido * 3 + ic_base - 1, &c4_r, &c4_i);

        v8f ti5v = v8f_add(c1_i, c2_i), ti2v = v8f_sub(c1_i, c2_i);
        v8f ti4v = v8f_add(c3_i, c4_i), ti3v = v8f_sub(c3_i, c4_i);
        v8f tr5v = v8f_sub(c1_r, c2_r), tr2v = v8f_add(c1_r, c2_r);
        v8f tr4v = v8f_sub(c3_r, c4_r), tr3v = v8f_add(c3_r, c4_r);

        v8f_interleave_store_blk(ch + t1 + i - 1,
            v8f_add(c0_r, v8f_add(tr2v, tr3v)),
            v8f_add(c0_i, v8f_add(ti2v, ti3v)));

        v8f cr2v = v8f_fmadd(vtr12_8, tr3v, v8f_fmadd(vtr11_8, tr2v, c0_r));
        v8f ci2v = v8f_fmadd(vtr12_8, ti3v, v8f_fmadd(vtr11_8, ti2v, c0_i));
        v8f cr3v = v8f_fmadd(vtr11_8, tr3v, v8f_fmadd(vtr12_8, tr2v, c0_r));
        v8f ci3v = v8f_fmadd(vtr11_8, ti3v, v8f_fmadd(vtr12_8, ti2v, c0_i));

        v8f cr5v = v8f_fmadd(vti12_8, tr4v, v8f_mul(vti11_8, tr5v));
        v8f ci5v = v8f_fmadd(vti12_8, ti4v, v8f_mul(vti11_8, ti5v));
        v8f cr4v = v8f_fnmadd(vti11_8, tr4v, v8f_mul(vti12_8, tr5v));
        v8f ci4v = v8f_fnmadd(vti11_8, ti4v, v8f_mul(vti12_8, ti5v));

        v8f dr3v = v8f_sub(cr3v, ci4v), dr4v = v8f_add(cr3v, ci4v);
        v8f di3v = v8f_add(ci3v, cr4v), di4v = v8f_sub(ci3v, cr4v);
        v8f dr5v = v8f_add(cr2v, ci5v), dr2v = v8f_sub(cr2v, ci5v);
        v8f di5v = v8f_sub(ci2v, cr5v), di2v = v8f_add(ci2v, cr5v);

        v8f_deinterleave_blk(wa1 + i - 2, &w_r, &w_i);
        v8f_interleave_store_blk(ch + t2 + i - 1,
            v8f_fnmadd(w_i, di2v, v8f_mul(w_r, dr2v)),
            v8f_fmadd(w_i, dr2v, v8f_mul(w_r, di2v)));

        v8f_deinterleave_blk(wa2 + i - 2, &w_r, &w_i);
        v8f_interleave_store_blk(ch + t3 + i - 1,
            v8f_fnmadd(w_i, di3v, v8f_mul(w_r, dr3v)),
            v8f_fmadd(w_i, dr3v, v8f_mul(w_r, di3v)));

        v8f_deinterleave_blk(wa3 + i - 2, &w_r, &w_i);
        v8f_interleave_store_blk(ch + t4 + i - 1,
            v8f_fnmadd(w_i, di4v, v8f_mul(w_r, dr4v)),
            v8f_fmadd(w_i, dr4v, v8f_mul(w_r, di4v)));

        v8f_deinterleave_blk(wa4 + i - 2, &w_r, &w_i);
        v8f_interleave_store_blk(ch + t5 + i - 1,
            v8f_fnmadd(w_i, di5v, v8f_mul(w_r, dr5v)),
            v8f_fmadd(w_i, dr5v, v8f_mul(w_r, di5v)));
      }
#endif
#ifdef FFTPACK_HAS_SIMD
      for (; i <= ido - 7; i += 8) {
        int ic_base = ido - (i + 6);
        v4f c0_r, c0_i, c1_r, c1_i, c2_r, c2_i;
        v4f c3_r, c3_i, c4_r, c4_i, w_r, w_i;

        v4f_deinterleave(cc + c0 + i - 1, &c0_r, &c0_i);
        v4f_deinterleave(cc + c0 + (ido << 1) + i - 1, &c1_r, &c1_i);
        v4f_deinterleave_rev(cc + c0 + ido + ic_base - 1, &c2_r, &c2_i);

        v4f_deinterleave(cc + c0 + (ido << 2) + i - 1, &c3_r, &c3_i);
        v4f_deinterleave_rev(cc + c0 + ido * 3 + ic_base - 1, &c4_r, &c4_i);

        v4f ti5v = v4f_add(c1_i, c2_i);
        v4f ti2v = v4f_sub(c1_i, c2_i);
        v4f ti4v = v4f_add(c3_i, c4_i);
        v4f ti3v = v4f_sub(c3_i, c4_i);
        v4f tr5v = v4f_sub(c1_r, c2_r);
        v4f tr2v = v4f_add(c1_r, c2_r);
        v4f tr4v = v4f_sub(c3_r, c4_r);
        v4f tr3v = v4f_add(c3_r, c4_r);

        v4f_interleave_store(ch + t1 + i - 1,
            v4f_add(c0_r, v4f_add(tr2v, tr3v)),
            v4f_add(c0_i, v4f_add(ti2v, ti3v)));

        v4f cr2v = v4f_fmadd(vtr12, tr3v, v4f_fmadd(vtr11, tr2v, c0_r));
        v4f ci2v = v4f_fmadd(vtr12, ti3v, v4f_fmadd(vtr11, ti2v, c0_i));
        v4f cr3v = v4f_fmadd(vtr11, tr3v, v4f_fmadd(vtr12, tr2v, c0_r));
        v4f ci3v = v4f_fmadd(vtr11, ti3v, v4f_fmadd(vtr12, ti2v, c0_i));

        v4f cr5v = v4f_fmadd(vti12, tr4v, v4f_mul(vti11, tr5v));
        v4f ci5v = v4f_fmadd(vti12, ti4v, v4f_mul(vti11, ti5v));
        v4f cr4v = v4f_fnmadd(vti11, tr4v, v4f_mul(vti12, tr5v));
        v4f ci4v = v4f_fnmadd(vti11, ti4v, v4f_mul(vti12, ti5v));

        v4f dr3v = v4f_sub(cr3v, ci4v);
        v4f dr4v = v4f_add(cr3v, ci4v);
        v4f di3v = v4f_add(ci3v, cr4v);
        v4f di4v = v4f_sub(ci3v, cr4v);
        v4f dr5v = v4f_add(cr2v, ci5v);
        v4f dr2v = v4f_sub(cr2v, ci5v);
        v4f di5v = v4f_sub(ci2v, cr5v);
        v4f di2v = v4f_add(ci2v, cr5v);

        v4f_deinterleave(wa1 + i - 2, &w_r, &w_i);
        v4f_interleave_store(ch + t2 + i - 1,
            v4f_fnmadd(w_i, di2v, v4f_mul(w_r, dr2v)),
            v4f_fmadd(w_i, dr2v, v4f_mul(w_r, di2v)));

        v4f_deinterleave(wa2 + i - 2, &w_r, &w_i);
        v4f_interleave_store(ch + t3 + i - 1,
            v4f_fnmadd(w_i, di3v, v4f_mul(w_r, dr3v)),
            v4f_fmadd(w_i, dr3v, v4f_mul(w_r, di3v)));

        v4f_deinterleave(wa3 + i - 2, &w_r, &w_i);
        v4f_interleave_store(ch + t4 + i - 1,
            v4f_fnmadd(w_i, di4v, v4f_mul(w_r, dr4v)),
            v4f_fmadd(w_i, dr4v, v4f_mul(w_r, di4v)));

        v4f_deinterleave(wa4 + i - 2, &w_r, &w_i);
        v4f_interleave_store(ch + t5 + i - 1,
            v4f_fnmadd(w_i, di5v, v4f_mul(w_r, dr5v)),
            v4f_fmadd(w_i, dr5v, v4f_mul(w_r, di5v)));
      }
#endif
      for (; i < ido; i += 2) {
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
}

/* dradbg: cc[l1][ip][ido] -> ch[ip][l1][1] (ido == 1), or
   cc[l1][ip][ido] -> cc[ip][l1][ido] using ch as scratch (ido > 1) */
static void dradbg(int ido, int ip, int l1, int idl1,
                   float * FFTPACK_RESTRICT cc, float * FFTPACK_RESTRICT ch,
                   const float * FFTPACK_RESTRICT wa) {
  static const double tpi = 6.28318530717958647692528676655900577;
  int idij, ipph, i, j, k, l, ik, is, t0, t1, t2, t3, t4, t5, t6, t7, t8, t9,
      t10, t11, t12;
  double dc2, ai1, ai2, ar1, ar2, ds2, dcp, arg, dsp, ar1h, ar2h;
  int nbd;
  int ipp2;

  t10 = ip * ido;
  t0 = l1 * ido;
  arg = tpi / (double)ip;
  dcp = cos(arg);
  dsp = sin(arg);
  nbd = (ido - 1) >> 1;
  ipp2 = ip;
  ipph = (ip + 1) >> 1;

  if (ido >= l1) {
    t1 = 0;
    t2 = 0;
    for (k = 0; k < l1; k++) {
      memcpy(ch + t1, cc + t2, (size_t)ido * sizeof(float));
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

  ar1 = 1.0;
  ai1 = 0.0;
  t1 = 0;
  t9 = (t2 = ipp2 * idl1);
  t3 = (ip - 1) * idl1;
  const float *ch_1    = ch + idl1;
  const float *ch_last = ch + t3;
  if (idl1 == 1) {
    float h0 = ch[0], h1 = ch[1], hl = ch[ip - 1];
    for (l = 1; l < ipph; l++) {
      t1++;
      t2--;
      ar1h = dcp * ar1 - dsp * ai1;
      ai1 = dcp * ai1 + dsp * ar1;
      ar1 = ar1h;
      float s = h0 + (float)ar1 * h1;
      float u = (float)ai1 * hl;
      dc2 = ar1; ds2 = ai1; ar2 = ar1; ai2 = ai1;
      t6 = 1; t7 = t9 - 1;
      for (j = 2; j < ipph; j++) {
        t6++; t7--;
        ar2h = dc2 * ar2 - ds2 * ai2;
        ai2 = dc2 * ai2 + ds2 * ar2;
        ar2 = ar2h;
        s += (float)ar2 * ch[t6];
        u += (float)ai2 * ch[t7];
      }
      cc[t1] = s;
      cc[t2] = u;
    }
  } else if (idl1 == 3) {
    float h00 = ch[0], h01 = ch[1], h02 = ch[2];
    float h10 = ch[3], h11 = ch[4], h12 = ch[5];
    float hl0 = ch[t3], hl1 = ch[t3 + 1], hl2 = ch[t3 + 2];
    for (l = 1; l < ipph; l++) {
      t1 += 3;
      t2 -= 3;
      ar1h = dcp * ar1 - dsp * ai1;
      ai1 = dcp * ai1 + dsp * ar1;
      ar1 = ar1h;
      float far1 = (float)ar1, fai1 = (float)ai1;
      float s0 = h00 + far1 * h10, s1 = h01 + far1 * h11, s2 = h02 + far1 * h12;
      float u0 = fai1 * hl0,       u1 = fai1 * hl1,       u2 = fai1 * hl2;
      dc2 = ar1; ds2 = ai1; ar2 = ar1; ai2 = ai1;
      t6 = 3; t7 = t9 - 3;
      for (j = 2; j < ipph; j++) {
        t6 += 3; t7 -= 3;
        ar2h = dc2 * ar2 - ds2 * ai2;
        ai2 = dc2 * ai2 + ds2 * ar2;
        ar2 = ar2h;
        float far2 = (float)ar2, fai2 = (float)ai2;
        s0 += far2 * ch[t6];
        s1 += far2 * ch[t6 + 1];
        s2 += far2 * ch[t6 + 2];
        u0 += fai2 * ch[t7];
        u1 += fai2 * ch[t7 + 1];
        u2 += fai2 * ch[t7 + 2];
      }
      cc[t1] = s0; cc[t1 + 1] = s1; cc[t1 + 2] = s2;
      cc[t2] = u0; cc[t2 + 1] = u1; cc[t2 + 2] = u2;
    }
  } else {
    for (l = 1; l < ipph; l++) {
      t1 += idl1;
      t2 -= idl1;

      ar1h = dcp * ar1 - dsp * ai1;
      ai1 = dcp * ai1 + dsp * ar1;
      ar1 = ar1h;

      float *c2_l  = cc + t1;
      float *c2_lc = cc + t2;
      fftpack_vec_init_pair(c2_l, c2_lc, ch, ch_1, ch_last,
                            (float)ar1, (float)ai1, idl1);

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

        fftpack_vec_fmadd_pair(c2_l, c2_lc, ch + t6, ch + t7,
                               (float)ar2, (float)ai2, idl1);
      }
    }
  }

  t1 = 0;
  for (j = 1; j < ipph; j++) {
    t1 += idl1;
    const float *ch_j = ch + t1;
    ik = 0;
#ifdef FFTPACK_HAS_AVX
    for (; ik <= idl1 - 8; ik += 8) {
      v8f_storeu(ch + ik, v8f_add(v8f_loadu(ch + ik), v8f_loadu(ch_j + ik)));
    }
#endif
#ifdef FFTPACK_HAS_SIMD
    for (; ik <= idl1 - 4; ik += 4) {
      v4f_storeu(ch + ik, v4f_add(v4f_loadu(ch + ik), v4f_loadu(ch_j + ik)));
    }
#endif
    for (; ik < idl1; ik++)
      ch[ik] += ch_j[ik];
  }

  t1 = 0;
  t2 = ipp2 * t0;
  for (j = 1; j < ipph; j++) {
    t1 += t0;
    t2 -= t0;
    t3 = t1;
    t4 = t2;
    for (k = 0; k < l1; k++) {
      ch[t3] = cc[t3] - cc[t4];
      ch[t4] = cc[t3] + cc[t4];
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
          ch[t5 - 1] = cc[t5 - 1] - cc[t6];
          ch[t6 - 1] = cc[t5 - 1] + cc[t6];
          ch[t5] = cc[t5] + cc[t6 - 1];
          ch[t6] = cc[t5] - cc[t6 - 1];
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
          ch[t5 - 1] = cc[t5 - 1] - cc[t6];
          ch[t6 - 1] = cc[t5 - 1] + cc[t6];
          ch[t5] = cc[t5] + cc[t6 - 1];
          ch[t6] = cc[t5] - cc[t6 - 1];
          t5 += ido;
          t6 += ido;
        }
      }
    }
  }

  memcpy(cc, ch, (size_t)idl1 * sizeof(float));

  t1 = 0;
  for (j = 1; j < ip; j++) {
    t2 = (t1 += t0);
    for (k = 0; k < l1; k++) {
      cc[t2] = ch[t2];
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
        float wr = wa[idij - 1], wi = wa[idij];
        for (k = 0; k < l1; k++) {
          cc[t3 - 1] = wr * ch[t3 - 1] - wi * ch[t3];
          cc[t3]     = wr * ch[t3] + wi * ch[t3 - 1];
          t3 += ido;
        }
      }
    }
  } else {
    is = -ido;
    t1 = 0;
    for (j = 1; j < ip; j++) {
      is += ido;
      t1 += t0;
      const float *waj = wa + is;
      t2 = t1;
      for (k = 0; k < l1; k++) {
        const float *hr = ch + t2;
        float *cr = cc + t2;
        i = 2;
#ifdef FFTPACK_HAS_AVX
        for (; i <= ido - 7; i += 8) {
          v8f_storeu(cr + i - 1,
              v8f_cmul(v8f_loadu(hr + i - 1), v8f_loadu(waj + i - 2)));
        }
#endif
#ifdef FFTPACK_HAS_SIMD
        for (; i <= ido - 3; i += 4) {
          v4f_storeu(cr + i - 1,
              v4f_cmul(v4f_loadu(hr + i - 1), v4f_loadu(waj + i - 2)));
        }
#endif
        for (; i < ido; i += 2) {
          cr[i - 1] = waj[i - 2] * hr[i - 1] - waj[i - 1] * hr[i];
          cr[i]     = waj[i - 2] * hr[i] + waj[i - 1] * hr[i - 1];
        }
        t2 += ido;
      }
    }
  }
}

#ifndef FFTPACK_NO_BLUESTEIN
static inline void dradbg_store_tw(float *ok, const float *wa, int ido,
                                   int idl1, int i, int j, float zr, float zi) {
  const float *wj = wa + (j - 1) * ido + i - 2;
  float *dst = ok + i - 1 + j * idl1;
  dst[0] = wj[0] * zr - wj[1] * zi;
  dst[1] = wj[0] * zi + wj[1] * zr;
}

/* Native Hermitian-aware backward Rader/Bluestein stage for odd prime ip
   inside drftb1: pairs 2 Hermitian half-complex spectra into 1 inverse complex
   FFT (yielding 2 real DC columns) and transforms only the (ido - 1)/2
   non-conjugate interior complex pairs. */
static void dradbg_bluestein(int ido, int l1,
                             const float * FFTPACK_RESTRICT in,
                             float * FFTPACK_RESTRICT out,
                             const float * FFTPACK_RESTRICT wa,
                             const fftpack_prime_node_t * FFTPACK_RESTRICT node,
                             float * FFTPACK_RESTRICT conv_work) {
  int ip   = node->ip;
  int m    = node->m;
  int idl1 = ido * l1;
  int t10  = ip * ido;
  int half = (ip - 1) / 2;
  float *a_buf    = conv_work;
  float *inner_ch = a_buf + 2 * m;

  if (node->is_rader) {
    const uint32_t * FFTPACK_RESTRICT perm = node->perm;
    int k = 0;
    for (; k <= l1 - 2; k += 2) {
      const float *in0 = in + k * t10;
      const float *in1 = in + (k + 1) * t10;
      float c0_r = in0[0], c0_i = in1[0];
      float sum_r = c0_r, sum_i = c0_i;
      for (int v = 0; v < half; v++) {
        int j   = (int)perm[v];
        int l   = (j <= half) ? j : (ip - j);
        int pos = 2 * l * ido;
        float r0 = in0[pos - 1], i0 = in0[pos];
        float r1 = in1[pos - 1], i1 = in1[pos];
        float z_lo_r = r0 - i1, z_lo_i = i0 + r1;
        float z_hi_r = r0 + i1, z_hi_i = r1 - i0;
        sum_r += 2.0f * r0;
        sum_i += 2.0f * r1;
        if (j <= half) {
          a_buf[2 * v]              = z_lo_r;
          a_buf[2 * v + 1]          = z_lo_i;
          a_buf[2 * (v + half)]     = z_hi_r;
          a_buf[2 * (v + half) + 1] = z_hi_i;
        } else {
          a_buf[2 * v]              = z_hi_r;
          a_buf[2 * v + 1]          = z_hi_i;
          a_buf[2 * (v + half)]     = z_lo_r;
          a_buf[2 * (v + half) + 1] = z_lo_i;
        }
      }
      fftpack_rader_conv_core(node, a_buf, inner_ch, +1.0f);
      float *o0 = out + k * ido;
      float *o1 = out + (k + 1) * ido;
      o0[0]               = sum_r;
      o1[0]               = sum_i;
      o0[idl1]            = c0_r + a_buf[0];
      o1[idl1]            = c0_i + a_buf[1];
      o0[(ip - 1) * idl1] = c0_r + a_buf[2 * half];
      o1[(ip - 1) * idl1] = c0_i + a_buf[2 * half + 1];
      for (int v = 1; v < half; v++) {
        int j  = (int)perm[v];
        int jc = ip - j;
        o0[jc * idl1] = c0_r + a_buf[2 * (half - v)];
        o1[jc * idl1] = c0_i + a_buf[2 * (half - v) + 1];
        o0[j * idl1]  = c0_r + a_buf[2 * (m - v)];
        o1[j * idl1]  = c0_i + a_buf[2 * (m - v) + 1];
      }
    }
    if (k < l1) {
      const float *in0 = in + k * t10;
      float c0_r = in0[0], sum_r = c0_r;
      for (int v = 0; v < half; v++) {
        int j   = (int)perm[v];
        int l   = (j <= half) ? j : (ip - j);
        int pos = 2 * l * ido;
        float r0 = in0[pos - 1];
        float i0 = (j <= half) ? in0[pos] : -in0[pos];
        sum_r += 2.0f * r0;
        a_buf[2 * v]              = r0;
        a_buf[2 * v + 1]          = i0;
        a_buf[2 * (v + half)]     = r0;
        a_buf[2 * (v + half) + 1] = -i0;
      }
      fftpack_rader_conv_core(node, a_buf, inner_ch, +1.0f);
      float *o0 = out + k * ido;
      o0[0]               = sum_r;
      o0[idl1]            = c0_r + a_buf[0];
      o0[(ip - 1) * idl1] = c0_r + a_buf[2 * half];
      for (int v = 1; v < half; v++) {
        int j  = (int)perm[v];
        int jc = ip - j;
        o0[jc * idl1] = c0_r + a_buf[2 * (half - v)];
        o0[j * idl1]  = c0_r + a_buf[2 * (m - v)];
      }
    }
    if (ido == 1)
      return;

    for (k = 0; k < l1; k++) {
      const float *ik_in = in + k * t10;
      float *ok = out + k * ido;
      for (int i = 2; i < ido; i += 2) {
        int ic = ido - i;
        float c0_r = ik_in[i - 1], c0_i = ik_in[i];
        float sum_r = c0_r, sum_i = c0_i;
        for (int v = 0; v < half; v++) {
          int j = (int)perm[v];
          int l = (j <= half) ? j : (ip - j);
          float rl = ik_in[2 * l * ido + i - 1];
          float il = ik_in[2 * l * ido + i];
          float rc = ik_in[(2 * l - 1) * ido + ic - 1];
          float ci = -ik_in[(2 * l - 1) * ido + ic];
          sum_r += rl + rc;
          sum_i += il + ci;
          if (j <= half) {
            a_buf[2 * v]              = rl;
            a_buf[2 * v + 1]          = il;
            a_buf[2 * (v + half)]     = rc;
            a_buf[2 * (v + half) + 1] = ci;
          } else {
            a_buf[2 * v]              = rc;
            a_buf[2 * v + 1]          = ci;
            a_buf[2 * (v + half)]     = rl;
            a_buf[2 * (v + half) + 1] = il;
          }
        }
        fftpack_rader_conv_core(node, a_buf, inner_ch, +1.0f);
        ok[i - 1] = sum_r;
        ok[i]     = sum_i;
        dradbg_store_tw(ok, wa, ido, idl1, i, 1,
                        c0_r + a_buf[0], c0_i + a_buf[1]);
        dradbg_store_tw(ok, wa, ido, idl1, i, ip - 1,
                        c0_r + a_buf[2 * half], c0_i + a_buf[2 * half + 1]);
        for (int v = 1; v < half; v++) {
          int j = (int)perm[v];
          dradbg_store_tw(ok, wa, ido, idl1, i, ip - j,
                          c0_r + a_buf[2 * (half - v)],
                          c0_i + a_buf[2 * (half - v) + 1]);
          dradbg_store_tw(ok, wa, ido, idl1, i, j,
                          c0_r + a_buf[2 * (m - v)],
                          c0_i + a_buf[2 * (m - v) + 1]);
        }
      }
    }
    return;
  }

  /* 1. DC (i = 0): pair adjacent Hermitian spectra (k, k + 1) */
  int k = 0;
  for (; k <= l1 - 2; k += 2) {
    const float *in0 = in + k * t10;
    const float *in1 = in + (k + 1) * t10;
    a_buf[0] = in0[0];
    a_buf[1] = in1[0];
    int l = 1;
    if (ido == 1) {
#ifdef FFTPACK_HAS_AVX
      for (; l <= half - 7; l += 8) {
        int lc_base = ip - l - 7;
        v8f r0, i0, r1, i1;
        v8f_deinterleave_blk(in0 + 2 * l - 1, &r0, &i0);
        v8f_deinterleave_blk(in1 + 2 * l - 1, &r1, &i1);
        v8f_interleave_store_blk(a_buf + 2 * l,
            v8f_sub(r0, i1), v8f_add(i0, r1));
        v8f_interleave_store_rev_blk(a_buf + 2 * lc_base,
            v8f_add(r0, i1), v8f_sub(r1, i0));
      }
#endif
#ifdef FFTPACK_HAS_SIMD
      for (; l <= half - 3; l += 4) {
        int lc_base = ip - l - 3;
        v4f r0, i0, r1, i1;
        v4f_deinterleave(in0 + 2 * l - 1, &r0, &i0);
        v4f_deinterleave(in1 + 2 * l - 1, &r1, &i1);
        v4f_interleave_store(a_buf + 2 * l,
            v4f_sub(r0, i1), v4f_add(i0, r1));
        v4f_interleave_store_rev(a_buf + 2 * lc_base,
            v4f_add(r0, i1), v4f_sub(r1, i0));
      }
#endif
    }
    for (; l <= half; l++) {
      int lc = ip - l;
      int pos = 2 * l * ido;
      float r0 = in0[pos - 1], i0 = in0[pos];
      float r1 = in1[pos - 1], i1 = in1[pos];
      a_buf[2 * l]      = r0 - i1;
      a_buf[2 * l + 1]  = i0 + r1;
      a_buf[2 * lc]     = r0 + i1;
      a_buf[2 * lc + 1] = r1 - i0;
    }
    fftpack_blue_exec_inplace(node, a_buf, inner_ch, +1.0f);
    float *o0 = out + k * ido;
    float *o1 = out + (k + 1) * ido;
    for (int j = 0; j < ip; j++) {
      o0[j * idl1] = a_buf[2 * j];
      o1[j * idl1] = a_buf[2 * j + 1];
    }
  }
  if (k < l1) {
    const float *in0 = in + k * t10;
    a_buf[0] = in0[0];
    a_buf[1] = 0.0f;
    for (int l = 1; l <= half; l++) {
      int lc = ip - l;
      int pos = 2 * l * ido;
      float r0 = in0[pos - 1], i0 = in0[pos];
      a_buf[2 * l]      = r0;
      a_buf[2 * l + 1]  = i0;
      a_buf[2 * lc]     = r0;
      a_buf[2 * lc + 1] = -i0;
    }
    fftpack_blue_exec_inplace(node, a_buf, inner_ch, +1.0f);
    float *o0 = out + k * ido;
    for (int j = 0; j < ip; j++) {
      o0[j * idl1] = a_buf[2 * j];
    }
  }

  if (ido == 1)
    return;

  /* 2. Complex interior pairs i = 2, 4, ..., ido - 1 (offsets [i - 1, i];
     ido is always odd here since n is odd, so there is no Nyquist bin) */
  for (k = 0; k < l1; k++) {
    const float *ik_in = in + k * t10;
    float *ok = out + k * ido;
    for (int i = 2; i < ido; i += 2) {
      int ic = ido - i;
      a_buf[0] = ik_in[i - 1];
      a_buf[1] = ik_in[i];
      for (int l = 1; l <= half; l++) {
        int lc = ip - l;
        a_buf[2 * l]      = ik_in[2 * l * ido + i - 1];
        a_buf[2 * l + 1]  = ik_in[2 * l * ido + i];
        a_buf[2 * lc]     = ik_in[(2 * l - 1) * ido + ic - 1];
        a_buf[2 * lc + 1] = -ik_in[(2 * l - 1) * ido + ic];
      }
      fftpack_blue_exec_inplace(node, a_buf, inner_ch, +1.0f);
      ok[i - 1] = a_buf[0];
      ok[i]     = a_buf[1];
      for (int j = 1; j < ip; j++) {
        dradbg_store_tw(ok, wa, ido, idl1, i, j,
                        a_buf[2 * j], a_buf[2 * j + 1]);
      }
    }
  }
}
#endif

static inline void drftb1(int n, float * FFTPACK_RESTRICT c,
                          float * FFTPACK_RESTRICT ch,
                          const float * FFTPACK_RESTRICT wa, const int *ifac,
                          float * FFTPACK_RESTRICT conv_work,
                          const void *primes_ptr, int num_primes) {
  int k1, l1, l2;
  int na;
  int nf, ip, iw, ix2, ix3, ix4, ido, idl1;

  nf = ifac[1];
  na = 0;
  l1 = 1;
  iw = 1;

#ifndef FFTPACK_NO_BLUESTEIN
  const fftpack_prime_node_t *primes =
      (const fftpack_prime_node_t *)primes_ptr;
#else
  (void)conv_work;
  (void)primes_ptr;
  (void)num_primes;
#endif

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
#ifndef FFTPACK_NO_BLUESTEIN
      if (ip >= BLUESTEIN_MIN_PRIME) {
        const fftpack_prime_node_t *node =
            rfft_find_prime_node(primes, num_primes, ip);
        const float *wa_s = (ido == 1) ? NULL : (wa + iw - 1);
        if (na != 0)
          dradbg_bluestein(ido, l1, ch, c, wa_s, node, conv_work);
        else
          dradbg_bluestein(ido, l1, c, ch, wa_s, node, conv_work);
        na = 1 - na;
      } else {
#endif
        if (na != 0)
          dradbg(ido, ip, l1, idl1, ch, c, wa + iw - 1);
        else
          dradbg(ido, ip, l1, idl1, c, ch, wa + iw - 1);
        if (ido == 1)
          na = 1 - na;
#ifndef FFTPACK_NO_BLUESTEIN
      }
#endif
      break;
    }

    l1 = l2;
    iw += (ip - 1) * ido;
  }

  if (na == 0)
    return;

  memcpy(c, ch, (size_t)n * sizeof(float));
}

#ifndef FFTPACK_NO_BLUESTEIN
static void drfftb_even_bluestein(const fftpack_drfft_plan *plan, float *r,
                                  float *w) {
  int n = plan->n;
  int k = n / 2;
  int half_k = k / 2;
  const float *wa_half = plan->wa_half;

  float r0 = r[0], rn1 = r[n - 1];
  memmove(r + 2, r + 1, (size_t)(n - 2) * sizeof(float));
  r[0] = r0 + rn1;
  r[1] = r0 - rn1;

  int m = 1;
#ifdef FFTPACK_HAS_AVX
  {
    int m_simd_max8 = (k - 1) / 2 - 7;
    for (; m <= m_simd_max8; m += 8) {
      int mc_base = k - (m + 7);
      v8f x_r, x_i, xc_r, xc_im_raw, w_r, w_i;
      v8f_deinterleave_blk(r + 2 * m, &x_r, &x_i);
      v8f_deinterleave_rev_blk(r + 2 * mc_base, &xc_r, &xc_im_raw);
      v8f xc_i = v8f_neg(xc_im_raw);
      v8f_deinterleave_blk(wa_half + 2 * (m - 1), &w_r, &w_i);

      v8f even_r = v8f_add(x_r, xc_r);
      v8f even_i = v8f_add(x_i, xc_i);
      v8f odd_r  = v8f_sub(x_r, xc_r);
      v8f odd_i  = v8f_sub(x_i, xc_i);

      v8f rot_r  = v8f_fnmadd(w_i, odd_i, v8f_mul(w_r, odd_r));
      v8f rot_i  = v8f_fmadd(w_i, odd_r, v8f_mul(w_r, odd_i));

      v8f_interleave_store_blk(r + 2 * m,
          v8f_sub(even_r, rot_i), v8f_add(even_i, rot_r));
      v8f_interleave_store_rev_blk(r + 2 * mc_base,
          v8f_add(even_r, rot_i), v8f_sub(rot_r, even_i));
    }
  }
#endif
#ifdef FFTPACK_HAS_SIMD
  {
    int m_simd_max = (k - 1) / 2 - 3;
    for (; m <= m_simd_max; m += 4) {
      int mc_base = k - (m + 3);
      v4f x_r, x_i, xc_r, xc_im_raw, w_r, w_i;
      v4f_deinterleave(r + 2 * m, &x_r, &x_i);
      v4f_deinterleave_rev(r + 2 * mc_base, &xc_r, &xc_im_raw);
      v4f xc_i = v4f_neg(xc_im_raw);
      v4f_deinterleave(wa_half + 2 * (m - 1), &w_r, &w_i);

      v4f even_r = v4f_add(x_r, xc_r);
      v4f even_i = v4f_add(x_i, xc_i);
      v4f odd_r  = v4f_sub(x_r, xc_r);
      v4f odd_i  = v4f_sub(x_i, xc_i);

      v4f rot_r  = v4f_fnmadd(w_i, odd_i, v4f_mul(w_r, odd_r));
      v4f rot_i  = v4f_fmadd(w_i, odd_r, v4f_mul(w_r, odd_i));

      v4f_interleave_store(r + 2 * m,
          v4f_sub(even_r, rot_i), v4f_add(even_i, rot_r));
      v4f_interleave_store_rev(r + 2 * mc_base,
          v4f_add(even_r, rot_i), v4f_sub(rot_r, even_i));
    }
  }
#endif
  for (; m <= half_k; m++) {
    int mc = k - m;
    float x_re  = r[2 * m];
    float x_im  = r[2 * m + 1];
    float xc_re = r[2 * mc];
    float xc_im = -r[2 * mc + 1];

    float even_re = x_re + xc_re;
    float even_im = x_im + xc_im;
    float odd_re  = x_re - xc_re;
    float odd_im  = x_im - xc_im;

    float wr = wa_half[2 * (m - 1)];
    float wi = wa_half[2 * (m - 1) + 1];
    float rot_re = wr * odd_re - wi * odd_im;
    float rot_im = wr * odd_im + wi * odd_re;

    r[2 * m]      = even_re - rot_im;
    r[2 * m + 1]  = even_im + rot_re;
    r[2 * mc]     = even_re + rot_im;
    r[2 * mc + 1] = -even_im + rot_re;
  }

  fftpack_cfftb_work(plan->sub_cfft, r, w);
}

static void drfftb_rader_prime(const fftpack_drfft_plan *plan,
                               float * FFTPACK_RESTRICT r,
                               float * FFTPACK_RESTRICT w) {
  int n    = plan->n;
  int m    = n - 1;
  int half = m / 2;
  float *a_buf          = w;
  float *ch             = a_buf + m;
  const float *wa_m     = plan->wa_m;
  const float *rkern    = plan->rkern;
  const uint32_t *rperm = plan->rperm;

  float r0     = r[0];
  float w0_re  = r[1];
  float w0_im  = r[2];
  float re_sum = w0_re;
  a_buf[0]     = w0_re + w0_im;
  a_buf[half]  = w0_re - w0_im;

  for (int u = 1; u < half; u++) {
    int k_raw = n - (int)rperm[half - u];
    int k     = (k_raw <= half) ? k_raw : (n - k_raw);
    float wre = r[2 * k - 1];
    float wim = (k_raw <= half) ? r[2 * k] : -r[2 * k];
    re_sum += wre;
    a_buf[u]        = wre + wim;
    a_buf[u + half] = wre - wim;
  }

  drftf1(m, a_buf, ch, wa_m, plan->ifac_m, NULL, NULL, 0);

  a_buf[0] *= rkern[0];
  int i = 1;
#ifdef FFTPACK_HAS_AVX
  for (; i <= m - 9; i += 8) {
    v8f_storeu(a_buf + i,
        v8f_cmul_conj(v8f_loadu(a_buf + i), v8f_loadu(rkern + i)));
  }
#endif
#ifdef FFTPACK_HAS_SIMD
  for (; i <= m - 5; i += 4) {
    v4f_storeu(a_buf + i,
        v4f_cmul_conj(v4f_loadu(a_buf + i), v4f_loadu(rkern + i)));
  }
#endif
  for (; i <= m - 3; i += 2) {
    float ar = a_buf[i], ai = a_buf[i + 1];
    float kr = rkern[i], ki = rkern[i + 1];
    a_buf[i]     = ar * kr + ai * ki;
    a_buf[i + 1] = ai * kr - ar * ki;
  }
  a_buf[m - 1] *= rkern[m - 1];

  drftb1(m, a_buf, ch, wa_m, plan->ifac_m, NULL, NULL, 0);

  r[0] = r0 + 2.0f * re_sum;
  for (int v = 0; v < half; v++) {
    int j = (int)rperm[v];
    r[j]     = r0 + a_buf[v];
    r[n - j] = r0 + a_buf[v + half];
  }
}
#endif

FFTPACK_API void fftpack_drfftb_work(const fftpack_drfft_plan *plan,
                                     float *r, float *work) {
  if (plan == NULL || r == NULL || plan->n <= 1)
    return;
  if (work == NULL)
    return;

  float *w = fftpack_align32(work);
#ifndef FFTPACK_NO_BLUESTEIN
  switch (plan->mode) {
  case RFFT_MODE_EVEN_CONV:
    drfftb_even_bluestein(plan, r, w);
    return;
  case RFFT_MODE_ODD_RADER:
    drfftb_rader_prime(plan, r, w);
    return;
  case RFFT_MODE_ODD_BLUE:
    fftpack_real_blue_prime_bwd(&plan->primes[0], r, w);
    return;
  case RFFT_MODE_ODD_COMP: {
    float *conv_work = w + fftpack_round8((size_t)plan->n);
    drftb1(plan->n, r, w, plan->wa, plan->ifac, conv_work,
           plan->primes, plan->num_primes);
    return;
  }
  case RFFT_MODE_CLASSIC:
    break;
  }
#endif
  drftb1(plan->n, r, w, plan->wa, plan->ifac, NULL, NULL, 0);
}

FFTPACK_API void fftpack_drfftb(fftpack_drfft_plan *plan, float *r) {
  if (plan == NULL || !plan->has_work)
    return;
  fftpack_drfftb_work(plan, r, plan->work);
}

static inline void dcsqb1(int n, float *x, const float *w, float *xh,
                          const fftpack_drfft_plan *rfft) {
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

  fftpack_drfftb_work(rfft, x, xh);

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

FFTPACK_API void fftpack_dcosqb_work(const fftpack_dcosq_plan *plan,
                                     float *x, float *work) {
  if (plan == NULL || x == NULL || plan->n <= 0)
    return;

  if (plan->n == 1) {
    x[0] *= 4.0f;
    return;
  }

  if (plan->n == 2) {
    static const float tsqrt2 = 2.8284271247461900976033774484194f;
    float x1 = (x[0] + x[1]) * 4.0f;
    x[1] = tsqrt2 * (x[0] - x[1]);
    x[0] = x1;
    return;
  }

  if (work == NULL)
    return;
  float *xh = fftpack_align32(work);
  dcsqb1(plan->n, x, plan->cos_tab, xh, plan->rfft);
}

FFTPACK_API void fftpack_dcosqb(fftpack_dcosq_plan *plan, float *x) {
  if (plan == NULL || !plan->has_work)
    return;
  fftpack_dcosqb_work(plan, x, plan->work);
}
