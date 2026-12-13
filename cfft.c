/****************************************************************************
 *                                                                          *
 * THIS FILE IS PART OF THE FFTPACK-C99 LIBRARY SOURCE CODE.                *
 *                                                                          *
 ****************************************************************************

  file: cfft.c
  function: Complex fast discrete Fourier transforms and inverses
  notes: Goto-free C99 translation of Netlib FFTPACK cfft routines, modernized
         with opaque arena plans, const external-work execution, and O(n log n)
         hybrid 5-smooth Rader / Bluestein dispatch

 ****************************************************************************/

/* These Fourier routines are based on the routines of the same names from the
   NETLIB fftpack fortran library developed by Paul N. Swarztrauber at the
   National Center for Atmospheric Research in Boulder, CO USA.  They have been
   translated into standalone, goto-free C99 for FFTPACK-C99 with opaque arena
   plans and O(n log n) 5-smooth Rader and Bluestein support for large prime
   factors. */

/* As the original fortran library is public domain, the C routines in this file
   are hereby released into the public domain as well. */

#include <math.h>
#include <string.h>
#include "fft_internal.h"

struct fftpack_cfft_plan {
  int n;
  int has_work;
  int ifac[FFTPACK_IFAC_MAX];
  size_t work_floats;
  float *wa;
  float *work;
#ifndef FFTPACK_NO_BLUESTEIN
  int num_primes;
  int m_max;
  fftpack_prime_node_t *primes;
#endif
};

static const int cfft_ntryh[4] = { 3, 4, 2, 5 };

static void cfftf1(int n, float *c, float *ch, const float *wa,
                   const int *ifac, float *conv_work,
                   const void *primes_ptr, float isign);

static void cffti1_twiddles(int n, float *wa, const int *ifac) {
  static const double tpi = 6.28318530717958647692528676655900577;
  int nf = ifac[1];
  int nfm1 = nf - 1;
  if (nfm1 <= 0 || wa == NULL)
    return;

  double argh = tpi / (double)n;
  int i = 0;
  int l1 = 1;
  for (int k1 = 0; k1 < nfm1; k1++) {
    int ip = ifac[k1 + 2];
    int ld = 0;
    int l2 = l1 * ip;
    int ido = n / l2;
    int ipm = ip - 1;

    for (int j = 0; j < ipm; j++) {
      ld += l1;
      double argld = (double)ld * argh;
      for (int ii = 0; ii < ido; ii++) {
        double arg = (double)ii * argld;
        wa[i++] = (float)cos(arg);
        wa[i++] = (float)sin(arg);
      }
    }
    l1 = l2;
  }
}

#ifndef FFTPACK_NO_BLUESTEIN
static void cffti1(int n, float *wa, int *ifac) {
  fftpack_factor(n, ifac, cfft_ntryh);
  cffti1_twiddles(n, wa, ifac);
}
/*
 * Initializes half-chirp (ip + 1 floats: k = 0..(ip-1)/2, since odd prime
 * chirp satisfies chirp[ip - k] = -chirp[k]) and half-kernel_fft
 * (2 * (m/2 + 1) floats: l = 0..m/2, since even time kernel has even DFT
 * kernel_fft[m - l] = kernel_fft[l]).
 */
static void bluestein_init_node(fftpack_prime_node_t *node,
                                float *conv_scratch) {
  static const double pi = 3.14159265358979323846264338327950288;
  int ip   = node->ip;
  int m    = node->m;
  int half = (ip - 1) / 2;
  uint64_t two_p = (uint64_t)2 * (uint64_t)ip;
  float *chirp      = node->chirp;
  float *kernel_fft = node->kernel_fft;

  for (int k = 0; k <= half; k++) {
    uint64_t rem = ((uint64_t)k * (uint64_t)k) % two_p;
    double angle = -pi * (double)rem / (double)ip;
    chirp[2 * k]     = (float)cos(angle);
    chirp[2 * k + 1] = (float)sin(angle);
  }

  float *a_buf    = conv_scratch;
  float *inner_ch = a_buf + 2 * m;
  memset(a_buf, 0, (size_t)(2 * m) * sizeof(float));
  a_buf[0] = chirp[0];
  a_buf[1] = -chirp[1];
  for (int k = 1; k <= half; k++) {
    float re = chirp[2 * k];
    float im = -chirp[2 * k + 1];
    int kc = ip - k;
    a_buf[2 * k]            = re;
    a_buf[2 * k + 1]        = im;
    a_buf[2 * (m - k)]      = re;
    a_buf[2 * (m - k) + 1]  = im;
    a_buf[2 * kc]           = -re;
    a_buf[2 * kc + 1]       = -im;
    a_buf[2 * (m - kc)]     = -re;
    a_buf[2 * (m - kc) + 1] = -im;
  }

  cfftf1(m, a_buf, inner_ch, node->wa_m, node->ifac_m, NULL, NULL, -1.0f);

  float inv_m = 1.0f / (float)m;
  int kern_floats = 2 * (m / 2 + 1);
  for (int k = 0; k < kern_floats; k++) {
    kernel_fft[k] = a_buf[k] * inv_m;
  }
}

/*
 * Initializes 5-smooth Rader tables for odd prime ip (m = ip - 1):
 *   - perm (m / 2 uint32_t): native integer indices g^v mod ip (v = 0..m/2-1),
 *     exploiting g^{v + m/2} = ip - g^v (mod ip).
 *   - half kernel_fft (2 * (m/2 + 1) floats): 1/m-scaled DFT of exp(-2pi*i *
 *     g^{-w} / ip), exploiting K[m - r] = (-1)^r * conj(K[r]).
 */
static void rader_init_node(fftpack_prime_node_t *node, float *conv_scratch) {
  static const double tpi = 6.28318530717958647692528676655900577;
  int ip   = node->ip;
  int m    = node->m;
  int half = m / 2;
  int g    = fftpack_primitive_root_smooth5(ip);
  int ginv = fftpack_powmod(g, ip - 2, ip);

  int gv = 1;
  for (int v = 0; v < half; v++) {
    node->perm[v] = (uint32_t)gv;
    gv = (int)(((uint64_t)gv * (uint64_t)g) % (uint64_t)ip);
  }

  float *a_buf    = conv_scratch;
  float *inner_ch = a_buf + 2 * m;
  int gw = 1;
  for (int w = 0; w < half; w++) {
    double angle = -tpi * (double)gw / (double)ip;
    float re = (float)cos(angle);
    float im = (float)sin(angle);
    a_buf[2 * w]              = re;
    a_buf[2 * w + 1]          = im;
    a_buf[2 * (w + half)]     = re;
    a_buf[2 * (w + half) + 1] = -im;
    gw = (int)(((uint64_t)gw * (uint64_t)ginv) % (uint64_t)ip);
  }

  cfftf1(m, a_buf, inner_ch, node->wa_m, node->ifac_m, NULL, NULL, -1.0f);

  float inv_m = 1.0f / (float)m;
  int kern_floats = 2 * (half + 1);
  for (int k = 0; k < kern_floats; k++) {
    node->kernel_fft[k] = a_buf[k] * inv_m;
  }
  /* Exact analytical DC sum of non-trivial p-th roots (-1) and Nyquist axis */
  node->kernel_fft[0] = -inv_m;
  node->kernel_fft[1] = 0.0f;
  if ((half & 1) == 0) {
    node->kernel_fft[2 * half + 1] = 0.0f;
  } else {
    node->kernel_fft[2 * half] = 0.0f;
  }
}

void fftpack_init_prime_nodes(fftpack_prime_node_t *nodes, int num_primes,
                              float *conv_scratch) {
  for (int i = 0; i < num_primes; i++) {
    cffti1(nodes[i].m, nodes[i].wa_m, nodes[i].ifac_m);
    if (nodes[i].is_rader) {
      rader_init_node(&nodes[i], conv_scratch);
    } else {
      bluestein_init_node(&nodes[i], conv_scratch);
    }
  }
}
#endif

fftpack_cfft_plan *fftpack_cfft_carve(int n, fftpack_arena_t *c,
                                      size_t *raw_work_out,
                                      size_t *init_work_out) {
  fftpack_cfft_plan *plan = (fftpack_cfft_plan *)fftpack_arena_alloc(
      c, 1u, sizeof(fftpack_cfft_plan), FFTPACK_PLAN_ALIGN);

  if (n == 1) {
    *raw_work_out  = 0u;
    *init_work_out = 0u;
    if (plan != NULL) {
      plan->n           = 1;
      plan->has_work    = 0;
      plan->ifac[0]     = 1;
      plan->ifac[1]     = 0;
      plan->work_floats = 1u;
      plan->wa          = NULL;
      plan->work        = NULL;
#ifndef FFTPACK_NO_BLUESTEIN
      plan->num_primes  = 0;
      plan->m_max       = 0;
      plan->primes      = NULL;
#endif
    }
    return plan;
  }

  int ifac_tmp[FFTPACK_IFAC_MAX];
  fftpack_factor(n, ifac_tmp, cfft_ntryh);
  int nf = ifac_tmp[1];

#ifndef FFTPACK_NO_BLUESTEIN
  int m_max = 0;
  int p_max = fftpack_bluestein_max_prime(ifac_tmp);
  int num_primes = fftpack_count_conv_primes(ifac_tmp, &m_max);
  fftpack_prime_node_t *primes =
      fftpack_layout_prime_nodes(c, ifac_tmp, num_primes);

  size_t wa_floats = 2u * (size_t)n;
  size_t raw_work  = 2u * (size_t)n;
  size_t init_work = 0u;
  if (num_primes > 0) {
    size_t ch_floats = (nf == 1) ? 0u : fftpack_round8(2u * (size_t)n);
    wa_floats = (nf == 1) ? 0u : (2u * (size_t)(n - p_max));
    raw_work  = ch_floats + 4u * (size_t)m_max;
    init_work = 4u * (size_t)m_max;
  }
#else
  (void)nf;
  size_t wa_floats = 2u * (size_t)n;
  size_t raw_work  = 2u * (size_t)n;
  size_t init_work = 0u;
#endif

  float *wa = (float *)fftpack_arena_alloc(c, wa_floats, sizeof(float), 32u);

  *raw_work_out  = raw_work;
  *init_work_out = init_work;
  if (plan != NULL) {
    plan->n        = n;
    plan->has_work = 0;
    memcpy(plan->ifac, ifac_tmp, sizeof(ifac_tmp));
    plan->work_floats = raw_work + 8u;
    plan->wa          = wa;
    plan->work        = NULL;
#ifndef FFTPACK_NO_BLUESTEIN
    plan->num_primes  = num_primes;
    plan->m_max       = m_max;
    plan->primes      = primes;
#endif
  }
  return plan;
}

void fftpack_cfft_populate(fftpack_cfft_plan *plan, float *init_work) {
  if (plan == NULL || plan->n <= 1)
    return;
  cffti1_twiddles(plan->n, plan->wa, plan->ifac);
#ifndef FFTPACK_NO_BLUESTEIN
  if (plan->num_primes > 0) {
    fftpack_init_prime_nodes(plan->primes, plan->num_primes, init_work);
  }
#else
  (void)init_work;
#endif
}

static size_t cfft_plan_bytes_impl(int n, int with_work) {
  if (n <= 0 || n > FFTPACK_MAX_N)
    return 0u;
  fftpack_arena_t c;
  fftpack_arena_init(&c, NULL);
  size_t raw_work = 0u, init_work = 0u;
  (void)fftpack_cfft_carve(n, &c, &raw_work, &init_work);
  (void)fftpack_arena_carve_work(&c, with_work, raw_work, init_work, NULL);
  return c.overflow ? 0u : c.offset;
}

static fftpack_cfft_plan *cffti_impl(int n, void *mem, int with_work) {
  if (n <= 0 || n > FFTPACK_MAX_N || !fftpack_mem_is_aligned(mem))
    return NULL;
  fftpack_arena_t c;
  fftpack_arena_init(&c, mem);
  size_t raw_work = 0u, init_work = 0u;
  fftpack_cfft_plan *plan = fftpack_cfft_carve(n, &c, &raw_work, &init_work);
  float *arena_scratch = fftpack_arena_carve_work(
      &c, with_work, raw_work, init_work, &plan->work);
  if (c.overflow)
    return NULL;
  plan->has_work = with_work;

  float stack_buf[FFTPACK_INIT_STACK_FLOATS + 8];
  float *init_buf = (arena_scratch != NULL)
                        ? arena_scratch
                        : fftpack_align32(stack_buf);
  fftpack_cfft_populate(plan, init_buf);
  return plan;
}

FFTPACK_API size_t fftpack_cfft_plan_bytes(int n) {
  return cfft_plan_bytes_impl(n, 1);
}

FFTPACK_API size_t fftpack_cfft_plan_bytes_no_work(int n) {
  return cfft_plan_bytes_impl(n, 0);
}

FFTPACK_API size_t fftpack_cfft_work_len(const fftpack_cfft_plan *plan) {
  return (plan != NULL) ? plan->work_floats : 0u;
}

FFTPACK_API fftpack_cfft_plan *fftpack_cffti(int n, void *mem) {
  return cffti_impl(n, mem, 1);
}

FFTPACK_API fftpack_cfft_plan *fftpack_cffti_no_work(int n, void *mem) {
  return cffti_impl(n, mem, 0);
}

/* ==========================================================================
 * Direction-specialized Stockham complex radix-2, 3, 4, 5 passes.
 * Specializing on compile-time ISIGN (-1.0f / +1.0f) eliminates runtime
 * branch/sign-mask overhead inside inner SIMD loops.
 * Note: parameter `ido` in pass2..pass5, passg, and passg_bluestein is
 * `idot = 2 * (n / l2)` floats (interleaved [re, im] pairs, so ido == 2 is
 * the 1-complex-element base case).
 * ========================================================================== */

#ifdef FFTPACK_HAS_AVX
#  define CFFT_AVX_PASS2_IDO2 \
    for (; k <= l1 - 4; k += 4) { \
      v8f c0, c1; \
      v8f_deinterleave_c2(cc + k * 4, &c0, &c1); \
      v8f_storeu(ch + k * 2,      v8f_add(c0, c1)); \
      v8f_storeu(ch + k * 2 + t0, v8f_sub(c0, c1)); \
    }
#  define CFFT_AVX_PASS2_GEN(CMUL, CMUL8) \
    if (ido >= 12 && (((uintptr_t)(h0) & 31u) == 16u)) { \
      v4f a0   = v4f_loadu(c0); \
      v4f a1   = v4f_loadu(c1); \
      v4f w1   = v4f_loadu(wa1); \
      v4f diff = v4f_sub(a0, a1); \
      v4f_storeu(h0, v4f_add(a0, a1)); \
      v4f_storeu(h1, CMUL(diff, w1)); \
      i = 4; \
    } \
    for (; i <= ido - 8; i += 8) { \
      v8f a0   = v8f_loadu(c0 + i); \
      v8f a1   = v8f_loadu(c1 + i); \
      v8f w1   = v8f_loadu(wa1 + i); \
      v8f diff = v8f_sub(a0, a1); \
      v8f_storeu(h0 + i, v8f_add(a0, a1)); \
      v8f_storeu(h1 + i, CMUL8(diff, w1)); \
    }
#else
#  define CFFT_AVX_PASS2_IDO2
#  define CFFT_AVX_PASS2_GEN(CMUL, CMUL8)
#endif

#ifdef FFTPACK_HAS_SIMD
#  define CFFT_SIMD_PASS2_IDO2 \
    CFFT_AVX_PASS2_IDO2 \
    for (; k <= l1 - 2; k += 2) { \
      const float *p = cc + k * 4; \
      v4f v0 = v4f_loadu(p); \
      v4f v1 = v4f_loadu(p + 4); \
      v4f c0 = v4f_lo_lo(v0, v1); \
      v4f c1 = v4f_hi_hi(v0, v1); \
      v4f_storeu(ch + k * 2,      v4f_add(c0, c1)); \
      v4f_storeu(ch + k * 2 + t0, v4f_sub(c0, c1)); \
    }
#  define CFFT_SIMD_PASS2_GEN(CMUL, CMUL8) \
    CFFT_AVX_PASS2_GEN(CMUL, CMUL8) \
    for (; i <= ido - 4; i += 4) { \
      v4f a0   = v4f_loadu(c0 + i); \
      v4f a1   = v4f_loadu(c1 + i); \
      v4f w1   = v4f_loadu(wa1 + i); \
      v4f diff = v4f_sub(a0, a1); \
      v4f_storeu(h0 + i, v4f_add(a0, a1)); \
      v4f_storeu(h1 + i, CMUL(diff, w1)); \
    }
#else
#  define CFFT_SIMD_PASS2_IDO2
#  define CFFT_SIMD_PASS2_GEN(CMUL, CMUL8)
#endif

/* C row-major cc[l1][2][ido] -> ch[2][l1][ido] (ido = 2 * (n / l2) floats) */
#define DEFINE_PASS2(NAME, ISIGN, CMUL, CMUL8) \
static void NAME(int ido, int l1, const float * FFTPACK_RESTRICT cc, \
                 float * FFTPACK_RESTRICT ch, \
                 const float * FFTPACK_RESTRICT wa1) { \
  int i, k; \
  int t0 = l1 * ido; \
  int c_step = 2 * ido; \
  int h_step = ido; \
  if (ido == 2) { \
    k = 0; \
    CFFT_SIMD_PASS2_IDO2 \
    for (; k < l1; k++) { \
      const float *c0 = cc + k * c_step; \
      const float *c1 = c0 + ido; \
      float *h0 = ch + k * h_step; \
      float *h1 = h0 + t0; \
      h0[0] = c0[0] + c1[0]; \
      h1[0] = c0[0] - c1[0]; \
      h0[1] = c0[1] + c1[1]; \
      h1[1] = c0[1] - c1[1]; \
    } \
    return; \
  } \
  for (k = 0; k < l1; k++) { \
    const float *c0 = cc + k * c_step; \
    const float *c1 = c0 + ido; \
    float *h0 = ch + k * h_step; \
    float *h1 = h0 + t0; \
    i = 0; \
    CFFT_SIMD_PASS2_GEN(CMUL, CMUL8) \
    for (; i < ido; i += 2) { \
      float tr2 = c0[i] - c1[i]; \
      float ti2 = c0[i + 1] - c1[i + 1]; \
      h0[i]     = c0[i] + c1[i]; \
      h0[i + 1] = c0[i + 1] + c1[i + 1]; \
      h1[i]     = wa1[i] * tr2 - (ISIGN) * wa1[i + 1] * ti2; \
      h1[i + 1] = wa1[i] * ti2 + (ISIGN) * wa1[i + 1] * tr2; \
    } \
  } \
}

DEFINE_PASS2(pass2_fwd, -1.0f, v4f_cmul_conj, v8f_cmul_conj)
DEFINE_PASS2(pass2_bwd, +1.0f, v4f_cmul,      v8f_cmul)

#ifdef FFTPACK_HAS_AVX
#  define CFFT_AVX_PASS3_GEN_DECL \
    v8f vtaur8 = v8f_set1(taur); \
    v8f vtaui8 = v8f_set1(taui);
#  define CFFT_AVX_PASS3_GEN(CMUL8, MUL_NEG_I8) \
    for (; i <= ido - 8; i += 8) { \
      v8f a0 = v8f_loadu(c0 + i); \
      v8f a1 = v8f_loadu(c1 + i); \
      v8f a2 = v8f_loadu(c2 + i); \
      v8f s12 = v8f_add(a1, a2); \
      v8f c2v = v8f_fmadd(vtaur8, s12, a0); \
      v8f c3v = MUL_NEG_I8(v8f_mul(vtaui8, v8f_sub(a1, a2))); \
      v8f_storeu(h0 + i, v8f_add(a0, s12)); \
      v8f_storeu(h1 + i, CMUL8(v8f_add(c2v, c3v), v8f_loadu(wa1 + i))); \
      v8f_storeu(h2 + i, CMUL8(v8f_sub(c2v, c3v), v8f_loadu(wa2 + i))); \
    }
#else
#  define CFFT_AVX_PASS3_GEN_DECL
#  define CFFT_AVX_PASS3_GEN(CMUL8, MUL_NEG_I8)
#endif

#ifdef FFTPACK_HAS_SIMD
#  define CFFT_SIMD_PASS3_IDO2(MUL_NEG_I) \
    { \
      v4f vtaur = v4f_set1(taur); \
      v4f vtaui = v4f_set1(taui); \
      for (; k <= l1 - 2; k += 2) { \
        const float *p = cc + k * 6; \
        v4f v0 = v4f_loadu(p); \
        v4f v1 = v4f_loadu(p + 4); \
        v4f v2 = v4f_loadu(p + 8); \
        v4f a0 = v4f_lo_hi(v0, v1); \
        v4f a1 = v4f_hi_lo(v0, v2); \
        v4f a2 = v4f_lo_hi(v1, v2); \
        v4f s12 = v4f_add(a1, a2); \
        v4f c2v = v4f_fmadd(vtaur, s12, a0); \
        v4f c3v = MUL_NEG_I(v4f_mul(vtaui, v4f_sub(a1, a2))); \
        float *hp = ch + k * 2; \
        v4f_storeu(hp,          v4f_add(a0, s12)); \
        v4f_storeu(hp + t0,     v4f_add(c2v, c3v)); \
        v4f_storeu(hp + 2 * t0, v4f_sub(c2v, c3v)); \
      } \
    }
#  define CFFT_SIMD_PASS3_GEN_DECL \
    CFFT_AVX_PASS3_GEN_DECL \
    v4f vtaur = v4f_set1(taur); \
    v4f vtaui = v4f_set1(taui);
#  define CFFT_SIMD_PASS3_GEN(CMUL, MUL_NEG_I, CMUL8, MUL_NEG_I8) \
    CFFT_AVX_PASS3_GEN(CMUL8, MUL_NEG_I8) \
    for (; i <= ido - 4; i += 4) { \
      v4f a0 = v4f_loadu(c0 + i); \
      v4f a1 = v4f_loadu(c1 + i); \
      v4f a2 = v4f_loadu(c2 + i); \
      v4f s12 = v4f_add(a1, a2); \
      v4f c2v = v4f_fmadd(vtaur, s12, a0); \
      v4f c3v = MUL_NEG_I(v4f_mul(vtaui, v4f_sub(a1, a2))); \
      v4f_storeu(h0 + i, v4f_add(a0, s12)); \
      v4f_storeu(h1 + i, CMUL(v4f_add(c2v, c3v), v4f_loadu(wa1 + i))); \
      v4f_storeu(h2 + i, CMUL(v4f_sub(c2v, c3v), v4f_loadu(wa2 + i))); \
    }
#else
#  define CFFT_SIMD_PASS3_IDO2(MUL_NEG_I)
#  define CFFT_SIMD_PASS3_GEN_DECL
#  define CFFT_SIMD_PASS3_GEN(CMUL, MUL_NEG_I, CMUL8, MUL_NEG_I8)
#endif

/* C row-major cc[l1][3][ido] -> ch[3][l1][ido] (ido = 2 * (n / l2) floats) */
#define DEFINE_PASS3(NAME, ISIGN, CMUL, MUL_NEG_I, CMUL8, MUL_NEG_I8) \
static void NAME(int ido, int l1, const float * FFTPACK_RESTRICT cc, \
                 float * FFTPACK_RESTRICT ch, \
                 const float * FFTPACK_RESTRICT wa1, \
                 const float * FFTPACK_RESTRICT wa2) { \
  static const float taur = -0.5f; \
  static const float taui = 0.86602540378443864676372317075293618f; \
  int i, k; \
  int t0 = l1 * ido; \
  int c_step = 3 * ido; \
  int h_step = ido; \
  if (ido == 2) { \
    k = 0; \
    CFFT_SIMD_PASS3_IDO2(MUL_NEG_I) \
    for (; k < l1; k++) { \
      const float *c0 = cc + k * c_step; \
      const float *c1 = c0 + ido; \
      const float *c2 = c1 + ido; \
      float *h0 = ch + k * h_step; \
      float *h1 = h0 + t0; \
      float *h2 = h1 + t0; \
      float tr2 = c1[0] + c2[0]; \
      float cr2 = c0[0] + taur * tr2; \
      float ti2 = c1[1] + c2[1]; \
      float ci2 = c0[1] + taur * ti2; \
      float cr3 = (ISIGN) * taui * (c1[0] - c2[0]); \
      float ci3 = (ISIGN) * taui * (c1[1] - c2[1]); \
      h0[0] = c0[0] + tr2; \
      h0[1] = c0[1] + ti2; \
      h1[0] = cr2 - ci3; \
      h1[1] = ci2 + cr3; \
      h2[0] = cr2 + ci3; \
      h2[1] = ci2 - cr3; \
    } \
    return; \
  } \
  { \
    CFFT_SIMD_PASS3_GEN_DECL \
    for (k = 0; k < l1; k++) { \
      const float *c0 = cc + k * c_step; \
      const float *c1 = c0 + ido; \
      const float *c2 = c1 + ido; \
      float *h0 = ch + k * h_step; \
      float *h1 = h0 + t0; \
      float *h2 = h1 + t0; \
      i = 0; \
      CFFT_SIMD_PASS3_GEN(CMUL, MUL_NEG_I, CMUL8, MUL_NEG_I8) \
      for (; i < ido; i += 2) { \
        float tr2 = c1[i] + c2[i]; \
        float cr2 = c0[i] + taur * tr2; \
        float ti2 = c1[i + 1] + c2[i + 1]; \
        float ci2 = c0[i + 1] + taur * ti2; \
        float cr3 = (ISIGN) * taui * (c1[i] - c2[i]); \
        float ci3 = (ISIGN) * taui * (c1[i + 1] - c2[i + 1]); \
        float dr2 = cr2 - ci3; \
        float dr3 = cr2 + ci3; \
        float di2 = ci2 + cr3; \
        float di3 = ci2 - cr3; \
        h0[i]     = c0[i] + tr2; \
        h0[i + 1] = c0[i + 1] + ti2; \
        h1[i]     = wa1[i] * dr2 - (ISIGN) * wa1[i + 1] * di2; \
        h1[i + 1] = wa1[i] * di2 + (ISIGN) * wa1[i + 1] * dr2; \
        h2[i]     = wa2[i] * dr3 - (ISIGN) * wa2[i + 1] * di3; \
        h2[i + 1] = wa2[i] * di3 + (ISIGN) * wa2[i + 1] * dr3; \
      } \
    } \
  } \
}

DEFINE_PASS3(pass3_fwd, -1.0f, v4f_cmul_conj, v4f_mul_neg_i_neg,
             v8f_cmul_conj, v8f_mul_neg_i_neg)
DEFINE_PASS3(pass3_bwd, +1.0f, v4f_cmul,      v4f_mul_neg_i_pos,
             v8f_cmul,      v8f_mul_neg_i_pos)

#ifdef FFTPACK_HAS_AVX
#  define CFFT_AVX_PASS4_IDO2(MUL_NEG_I8) \
    for (; k <= l1 - 4; k += 4) { \
      v8f a0, a1, a2, a3; \
      v8f_deinterleave_c4(cc + k * 8, &a0, &a1, &a2, &a3); \
      v8f t2 = v8f_add(a0, a2); \
      v8f t1 = v8f_sub(a0, a2); \
      v8f t3 = v8f_add(a1, a3); \
      v8f t4 = MUL_NEG_I8(v8f_sub(a1, a3)); \
      float *hp = ch + k * 2; \
      v8f_storeu(hp,          v8f_add(t2, t3)); \
      v8f_storeu(hp + t0,     v8f_add(t1, t4)); \
      v8f_storeu(hp + 2 * t0, v8f_sub(t2, t3)); \
      v8f_storeu(hp + 3 * t0, v8f_sub(t1, t4)); \
    }
#  define CFFT_AVX_PASS4_GEN(CMUL, MUL_NEG_I, CMUL8, MUL_NEG_I8) \
    if (ido >= 12 && (((uintptr_t)(h0) & 31u) == 16u)) { \
      v4f a0 = v4f_loadu(c0); \
      v4f a1 = v4f_loadu(c1); \
      v4f a2 = v4f_loadu(c2); \
      v4f a3 = v4f_loadu(c3); \
      v4f t2 = v4f_add(a0, a2); \
      v4f t1 = v4f_sub(a0, a2); \
      v4f t3 = v4f_add(a1, a3); \
      v4f t4 = MUL_NEG_I(v4f_sub(a1, a3)); \
      v4f_storeu(h0, v4f_add(t2, t3)); \
      v4f_storeu(h1, CMUL(v4f_add(t1, t4), v4f_loadu(wa1))); \
      v4f_storeu(h2, CMUL(v4f_sub(t2, t3), v4f_loadu(wa2))); \
      v4f_storeu(h3, CMUL(v4f_sub(t1, t4), v4f_loadu(wa3))); \
      i = 4; \
    } \
    for (; i <= ido - 8; i += 8) { \
      v8f a0 = v8f_loadu(c0 + i); \
      v8f a1 = v8f_loadu(c1 + i); \
      v8f a2 = v8f_loadu(c2 + i); \
      v8f a3 = v8f_loadu(c3 + i); \
      v8f t2 = v8f_add(a0, a2); \
      v8f t1 = v8f_sub(a0, a2); \
      v8f t3 = v8f_add(a1, a3); \
      v8f t4 = MUL_NEG_I8(v8f_sub(a1, a3)); \
      v8f_storeu(h0 + i, v8f_add(t2, t3)); \
      v8f_storeu(h1 + i, CMUL8(v8f_add(t1, t4), v8f_loadu(wa1 + i))); \
      v8f_storeu(h2 + i, CMUL8(v8f_sub(t2, t3), v8f_loadu(wa2 + i))); \
      v8f_storeu(h3 + i, CMUL8(v8f_sub(t1, t4), v8f_loadu(wa3 + i))); \
    }
#else
#  define CFFT_AVX_PASS4_IDO2(MUL_NEG_I8)
#  define CFFT_AVX_PASS4_GEN(CMUL, MUL_NEG_I, CMUL8, MUL_NEG_I8)
#endif

#ifdef FFTPACK_HAS_SIMD
#  define CFFT_SIMD_PASS4_IDO2(MUL_NEG_I, MUL_NEG_I8) \
    CFFT_AVX_PASS4_IDO2(MUL_NEG_I8) \
    for (; k <= l1 - 2; k += 2) { \
      const float *p = cc + k * 8; \
      v4f v0 = v4f_loadu(p); \
      v4f v1 = v4f_loadu(p + 4); \
      v4f v2 = v4f_loadu(p + 8); \
      v4f v3 = v4f_loadu(p + 12); \
      v4f a0 = v4f_lo_lo(v0, v2); \
      v4f a1 = v4f_hi_hi(v0, v2); \
      v4f a2 = v4f_lo_lo(v1, v3); \
      v4f a3 = v4f_hi_hi(v1, v3); \
      v4f t2 = v4f_add(a0, a2); \
      v4f t1 = v4f_sub(a0, a2); \
      v4f t3 = v4f_add(a1, a3); \
      v4f t4 = MUL_NEG_I(v4f_sub(a1, a3)); \
      float *hp = ch + k * 2; \
      v4f_storeu(hp,          v4f_add(t2, t3)); \
      v4f_storeu(hp + t0,     v4f_add(t1, t4)); \
      v4f_storeu(hp + 2 * t0, v4f_sub(t2, t3)); \
      v4f_storeu(hp + 3 * t0, v4f_sub(t1, t4)); \
    }
#  define CFFT_SIMD_PASS4_GEN(CMUL, MUL_NEG_I, CMUL8, MUL_NEG_I8) \
    CFFT_AVX_PASS4_GEN(CMUL, MUL_NEG_I, CMUL8, MUL_NEG_I8) \
    for (; i <= ido - 4; i += 4) { \
      v4f a0 = v4f_loadu(c0 + i); \
      v4f a1 = v4f_loadu(c1 + i); \
      v4f a2 = v4f_loadu(c2 + i); \
      v4f a3 = v4f_loadu(c3 + i); \
      v4f t2 = v4f_add(a0, a2); \
      v4f t1 = v4f_sub(a0, a2); \
      v4f t3 = v4f_add(a1, a3); \
      v4f t4 = MUL_NEG_I(v4f_sub(a1, a3)); \
      v4f_storeu(h0 + i, v4f_add(t2, t3)); \
      v4f_storeu(h1 + i, CMUL(v4f_add(t1, t4), v4f_loadu(wa1 + i))); \
      v4f_storeu(h2 + i, CMUL(v4f_sub(t2, t3), v4f_loadu(wa2 + i))); \
      v4f_storeu(h3 + i, CMUL(v4f_sub(t1, t4), v4f_loadu(wa3 + i))); \
    }
#else
#  define CFFT_SIMD_PASS4_IDO2(MUL_NEG_I, MUL_NEG_I8)
#  define CFFT_SIMD_PASS4_GEN(CMUL, MUL_NEG_I, CMUL8, MUL_NEG_I8)
#endif

/* C row-major cc[l1][4][ido] -> ch[4][l1][ido] (ido = 2 * (n / l2) floats) */
#define DEFINE_PASS4(NAME, ISIGN, CMUL, MUL_NEG_I, CMUL8, MUL_NEG_I8) \
static void NAME(int ido, int l1, const float * FFTPACK_RESTRICT cc, \
                 float * FFTPACK_RESTRICT ch, \
                 const float * FFTPACK_RESTRICT wa1, \
                 const float * FFTPACK_RESTRICT wa2, \
                 const float * FFTPACK_RESTRICT wa3) { \
  int i, k; \
  int t0 = l1 * ido; \
  int c_step = 4 * ido; \
  int h_step = ido; \
  if (ido == 2) { \
    k = 0; \
    CFFT_SIMD_PASS4_IDO2(MUL_NEG_I, MUL_NEG_I8) \
    for (; k < l1; k++) { \
      const float *c0 = cc + k * c_step; \
      const float *c1 = c0 + ido; \
      const float *c2 = c1 + ido; \
      const float *c3 = c2 + ido; \
      float *h0 = ch + k * h_step; \
      float *h1 = h0 + t0; \
      float *h2 = h1 + t0; \
      float *h3 = h2 + t0; \
      float ti1 = c0[1] - c2[1]; \
      float ti2 = c0[1] + c2[1]; \
      float tr4 = (ISIGN) * (c3[1] - c1[1]); \
      float ti3 = c1[1] + c3[1]; \
      float tr1 = c0[0] - c2[0]; \
      float tr2 = c0[0] + c2[0]; \
      float ti4 = (ISIGN) * (c1[0] - c3[0]); \
      float tr3 = c1[0] + c3[0]; \
      h0[0] = tr2 + tr3; \
      h2[0] = tr2 - tr3; \
      h0[1] = ti2 + ti3; \
      h2[1] = ti2 - ti3; \
      h1[0] = tr1 + tr4; \
      h3[0] = tr1 - tr4; \
      h1[1] = ti1 + ti4; \
      h3[1] = ti1 - ti4; \
    } \
    return; \
  } \
  for (k = 0; k < l1; k++) { \
    const float *c0 = cc + k * c_step; \
    const float *c1 = c0 + ido; \
    const float *c2 = c1 + ido; \
    const float *c3 = c2 + ido; \
    float *h0 = ch + k * h_step; \
    float *h1 = h0 + t0; \
    float *h2 = h1 + t0; \
    float *h3 = h2 + t0; \
    i = 0; \
    CFFT_SIMD_PASS4_GEN(CMUL, MUL_NEG_I, CMUL8, MUL_NEG_I8) \
    for (; i < ido; i += 2) { \
      float ti1 = c0[i + 1] - c2[i + 1]; \
      float ti2 = c0[i + 1] + c2[i + 1]; \
      float ti3 = c1[i + 1] + c3[i + 1]; \
      float tr4 = (ISIGN) * (c3[i + 1] - c1[i + 1]); \
      float tr1 = c0[i] - c2[i]; \
      float tr2 = c0[i] + c2[i]; \
      float ti4 = (ISIGN) * (c1[i] - c3[i]); \
      float tr3 = c1[i] + c3[i]; \
      float cr3 = tr2 - tr3; \
      float ci3 = ti2 - ti3; \
      float cr2 = tr1 + tr4; \
      float cr4 = tr1 - tr4; \
      float ci2 = ti1 + ti4; \
      float ci4 = ti1 - ti4; \
      h0[i]     = tr2 + tr3; \
      h0[i + 1] = ti2 + ti3; \
      h1[i]     = wa1[i] * cr2 - (ISIGN) * wa1[i + 1] * ci2; \
      h1[i + 1] = wa1[i] * ci2 + (ISIGN) * wa1[i + 1] * cr2; \
      h2[i]     = wa2[i] * cr3 - (ISIGN) * wa2[i + 1] * ci3; \
      h2[i + 1] = wa2[i] * ci3 + (ISIGN) * wa2[i + 1] * cr3; \
      h3[i]     = wa3[i] * cr4 - (ISIGN) * wa3[i + 1] * ci4; \
      h3[i + 1] = wa3[i] * ci4 + (ISIGN) * wa3[i + 1] * cr4; \
    } \
  } \
}

DEFINE_PASS4(pass4_fwd, -1.0f, v4f_cmul_conj, v4f_mul_neg_i_neg,
             v8f_cmul_conj, v8f_mul_neg_i_neg)
DEFINE_PASS4(pass4_bwd, +1.0f, v4f_cmul,      v4f_mul_neg_i_pos,
             v8f_cmul,      v8f_mul_neg_i_pos)

#ifdef FFTPACK_HAS_AVX
#  define CFFT_AVX_PASS5_GEN_DECL \
    v8f vtr11_8 = v8f_set1(tr11); \
    v8f vti11_8 = v8f_set1(ti11); \
    v8f vtr12_8 = v8f_set1(tr12); \
    v8f vti12_8 = v8f_set1(ti12);
#  define CFFT_AVX_PASS5_GEN(CMUL8, MUL_NEG_I8) \
    for (; i <= ido - 8; i += 8) { \
      v8f a0  = v8f_loadu(c0 + i); \
      v8f a1  = v8f_loadu(c1 + i); \
      v8f a4  = v8f_loadu(c4 + i); \
      v8f s14 = v8f_add(a1, a4); \
      v8f d14 = v8f_sub(a1, a4); \
      v8f a2  = v8f_loadu(c2 + i); \
      v8f a3  = v8f_loadu(c3 + i); \
      v8f s23 = v8f_add(a2, a3); \
      v8f d23 = v8f_sub(a2, a3); \
      v8f_storeu(h0 + i, v8f_add(a0, v8f_add(s14, s23))); \
      v8f c2v = v8f_fmadd(vtr12_8, s23, v8f_fmadd(vtr11_8, s14, a0)); \
      v8f c5v = MUL_NEG_I8(v8f_fmadd(vti12_8, d23, v8f_mul(vti11_8, d14))); \
      v8f_storeu(h1 + i, CMUL8(v8f_add(c2v, c5v), v8f_loadu(wa1 + i))); \
      v8f_storeu(h4 + i, CMUL8(v8f_sub(c2v, c5v), v8f_loadu(wa4 + i))); \
      v8f c3v = v8f_fmadd(vtr11_8, s23, v8f_fmadd(vtr12_8, s14, a0)); \
      v8f c4v = MUL_NEG_I8(v8f_fnmadd(vti11_8, d23, v8f_mul(vti12_8, d14))); \
      v8f_storeu(h2 + i, CMUL8(v8f_add(c3v, c4v), v8f_loadu(wa2 + i))); \
      v8f_storeu(h3 + i, CMUL8(v8f_sub(c3v, c4v), v8f_loadu(wa3 + i))); \
    }
#else
#  define CFFT_AVX_PASS5_GEN_DECL
#  define CFFT_AVX_PASS5_GEN(CMUL8, MUL_NEG_I8)
#endif

#ifdef FFTPACK_HAS_SIMD
#  define CFFT_SIMD_PASS5_IDO2(MUL_NEG_I) \
    { \
      v4f vtr11 = v4f_set1(tr11); \
      v4f vti11 = v4f_set1(ti11); \
      v4f vtr12 = v4f_set1(tr12); \
      v4f vti12 = v4f_set1(ti12); \
      for (; k <= l1 - 2; k += 2) { \
        const float *p = cc + k * 10; \
        v4f v0 = v4f_loadu(p); \
        v4f v1 = v4f_loadu(p + 4); \
        v4f v2 = v4f_loadu(p + 8); \
        v4f v3 = v4f_loadu(p + 12); \
        v4f v4 = v4f_loadu(p + 16); \
        v4f a0 = v4f_lo_hi(v0, v2); \
        v4f a1 = v4f_hi_lo(v0, v3); \
        v4f a2 = v4f_lo_hi(v1, v3); \
        v4f a3 = v4f_hi_lo(v1, v4); \
        v4f a4 = v4f_lo_hi(v2, v4); \
        v4f s14 = v4f_add(a1, a4); \
        v4f d14 = v4f_sub(a1, a4); \
        v4f s23 = v4f_add(a2, a3); \
        v4f d23 = v4f_sub(a2, a3); \
        float *hp = ch + k * 2; \
        v4f_storeu(hp, v4f_add(a0, v4f_add(s14, s23))); \
        v4f c2v = v4f_fmadd(vtr12, s23, v4f_fmadd(vtr11, s14, a0)); \
        v4f c5v = MUL_NEG_I(v4f_fmadd(vti12, d23, v4f_mul(vti11, d14))); \
        v4f_storeu(hp + t0,     v4f_add(c2v, c5v)); \
        v4f_storeu(hp + 4 * t0, v4f_sub(c2v, c5v)); \
        v4f c3v = v4f_fmadd(vtr11, s23, v4f_fmadd(vtr12, s14, a0)); \
        v4f c4v = MUL_NEG_I(v4f_fnmadd(vti11, d23, v4f_mul(vti12, d14))); \
        v4f_storeu(hp + 2 * t0, v4f_add(c3v, c4v)); \
        v4f_storeu(hp + 3 * t0, v4f_sub(c3v, c4v)); \
      } \
    }
#  define CFFT_SIMD_PASS5_GEN_DECL \
    CFFT_AVX_PASS5_GEN_DECL \
    v4f vtr11 = v4f_set1(tr11); \
    v4f vti11 = v4f_set1(ti11); \
    v4f vtr12 = v4f_set1(tr12); \
    v4f vti12 = v4f_set1(ti12);
#  define CFFT_SIMD_PASS5_GEN(CMUL, MUL_NEG_I, CMUL8, MUL_NEG_I8) \
    CFFT_AVX_PASS5_GEN(CMUL8, MUL_NEG_I8) \
    for (; i <= ido - 4; i += 4) { \
      v4f a0  = v4f_loadu(c0 + i); \
      v4f a1  = v4f_loadu(c1 + i); \
      v4f a4  = v4f_loadu(c4 + i); \
      v4f s14 = v4f_add(a1, a4); \
      v4f d14 = v4f_sub(a1, a4); \
      v4f a2  = v4f_loadu(c2 + i); \
      v4f a3  = v4f_loadu(c3 + i); \
      v4f s23 = v4f_add(a2, a3); \
      v4f d23 = v4f_sub(a2, a3); \
      v4f_storeu(h0 + i, v4f_add(a0, v4f_add(s14, s23))); \
      v4f c2v = v4f_fmadd(vtr12, s23, v4f_fmadd(vtr11, s14, a0)); \
      v4f c5v = MUL_NEG_I(v4f_fmadd(vti12, d23, v4f_mul(vti11, d14))); \
      v4f_storeu(h1 + i, CMUL(v4f_add(c2v, c5v), v4f_loadu(wa1 + i))); \
      v4f_storeu(h4 + i, CMUL(v4f_sub(c2v, c5v), v4f_loadu(wa4 + i))); \
      v4f c3v = v4f_fmadd(vtr11, s23, v4f_fmadd(vtr12, s14, a0)); \
      v4f c4v = MUL_NEG_I(v4f_fnmadd(vti11, d23, v4f_mul(vti12, d14))); \
      v4f_storeu(h2 + i, CMUL(v4f_add(c3v, c4v), v4f_loadu(wa2 + i))); \
      v4f_storeu(h3 + i, CMUL(v4f_sub(c3v, c4v), v4f_loadu(wa3 + i))); \
    }
#else
#  define CFFT_SIMD_PASS5_IDO2(MUL_NEG_I)
#  define CFFT_SIMD_PASS5_GEN_DECL
#  define CFFT_SIMD_PASS5_GEN(CMUL, MUL_NEG_I, CMUL8, MUL_NEG_I8)
#endif

/* C row-major cc[l1][5][ido] -> ch[5][l1][ido] (ido = 2 * (n / l2) floats) */
#define DEFINE_PASS5(NAME, ISIGN, CMUL, MUL_NEG_I, CMUL8, MUL_NEG_I8) \
static void NAME(int ido, int l1, const float * FFTPACK_RESTRICT cc, \
                 float * FFTPACK_RESTRICT ch, \
                 const float * FFTPACK_RESTRICT wa1, \
                 const float * FFTPACK_RESTRICT wa2, \
                 const float * FFTPACK_RESTRICT wa3, \
                 const float * FFTPACK_RESTRICT wa4) { \
  static const float tr11 = 0.30901699437494742410229341718281906f; \
  static const float ti11 = 0.95105651629515357211643933337938214f; \
  static const float tr12 = -0.80901699437494742410229341718281906f; \
  static const float ti12 = 0.58778525229247312916870595463907277f; \
  int i, k; \
  int t0 = l1 * ido; \
  int c_step = 5 * ido; \
  int h_step = ido; \
  if (ido == 2) { \
    k = 0; \
    CFFT_SIMD_PASS5_IDO2(MUL_NEG_I) \
    for (; k < l1; k++) { \
      const float *c0 = cc + k * c_step; \
      const float *c1 = c0 + ido; \
      const float *c2 = c1 + ido; \
      const float *c3 = c2 + ido; \
      const float *c4 = c3 + ido; \
      float *h0 = ch + k * h_step; \
      float *h1 = h0 + t0; \
      float *h2 = h1 + t0; \
      float *h3 = h2 + t0; \
      float *h4 = h3 + t0; \
      float ti5 = c1[1] - c4[1]; \
      float ti2 = c1[1] + c4[1]; \
      float ti4 = c2[1] - c3[1]; \
      float ti3 = c2[1] + c3[1]; \
      float tr5 = c1[0] - c4[0]; \
      float tr2 = c1[0] + c4[0]; \
      float tr4 = c2[0] - c3[0]; \
      float tr3 = c2[0] + c3[0]; \
      float cr2 = c0[0] + tr11 * tr2 + tr12 * tr3; \
      float ci2 = c0[1] + tr11 * ti2 + tr12 * ti3; \
      float cr3 = c0[0] + tr12 * tr2 + tr11 * tr3; \
      float ci3 = c0[1] + tr12 * ti2 + tr11 * ti3; \
      float cr5 = (ISIGN) * (ti11 * tr5 + ti12 * tr4); \
      float ci5 = (ISIGN) * (ti11 * ti5 + ti12 * ti4); \
      float cr4 = (ISIGN) * (ti12 * tr5 - ti11 * tr4); \
      float ci4 = (ISIGN) * (ti12 * ti5 - ti11 * ti4); \
      h0[0] = c0[0] + tr2 + tr3; \
      h0[1] = c0[1] + ti2 + ti3; \
      h1[0] = cr2 - ci5; \
      h1[1] = ci2 + cr5; \
      h2[0] = cr3 - ci4; \
      h2[1] = ci3 + cr4; \
      h3[0] = cr3 + ci4; \
      h3[1] = ci3 - cr4; \
      h4[0] = cr2 + ci5; \
      h4[1] = ci2 - cr5; \
    } \
    return; \
  } \
  { \
    CFFT_SIMD_PASS5_GEN_DECL \
    for (k = 0; k < l1; k++) { \
      const float *c0 = cc + k * c_step; \
      const float *c1 = c0 + ido; \
      const float *c2 = c1 + ido; \
      const float *c3 = c2 + ido; \
      const float *c4 = c3 + ido; \
      float *h0 = ch + k * h_step; \
      float *h1 = h0 + t0; \
      float *h2 = h1 + t0; \
      float *h3 = h2 + t0; \
      float *h4 = h3 + t0; \
      i = 0; \
      CFFT_SIMD_PASS5_GEN(CMUL, MUL_NEG_I, CMUL8, MUL_NEG_I8) \
      for (; i < ido; i += 2) { \
        float ti5 = c1[i + 1] - c4[i + 1]; \
        float ti2 = c1[i + 1] + c4[i + 1]; \
        float ti4 = c2[i + 1] - c3[i + 1]; \
        float ti3 = c2[i + 1] + c3[i + 1]; \
        float tr5 = c1[i] - c4[i]; \
        float tr2 = c1[i] + c4[i]; \
        float tr4 = c2[i] - c3[i]; \
        float tr3 = c2[i] + c3[i]; \
        float cr2 = c0[i] + tr11 * tr2 + tr12 * tr3; \
        float ci2 = c0[i + 1] + tr11 * ti2 + tr12 * ti3; \
        float cr3 = c0[i] + tr12 * tr2 + tr11 * tr3; \
        float ci3 = c0[i + 1] + tr12 * ti2 + tr11 * ti3; \
        float cr5 = (ISIGN) * (ti11 * tr5 + ti12 * tr4); \
        float ci5 = (ISIGN) * (ti11 * ti5 + ti12 * ti4); \
        float cr4 = (ISIGN) * (ti12 * tr5 - ti11 * tr4); \
        float ci4 = (ISIGN) * (ti12 * ti5 - ti11 * ti4); \
        float dr3 = cr3 - ci4; \
        float dr4 = cr3 + ci4; \
        float di3 = ci3 + cr4; \
        float di4 = ci3 - cr4; \
        float dr5 = cr2 + ci5; \
        float dr2 = cr2 - ci5; \
        float di5 = ci2 - cr5; \
        float di2 = ci2 + cr5; \
        h0[i]     = c0[i] + tr2 + tr3; \
        h0[i + 1] = c0[i + 1] + ti2 + ti3; \
        h1[i]     = wa1[i] * dr2 - (ISIGN) * wa1[i + 1] * di2; \
        h1[i + 1] = wa1[i] * di2 + (ISIGN) * wa1[i + 1] * dr2; \
        h2[i]     = wa2[i] * dr3 - (ISIGN) * wa2[i + 1] * di3; \
        h2[i + 1] = wa2[i] * di3 + (ISIGN) * wa2[i + 1] * dr3; \
        h3[i]     = wa3[i] * dr4 - (ISIGN) * wa3[i + 1] * di4; \
        h3[i + 1] = wa3[i] * di4 + (ISIGN) * wa3[i + 1] * dr4; \
        h4[i]     = wa4[i] * dr5 - (ISIGN) * wa4[i + 1] * di5; \
        h4[i + 1] = wa4[i] * di5 + (ISIGN) * wa4[i + 1] * dr5; \
      } \
    } \
  } \
}

DEFINE_PASS5(pass5_fwd, -1.0f, v4f_cmul_conj, v4f_mul_neg_i_neg,
             v8f_cmul_conj, v8f_mul_neg_i_neg)
DEFINE_PASS5(pass5_bwd, +1.0f, v4f_cmul,      v4f_mul_neg_i_pos,
             v8f_cmul,      v8f_mul_neg_i_pos)

#undef CFFT_AVX_PASS2_IDO2
#undef CFFT_AVX_PASS2_GEN
#undef CFFT_SIMD_PASS2_IDO2
#undef CFFT_SIMD_PASS2_GEN
#undef DEFINE_PASS2
#undef CFFT_AVX_PASS3_GEN_DECL
#undef CFFT_AVX_PASS3_GEN
#undef CFFT_SIMD_PASS3_IDO2
#undef CFFT_SIMD_PASS3_GEN_DECL
#undef CFFT_SIMD_PASS3_GEN
#undef DEFINE_PASS3
#undef CFFT_AVX_PASS4_IDO2
#undef CFFT_AVX_PASS4_GEN
#undef CFFT_SIMD_PASS4_IDO2
#undef CFFT_SIMD_PASS4_GEN
#undef DEFINE_PASS4
#undef CFFT_AVX_PASS5_GEN_DECL
#undef CFFT_AVX_PASS5_GEN
#undef CFFT_SIMD_PASS5_IDO2
#undef CFFT_SIMD_PASS5_GEN_DECL
#undef CFFT_SIMD_PASS5_GEN
#undef DEFINE_PASS5

/* C row-major cc[l1][ip][ido] -> ch[ip][l1][ido] (ido == 2) or cc[ip][l1][ido]
   (ido > 2), where ido = 2 * (n / l2) floats */
static void passg(int * FFTPACK_RESTRICT nac, int ido, int ip, int l1,
                  int idl1, float * FFTPACK_RESTRICT cc,
                  float * FFTPACK_RESTRICT ch,
                  const float * FFTPACK_RESTRICT wa, float isign) {
  static const double tpi = 6.28318530717958647692528676655900577;
  int idot = ido / 2;
  int ipph = (ip + 1) / 2;
  int i, j, k, l, ik, idij, idj;
  double arg = (double)isign * tpi / (double)ip;
  double dcp = cos(arg);
  double dsp = sin(arg);

  if (ido >= l1) {
    for (j = 1; j < ipph; j++) {
      int jc = ip - j;
      for (k = 0; k < l1; k++) {
        const float *cj  = cc + (j  + k * ip) * ido;
        const float *cjc = cc + (jc + k * ip) * ido;
        float *hj  = ch + k * ido + j  * idl1;
        float *hjc = ch + k * ido + jc * idl1;
        i = 0;
#ifdef FFTPACK_HAS_AVX
        for (; i <= ido - 8; i += 8) {
          v8f a = v8f_loadu(cj + i);
          v8f b = v8f_loadu(cjc + i);
          v8f_storeu(hj  + i, v8f_add(a, b));
          v8f_storeu(hjc + i, v8f_sub(a, b));
        }
#endif
#ifdef FFTPACK_HAS_SIMD
        for (; i <= ido - 4; i += 4) {
          v4f a = v4f_loadu(cj + i);
          v4f b = v4f_loadu(cjc + i);
          v4f_storeu(hj  + i, v4f_add(a, b));
          v4f_storeu(hjc + i, v4f_sub(a, b));
        }
#endif
        for (; i < ido; i++) {
          hj[i]  = cj[i] + cjc[i];
          hjc[i] = cj[i] - cjc[i];
        }
      }
    }
    for (k = 0; k < l1; k++) {
      memcpy(ch + k * ido, cc + k * ip * ido, (size_t)ido * sizeof(float));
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

  double ar1 = 1.0, ai1 = 0.0;
  const float *ch_1    = ch + idl1;
  const float *ch_last = ch + (ip - 1) * idl1;
  if (idl1 == 2) {
    float h0_0 = ch[0], h0_1 = ch[1];
    float h1_0 = ch_1[0], h1_1 = ch_1[1];
    float hl_0 = ch_last[0], hl_1 = ch_last[1];
    for (l = 1; l < ipph; l++) {
      int lc = ip - l;
      double ar1h = dcp * ar1 - dsp * ai1;
      ai1 = dcp * ai1 + dsp * ar1;
      ar1 = ar1h;

      float far1 = (float)ar1, fai1 = (float)ai1;
      float s0 = h0_0 + far1 * h1_0;
      float s1 = h0_1 + far1 * h1_1;
      float t0 = fai1 * hl_0;
      float t1 = fai1 * hl_1;

      double dc2 = ar1, ds2 = ai1;
      double ar2 = ar1, ai2 = ai1;
      for (j = 2; j < ipph; j++) {
        int jc = ip - j;
        double ar2h = dc2 * ar2 - ds2 * ai2;
        ai2 = dc2 * ai2 + ds2 * ar2;
        ar2 = ar2h;
        float far2 = (float)ar2, fai2 = (float)ai2;
        const float *ch_j  = ch + j  * 2;
        const float *ch_jc = ch + jc * 2;
        s0 += far2 * ch_j[0];
        s1 += far2 * ch_j[1];
        t0 += fai2 * ch_jc[0];
        t1 += fai2 * ch_jc[1];
      }
      cc[l  * 2]     = s0;
      cc[l  * 2 + 1] = s1;
      cc[lc * 2]     = t0;
      cc[lc * 2 + 1] = t1;
    }
  } else {
    for (l = 1; l < ipph; l++) {
      int lc = ip - l;
      double ar1h = dcp * ar1 - dsp * ai1;
      ai1 = dcp * ai1 + dsp * ar1;
      ar1 = ar1h;

      float *c2_l  = cc + l  * idl1;
      float *c2_lc = cc + lc * idl1;
      fftpack_vec_init_pair(c2_l, c2_lc, ch, ch_1, ch_last,
                            (float)ar1, (float)ai1, idl1);

      double dc2 = ar1, ds2 = ai1;
      double ar2 = ar1, ai2 = ai1;
      for (j = 2; j < ipph; j++) {
        int jc = ip - j;
        double ar2h = dc2 * ar2 - ds2 * ai2;
        ai2 = dc2 * ai2 + ds2 * ar2;
        ar2 = ar2h;

        fftpack_vec_fmadd_pair(c2_l, c2_lc, ch + j * idl1, ch + jc * idl1,
                               (float)ar2, (float)ai2, idl1);
      }
    }
  }

  for (j = 1; j < ipph; j++) {
    const float *ch_j = ch + j * idl1;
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
    for (; ik < idl1; ik++) {
      ch[ik] += ch_j[ik];
    }
  }

  for (j = 1; j < ipph; j++) {
    int jc = ip - j;
    const float *c2_j  = cc + j  * idl1;
    const float *c2_jc = cc + jc * idl1;
    float *ch_j  = ch + j  * idl1;
    float *ch_jc = ch + jc * idl1;
    ik = 0;
#ifdef FFTPACK_HAS_AVX
    for (; ik <= idl1 - 8; ik += 8) {
      v8f vj  = v8f_loadu(c2_j  + ik);
      v8f vjc = v8f_mul_neg_i_pos(v8f_loadu(c2_jc + ik));
      v8f_storeu(ch_j  + ik, v8f_add(vj, vjc));
      v8f_storeu(ch_jc + ik, v8f_sub(vj, vjc));
    }
#endif
#ifdef FFTPACK_HAS_SIMD
    for (; ik <= idl1 - 4; ik += 4) {
      v4f vj  = v4f_loadu(c2_j  + ik);
      v4f vjc = v4f_mul_neg_i_pos(v4f_loadu(c2_jc + ik));
      v4f_storeu(ch_j  + ik, v4f_add(vj, vjc));
      v4f_storeu(ch_jc + ik, v4f_sub(vj, vjc));
    }
#endif
    for (; ik < idl1; ik += 2) {
      ch_j[ik]      = c2_j[ik]     - c2_jc[ik + 1];
      ch_jc[ik]     = c2_j[ik]     + c2_jc[ik + 1];
      ch_j[ik + 1]  = c2_j[ik + 1] + c2_jc[ik];
      ch_jc[ik + 1] = c2_j[ik + 1] - c2_jc[ik];
    }
  }

  *nac = 1;
  if (ido == 2)
    return;
  *nac = 0;

  memcpy(cc, ch, (size_t)idl1 * sizeof(float));
  for (j = 1; j < ip; j++) {
    for (k = 0; k < l1; k++) {
      cc[(k * ido) + j * idl1]     = ch[(k * ido) + j * idl1];
      cc[1 + (k * ido) + j * idl1] = ch[1 + (k * ido) + j * idl1];
    }
  }

  if (idot <= l1) {
    idij = 0;
    for (j = 1; j < ip; j++) {
      idij += 2;
      for (i = 3; i < ido; i += 2) {
        idij += 2;
        float wr = wa[idij - 2];
        float wi = isign * wa[idij - 1];
        for (k = 0; k < l1; k++) {
          int off = i - 1 + (k * ido) + j * idl1;
          cc[off]     = wr * ch[off] - wi * ch[off + 1];
          cc[off + 1] = wr * ch[off + 1] + wi * ch[off];
        }
      }
    }
  } else {
#ifdef FFTPACK_HAS_SIMD
    int is_fwd = (isign < 0.0f);
#endif
    idj = 0;
    for (j = 1; j < ip; j++) {
      const float *waj = wa + idj;
      idj += ido;
      for (k = 0; k < l1; k++) {
        const float *hp = ch + (k * ido) + j * idl1;
        float *cp = cc + (k * ido) + j * idl1;
        i = 2;
#ifdef FFTPACK_HAS_AVX
        if (is_fwd) {
          for (; i <= ido - 8; i += 8) {
            v8f_storeu(cp + i, v8f_cmul_conj(v8f_loadu(hp + i),
                                             v8f_loadu(waj + i)));
          }
        } else {
          for (; i <= ido - 8; i += 8) {
            v8f_storeu(cp + i, v8f_cmul(v8f_loadu(hp + i),
                                        v8f_loadu(waj + i)));
          }
        }
#endif
#ifdef FFTPACK_HAS_SIMD
        if (is_fwd) {
          for (; i <= ido - 4; i += 4) {
            v4f_storeu(cp + i, v4f_cmul_conj(v4f_loadu(hp + i),
                                             v4f_loadu(waj + i)));
          }
        } else {
          for (; i <= ido - 4; i += 4) {
            v4f_storeu(cp + i, v4f_cmul(v4f_loadu(hp + i),
                                        v4f_loadu(waj + i)));
          }
        }
#endif
        for (; i < ido; i += 2) {
          cp[i]     = waj[i] * hp[i] - isign * waj[i + 1] * hp[i + 1];
          cp[i + 1] = waj[i] * hp[i + 1] + isign * waj[i + 1] * hp[i];
        }
      }
    }
  }
}

#ifndef FFTPACK_NO_BLUESTEIN
/* Pointwise complex multiply: dst[0..2*count-1] = a * b */
static inline void bluestein_cmul_vec(float *dst, const float *a,
                                      const float *b, int count) {
  int j = 0;
#ifdef FFTPACK_HAS_AVX
  for (; j <= count - 4; j += 4) {
    int idx = 2 * j;
    v8f_storeu(dst + idx, v8f_cmul(v8f_loadu(a + idx), v8f_loadu(b + idx)));
  }
#endif
#ifdef FFTPACK_HAS_SIMD
  for (; j <= count - 2; j += 2) {
    int idx = 2 * j;
    v4f_storeu(dst + idx, v4f_cmul(v4f_loadu(a + idx), v4f_loadu(b + idx)));
  }
#endif
  for (; j < count; j++) {
    int idx = 2 * j;
    float ar = a[idx], ai = a[idx + 1];
    float br = b[idx], bi = b[idx + 1];
    dst[idx]     = ar * br - ai * bi;
    dst[idx + 1] = ar * bi + ai * br;
  }
}

/* Pointwise conjugate complex multiply: dst[0..2*count-1] = a * conj(b) */
static inline void bluestein_cmul_conj_vec(float *dst, const float *a,
                                           const float *b, int count) {
  int j = 0;
#ifdef FFTPACK_HAS_AVX
  for (; j <= count - 4; j += 4) {
    int idx = 2 * j;
    v8f_storeu(dst + idx,
        v8f_cmul_conj(v8f_loadu(a + idx), v8f_loadu(b + idx)));
  }
#endif
#ifdef FFTPACK_HAS_SIMD
  for (; j <= count - 2; j += 2) {
    int idx = 2 * j;
    v4f_storeu(dst + idx,
        v4f_cmul_conj(v4f_loadu(a + idx), v4f_loadu(b + idx)));
  }
#endif
  for (; j < count; j++) {
    int idx = 2 * j;
    float ar = a[idx], ai = a[idx + 1];
    float br = b[idx], bi = b[idx + 1];
    dst[idx]     = ar * br + ai * bi;
    dst[idx + 1] = ai * br - ar * bi;
  }
}

/* Multiply m complex pairs in a_buf[0..2*m-1] by even-symmetric half
   kernel_fft (m/2 + 1 complex pairs in kernel_fft[0..2*(m/2)+1]) */
static inline void bluestein_cmul_kernel_vec(float *a_buf,
                                             const float *kernel_fft, int m) {
  int half = m / 2;
  bluestein_cmul_vec(a_buf, a_buf, kernel_fft, half + 1);
  int j = half + 1;
#ifdef FFTPACK_HAS_AVX
  for (; j <= m - 4; j += 4) {
    v8f w = v8f_rev_pairs(v8f_loadu(kernel_fft + 2 * (m - j - 3)));
    v8f_storeu(a_buf + 2 * j, v8f_cmul(v8f_loadu(a_buf + 2 * j), w));
  }
#endif
#ifdef FFTPACK_HAS_SIMD
  for (; j <= m - 2; j += 2) {
    v4f w = v4f_swap_pairs(v4f_loadu(kernel_fft + 2 * (m - j - 1)));
    v4f_storeu(a_buf + 2 * j, v4f_cmul(v4f_loadu(a_buf + 2 * j), w));
  }
#endif
  for (; j < m; j++) {
    int idx = 2 * j;
    int kidx = 2 * (m - j);
    float ar = a_buf[idx], ai = a_buf[idx + 1];
    float br = kernel_fft[kidx], bi = kernel_fft[kidx + 1];
    a_buf[idx]     = ar * br - ai * bi;
    a_buf[idx + 1] = ar * bi + ai * br;
  }
}

/* Multiply m complex pairs in a_buf[0..2*m-1] by conjugate of even-symmetric
   half kernel_fft (m/2 + 1 complex pairs) */
static inline void bluestein_cmul_kernel_conj_vec(float *a_buf,
                                                  const float *kernel_fft,
                                                  int m) {
  int half = m / 2;
  bluestein_cmul_conj_vec(a_buf, a_buf, kernel_fft, half + 1);
  int j = half + 1;
#ifdef FFTPACK_HAS_AVX
  for (; j <= m - 4; j += 4) {
    v8f w = v8f_rev_pairs(v8f_loadu(kernel_fft + 2 * (m - j - 3)));
    v8f_storeu(a_buf + 2 * j, v8f_cmul_conj(v8f_loadu(a_buf + 2 * j), w));
  }
#endif
#ifdef FFTPACK_HAS_SIMD
  for (; j <= m - 2; j += 2) {
    v4f w = v4f_swap_pairs(v4f_loadu(kernel_fft + 2 * (m - j - 1)));
    v4f_storeu(a_buf + 2 * j, v4f_cmul_conj(v4f_loadu(a_buf + 2 * j), w));
  }
#endif
  for (; j < m; j++) {
    int idx = 2 * j;
    int kidx = 2 * (m - j);
    float ar = a_buf[idx], ai = a_buf[idx + 1];
    float br = kernel_fft[kidx], bi = kernel_fft[kidx + 1];
    a_buf[idx]     = ar * br + ai * bi;
    a_buf[idx + 1] = ai * br - ar * bi;
  }
}

static inline void bluestein_cmul_kernel_isign(float *a_buf,
                                               const float *kernel_fft,
                                               int m, float isign) {
  if (isign < 0.0f) {
    bluestein_cmul_kernel_vec(a_buf, kernel_fft, m);
  } else {
    bluestein_cmul_kernel_conj_vec(a_buf, kernel_fft, m);
  }
}

/* Multiply ip complex pairs in a[0..2*ip-1] by anti-symmetric half chirp
   ((ip + 1)/2 complex pairs in chirp[0..ip]) */
static inline void bluestein_cmul_chirp_vec(float *dst, const float *a,
                                            const float *chirp, int ip) {
  int half = (ip - 1) / 2;
  bluestein_cmul_vec(dst, a, chirp, half + 1);
  int j = half + 1;
#ifdef FFTPACK_HAS_AVX
  for (; j <= ip - 4; j += 4) {
    v8f w = v8f_neg(v8f_rev_pairs(v8f_loadu(chirp + 2 * (ip - j - 3))));
    v8f_storeu(dst + 2 * j, v8f_cmul(v8f_loadu(a + 2 * j), w));
  }
#endif
#ifdef FFTPACK_HAS_SIMD
  for (; j <= ip - 2; j += 2) {
    v4f w = v4f_neg(v4f_swap_pairs(v4f_loadu(chirp + 2 * (ip - j - 1))));
    v4f_storeu(dst + 2 * j, v4f_cmul(v4f_loadu(a + 2 * j), w));
  }
#endif
  for (; j < ip; j++) {
    int idx = 2 * j;
    int cidx = 2 * (ip - j);
    float ar = a[idx], ai = a[idx + 1];
    float br = -chirp[cidx], bi = -chirp[cidx + 1];
    dst[idx]     = ar * br - ai * bi;
    dst[idx + 1] = ar * bi + ai * br;
  }
}

/* Multiply ip complex pairs in a[0..2*ip-1] by conjugate of anti-symmetric
   half chirp ((ip + 1)/2 complex pairs in chirp[0..ip]) */
static inline void bluestein_cmul_chirp_conj_vec(float *dst, const float *a,
                                                 const float *chirp, int ip) {
  int half = (ip - 1) / 2;
  bluestein_cmul_conj_vec(dst, a, chirp, half + 1);
  int j = half + 1;
#ifdef FFTPACK_HAS_AVX
  for (; j <= ip - 4; j += 4) {
    v8f w = v8f_neg(v8f_rev_pairs(v8f_loadu(chirp + 2 * (ip - j - 3))));
    v8f_storeu(dst + 2 * j, v8f_cmul_conj(v8f_loadu(a + 2 * j), w));
  }
#endif
#ifdef FFTPACK_HAS_SIMD
  for (; j <= ip - 2; j += 2) {
    v4f w = v4f_neg(v4f_swap_pairs(v4f_loadu(chirp + 2 * (ip - j - 1))));
    v4f_storeu(dst + 2 * j, v4f_cmul_conj(v4f_loadu(a + 2 * j), w));
  }
#endif
  for (; j < ip; j++) {
    int idx = 2 * j;
    int cidx = 2 * (ip - j);
    float ar = a[idx], ai = a[idx + 1];
    float br = -chirp[cidx], bi = -chirp[cidx + 1];
    dst[idx]     = ar * br + ai * bi;
    dst[idx + 1] = ai * br - ar * bi;
  }
}

static inline void bluestein_cmul_chirp_isign(float *dst, const float *a,
                                              const float *chirp, int ip,
                                              float isign) {
  if (isign < 0.0f) {
    bluestein_cmul_chirp_vec(dst, a, chirp, ip);
  } else {
    bluestein_cmul_chirp_conj_vec(dst, a, chirp, ip);
  }
}

/* In-place length-ip complex Bluestein DFT on 32B-aligned a_buf[0..2*ip-1],
   using a_buf[2*ip..2*m-1] and inner_ch[0..2*m-1] as convolution scratch */
void fftpack_blue_exec_inplace(const fftpack_prime_node_t *node, float *a_buf,
                               float *inner_ch, float isign) {
  int ip = node->ip;
  int m  = node->m;
  bluestein_cmul_chirp_isign(a_buf, a_buf, node->chirp, ip, isign);
  memset(a_buf + 2 * ip, 0, (size_t)(2 * (m - ip)) * sizeof(float));

  cfftf1(m, a_buf, inner_ch, node->wa_m, node->ifac_m, NULL, NULL, -1.0f);
  bluestein_cmul_kernel_isign(a_buf, node->kernel_fft, m, isign);
  cfftf1(m, a_buf, inner_ch, node->wa_m, node->ifac_m, NULL, NULL, +1.0f);

  bluestein_cmul_chirp_isign(a_buf, a_buf, node->chirp, ip, isign);
}

/* Pointwise multiply m complex bins in a_buf[0..2*m-1] by Rader half-kernel
   kernel_fft[0..2*(m/2)+1], where K[m - r] = (-1)^r * conj(K[r]) for fwd
   (isign < 0) and K_bwd[r] = conj(K[(m - r) mod m]) for bwd (isign > 0). */
static void rader_cmul_kernel_isign(float *a_buf, const float *kernel_fft,
                                    int m, float isign) {
  int half = m / 2;
  int is_fwd = (isign < 0.0f);

  float ar0 = a_buf[0], ai0 = a_buf[1];
  float kr0 = kernel_fft[0], ki0 = kernel_fft[1];
  a_buf[0] = ar0 * kr0 - ai0 * ki0;
  a_buf[1] = ar0 * ki0 + ai0 * kr0;

  float sgn_h = (!is_fwd && (half & 1)) ? -1.0f : 1.0f;
  float arh = a_buf[2 * half], aih = a_buf[2 * half + 1];
  float krh = sgn_h * kernel_fft[2 * half];
  float kih = sgn_h * kernel_fft[2 * half + 1];
  a_buf[2 * half]     = arh * krh - aih * kih;
  a_buf[2 * half + 1] = arh * kih + aih * krh;

  int r = 1;
#ifdef FFTPACK_HAS_AVX
  for (; r <= half - 4; r += 4) {
    int hi = 2 * (m - r - 3);
    v8f kw     = v8f_loadu(kernel_fft + 2 * r);
    v8f kw_alt = v8f_neg_even_pairs(kw);
    if (is_fwd) {
      v8f_storeu(a_buf + 2 * r, v8f_cmul(v8f_loadu(a_buf + 2 * r), kw));
      v8f_storeu(a_buf + hi,
          v8f_cmul_conj(v8f_loadu(a_buf + hi), v8f_rev_pairs(kw_alt)));
    } else {
      v8f_storeu(a_buf + 2 * r, v8f_cmul(v8f_loadu(a_buf + 2 * r), kw_alt));
      v8f_storeu(a_buf + hi,
          v8f_cmul_conj(v8f_loadu(a_buf + hi), v8f_rev_pairs(kw)));
    }
  }
#endif
#ifdef FFTPACK_HAS_SIMD
  for (; r <= half - 2; r += 2) {
    int hi = 2 * (m - r - 1);
    v4f kw     = v4f_loadu(kernel_fft + 2 * r);
    v4f kw_alt = v4f_neg_pair0(kw);
    if (is_fwd) {
      v4f_storeu(a_buf + 2 * r, v4f_cmul(v4f_loadu(a_buf + 2 * r), kw));
      v4f_storeu(a_buf + hi,
          v4f_cmul_conj(v4f_loadu(a_buf + hi), v4f_swap_pairs(kw_alt)));
    } else {
      v4f_storeu(a_buf + 2 * r, v4f_cmul(v4f_loadu(a_buf + 2 * r), kw_alt));
      v4f_storeu(a_buf + hi,
          v4f_cmul_conj(v4f_loadu(a_buf + hi), v4f_swap_pairs(kw)));
    }
  }
#endif
  for (; r < half; r++) {
    float sgn = (r & 1) ? -1.0f : 1.0f;
    float kr = kernel_fft[2 * r], ki = kernel_fft[2 * r + 1];
    float alo_r = a_buf[2 * r], alo_i = a_buf[2 * r + 1];
    int mc = 2 * (m - r);
    float ahi_r = a_buf[mc], ahi_i = a_buf[mc + 1];
    if (is_fwd) {
      a_buf[2 * r]     = alo_r * kr - alo_i * ki;
      a_buf[2 * r + 1] = alo_r * ki + alo_i * kr;
      a_buf[mc]        = sgn * (ahi_r * kr + ahi_i * ki);
      a_buf[mc + 1]    = sgn * (ahi_i * kr - ahi_r * ki);
    } else {
      a_buf[2 * r]     = sgn * (alo_r * kr - alo_i * ki);
      a_buf[2 * r + 1] = sgn * (alo_r * ki + alo_i * kr);
      a_buf[mc]        = ahi_r * kr + ahi_i * ki;
      a_buf[mc + 1]    = ahi_i * kr - ahi_r * ki;
    }
  }
}

/* Executes the length-m 5-smooth cyclic convolution core of Rader on a_buf */
void fftpack_rader_conv_core(const fftpack_prime_node_t *node, float *a_buf,
                             float *inner_ch, float isign) {
  int m = node->m;
  cfftf1(m, a_buf, inner_ch, node->wa_m, node->ifac_m, NULL, NULL, -1.0f);
  rader_cmul_kernel_isign(a_buf, node->kernel_fft, m, isign);
  cfftf1(m, a_buf, inner_ch, node->wa_m, node->ifac_m, NULL, NULL, +1.0f);
}

/* Unit-stride complex Rader DFT (safe in-place when in_c == out_c) */
static void rader_cfft_contig(const fftpack_prime_node_t *node,
                              const float *in_c, float *out_c,
                              float *a_buf, float *inner_ch, float isign) {
  int ip   = node->ip;
  int m    = node->m;
  int half = m / 2;
  const uint32_t *perm = node->perm;
  float c0_r = in_c[0], c0_i = in_c[1];
  float sum_r = c0_r, sum_i = c0_i;

  for (int v = 0; v < half; v++) {
    int j  = (int)perm[v];
    int jc = ip - j;
    float r0 = in_c[2 * j],  i0 = in_c[2 * j + 1];
    float r1 = in_c[2 * jc], i1 = in_c[2 * jc + 1];
    sum_r += r0 + r1;
    sum_i += i0 + i1;
    a_buf[2 * v]              = r0;
    a_buf[2 * v + 1]          = i0;
    a_buf[2 * (v + half)]     = r1;
    a_buf[2 * (v + half) + 1] = i1;
  }

  fftpack_rader_conv_core(node, a_buf, inner_ch, isign);

  out_c[0]            = sum_r;
  out_c[1]            = sum_i;
  out_c[2]            = c0_r + a_buf[0];
  out_c[3]            = c0_i + a_buf[1];
  out_c[2 * (ip - 1)] = c0_r + a_buf[2 * half];
  out_c[2 * ip - 1]   = c0_i + a_buf[2 * half + 1];
  for (int v = 1; v < half; v++) {
    int j  = (int)perm[v];
    int jc = ip - j;
    out_c[2 * jc]     = c0_r + a_buf[2 * (half - v)];
    out_c[2 * jc + 1] = c0_i + a_buf[2 * (half - v) + 1];
    out_c[2 * j]      = c0_r + a_buf[2 * (m - v)];
    out_c[2 * j + 1]  = c0_i + a_buf[2 * (m - v) + 1];
  }
}

static inline void passg_store_tw(float *h_base, const float *wa_stage,
                                  int ido, int idl1, int idx_re,
                                  float isign, int j, float dr, float di) {
  int tw_idx = (j - 1) * ido + idx_re;
  float tr = wa_stage[tw_idx];
  float ti = wa_stage[tw_idx + 1];
  float *h_out = h_base + j * idl1;
  h_out[0] = tr * dr - isign * ti * di;
  h_out[1] = tr * di + isign * ti * dr;
}

/* O(ip log ip) Rader/Bluestein replacement for passg when
   ip >= BLUESTEIN_MIN_PRIME */
static void passg_bluestein(int * FFTPACK_RESTRICT nac, int ido, int l1,
                            int idl1, const float * FFTPACK_RESTRICT cc,
                            float * FFTPACK_RESTRICT ch,
                            const float * FFTPACK_RESTRICT wa_stage,
                            const fftpack_prime_node_t * FFTPACK_RESTRICT node,
                            float * FFTPACK_RESTRICT conv_work, float isign) {
  int i, j, k;
  int idot = ido / 2;
  int ip   = node->ip;
  int m    = node->m;

  float * FFTPACK_RESTRICT a_buf    = conv_work;
  float * FFTPACK_RESTRICT inner_ch = a_buf + 2 * m;

  if (node->is_rader) {
    int half = m / 2;
    const uint32_t * FFTPACK_RESTRICT perm = node->perm;
    if (ido == 2) {
      if (l1 == 1) {
        rader_cfft_contig(node, cc, ch, a_buf, inner_ch, isign);
      } else {
        for (k = 0; k < l1; k++) {
          const float *c_col = cc + k * ip * 2;
          float c0_r = c_col[0], c0_i = c_col[1];
          float sum_r = c0_r, sum_i = c0_i;
          for (int v = 0; v < half; v++) {
            int jv = (int)perm[v];
            int jc = ip - jv;
            float r0 = c_col[2 * jv], i0 = c_col[2 * jv + 1];
            float r1 = c_col[2 * jc], i1 = c_col[2 * jc + 1];
            sum_r += r0 + r1;
            sum_i += i0 + i1;
            a_buf[2 * v]              = r0;
            a_buf[2 * v + 1]          = i0;
            a_buf[2 * (v + half)]     = r1;
            a_buf[2 * (v + half) + 1] = i1;
          }
          fftpack_rader_conv_core(node, a_buf, inner_ch, isign);
          float *h_base = ch + 2 * k;
          h_base[0]                   = sum_r;
          h_base[1]                   = sum_i;
          h_base[idl1]                = c0_r + a_buf[0];
          h_base[idl1 + 1]            = c0_i + a_buf[1];
          h_base[(ip - 1) * idl1]     = c0_r + a_buf[2 * half];
          h_base[(ip - 1) * idl1 + 1] = c0_i + a_buf[2 * half + 1];
          for (int v = 1; v < half; v++) {
            int jv = (int)perm[v];
            int jc = ip - jv;
            h_base[jc * idl1]     = c0_r + a_buf[2 * (half - v)];
            h_base[jc * idl1 + 1] = c0_i + a_buf[2 * (half - v) + 1];
            h_base[jv * idl1]     = c0_r + a_buf[2 * (m - v)];
            h_base[jv * idl1 + 1] = c0_i + a_buf[2 * (m - v) + 1];
          }
        }
      }
      *nac = 1;
      return;
    }

    for (k = 0; k < l1; k++) {
      for (i = 0; i < idot; i++) {
        int idx_re = 2 * i;
        const float *c_base = cc + idx_re + k * ip * ido;
        float c0_r = c_base[0], c0_i = c_base[1];
        float sum_r = c0_r, sum_i = c0_i;
        for (int v = 0; v < half; v++) {
          int jv = (int)perm[v];
          int jc = ip - jv;
          const float *cj  = c_base + jv * ido;
          const float *cjc = c_base + jc * ido;
          sum_r += cj[0] + cjc[0];
          sum_i += cj[1] + cjc[1];
          a_buf[2 * v]              = cj[0];
          a_buf[2 * v + 1]          = cj[1];
          a_buf[2 * (v + half)]     = cjc[0];
          a_buf[2 * (v + half) + 1] = cjc[1];
        }
        fftpack_rader_conv_core(node, a_buf, inner_ch, isign);
        float *h_base = ch + idx_re + k * ido;
        h_base[0] = sum_r;
        h_base[1] = sum_i;
        passg_store_tw(h_base, wa_stage, ido, idl1, idx_re, isign, 1,
                       c0_r + a_buf[0], c0_i + a_buf[1]);
        passg_store_tw(h_base, wa_stage, ido, idl1, idx_re, isign, ip - 1,
                       c0_r + a_buf[2 * half], c0_i + a_buf[2 * half + 1]);
        for (int v = 1; v < half; v++) {
          int jv = (int)perm[v];
          passg_store_tw(h_base, wa_stage, ido, idl1, idx_re, isign, ip - jv,
                         c0_r + a_buf[2 * (half - v)],
                         c0_i + a_buf[2 * (half - v) + 1]);
          passg_store_tw(h_base, wa_stage, ido, idl1, idx_re, isign, jv,
                         c0_r + a_buf[2 * (m - v)],
                         c0_i + a_buf[2 * (m - v) + 1]);
        }
      }
    }
    *nac = 1;
    return;
  }

  const float * FFTPACK_RESTRICT chirp = node->chirp;
  if (ido == 2) {
    for (k = 0; k < l1; k++) {
      bluestein_cmul_chirp_isign(a_buf, cc + k * ip * 2, chirp, ip, isign);
      memset(a_buf + 2 * ip, 0, (size_t)(2 * (m - ip)) * sizeof(float));

      cfftf1(m, a_buf, inner_ch, node->wa_m, node->ifac_m, NULL, NULL, -1.0f);
      bluestein_cmul_kernel_isign(a_buf, node->kernel_fft, m, isign);
      cfftf1(m, a_buf, inner_ch, node->wa_m, node->ifac_m, NULL, NULL, +1.0f);

      if (l1 == 1) {
        bluestein_cmul_chirp_isign(ch, a_buf, chirp, ip, isign);
      } else {
        bluestein_cmul_chirp_isign(a_buf, a_buf, chirp, ip, isign);
        for (j = 0; j < ip; j++) {
          float *h_out = ch + 2 * k + j * idl1;
          h_out[0] = a_buf[2 * j];
          h_out[1] = a_buf[2 * j + 1];
        }
      }
    }
    *nac = 1;
    return;
  }

  for (k = 0; k < l1; k++) {
    for (i = 0; i < idot; i++) {
      int idx_re = 2 * i;

      for (j = 0; j < ip; j++) {
        const float *c_in = cc + idx_re + (j + k * ip) * ido;
        a_buf[2 * j]     = c_in[0];
        a_buf[2 * j + 1] = c_in[1];
      }

      fftpack_blue_exec_inplace(node, a_buf, inner_ch, isign);

      float *h_base = ch + idx_re + k * ido;
      h_base[0] = a_buf[0];
      h_base[1] = a_buf[1];
      for (j = 1; j < ip; j++) {
        passg_store_tw(h_base, wa_stage, ido, idl1, idx_re, isign, j,
                       a_buf[2 * j], a_buf[2 * j + 1]);
      }
    }
  }

  *nac = 1;
}

/* Direct in-place Rader/Bluestein complex FFT for pure prime
   n >= BLUESTEIN_MIN_PRIME */
static void cfftf_conv_prime(const fftpack_prime_node_t *node, float *c,
                             float *conv_work, float isign) {
  int n = node->ip;
  int m = node->m;
  float *a_buf    = conv_work;
  float *inner_ch = a_buf + 2 * m;

  if (node->is_rader) {
    rader_cfft_contig(node, c, c, a_buf, inner_ch, isign);
    return;
  }

  bluestein_cmul_chirp_isign(a_buf, c, node->chirp, n, isign);
  memset(a_buf + 2 * n, 0, (size_t)(2 * (m - n)) * sizeof(float));

  cfftf1(m, a_buf, inner_ch, node->wa_m, node->ifac_m, NULL, NULL, -1.0f);
  bluestein_cmul_kernel_isign(a_buf, node->kernel_fft, m, isign);
  cfftf1(m, a_buf, inner_ch, node->wa_m, node->ifac_m, NULL, NULL, +1.0f);

  bluestein_cmul_chirp_isign(c, a_buf, node->chirp, n, isign);
}
#endif

static void cfftf1(int n, float *c, float *ch, const float *wa,
                   const int *ifac, float *conv_work,
                   const void *primes_ptr, float isign) {
  int nf = ifac[1];
  int na = 0;
  int l1 = 1;
  int iw = 1;
  int is_fwd = (isign < 0.0f);
  int k1, l2, ip, ido, idot, idl1, ix2, ix3, ix4, nac;

#ifndef FFTPACK_NO_BLUESTEIN
  const fftpack_prime_node_t *primes =
      (const fftpack_prime_node_t *)primes_ptr;
  int prev_blue_ip = 0;
  int prime_idx = -1;
#else
  (void)conv_work;
  (void)primes_ptr;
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
      if (is_fwd) {
        if (na != 0)
          pass4_fwd(idot, l1, ch, c, wa + iw - 1, wa + ix2 - 1, wa + ix3 - 1);
        else
          pass4_fwd(idot, l1, c, ch, wa + iw - 1, wa + ix2 - 1, wa + ix3 - 1);
      } else {
        if (na != 0)
          pass4_bwd(idot, l1, ch, c, wa + iw - 1, wa + ix2 - 1, wa + ix3 - 1);
        else
          pass4_bwd(idot, l1, c, ch, wa + iw - 1, wa + ix2 - 1, wa + ix3 - 1);
      }
      na = 1 - na;
      break;

    case 2:
      if (is_fwd) {
        if (na != 0)
          pass2_fwd(idot, l1, ch, c, wa + iw - 1);
        else
          pass2_fwd(idot, l1, c, ch, wa + iw - 1);
      } else {
        if (na != 0)
          pass2_bwd(idot, l1, ch, c, wa + iw - 1);
        else
          pass2_bwd(idot, l1, c, ch, wa + iw - 1);
      }
      na = 1 - na;
      break;

    case 3:
      ix2 = iw + idot;
      if (is_fwd) {
        if (na != 0)
          pass3_fwd(idot, l1, ch, c, wa + iw - 1, wa + ix2 - 1);
        else
          pass3_fwd(idot, l1, c, ch, wa + iw - 1, wa + ix2 - 1);
      } else {
        if (na != 0)
          pass3_bwd(idot, l1, ch, c, wa + iw - 1, wa + ix2 - 1);
        else
          pass3_bwd(idot, l1, c, ch, wa + iw - 1, wa + ix2 - 1);
      }
      na = 1 - na;
      break;

    case 5:
      ix2 = iw + idot;
      ix3 = ix2 + idot;
      ix4 = ix3 + idot;
      if (is_fwd) {
        if (na != 0)
          pass5_fwd(idot, l1, ch, c, wa + iw - 1, wa + ix2 - 1, wa + ix3 - 1,
                    wa + ix4 - 1);
        else
          pass5_fwd(idot, l1, c, ch, wa + iw - 1, wa + ix2 - 1, wa + ix3 - 1,
                    wa + ix4 - 1);
      } else {
        if (na != 0)
          pass5_bwd(idot, l1, ch, c, wa + iw - 1, wa + ix2 - 1, wa + ix3 - 1,
                    wa + ix4 - 1);
        else
          pass5_bwd(idot, l1, c, ch, wa + iw - 1, wa + ix2 - 1, wa + ix3 - 1,
                    wa + ix4 - 1);
      }
      na = 1 - na;
      break;

    default:
#ifndef FFTPACK_NO_BLUESTEIN
      if (ip >= BLUESTEIN_MIN_PRIME) {
        if (ip != prev_blue_ip) {
          prev_blue_ip = ip;
          prime_idx++;
        }
        const fftpack_prime_node_t *node = &primes[prime_idx];
        const float *wa_s = (idot == 2) ? NULL : (wa + iw - 1);
        if (na != 0)
          passg_bluestein(&nac, idot, l1, idl1, ch, c, wa_s, node,
                          conv_work, isign);
        else
          passg_bluestein(&nac, idot, l1, idl1, c, ch, wa_s, node,
                          conv_work, isign);
        na = 1 - na;
      } else {
#endif
        if (na != 0)
          passg(&nac, idot, ip, l1, idl1, ch, c, wa + iw - 1, isign);
        else
          passg(&nac, idot, ip, l1, idl1, c, ch, wa + iw - 1, isign);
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

  memcpy(c, ch, (size_t)(2 * n) * sizeof(float));
}

static void cfft_exec(const fftpack_cfft_plan *plan, float *c, float *work,
                      float isign) {
  if (plan == NULL || c == NULL || plan->n <= 1)
    return;
  if (work == NULL)
    return;

  int n = plan->n;
  float *w = fftpack_align32(work);
#ifndef FFTPACK_NO_BLUESTEIN
  if (plan->num_primes > 0) {
    if (plan->ifac[1] == 1) {
      cfftf_conv_prime(&plan->primes[0], c, w, isign);
      return;
    }
    float *conv_work = w + fftpack_round8(2u * (size_t)n);
    cfftf1(n, c, w, plan->wa, plan->ifac, conv_work, plan->primes, isign);
    return;
  }
#endif
  cfftf1(n, c, w, plan->wa, plan->ifac, NULL, NULL, isign);
}

FFTPACK_API void fftpack_cfftf_work(const fftpack_cfft_plan *plan,
                                    float *c, float *work) {
  cfft_exec(plan, c, work, -1.0f);
}

FFTPACK_API void fftpack_cfftb_work(const fftpack_cfft_plan *plan,
                                    float *c, float *work) {
  cfft_exec(plan, c, work, +1.0f);
}

FFTPACK_API void fftpack_cfftf(fftpack_cfft_plan *plan, float *c) {
  if (plan == NULL || !plan->has_work)
    return;
  cfft_exec(plan, c, plan->work, -1.0f);
}

FFTPACK_API void fftpack_cfftb(fftpack_cfft_plan *plan, float *c) {
  if (plan == NULL || !plan->has_work)
    return;
  cfft_exec(plan, c, plan->work, +1.0f);
}

#ifndef FFTPACK_NO_BLUESTEIN
/* Real input pre-multiply: a_buf[j] = r[j] * chirp[j] (half chirp table) */
static inline void bluestein_real_pre_chirp(
    float * FFTPACK_RESTRICT a_buf, const float * FFTPACK_RESTRICT r,
    const float * FFTPACK_RESTRICT chirp, int n) {
  int half = (n - 1) / 2;
  int end0 = half + 1;
  int j = 0;
#ifdef FFTPACK_HAS_AVX
  for (; j <= end0 - 8; j += 8) {
    v8f r0, r1;
    v8f_dup_pairs(v8f_loadu(r + j), &r0, &r1);
    v8f_storeu(a_buf + 2 * j,     v8f_mul(r0, v8f_loadu(chirp + 2 * j)));
    v8f_storeu(a_buf + 2 * j + 8, v8f_mul(r1, v8f_loadu(chirp + 2 * j + 8)));
  }
#endif
#ifdef FFTPACK_HAS_SIMD
  for (; j <= end0 - 4; j += 4) {
    v4f vr = v4f_loadu(r + j);
    v4f_storeu(a_buf + 2 * j,
        v4f_mul(v4f_dup_lo(vr), v4f_loadu(chirp + 2 * j)));
    v4f_storeu(a_buf + 2 * j + 4,
        v4f_mul(v4f_dup_hi(vr), v4f_loadu(chirp + 2 * j + 4)));
  }
#endif
  for (; j < end0; j++) {
    float xr = r[j];
    a_buf[2 * j]     = xr * chirp[2 * j];
    a_buf[2 * j + 1] = xr * chirp[2 * j + 1];
  }

#ifdef FFTPACK_HAS_AVX
  for (; j <= n - 8; j += 8) {
    v8f r0, r1;
    v8f_dup_pairs(v8f_loadu(r + j), &r0, &r1);
    v8f w0 = v8f_neg(v8f_rev_pairs(v8f_loadu(chirp + 2 * (n - j - 3))));
    v8f w1 = v8f_neg(v8f_rev_pairs(v8f_loadu(chirp + 2 * (n - j - 7))));
    v8f_storeu(a_buf + 2 * j,     v8f_mul(r0, w0));
    v8f_storeu(a_buf + 2 * j + 8, v8f_mul(r1, w1));
  }
#endif
#ifdef FFTPACK_HAS_SIMD
  for (; j <= n - 4; j += 4) {
    v4f vr = v4f_loadu(r + j);
    v4f w0 = v4f_neg(v4f_swap_pairs(v4f_loadu(chirp + 2 * (n - j - 1))));
    v4f w1 = v4f_neg(v4f_swap_pairs(v4f_loadu(chirp + 2 * (n - j - 3))));
    v4f_storeu(a_buf + 2 * j,     v4f_mul(v4f_dup_lo(vr), w0));
    v4f_storeu(a_buf + 2 * j + 4, v4f_mul(v4f_dup_hi(vr), w1));
  }
#endif
  for (; j < n; j++) {
    float xr = -r[j];
    int jc = n - j;
    a_buf[2 * j]     = xr * chirp[2 * jc];
    a_buf[2 * j + 1] = xr * chirp[2 * jc + 1];
  }
}

/* Unpack Hermitian half-complex r[0..n-1] and pre-multiply by conj(chirp).
   Uses chirp[n - k] = -chirp[k] so chirp is loaded only once per pair. */
static inline void bluestein_hermitian_pre_chirp(
    float * FFTPACK_RESTRICT a_buf, const float * FFTPACK_RESTRICT r,
    const float * FFTPACK_RESTRICT chirp, int n) {
  a_buf[0] = r[0] * chirp[0];
  a_buf[1] = -r[0] * chirp[1];
  int half = (n - 1) / 2;
  int k = 1;
#ifdef FFTPACK_HAS_AVX
  for (; k <= half - 3; k += 4) {
    v8f vr = v8f_loadu(r + 2 * k - 1);
    v8f w  = v8f_loadu(chirp + 2 * k);
    v8f_storeu(a_buf + 2 * k, v8f_cmul_conj(vr, w));

    int kc_base = n - k - 3;
    v8f vrc = v8f_rev_pairs(v8f_conj(vr));
    v8f wc  = v8f_neg(v8f_rev_pairs(w));
    v8f_storeu(a_buf + 2 * kc_base, v8f_cmul_conj(vrc, wc));
  }
#endif
#ifdef FFTPACK_HAS_SIMD
  for (; k <= half - 1; k += 2) {
    v4f vr = v4f_loadu(r + 2 * k - 1);
    v4f w  = v4f_loadu(chirp + 2 * k);
    v4f_storeu(a_buf + 2 * k, v4f_cmul_conj(vr, w));

    int kc_base = n - k - 1;
    v4f vrc = v4f_swap_pairs(v4f_conj(vr));
    v4f wc  = v4f_neg(v4f_swap_pairs(w));
    v4f_storeu(a_buf + 2 * kc_base, v4f_cmul_conj(vrc, wc));
  }
#endif
  for (; k <= half; k++) {
    float re = r[2 * k - 1];
    float im = r[2 * k];
    float wr = chirp[2 * k];
    float wi = -chirp[2 * k + 1];

    /* Bin k: (re + i*im) * (wr + i*wi) */
    a_buf[2 * k]     = re * wr - im * wi;
    a_buf[2 * k + 1] = re * wi + im * wr;

    /* Mirror bin n - k: (re - i*im) * (-wr - i*wi) */
    int kc = n - k;
    a_buf[2 * kc]     = -re * wr - im * wi;
    a_buf[2 * kc + 1] = -re * wi + im * wr;
  }
}

/* Real output post-multiply: r[j] = Re(a_buf[j] * conj(chirp[j])) */
static inline void bluestein_real_post_chirp(
    float * FFTPACK_RESTRICT r, const float * FFTPACK_RESTRICT a_buf,
    const float * FFTPACK_RESTRICT chirp, int n) {
  int half = (n - 1) / 2;
  int end0 = half + 1;
  int j = 0;
#ifdef FFTPACK_HAS_AVX
  for (; j <= end0 - 8; j += 8) {
    v8f ar, ai, wr, wi;
    v8f_deinterleave(a_buf + 2 * j, &ar, &ai);
    v8f_deinterleave(chirp + 2 * j, &wr, &wi);
    v8f_storeu(r + j, v8f_fmadd(ar, wr, v8f_mul(ai, wi)));
  }
#endif
#ifdef FFTPACK_HAS_SIMD
  for (; j <= end0 - 4; j += 4) {
    v4f ar, ai, wr, wi;
    v4f_deinterleave(a_buf + 2 * j, &ar, &ai);
    v4f_deinterleave(chirp + 2 * j, &wr, &wi);
    v4f_storeu(r + j, v4f_fmadd(ar, wr, v4f_mul(ai, wi)));
  }
#endif
  for (; j < end0; j++) {
    r[j] = a_buf[2 * j] * chirp[2 * j] + a_buf[2 * j + 1] * chirp[2 * j + 1];
  }

#ifdef FFTPACK_HAS_AVX
  for (; j <= n - 8; j += 8) {
    v8f ar, ai, wr, wi;
    v8f_deinterleave(a_buf + 2 * j, &ar, &ai);
    v8f_deinterleave_rev(chirp + 2 * (n - j - 7), &wr, &wi);
    v8f_storeu(r + j, v8f_neg(v8f_fmadd(ar, wr, v8f_mul(ai, wi))));
  }
#endif
#ifdef FFTPACK_HAS_SIMD
  for (; j <= n - 4; j += 4) {
    v4f ar, ai, wr, wi;
    v4f_deinterleave(a_buf + 2 * j, &ar, &ai);
    v4f_deinterleave_rev(chirp + 2 * (n - j - 3), &wr, &wi);
    v4f_storeu(r + j, v4f_neg(v4f_fmadd(ar, wr, v4f_mul(ai, wi))));
  }
#endif
  for (; j < n; j++) {
    int jc = n - j;
    r[j] = -(a_buf[2 * j] * chirp[2 * jc] +
             a_buf[2 * j + 1] * chirp[2 * jc + 1]);
  }
}

/*
 * In-place Bluestein RFFT for odd prime n >= BLUESTEIN_MIN_PRIME (non-Rader):
 * reads/writes real or half-complex r[0..n-1] directly, using 32B-aligned
 * conv_work (4*m floats).
 */
void fftpack_real_blue_prime_fwd(const fftpack_prime_node_t *node,
                                 float * FFTPACK_RESTRICT r,
                                 float * FFTPACK_RESTRICT conv_work) {
  int n = node->ip;
  int m = node->m;
  float *a_buf    = conv_work;
  float *inner_ch = a_buf + 2 * m;

  bluestein_real_pre_chirp(a_buf, r, node->chirp, n);
  memset(a_buf + 2 * n, 0, (size_t)(2 * (m - n)) * sizeof(float));

  cfftf1(m, a_buf, inner_ch, node->wa_m, node->ifac_m, NULL, NULL, -1.0f);
  bluestein_cmul_kernel_vec(a_buf, node->kernel_fft, m);
  cfftf1(m, a_buf, inner_ch, node->wa_m, node->ifac_m, NULL, NULL, +1.0f);

  r[0] = a_buf[0] * node->chirp[0] - a_buf[1] * node->chirp[1];
  bluestein_cmul_vec(r + 1, a_buf + 2, node->chirp + 2, (n - 1) / 2);
}

void fftpack_real_blue_prime_bwd(const fftpack_prime_node_t *node,
                                 float * FFTPACK_RESTRICT r,
                                 float * FFTPACK_RESTRICT conv_work) {
  int n = node->ip;
  int m = node->m;
  float *a_buf    = conv_work;
  float *inner_ch = a_buf + 2 * m;

  bluestein_hermitian_pre_chirp(a_buf, r, node->chirp, n);
  memset(a_buf + 2 * n, 0, (size_t)(2 * (m - n)) * sizeof(float));

  cfftf1(m, a_buf, inner_ch, node->wa_m, node->ifac_m, NULL, NULL, -1.0f);
  bluestein_cmul_kernel_conj_vec(a_buf, node->kernel_fft, m);
  cfftf1(m, a_buf, inner_ch, node->wa_m, node->ifac_m, NULL, NULL, +1.0f);

  bluestein_real_post_chirp(r, a_buf, node->chirp, n);
}
#endif
