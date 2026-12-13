/****************************************************************************
 *                                                                          *
 * THIS FILE IS PART OF THE FFTPACK-C99 LIBRARY SOURCE CODE.                *
 *                                                                          *
 ****************************************************************************

  file: fft_internal.h
  function: Internal declarations, arena allocator, and shared helpers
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

/* ==========================================================================
 * Two-Pass Contiguous Arena Bump Allocator
 *   - Dry-run mode (base == NULL): computes exact byte size with worst-case
 *     31-byte SIMD alignment slack on the first >pointer-aligned allocation.
 *   - Carve mode (base != NULL): carves non-overlapping typed sub-buffers
 *     with plan header at offset 0 (so free(plan) works directly) and all
 *     32-byte SIMD slices aligned to hardware 32-byte boundaries.
 * ========================================================================== */

#define FFTPACK_PLAN_ALIGN sizeof(void *)

typedef struct {
  unsigned char *base;
  size_t offset;
  size_t sync_origin;
  int synced32;
  int overflow;
} fftpack_arena_t;

static inline void fftpack_arena_init(fftpack_arena_t *c, void *mem) {
  c->base        = (unsigned char *)mem;
  c->offset      = 0u;
  c->sync_origin = 0u;
  c->synced32    = 0;
  c->overflow    = 0;
}

static inline int fftpack_mem_is_aligned(const void *mem) {
  return mem != NULL &&
         (((uintptr_t)mem & (uintptr_t)(FFTPACK_PLAN_ALIGN - 1u)) == 0u);
}

static inline void *fftpack_arena_alloc(fftpack_arena_t *c, size_t count,
                                        size_t elem_size, size_t align) {
  if (c->overflow || count == 0u)
    return NULL;
  if (elem_size > 0u && count > SIZE_MAX / elem_size) {
    c->overflow = 1;
    return NULL;
  }
  size_t bytes = count * elem_size;

  if (!c->synced32 && align > FFTPACK_PLAN_ALIGN) {
    size_t pad = 31u;
    if (c->base != NULL) {
      uintptr_t addr = (uintptr_t)c->base + (uintptr_t)c->offset;
      uintptr_t aligned = (addr + (uintptr_t)31u) & ~(uintptr_t)31u;
      pad = (size_t)(aligned - addr);
    }
    if (c->offset > SIZE_MAX - pad) {
      c->overflow = 1;
      return NULL;
    }
    c->offset += pad;
    c->sync_origin = c->offset;
    c->synced32 = 1;
  }

  size_t base_org = c->synced32 ? c->sync_origin : 0u;
  size_t rel = c->offset - base_org;
  size_t mask = align - 1u;
  if (rel > SIZE_MAX - mask) {
    c->overflow = 1;
    return NULL;
  }
  size_t aligned_rel = (rel + mask) & ~mask;
  if (base_org > SIZE_MAX - aligned_rel ||
      base_org + aligned_rel > SIZE_MAX - bytes) {
    c->overflow = 1;
    return NULL;
  }
  size_t start = base_org + aligned_rel;
  c->offset = start + bytes;
  return (c->base != NULL) ? (void *)(c->base + start) : NULL;
}

/* Advances p by 0..7 floats to a 32-byte boundary (requires +8 float slack) */
static inline float *fftpack_align32(float *p) {
  uintptr_t rem = (uintptr_t)p & 31u;
  size_t pad = (rem == 0u) ? 0u : ((32u - rem) / sizeof(float));
  return p + pad;
}

/* Rounds a float count up to a multiple of 8 floats (32 bytes) */
static inline size_t fftpack_round8(size_t count) {
  return (count + 7u) & ~(size_t)7u;
}

/* Base ifac capacity: 2 header entries + up to 18 radix/prime factors */
#define FFTPACK_IFAC_MAX 20

/* Stack scratch threshold (m <= 256 -> 1024 floats = 4 KiB stack buffer) */
#define FFTPACK_INIT_STACK_M     256
#define FFTPACK_INIT_STACK_FLOATS (4 * FFTPACK_INIT_STACK_M)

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

#ifndef FFTPACK_NO_BLUESTEIN
/*
 * Prime crossover threshold between O(p^2) generic passg/dradfg and O(p log p)
 * 5-smooth Rader / Bluestein convolution (uniform across complex and real
 * transforms). Overridable via -DBLUESTEIN_MIN_PRIME=...
 */
#  ifdef FFTPACK_HAS_AVX
#    ifndef BLUESTEIN_MIN_PRIME
#      define BLUESTEIN_MIN_PRIME 29
#    endif
#  elif defined(FFTPACK_HAS_SIMD)
#    ifndef BLUESTEIN_MIN_PRIME
#      define BLUESTEIN_MIN_PRIME 31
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

/* True if odd prime ip uses 5-smooth Rader (ip - 1 = 2^a 3^b 5^c) */
static inline int fftpack_is_rader_prime(int ip) {
  if (ip < BLUESTEIN_MIN_PRIME)
    return 0;
  int m = ip - 1;
  while ((m & 1) == 0) m >>= 1;
  while (m % 3 == 0)   m /= 3;
  while (m % 5 == 0)   m /= 5;
  return m == 1;
}

/* Inner 5-smooth FFT length m for prime ip >= BLUESTEIN_MIN_PRIME */
static inline int fftpack_conv_m(int ip) {
  return fftpack_is_rader_prime(ip)
             ? (ip - 1)
             : fftpack_next_smooth5(2 * ip - 1);
}

/* Modular exponentiation (base^exp mod m) using 64-bit intermediate products */
static inline int fftpack_powmod(int base, int exp, int mod) {
  uint64_t res = 1u;
  uint64_t b   = (uint64_t)(base % mod);
  uint64_t m   = (uint64_t)mod;
  while (exp > 0) {
    if (exp & 1)
      res = (res * b) % m;
    b = (b * b) % m;
    exp >>= 1;
  }
  return (int)res;
}

/* Smallest primitive root modulo odd prime ip when ip - 1 is 5-smooth */
static inline int fftpack_primitive_root_smooth5(int ip) {
  int m = ip - 1;
  int has3 = (m % 3 == 0);
  int has5 = (m % 5 == 0);
  for (int g = 2; g < ip; g++) {
    if (fftpack_powmod(g, m / 2, ip) == 1)
      continue;
    if (has3 && fftpack_powmod(g, m / 3, ip) == 1)
      continue;
    if (has5 && fftpack_powmod(g, m / 5, ip) == 1)
      continue;
    return g;
  }
  return 2;
}

/* Largest prime factor >= BLUESTEIN_MIN_PRIME in ifac, or 0 if none */
static inline int fftpack_bluestein_max_prime(const int *ifac) {
  int nf = ifac[1];
  if (nf <= 0)
    return 0;
  int last_ip = ifac[nf + 1];
  return (last_ip >= BLUESTEIN_MIN_PRIME) ? last_ip : 0;
}

/* Precomputed per-prime Rader or Bluestein sub-plan node */
typedef struct {
  int ip;
  int m;
  int is_rader;
  int ifac_m[FFTPACK_IFAC_MAX];
  float *wa_m;        /* 32B-aligned twiddles for length-m CFFT (2*m floats) */
  float *kernel_fft;  /* 32B-aligned half kernel DFT (2*(m/2 + 1) floats) */
  float *chirp;       /* 32B-aligned half chirp (ip + 1 floats, Bluestein) */
  uint32_t *perm;     /* Half-permutation g^v mod ip (m/2 uint32_t, Rader) */
} fftpack_prime_node_t;

/* Counts distinct prime factors >= BLUESTEIN_MIN_PRIME in ifac and sets
   *m_max_out to the maximum inner 5-smooth FFT size m across them. */
static inline int fftpack_count_conv_primes(const int *ifac, int *m_max_out) {
  int nf = ifac[1];
  int count = 0;
  int m_max = 0;
  int prev_ip = 0;
  for (int k = 0; k < nf; k++) {
    int ip = ifac[k + 2];
    if (ip >= BLUESTEIN_MIN_PRIME && ip != prev_ip) {
      int m = fftpack_conv_m(ip);
      if (m > m_max)
        m_max = m;
      count++;
      prev_ip = ip;
    }
  }
  *m_max_out = m_max;
  return count;
}

/* Carves per-prime nodes and their 32B-aligned float / uint32_t sub-arrays */
static inline fftpack_prime_node_t *fftpack_layout_prime_nodes(
    fftpack_arena_t *c, const int *ifac, int num_primes) {
  if (num_primes <= 0)
    return NULL;
  fftpack_prime_node_t *nodes = (fftpack_prime_node_t *)fftpack_arena_alloc(
      c, (size_t)num_primes, sizeof(fftpack_prime_node_t), FFTPACK_PLAN_ALIGN);
  int nf = ifac[1];
  int prev_ip = 0;
  int idx = 0;
  for (int k = 0; k < nf; k++) {
    int ip = ifac[k + 2];
    if (ip >= BLUESTEIN_MIN_PRIME && ip != prev_ip) {
      int m = fftpack_conv_m(ip);
      int is_rad = (m == ip - 1);
      float *wa_m = (float *)fftpack_arena_alloc(
          c, 2u * (size_t)m, sizeof(float), 32u);
      float *kfft = (float *)fftpack_arena_alloc(
          c, 2u * (size_t)(m / 2 + 1), sizeof(float), 32u);
      float *chirp = NULL;
      uint32_t *perm = NULL;
      if (is_rad) {
        perm = (uint32_t *)fftpack_arena_alloc(
            c, (size_t)(m / 2), sizeof(uint32_t), 16u);
      } else {
        chirp = (float *)fftpack_arena_alloc(
            c, (size_t)(ip + 1), sizeof(float), 32u);
      }
      if (nodes != NULL) {
        nodes[idx].ip         = ip;
        nodes[idx].m          = m;
        nodes[idx].is_rader   = is_rad;
        nodes[idx].wa_m       = wa_m;
        nodes[idx].kernel_fft = kfft;
        nodes[idx].chirp      = chirp;
        nodes[idx].perm       = perm;
      }
      idx++;
      prev_ip = ip;
    }
  }
  return nodes;
}

void fftpack_init_prime_nodes(fftpack_prime_node_t *nodes, int num_primes,
                              float *conv_scratch);
void fftpack_blue_exec_inplace(const fftpack_prime_node_t *node, float *a_buf,
                               float *inner_ch, float isign);
void fftpack_rader_conv_core(const fftpack_prime_node_t *node, float *a_buf,
                             float *inner_ch, float isign);
void fftpack_real_blue_prime_fwd(const fftpack_prime_node_t *node,
                                 float * FFTPACK_RESTRICT r,
                                 float * FFTPACK_RESTRICT conv_work);
void fftpack_real_blue_prime_bwd(const fftpack_prime_node_t *node,
                                 float * FFTPACK_RESTRICT r,
                                 float * FFTPACK_RESTRICT conv_work);
#endif /* !FFTPACK_NO_BLUESTEIN */

/* Sub-plan arena carve (pure layout: computes *raw_work_out and *init_work_out
   in floats) and table populate helpers shared across TUs */
fftpack_cfft_plan *fftpack_cfft_carve(int n, fftpack_arena_t *c,
                                      size_t *raw_work_out,
                                      size_t *init_work_out);
void fftpack_cfft_populate(fftpack_cfft_plan *plan, float *init_work);

fftpack_drfft_plan *fftpack_drfft_carve(int n, fftpack_arena_t *c,
                                        size_t *raw_work_out,
                                        size_t *init_work_out);
void fftpack_drfft_populate(fftpack_drfft_plan *plan, float *init_work);

fftpack_dcosq_plan *fftpack_dcosq_carve(int n, fftpack_arena_t *c,
                                        size_t *raw_work_out,
                                        size_t *init_work_out);
void fftpack_dcosq_populate(fftpack_dcosq_plan *plan, float *init_work);

/* Finalizes an arena layout by carving either the embedded work buffer
   (with_work != 0) or a one-time init tail when init_work > stack cap. */
static inline float *fftpack_arena_carve_work(fftpack_arena_t *c,
                                              int with_work, size_t raw_work,
                                              size_t init_work,
                                              float **plan_work_out) {
  if (with_work) {
    size_t wlen = (raw_work > init_work) ? raw_work : init_work;
    float *w = (float *)fftpack_arena_alloc(c, wlen, sizeof(float), 32u);
    if (plan_work_out != NULL)
      *plan_work_out = w;
    return w;
  }
  if (plan_work_out != NULL)
    *plan_work_out = NULL;
  if (init_work > (size_t)FFTPACK_INIT_STACK_FLOATS) {
    return (float *)fftpack_arena_alloc(c, init_work, sizeof(float), 32u);
  }
  return NULL;
}

#endif /* FFTPACK_INTERNAL_H */
