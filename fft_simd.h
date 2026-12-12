/****************************************************************************
 *                                                                          *
 * THIS FILE IS PART OF THE FFTPACK-C99 LIBRARY SOURCE CODE.                *
 *                                                                          *
 ****************************************************************************

  file: fft_simd.h
  function: 128-bit SSE2/SSE3, 256-bit AVX/AVX2+FMA & NEON SIMD helpers
  notes: Private header shared across translation units (not installed);
         released into the public domain under The Unlicense

 ****************************************************************************/

#ifndef FFTPACK_SIMD_H
#define FFTPACK_SIMD_H

#include <stddef.h>
#include <stdint.h>

#if !defined(FFTPACK_NO_SIMD)
#  if defined(__SSE2__) || defined(_M_X64) || \
      (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#    define FFTPACK_SIMD_X86 1
#    include <immintrin.h>
     typedef __m128 v4f;
#    if defined(__FMA__) || (defined(_MSC_VER) && defined(__AVX2__))
#      define FFTPACK_HAS_FMA 1
#    endif
#    if defined(__AVX__)
#      define FFTPACK_HAS_AVX 1
       typedef __m256 v8f;
#    endif
#  elif defined(__ARM_NEON) || defined(__aarch64__)
#    define FFTPACK_SIMD_NEON 1
#    include <arm_neon.h>
     typedef float32x4_t v4f;
#  endif
#endif

#if defined(FFTPACK_SIMD_X86) || defined(FFTPACK_SIMD_NEON)
#  define FFTPACK_HAS_SIMD 1

static inline v4f v4f_loadu(const float *p) {
#if defined(FFTPACK_SIMD_X86)
  return _mm_loadu_ps(p);
#else
  return vld1q_f32(p);
#endif
}

static inline void v4f_storeu(float *p, v4f a) {
#if defined(FFTPACK_SIMD_X86)
  _mm_storeu_ps(p, a);
#else
  vst1q_f32(p, a);
#endif
}

static inline v4f v4f_set1(float x) {
#if defined(FFTPACK_SIMD_X86)
  return _mm_set1_ps(x);
#else
  return vdupq_n_f32(x);
#endif
}

static inline v4f v4f_setr(float a, float b, float c, float d) {
#if defined(FFTPACK_SIMD_X86)
  return _mm_setr_ps(a, b, c, d);
#else
  const float tmp[4] = { a, b, c, d };
  return vld1q_f32(tmp);
#endif
}

static inline v4f v4f_add(v4f a, v4f b) {
#if defined(FFTPACK_SIMD_X86)
  return _mm_add_ps(a, b);
#else
  return vaddq_f32(a, b);
#endif
}

static inline v4f v4f_sub(v4f a, v4f b) {
#if defined(FFTPACK_SIMD_X86)
  return _mm_sub_ps(a, b);
#else
  return vsubq_f32(a, b);
#endif
}

static inline v4f v4f_mul(v4f a, v4f b) {
#if defined(FFTPACK_SIMD_X86)
  return _mm_mul_ps(a, b);
#else
  return vmulq_f32(a, b);
#endif
}

static inline v4f v4f_neg(v4f a) {
#if defined(FFTPACK_SIMD_X86)
  return _mm_xor_ps(a, _mm_set1_ps(-0.0f));
#else
  return vnegq_f32(a);
#endif
}

/* Fused/combined multiply-add: a * b + c */
static inline v4f v4f_fmadd(v4f a, v4f b, v4f c) {
#if defined(FFTPACK_SIMD_X86)
#  if defined(FFTPACK_HAS_FMA)
  return _mm_fmadd_ps(a, b, c);
#  else
  return _mm_add_ps(_mm_mul_ps(a, b), c);
#  endif
#elif defined(__aarch64__)
  return vfmaq_f32(c, a, b);
#else
  return vmlaq_f32(c, a, b);
#endif
}

/* Fused/combined negative multiply-add: c - a * b */
static inline v4f v4f_fnmadd(v4f a, v4f b, v4f c) {
#if defined(FFTPACK_SIMD_X86)
#  if defined(FFTPACK_HAS_FMA)
  return _mm_fnmadd_ps(a, b, c);
#  else
  return _mm_sub_ps(c, _mm_mul_ps(a, b));
#  endif
#elif defined(__aarch64__)
  return vfmsq_f32(c, a, b);
#else
  return vmlsq_f32(c, a, b);
#endif
}

/* Negates imaginary lanes of 2 interleaved complex pairs: [r0, -i0, r1, -i1] */
static inline v4f v4f_conj(v4f a) {
#if defined(FFTPACK_SIMD_X86)
  return _mm_xor_ps(a, _mm_setr_ps(0.0f, -0.0f, 0.0f, -0.0f));
#else
  const uint32_t m[4] = { 0u, 0x80000000u, 0u, 0x80000000u };
  return vreinterpretq_f32_u32(
      veorq_u32(vreinterpretq_u32_f32(a), vld1q_u32(m)));
#endif
}

/*
 * Standard complex multiply (isign = +1):
 *   (ar + i*ai) * (wr + i*wi) = (ar*wr - ai*wi) + i*(ar*wi + ai*wr)
 */
static inline v4f v4f_cmul(v4f a, v4f w) {
#if defined(FFTPACK_SIMD_X86)
#  if defined(__SSE3__) || defined(__AVX__)
  v4f a_re = _mm_moveldup_ps(a);
  v4f a_im = _mm_movehdup_ps(a);
#  else
  v4f a_re = _mm_shuffle_ps(a, a, _MM_SHUFFLE(2, 2, 0, 0));
  v4f a_im = _mm_shuffle_ps(a, a, _MM_SHUFFLE(3, 3, 1, 1));
#  endif
  v4f w_sw = _mm_shuffle_ps(w, w, _MM_SHUFFLE(2, 3, 0, 1));
#  if defined(FFTPACK_HAS_FMA)
  return _mm_fmaddsub_ps(a_re, w, _mm_mul_ps(a_im, w_sw));
#  elif defined(__SSE3__) || defined(__AVX__)
  return _mm_addsub_ps(_mm_mul_ps(a_re, w), _mm_mul_ps(a_im, w_sw));
#  else
  const v4f alt_sign = _mm_setr_ps(-0.0f, 0.0f, -0.0f, 0.0f);
  return _mm_add_ps(_mm_mul_ps(a_re, w),
                    _mm_xor_ps(_mm_mul_ps(a_im, w_sw), alt_sign));
#  endif
#elif defined(__aarch64__)
  v4f a_re = vtrn1q_f32(a, a);
  v4f a_im = vtrn2q_f32(a, a);
  v4f w_sw = vrev64q_f32(w);
  const uint32_t m_alt[4] = { 0x80000000u, 0u, 0x80000000u, 0u };
  v4f w_sw_s = vreinterpretq_f32_u32(
      veorq_u32(vreinterpretq_u32_f32(w_sw), vld1q_u32(m_alt)));
  return vfmaq_f32(vmulq_f32(a_re, w), a_im, w_sw_s);
#else
  float32x2x2_t ap = vuzp_f32(vget_low_f32(a), vget_high_f32(a));
  float32x2x2_t wp = vuzp_f32(vget_low_f32(w), vget_high_f32(w));
  float32x2_t re = vmls_f32(vmul_f32(ap.val[0], wp.val[0]),
                            ap.val[1], wp.val[1]);
  float32x2_t im = vmla_f32(vmul_f32(ap.val[0], wp.val[1]),
                            ap.val[1], wp.val[0]);
  float32x2x2_t r = vzip_f32(re, im);
  return vcombine_f32(r.val[0], r.val[1]);
#endif
}

/*
 * Conjugate complex multiply (isign = -1):
 *   (ar + i*ai) * (wr - i*wi) = (ar*wr + ai*wi) + i*(ai*wr - ar*wi)
 */
static inline v4f v4f_cmul_conj(v4f a, v4f w) {
#if defined(FFTPACK_SIMD_X86)
#  if defined(__SSE3__) || defined(__AVX__)
  v4f a_re = _mm_moveldup_ps(a);
  v4f a_im = _mm_movehdup_ps(a);
#  else
  v4f a_re = _mm_shuffle_ps(a, a, _MM_SHUFFLE(2, 2, 0, 0));
  v4f a_im = _mm_shuffle_ps(a, a, _MM_SHUFFLE(3, 3, 1, 1));
#  endif
  v4f w_sw = _mm_shuffle_ps(w, w, _MM_SHUFFLE(2, 3, 0, 1));
#  if defined(FFTPACK_HAS_FMA)
  return _mm_fmsubadd_ps(a_im, w_sw, _mm_mul_ps(a_re, w));
#  else
  const v4f conj_mask = _mm_setr_ps(0.0f, -0.0f, 0.0f, -0.0f);
  v4f p1 = _mm_mul_ps(_mm_xor_ps(a_re, conj_mask), w);
  return _mm_add_ps(p1, _mm_mul_ps(a_im, w_sw));
#  endif
#elif defined(__aarch64__)
  v4f a_re = vtrn1q_f32(a, a);
  v4f a_im = vtrn2q_f32(a, a);
  v4f w_sw = vrev64q_f32(w);
  const uint32_t m_conj[4] = { 0u, 0x80000000u, 0u, 0x80000000u };
  v4f a_re_s = vreinterpretq_f32_u32(
      veorq_u32(vreinterpretq_u32_f32(a_re), vld1q_u32(m_conj)));
  return vfmaq_f32(vmulq_f32(a_re_s, w), a_im, w_sw);
#else
  float32x2x2_t ap = vuzp_f32(vget_low_f32(a), vget_high_f32(a));
  float32x2x2_t wp = vuzp_f32(vget_low_f32(w), vget_high_f32(w));
  float32x2_t re = vmla_f32(vmul_f32(ap.val[0], wp.val[0]),
                            ap.val[1], wp.val[1]);
  float32x2_t im = vmls_f32(vmul_f32(ap.val[1], wp.val[0]),
                            ap.val[0], wp.val[1]);
  float32x2x2_t r = vzip_f32(re, im);
  return vcombine_f32(r.val[0], r.val[1]);
#endif
}

/* Multiply 2 complex values by (isign * i) for isign = -1 (-i):
   [re, im] -> [+im, -re] */
static inline v4f v4f_mul_neg_i_neg(v4f d) {
#if defined(FFTPACK_SIMD_X86)
  v4f sw = _mm_shuffle_ps(d, d, _MM_SHUFFLE(2, 3, 0, 1));
  return _mm_xor_ps(sw, _mm_setr_ps(0.0f, -0.0f, 0.0f, -0.0f));
#else
  v4f sw = vrev64q_f32(d);
  const uint32_t m_neg[4] = { 0u, 0x80000000u, 0u, 0x80000000u };
  return vreinterpretq_f32_u32(
      veorq_u32(vreinterpretq_u32_f32(sw), vld1q_u32(m_neg)));
#endif
}

/* Multiply 2 complex values by (isign * i) for isign = +1 (+i):
   [re, im] -> [-im, +re] */
static inline v4f v4f_mul_neg_i_pos(v4f d) {
#if defined(FFTPACK_SIMD_X86)
  v4f sw = _mm_shuffle_ps(d, d, _MM_SHUFFLE(2, 3, 0, 1));
  return _mm_xor_ps(sw, _mm_setr_ps(-0.0f, 0.0f, -0.0f, 0.0f));
#else
  v4f sw = vrev64q_f32(d);
  const uint32_t m_pos[4] = { 0x80000000u, 0u, 0x80000000u, 0u };
  return vreinterpretq_f32_u32(
      veorq_u32(vreinterpretq_u32_f32(sw), vld1q_u32(m_pos)));
#endif
}

/* 64-bit pair-combining and swap helpers for interleaved complex vectors */
static inline v4f v4f_lo_lo(v4f a, v4f b) {
#if defined(FFTPACK_SIMD_X86)
  return _mm_movelh_ps(a, b);
#else
  return vcombine_f32(vget_low_f32(a), vget_low_f32(b));
#endif
}

static inline v4f v4f_hi_hi(v4f a, v4f b) {
#if defined(FFTPACK_SIMD_X86)
  return _mm_movehl_ps(b, a);
#else
  return vcombine_f32(vget_high_f32(a), vget_high_f32(b));
#endif
}

static inline v4f v4f_lo_hi(v4f a, v4f b) {
#if defined(FFTPACK_SIMD_X86)
  return _mm_shuffle_ps(a, b, _MM_SHUFFLE(3, 2, 1, 0));
#else
  return vcombine_f32(vget_low_f32(a), vget_high_f32(b));
#endif
}

static inline v4f v4f_hi_lo(v4f a, v4f b) {
#if defined(FFTPACK_SIMD_X86)
  return _mm_shuffle_ps(a, b, _MM_SHUFFLE(1, 0, 3, 2));
#else
  return vcombine_f32(vget_high_f32(a), vget_low_f32(b));
#endif
}

/* Swaps the two complex pairs: [r0, i0, r1, i1] -> [r1, i1, r0, i0] */
static inline v4f v4f_swap_pairs(v4f a) {
#if defined(FFTPACK_SIMD_X86)
  return _mm_shuffle_ps(a, a, _MM_SHUFFLE(1, 0, 3, 2));
#else
  return vextq_f32(a, a, 2);
#endif
}

/* Negates complex pair 0 while keeping pair 1 unchanged: [-c0, +c1] */
static inline v4f v4f_neg_pair0(v4f a) {
#if defined(FFTPACK_SIMD_X86)
  return _mm_xor_ps(a, _mm_setr_ps(-0.0f, -0.0f, 0.0f, 0.0f));
#else
  const uint32_t m_p0[4] = { 0x80000000u, 0x80000000u, 0u, 0u };
  return vreinterpretq_f32_u32(
      veorq_u32(vreinterpretq_u32_f32(a), vld1q_u32(m_p0)));
#endif
}

/* Duplicates lower 2 floats into pairs: [a, b, c, d] -> [a, a, b, b] */
static inline v4f v4f_dup_lo(v4f a) {
#if defined(FFTPACK_SIMD_X86)
  return _mm_unpacklo_ps(a, a);
#elif defined(__aarch64__)
  return vzip1q_f32(a, a);
#else
  float32x2_t lo = vget_low_f32(a);
  float32x2x2_t z = vzip_f32(lo, lo);
  return vcombine_f32(z.val[0], z.val[1]);
#endif
}

/* Duplicates upper 2 floats into pairs: [a, b, c, d] -> [c, c, d, d] */
static inline v4f v4f_dup_hi(v4f a) {
#if defined(FFTPACK_SIMD_X86)
  return _mm_unpackhi_ps(a, a);
#elif defined(__aarch64__)
  return vzip2q_f32(a, a);
#else
  float32x2_t hi = vget_high_f32(a);
  float32x2x2_t z = vzip_f32(hi, hi);
  return vcombine_f32(z.val[0], z.val[1]);
#endif
}

/* Reverses the 4 float lanes: [a, b, c, d] -> [d, c, b, a] */
static inline v4f v4f_rev(v4f a) {
#if defined(FFTPACK_SIMD_X86)
  return _mm_shuffle_ps(a, a, _MM_SHUFFLE(0, 1, 2, 3));
#else
  v4f sw = vrev64q_f32(a);
  return vcombine_f32(vget_high_f32(sw), vget_low_f32(sw));
#endif
}

/*
 * De-interleaves 8 consecutive floats [r0, i0, r1, i1, r2, i2, r3, i3]
 * into re = [r0, r1, r2, r3] and im = [i0, i1, i2, i3].
 */
static inline void v4f_deinterleave(const float *p, v4f *re, v4f *im) {
#if defined(FFTPACK_SIMD_X86)
  v4f v0 = _mm_loadu_ps(p);
  v4f v1 = _mm_loadu_ps(p + 4);
  *re = _mm_shuffle_ps(v0, v1, _MM_SHUFFLE(2, 0, 2, 0));
  *im = _mm_shuffle_ps(v0, v1, _MM_SHUFFLE(3, 1, 3, 1));
#else
  float32x4x2_t d = vld2q_f32(p);
  *re = d.val[0];
  *im = d.val[1];
#endif
}

/*
 * De-interleaves 8 consecutive floats [r0, i0, r1, i1, r2, i2, r3, i3]
 * in REVERSE complex-pair order:
 *   re = [r3, r2, r1, r0], im = [i3, i2, i1, i0].
 */
static inline void v4f_deinterleave_rev(const float *p, v4f *re, v4f *im) {
#if defined(FFTPACK_SIMD_X86)
  v4f v0 = _mm_loadu_ps(p);
  v4f v1 = _mm_loadu_ps(p + 4);
  *re = _mm_shuffle_ps(v1, v0, _MM_SHUFFLE(0, 2, 0, 2));
  *im = _mm_shuffle_ps(v1, v0, _MM_SHUFFLE(1, 3, 1, 3));
#else
  float32x4x2_t d = vld2q_f32(p);
  *re = v4f_rev(d.val[0]);
  *im = v4f_rev(d.val[1]);
#endif
}

/*
 * Interleaves re = [r0, r1, r2, r3] and im = [i0, i1, i2, i3]
 * and stores 8 consecutive floats [r0, i0, r1, i1, r2, i2, r3, i3].
 */
static inline void v4f_interleave_store(float *p, v4f re, v4f im) {
#if defined(FFTPACK_SIMD_X86)
  _mm_storeu_ps(p,     _mm_unpacklo_ps(re, im));
  _mm_storeu_ps(p + 4, _mm_unpackhi_ps(re, im));
#else
  float32x4x2_t d = { { re, im } };
  vst2q_f32(p, d);
#endif
}

/*
 * Interleaves and stores in REVERSE complex-pair order:
 * Given re = [r0, r1, r2, r3], im = [i0, i1, i2, i3],
 * writes [r3, i3, r2, i2, r1, i1, r0, i0] to p[0..7].
 */
static inline void v4f_interleave_store_rev(float *p, v4f re, v4f im) {
  v4f_interleave_store(p, v4f_rev(re), v4f_rev(im));
}

/*
 * De-interleaves 12 consecutive floats [a0, b0, c0, a1, b1, c1, ...]
 * into a = [a0..a3], b = [b0..b3], c = [c0..c3].
 */
static inline void v4f_deinterleave3(const float *p, v4f *a, v4f *b, v4f *c) {
#if defined(FFTPACK_SIMD_X86)
  v4f v0 = _mm_loadu_ps(p);
  v4f v1 = _mm_loadu_ps(p + 4);
  v4f v2 = _mm_loadu_ps(p + 8);
  v4f t01 = _mm_shuffle_ps(v1, v2, _MM_SHUFFLE(2, 1, 3, 2));
  v4f t12 = _mm_shuffle_ps(v0, v1, _MM_SHUFFLE(1, 0, 2, 1));
  *a = _mm_shuffle_ps(v0,  t01, _MM_SHUFFLE(2, 0, 3, 0));
  *b = _mm_shuffle_ps(t12, t01, _MM_SHUFFLE(3, 1, 2, 0));
  *c = _mm_shuffle_ps(t12, v2,  _MM_SHUFFLE(3, 0, 3, 1));
#else
  float32x4x3_t d = vld3q_f32(p);
  *a = d.val[0];
  *b = d.val[1];
  *c = d.val[2];
#endif
}

/*
 * Interleaves a = [a0..a3], b = [b0..b3], c = [c0..c3]
 * and stores 12 consecutive floats [a0, b0, c0, a1, b1, c1, ...].
 */
static inline void v4f_interleave3_store(float *p, v4f a, v4f b, v4f c) {
#if defined(FFTPACK_SIMD_X86)
  v4f lo01 = _mm_unpacklo_ps(a, b);
  v4f hi01 = _mm_unpackhi_ps(a, b);
  v4f x0 = _mm_shuffle_ps(c, lo01, _MM_SHUFFLE(2, 3, 1, 0));
  v4f x1 = _mm_shuffle_ps(c, hi01, _MM_SHUFFLE(3, 2, 3, 2));
  _mm_storeu_ps(p,     _mm_shuffle_ps(lo01, x0, _MM_SHUFFLE(3, 0, 1, 0)));
  _mm_storeu_ps(p + 4, _mm_shuffle_ps(x0, hi01, _MM_SHUFFLE(1, 0, 1, 2)));
  _mm_storeu_ps(p + 8, _mm_shuffle_ps(x1, x1,   _MM_SHUFFLE(1, 3, 2, 0)));
#else
  float32x4x3_t d = { { a, b, c } };
  vst3q_f32(p, d);
#endif
}

/* In-register 4x4 float matrix transpose */
static inline void v4f_transpose4(v4f *r0, v4f *r1, v4f *r2, v4f *r3) {
#if defined(FFTPACK_SIMD_X86)
  v4f t01 = _mm_unpacklo_ps(*r0, *r1);
  v4f t23 = _mm_unpacklo_ps(*r2, *r3);
  v4f u01 = _mm_unpackhi_ps(*r0, *r1);
  v4f u23 = _mm_unpackhi_ps(*r2, *r3);
  *r0 = _mm_movelh_ps(t01, t23);
  *r1 = _mm_movehl_ps(t23, t01);
  *r2 = _mm_movelh_ps(u01, u23);
  *r3 = _mm_movehl_ps(u23, u01);
#elif defined(__aarch64__)
  v4f t0 = vtrn1q_f32(*r0, *r1);
  v4f t1 = vtrn2q_f32(*r0, *r1);
  v4f t2 = vtrn1q_f32(*r2, *r3);
  v4f t3 = vtrn2q_f32(*r2, *r3);
  *r0 = vcombine_f32(vget_low_f32(t0), vget_low_f32(t2));
  *r1 = vcombine_f32(vget_low_f32(t1), vget_low_f32(t3));
  *r2 = vcombine_f32(vget_high_f32(t0), vget_high_f32(t2));
  *r3 = vcombine_f32(vget_high_f32(t1), vget_high_f32(t3));
#else
  float32x4x2_t a01 = vtrnq_f32(*r0, *r1);
  float32x4x2_t a23 = vtrnq_f32(*r2, *r3);
  *r0 = vcombine_f32(vget_low_f32(a01.val[0]), vget_low_f32(a23.val[0]));
  *r1 = vcombine_f32(vget_low_f32(a01.val[1]), vget_low_f32(a23.val[1]));
  *r2 = vcombine_f32(vget_high_f32(a01.val[0]), vget_high_f32(a23.val[0]));
  *r3 = vcombine_f32(vget_high_f32(a01.val[1]), vget_high_f32(a23.val[1]));
#endif
}

/*
 * De-interleaves 16 consecutive floats (4 groups of 4) into 4 channel vectors.
 */
static inline void v4f_deinterleave4(const float *p,
                                     v4f *a, v4f *b, v4f *c, v4f *d) {
#if defined(FFTPACK_SIMD_X86)
  v4f r0 = _mm_loadu_ps(p);
  v4f r1 = _mm_loadu_ps(p + 4);
  v4f r2 = _mm_loadu_ps(p + 8);
  v4f r3 = _mm_loadu_ps(p + 12);
  v4f_transpose4(&r0, &r1, &r2, &r3);
  *a = r0; *b = r1; *c = r2; *d = r3;
#else
  float32x4x4_t in4 = vld4q_f32(p);
  *a = in4.val[0]; *b = in4.val[1]; *c = in4.val[2]; *d = in4.val[3];
#endif
}

/*
 * Interleaves 4 channel vectors and stores 16 consecutive floats.
 */
static inline void v4f_interleave4_store(float *p, v4f a, v4f b, v4f c, v4f d) {
#if defined(FFTPACK_SIMD_X86)
  v4f_transpose4(&a, &b, &c, &d);
  _mm_storeu_ps(p,      a);
  _mm_storeu_ps(p + 4,  b);
  _mm_storeu_ps(p + 8,  c);
  _mm_storeu_ps(p + 12, d);
#else
  float32x4x4_t out4 = { { a, b, c, d } };
  vst4q_f32(p, out4);
#endif
}

/* ==========================================================================
 * 256-bit AVX / AVX2 + FMA primitives (8 floats / 4 interleaved complex)
 * ========================================================================== */
#if defined(FFTPACK_HAS_AVX)

static inline v8f v8f_loadu(const float *p) { return _mm256_loadu_ps(p); }
static inline void v8f_storeu(float *p, v8f a) { _mm256_storeu_ps(p, a); }
static inline v8f v8f_set1(float x) { return _mm256_set1_ps(x); }
static inline v8f v8f_add(v8f a, v8f b) { return _mm256_add_ps(a, b); }
static inline v8f v8f_sub(v8f a, v8f b) { return _mm256_sub_ps(a, b); }
static inline v8f v8f_mul(v8f a, v8f b) { return _mm256_mul_ps(a, b); }
static inline v8f v8f_neg(v8f a) {
  return _mm256_xor_ps(a, _mm256_set1_ps(-0.0f));
}

static inline v8f v8f_fmadd(v8f a, v8f b, v8f c) {
#if defined(FFTPACK_HAS_FMA)
  return _mm256_fmadd_ps(a, b, c);
#else
  return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

static inline v8f v8f_fnmadd(v8f a, v8f b, v8f c) {
#if defined(FFTPACK_HAS_FMA)
  return _mm256_fnmadd_ps(a, b, c);
#else
  return _mm256_sub_ps(c, _mm256_mul_ps(a, b));
#endif
}

static inline v8f v8f_conj(v8f a) {
  return _mm256_xor_ps(a,
      _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f));
}

/* Reverses 4 complex pairs: [c0, c1, c2, c3] -> [c3, c2, c1, c0] */
static inline v8f v8f_rev_pairs(v8f a) {
  v8f sw = _mm256_permute_ps(a, _MM_SHUFFLE(1, 0, 3, 2));
  return _mm256_permute2f128_ps(sw, sw, 0x01);
}

/* Negates complex pairs 0 and 2: [-c0, +c1, -c2, +c3] */
static inline v8f v8f_neg_even_pairs(v8f a) {
  return _mm256_xor_ps(a,
      _mm256_setr_ps(-0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f, 0.0f, 0.0f));
}

/* Standard complex multiply (isign = +1) for 4 interleaved complex pairs */
static inline v8f v8f_cmul(v8f a, v8f w) {
  v8f a_re = _mm256_moveldup_ps(a);
  v8f a_im = _mm256_movehdup_ps(a);
  v8f w_sw = _mm256_permute_ps(w, _MM_SHUFFLE(2, 3, 0, 1));
#if defined(FFTPACK_HAS_FMA)
  return _mm256_fmaddsub_ps(a_re, w, _mm256_mul_ps(a_im, w_sw));
#else
  return _mm256_addsub_ps(_mm256_mul_ps(a_re, w), _mm256_mul_ps(a_im, w_sw));
#endif
}

/* Conjugate complex multiply (isign = -1) for 4 interleaved complex pairs */
static inline v8f v8f_cmul_conj(v8f a, v8f w) {
  v8f a_re = _mm256_moveldup_ps(a);
  v8f a_im = _mm256_movehdup_ps(a);
  v8f w_sw = _mm256_permute_ps(w, _MM_SHUFFLE(2, 3, 0, 1));
#if defined(FFTPACK_HAS_FMA)
  return _mm256_fmsubadd_ps(a_im, w_sw, _mm256_mul_ps(a_re, w));
#else
  const v8f cm = _mm256_setr_ps(
      0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
  v8f p1 = _mm256_mul_ps(_mm256_xor_ps(a_re, cm), w);
  return _mm256_add_ps(p1, _mm256_mul_ps(a_im, w_sw));
#endif
}

/* Multiply 4 complex values by (isign * i) for isign = -1 (-i):
   [re, im] -> [+im, -re] */
static inline v8f v8f_mul_neg_i_neg(v8f d) {
  v8f sw = _mm256_permute_ps(d, _MM_SHUFFLE(2, 3, 0, 1));
  return _mm256_xor_ps(sw,
      _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f));
}

/* Multiply 4 complex values by (isign * i) for isign = +1 (+i):
   [re, im] -> [-im, +re] */
static inline v8f v8f_mul_neg_i_pos(v8f d) {
  v8f sw = _mm256_permute_ps(d, _MM_SHUFFLE(2, 3, 0, 1));
  return _mm256_xor_ps(sw,
      _mm256_setr_ps(-0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f));
}

/*
 * Block-permuted de-interleave / interleave (zero cross-lane shuffles!):
 * Maps 16 floats [r0,i0..r7,i7] <-> re=[r0,r1,r4,r5 | r2,r3,r6,r7],
 *                                   im=[i0,i1,i4,i5 | i2,i3,i6,i7].
 * Safe for any element-wise butterfly paired with *_blk stores.
 */
static inline void v8f_deinterleave_blk(const float *p, v8f *re, v8f *im) {
  v8f v0 = _mm256_loadu_ps(p);
  v8f v1 = _mm256_loadu_ps(p + 8);
  *re = _mm256_shuffle_ps(v0, v1, _MM_SHUFFLE(2, 0, 2, 0));
  *im = _mm256_shuffle_ps(v0, v1, _MM_SHUFFLE(3, 1, 3, 1));
}

static inline void v8f_deinterleave_rev_blk(const float *p, v8f *re, v8f *im) {
  v8f v0 = _mm256_loadu_ps(p);
  v8f v1 = _mm256_loadu_ps(p + 8);
  v8f v1_sw = _mm256_permute2f128_ps(v1, v1, 0x01);
  v8f v0_sw = _mm256_permute2f128_ps(v0, v0, 0x01);
  *re = _mm256_shuffle_ps(v1_sw, v0_sw, _MM_SHUFFLE(0, 2, 0, 2));
  *im = _mm256_shuffle_ps(v1_sw, v0_sw, _MM_SHUFFLE(1, 3, 1, 3));
}

static inline void v8f_interleave_store_blk(float *p, v8f re, v8f im) {
  _mm256_storeu_ps(p,     _mm256_unpacklo_ps(re, im));
  _mm256_storeu_ps(p + 8, _mm256_unpackhi_ps(re, im));
}

static inline void v8f_interleave_store_rev_blk(float *p, v8f re, v8f im) {
  v8f u0 = _mm256_unpacklo_ps(re, im);
  v8f u1 = _mm256_unpackhi_ps(re, im);
  v8f p0 = _mm256_permute_ps(u0, _MM_SHUFFLE(1, 0, 3, 2));
  v8f p1 = _mm256_permute_ps(u1, _MM_SHUFFLE(1, 0, 3, 2));
  _mm256_storeu_ps(p,     _mm256_permute2f128_ps(p1, p1, 0x01));
  _mm256_storeu_ps(p + 8, _mm256_permute2f128_ps(p0, p0, 0x01));
}

/* Linear-order de-interleave: re=[r0..r7], im=[i0..i7] */
static inline void v8f_deinterleave(const float *p, v8f *re, v8f *im) {
  v8f v0 = _mm256_loadu_ps(p);
  v8f v1 = _mm256_loadu_ps(p + 8);
  v8f lo = _mm256_permute2f128_ps(v0, v1, 0x20);
  v8f hi = _mm256_permute2f128_ps(v0, v1, 0x31);
  *re = _mm256_shuffle_ps(lo, hi, _MM_SHUFFLE(2, 0, 2, 0));
  *im = _mm256_shuffle_ps(lo, hi, _MM_SHUFFLE(3, 1, 3, 1));
}

/* Linear-order reversed de-interleave: re=[r7..r0], im=[i7..i0] */
static inline void v8f_deinterleave_rev(const float *p, v8f *re, v8f *im) {
  v8f v0 = _mm256_loadu_ps(p);
  v8f v1 = _mm256_loadu_ps(p + 8);
  v8f hi = _mm256_permute2f128_ps(v1, v0, 0x31);
  v8f lo = _mm256_permute2f128_ps(v1, v0, 0x20);
  *re = _mm256_shuffle_ps(hi, lo, _MM_SHUFFLE(0, 2, 0, 2));
  *im = _mm256_shuffle_ps(hi, lo, _MM_SHUFFLE(1, 3, 1, 3));
}

/* Linear-order interleave store from re=[r0..r7], im=[i0..i7] */
static inline void v8f_interleave_store(float *p, v8f re, v8f im) {
  v8f lo = _mm256_unpacklo_ps(re, im); /* [r0,i0,r1,i1 | r4,i4,r5,i5] */
  v8f hi = _mm256_unpackhi_ps(re, im); /* [r2,i2,r3,i3 | r6,i6,r7,i7] */
  _mm256_storeu_ps(p,     _mm256_permute2f128_ps(lo, hi, 0x20));
  _mm256_storeu_ps(p + 8, _mm256_permute2f128_ps(lo, hi, 0x31));
}

/* Duplicates 8 floats [x0..x7] into [x0,x0,x1,x1,x2,x2,x3,x3] and [x4..x7] */
static inline void v8f_dup_pairs(v8f x, v8f *out0, v8f *out1) {
  v8f lo = _mm256_unpacklo_ps(x, x);
  v8f hi = _mm256_unpackhi_ps(x, x);
  *out0 = _mm256_permute2f128_ps(lo, hi, 0x20);
  *out1 = _mm256_permute2f128_ps(lo, hi, 0x31);
}

/* Interleaves 4 channel vectors (8 floats each) and stores 32 floats */
static inline void v8f_interleave4_store(float *p, v8f a, v8f b, v8f c, v8f d) {
  v8f t01 = _mm256_unpacklo_ps(a, b);
  v8f t23 = _mm256_unpacklo_ps(c, d);
  v8f u01 = _mm256_unpackhi_ps(a, b);
  v8f u23 = _mm256_unpackhi_ps(c, d);
  v8f r0  = _mm256_shuffle_ps(t01, t23, _MM_SHUFFLE(1, 0, 1, 0));
  v8f r1  = _mm256_shuffle_ps(t01, t23, _MM_SHUFFLE(3, 2, 3, 2));
  v8f r2  = _mm256_shuffle_ps(u01, u23, _MM_SHUFFLE(1, 0, 1, 0));
  v8f r3  = _mm256_shuffle_ps(u01, u23, _MM_SHUFFLE(3, 2, 3, 2));
  _mm256_storeu_ps(p,      _mm256_permute2f128_ps(r0, r1, 0x20));
  _mm256_storeu_ps(p + 8,  _mm256_permute2f128_ps(r2, r3, 0x20));
  _mm256_storeu_ps(p + 16, _mm256_permute2f128_ps(r0, r1, 0x31));
  _mm256_storeu_ps(p + 24, _mm256_permute2f128_ps(r2, r3, 0x31));
}

/* De-interleaves 32 consecutive floats (8 groups of 4) into 4 vectors */
static inline void v8f_deinterleave4(const float *p,
                                     v8f *a, v8f *b, v8f *c, v8f *d) {
  v8f in0 = _mm256_loadu_ps(p);
  v8f in1 = _mm256_loadu_ps(p + 8);
  v8f in2 = _mm256_loadu_ps(p + 16);
  v8f in3 = _mm256_loadu_ps(p + 24);
  v8f r0  = _mm256_permute2f128_ps(in0, in2, 0x20);
  v8f r1  = _mm256_permute2f128_ps(in0, in2, 0x31);
  v8f r2  = _mm256_permute2f128_ps(in1, in3, 0x20);
  v8f r3  = _mm256_permute2f128_ps(in1, in3, 0x31);
  v8f t01 = _mm256_unpacklo_ps(r0, r1);
  v8f t23 = _mm256_unpacklo_ps(r2, r3);
  v8f u01 = _mm256_unpackhi_ps(r0, r1);
  v8f u23 = _mm256_unpackhi_ps(r2, r3);
  *a = _mm256_shuffle_ps(t01, t23, _MM_SHUFFLE(1, 0, 1, 0));
  *b = _mm256_shuffle_ps(t01, t23, _MM_SHUFFLE(3, 2, 3, 2));
  *c = _mm256_shuffle_ps(u01, u23, _MM_SHUFFLE(1, 0, 1, 0));
  *d = _mm256_shuffle_ps(u01, u23, _MM_SHUFFLE(3, 2, 3, 2));
}

/* De-interleaves 4 groups of 2 complex values (16 floats) into 2 vectors */
static inline void v8f_deinterleave_c2(const float *p, v8f *c0, v8f *c1) {
  v8f v0 = _mm256_loadu_ps(p);
  v8f v1 = _mm256_loadu_ps(p + 8);
  v8f t0 = _mm256_permute2f128_ps(v0, v1, 0x20);
  v8f t1 = _mm256_permute2f128_ps(v0, v1, 0x31);
  *c0 = _mm256_shuffle_ps(t0, t1, _MM_SHUFFLE(1, 0, 1, 0));
  *c1 = _mm256_shuffle_ps(t0, t1, _MM_SHUFFLE(3, 2, 3, 2));
}

/* De-interleaves 4 groups of 4 complex values (32 floats) into 4 vectors */
static inline void v8f_deinterleave_c4(const float *p,
                                       v8f *a0, v8f *a1, v8f *a2, v8f *a3) {
  v8f v0 = _mm256_loadu_ps(p);
  v8f v1 = _mm256_loadu_ps(p + 8);
  v8f v2 = _mm256_loadu_ps(p + 16);
  v8f v3 = _mm256_loadu_ps(p + 24);
  v8f p01_lo = _mm256_shuffle_ps(v0, v1, _MM_SHUFFLE(1, 0, 1, 0));
  v8f p01_hi = _mm256_shuffle_ps(v0, v1, _MM_SHUFFLE(3, 2, 3, 2));
  v8f p23_lo = _mm256_shuffle_ps(v2, v3, _MM_SHUFFLE(1, 0, 1, 0));
  v8f p23_hi = _mm256_shuffle_ps(v2, v3, _MM_SHUFFLE(3, 2, 3, 2));
  *a0 = _mm256_permute2f128_ps(p01_lo, p23_lo, 0x20);
  *a2 = _mm256_permute2f128_ps(p01_lo, p23_lo, 0x31);
  *a1 = _mm256_permute2f128_ps(p01_hi, p23_hi, 0x20);
  *a3 = _mm256_permute2f128_ps(p01_hi, p23_hi, 0x31);
}

#endif /* FFTPACK_HAS_AVX */

#endif /* FFTPACK_SIMD_X86 || FFTPACK_SIMD_NEON */
#endif /* FFTPACK_SIMD_H */
