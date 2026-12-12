#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#define _POSIX_C_SOURCE 199309L
#include <time.h>
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "fftpack_c99.h"

static double now_sec(void) {
#if defined(_WIN32)
  static LARGE_INTEGER freq = {0};
  LARGE_INTEGER counter;
  if (freq.QuadPart == 0) {
    QueryPerformanceFrequency(&freq);
  }
  QueryPerformanceCounter(&counter);
  return (double)counter.QuadPart / (double)freq.QuadPart;
#else
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
#endif
}

static void bench_length(int n, const char *desc, int iters) {
  size_t sz_n  = (size_t)n * sizeof(float);
  size_t sz_2n = (size_t)(2 * n) * sizeof(float);
  size_t wr_len = fftpack_drffti_wsave_len(n);
  size_t wc_len = fftpack_cffti_wsave_len(n);
  size_t wsave_bytes = ((wr_len > wc_len) ? wr_len : wc_len) * sizeof(float);

  float *r_orig = (float *)malloc(sz_n);
  float *r_work = (float *)malloc(sz_n);
  float *c_orig = (float *)malloc(sz_2n);
  float *c_work = (float *)malloc(sz_2n);
  float *wsave  = (float *)malloc(wsave_bytes);
  int ifac[FFTPACK_IFAC_LEN];
  volatile float sink = 0.0f;

  for (int i = 0; i < n; i++) {
    r_orig[i] = sinf(0.37f * (float)(i + 1)) +
                0.5f * cosf(1.13f * (float)i);
    c_orig[2 * i]     = r_orig[i];
    c_orig[2 * i + 1] = cosf(0.29f * (float)(i + 2));
  }

  /* 1. Benchmark RFFT (fftpack_drfftf) */
  fftpack_drffti(n, wsave, ifac);
  for (int i = 0; i < n; i++) r_work[i] = r_orig[i];
  fftpack_drfftf(n, r_work, wsave, ifac); /* Warmup */

  double t0 = now_sec();
  for (int it = 0; it < iters; it++) {
    for (int i = 0; i < n; i++) r_work[i] = r_orig[i];
    fftpack_drfftf(n, r_work, wsave, ifac);
    sink += r_work[0];
  }
  double t1 = now_sec();
  double rfft_us = ((t1 - t0) / (double)iters) * 1e6;

  /* 2. Benchmark CFFT (fftpack_cfftf) */
  fftpack_cffti(n, wsave, ifac);
  for (int i = 0; i < 2 * n; i++) c_work[i] = c_orig[i];
  fftpack_cfftf(n, c_work, wsave, ifac); /* Warmup */

  double t2 = now_sec();
  for (int it = 0; it < iters; it++) {
    for (int i = 0; i < 2 * n; i++) c_work[i] = c_orig[i];
    fftpack_cfftf(n, c_work, wsave, ifac);
    sink += c_work[0];
  }
  double t3 = now_sec();
  double cfft_us = ((t3 - t2) / (double)iters) * 1e6;

  (void)sink;
  printf("n=%-6d %-23s | iters=%-6d | rfft=%10.2f us | cfft=%10.2f us\n",
         n, desc, iters, rfft_us, cfft_us);

  free(r_orig);
  free(r_work);
  free(c_orig);
  free(c_work);
  free(wsave);
}

int main(void) {
  struct { int n; const char *desc; int iters; } cases[] = {
    /* Prime crossover sweep (passg vs. Rader / Bluestein) */
    {    29, "prime 29 (avx cross)",    50000 },
    {    31, "prime 31 (simd cross)",   50000 },
    {    37, "prime 37 (simd rader)",   45000 },
    {    41, "prime 41 (simd rader)",   40000 },
    {    43, "prime 43 (simd blue)",    40000 },
    {    47, "prime 47 (scalar cross)", 40000 },
    {    53, "prime 53 (bluestein)",    30000 },
    {    61, "prime 61 (rader)",        30000 },
    {    84, "4*3*7 smooth mix",        30000 },
    {   127, "prime 127 (bluestein)",   15000 },
    /* Odd-composite crossover sweep (3 * p: dradfg vs. Rader / Bluestein) */
    {    87, "3*29 (avx cross)",        25000 },
    {    93, "3*31 (simd cross)",       25000 },
    {   111, "3*37 (simd rader)",       25000 },
    {   141, "3*47 (scalar cross)",     20000 },
    {   159, "3*53 odd comp",           20000 },
    {   177, "3*59 odd comp",           18000 },
    {   183, "3*61 odd comp rader",     18000 },
    {   201, "3*67 odd comp",           15000 },
    {   213, "3*71 odd comp",           15000 },
    {   219, "3*73 odd comp rader",     15000 },
    {   237, "3*79 odd comp",           15000 },
    {   249, "3*83 odd comp",           15000 },
    {   257, "prime 257 (rader)",        8000 },
    {   267, "3*89 odd comp",           15000 },
    {   509, "prime 509 (bluestein)",    3000 },
    {  1009, "prime 1009 (bluestein)",   1000 },
    {  3149, "47*67 diff-M blue",        1000 },
    {  4099, "prime 4099 (bluestein)",    200 },
    {  8198, "2*4099 even blue",          200 },
    { 16411, "prime 16411 (bluestein)",    40 },
    { 65536, "pow2 2^16 reference",       500 },
    { 65537, "prime 65537 (rader)",        10 }
  };

  int num_cases = (int)(sizeof(cases) / sizeof(cases[0]));
  printf("FFTPACK Microbenchmark (single forward transform latency)\n");
  printf("---------------------------------------------------------------------"
         "--------------------\n");
  for (int i = 0; i < num_cases; i++) {
    bench_length(cases[i].n, cases[i].desc, cases[i].iters);
  }
  return 0;
}
