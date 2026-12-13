# FFTPACK-C99

[![CI][ci-badge]][ci-url]

[ci-badge]: ../../actions/workflows/ci.yml/badge.svg
[ci-url]: ../../actions/workflows/ci.yml

A complete, standalone, `goto`-free, thread-safe C99 port of Paul N.
Swarztrauber's public-domain **FFTPACK** library, modernized from Christopher
"Monty" Montgomery's 1996 OggSquish C translation with zero-`malloc` opaque
arena plans and $O(n \log n)$ hybrid 5-smooth Rader and Bluestein transforms
across all seven FFTPACK transform families.

## Features

* **Full FFTPACK API coverage:** Real periodic (`drfft`), complex (`cfft`),
  simplified real (`ezfft`), even cosine (`dcost`), odd sine (`dsint`),
  quarter-wave cosine (`dcosq`), and quarter-wave sine (`dsinq`) transforms.
* **Zero-`malloc` opaque arena plans:** Type-safe per-family plan handles
  (`fftpack_drfft_plan`, `fftpack_cfft_plan`, etc.) carved from a single
  caller-supplied `void *mem` buffer via a two-pass arena allocator—eliminating
  separate `wsave`/`ifac` arrays, storing Rader permutations natively as
  `uint32_t` with zero type punning, aligning all internal SIMD tables to 32
  bytes automatically, and allowing direct `free(plan)` cleanup.
* **Single-allocation or lock-free multi-threaded execution:** Default plans
  embed per-call scratch space for ergonomic single-buffer usage, while
  `*_no_work` plans and `*_work(const plan, ..., float *work)` entry points let
  multiple threads share one immutable `const` plan concurrently using
  per-thread scratch buffers.
* **$O(n \log n)$ worst-case complexity for arbitrary lengths:** Specialized
  mixed-radix butterflies for radices `2`, `3`, `4`, and `5` (`dradf2`–`dradf5`,
  `dradb2`–`dradb5`, `pass2`–`pass5`), general prime-factor passes for small
  primes (`dradfg`, `dradbg`, `passg`), and automatic 5-smooth
  ($2^a \cdot 3^b \cdot 5^c$) Rader cyclic convolution (when $p - 1$ is
  5-smooth) or Bluestein chirp-z convolution for prime factors $\ge 29$ with
  AVX, $\ge 31$ with 128-bit SIMD, or $\ge 47$ in scalar mode (including
  shifted sub-transform lengths $n - 1$ in `dcost` and $n + 1$ in `dsint`).
* **Portable & strict C99:** No mutable `static` locals, zero `goto` statements,
  zero internal heap allocations, strict `-Wall -Wextra -pedantic -Wconversion`
  C99 compliance (plus MSVC `/TC /W4`), and cross-platform shared library export
  macros (`FFTPACK_API`).
* **128-bit & 256-bit SIMD acceleration (`fft_simd.h`):** Vectorized x86/x86-64
  SSE2/SSE3, AVX/AVX2+FMA, and ARMv7/AArch64 NEON kernels across all radix-2,
  -3, -4, and -5 passes, general prime passes, and Rader/Bluestein convolution
  loops, with automatic scalar C99 fallback (`-DFFTPACK_NO_SIMD`).

## Performance & Algorithm Architecture

- **Pure Prime Lengths (`n = p`)**: Uses classic $O(p^2)$ `passg` / `dradfg`
  for small primes (`p < BLUESTEIN_MIN_PRIME`). For larger primes:
  - **5-Smooth Rader Fast Path** ($p - 1 = 2^a \cdot 3^b \cdot 5^c$):
    Evaluates an exact cyclic convolution of length $m = p - 1$ with no
    zero-padding and native `uint32_t` half-permutation tables—using a
    single-real-RFFT Hartley kernel (`~18p` arena bytes) for `drfft` and a
    half-permutation/half-kernel complex convolution (`~30p` arena bytes) for
    `cfft`.
  - **5-Smooth Bluestein Fallback** (all other primes): Zero-pads to
    $M \ge 2p - 1$ decomposed into radices $\lbrace 2, 3, 4, 5 \rbrace$. By
    default, `BLUESTEIN_MIN_PRIME` is `29` with 256-bit AVX, `31` with 128-bit
    SIMD, and `47` in scalar mode (overridable via
    `-DBLUESTEIN_MIN_PRIME=...`).
- **Composite Lengths with Large Prime Factors (`n = r * p`)**:
  - For complex transforms (`cfft`), `cffti` emits per-prime Rader or Bluestein
    nodes (`passg_bluestein`) for any prime factor `p >= BLUESTEIN_MIN_PRIME`
    while keeping Stockham radix-`2, 3, 4, 5` passes for small factors.
  - For even real transforms (`n = 2k`) with a large prime factor, `drfft`
    embeds a half-length `cfft` sub-plan in the same arena and runs an in-place
    length-`k` complex FFT on `r` followed by a vectorized real-unpack/pack
    pass.
  - For odd composite real transforms (`drfft`, `dcosq`, `dsinq`, `dcost`,
    `dsint`), `drftf1` / `drftb1` invoke native Hermitian-aware Rader/Bluestein
    passes (`dradfg_bluestein` / `dradbg_bluestein`) for
    `p >= BLUESTEIN_MIN_PRIME` while keeping real radix-`3, 5` and small-prime
    passes for all smaller factors.
- **128-Bit & 256-Bit SIMD Acceleration (`fft_simd.h`)**: Vectorizes 4
  single-precision lanes (x86/x86-64 SSE2/SSE3, ARMv7/AArch64 NEON) or 8
  single-precision lanes (x86/x86-64 AVX / AVX2 + FMA) across Stockham
  `pass2`–`pass5` (`cfft.c`), real radix passes `dradf2`–`dradf5` /
  `dradb2`–`dradb5` (`fft.c`), general prime passes (`passg`, `dradfg`,
  `dradbg`), and Rader/Bluestein kernels. The default x86/x86-64 Make build
  targets portable `-msse3` (and `-mfpu=neon` on 32-bit ARM); enable 256-bit
  SIMD with `make SIMD_CFLAGS="-mavx2 -mfma"` (or `-mavx` without FMA, or
  `/arch:AVX2` on MSVC), or define `-DFFTPACK_NO_SIMD` to force pure scalar C99.

## Project Layout

| File | Description |
| :--- | :--- |
| `fftpack_c99.h` | Public API, opaque plans, `*_plan_bytes*` & `FFTPACK_API` |
| `fft_internal.h` | Two-pass arena allocator, `BLUESTEIN_MIN_PRIME` & helpers |
| `fft_simd.h` | 128-bit SSE2/SSE3, 256-bit AVX/AVX2+FMA & NEON SIMD helpers |
| `fft.c` | Real (`drfft`), `dcosq`, and Hermitian Rader/Bluestein passes |
| `cfft.c` | Complex (`cfft`) plans and 5-smooth Rader/Bluestein kernels |
| `trigfft.c` | Quarter-wave sine (`dsinq`), `dcost`, `dsint`, and `ezfft` |
| `test_fft.c` | 69-length (4-profile) & thread/alignment verification suite |
| `bench_fft.c` | Single forward `drfft` and `cfft` latency microbenchmark |
| `Makefile` | Builds static/shared libraries, tests, and benchmarks |

## Benchmark Summary

Single forward `drfft` latency measured on the same x86-64 machine (`-O2`,
pinned to a single performance core):

- **Classic**: `-DFFTPACK_NO_BLUESTEIN -DFFTPACK_NO_SIMD` (`make bench-classic`)
- **Scalar**: Rader/Bluestein enabled, `-DFFTPACK_NO_SIMD` (`make bench-scalar`)
- **128-bit SSE3**: Rader/Bluestein + `-msse3` (`make bench`)
- **256-bit AVX2+FMA**: Rader/Bluestein + `-mavx2 -mfma` (`make bench-avx2`)

| `n` | Category | Classic | Scalar | SSE3 | AVX2+FMA | Speedup |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
|`29`|Prime (AVX cross)|0.31 μs|0.32 μs|0.32 μs|**0.14 μs**|**2.2x**|
|`31`|Prime (SIMD cross)|0.36 μs|0.37 μs|0.11 μs|**0.11 μs**|**3.3x**|
|`37`|Prime (SIMD Rader)|0.53 μs|0.55 μs|0.12 μs|**0.11 μs**|**4.8x**|
|`47`|Prime (scalar cross)|0.89 μs|0.49 μs|0.24 μs|**0.15 μs**|**5.9x**|
|`53`|Prime (Bluestein)|1.15 μs|0.61 μs|0.29 μs|**0.17 μs**|**6.8x**|
|`61`|Prime (Rader)|1.54 μs|0.21 μs|0.18 μs|**0.17 μs**|**9.1x**|
|`87`|`3*29` (AVX cross)|0.46 μs|0.47 μs|0.45 μs|**0.31 μs**|**1.5x**|
|`93`|`3*31` (SIMD cross)|0.52 μs|0.54 μs|0.28 μs|**0.25 μs**|**2.1x**|
|`111`|`3*37` (SIMD Rader)|0.75 μs|0.78 μs|0.29 μs|**0.23 μs**|**3.3x**|
|`127`|Prime (Bluestein)|7.01 μs|1.44 μs|0.62 μs|**0.36 μs**|**19.5x**|
|`141`|`3*47` (scalar cross)|1.21 μs|1.17 μs|0.58 μs|**0.38 μs**|**3.2x**|
|`177`|`3*59` odd comp|1.88 μs|1.46 μs|0.80 μs|**0.57 μs**|**3.3x**|
|`237`|`3*79` odd comp|3.38 μs|1.93 μs|1.03 μs|**0.71 μs**|**4.8x**|
|`257`|Prime (Rader)|29.65 μs|0.84 μs|0.55 μs|**0.47 μs**|**63.1x**|
|`509`|Prime (Bluestein)|117.00 μs|7.06 μs|3.02 μs|**1.70 μs**|**68.8x**|
|`1009`|Prime (Bluestein)|465.93 μs|18.14 μs|8.53 μs|**5.23 μs**|**89.1x**|
|`3149`|`47*67` odd comp|40.25 μs|39.70 μs|21.43 μs|**14.54 μs**|**2.8x**|
|`4099`|Prime (Bluestein)|7.60 ms|81.10 μs|39.71 μs|**30.24 μs**|**251x**|
|`8198`|`2*4099` even blue|8.33 ms|88.30 μs|41.76 μs|**31.21 μs**|**267x**|
|`16411`|Prime (Bluestein)|122.90 ms|422.43 μs|206.08 μs|**166.60 μs**|**738x**|
|`65536`|Pow2 ($2^{16}$)|156.56 μs|160.23 μs|85.72 μs|**79.95 μs**|**2.0x**|
|`65537`|$2^{16}+1$ (Rader)|1.95 s|445.78 μs|284.29 μs|**269.65 μs**|**7,232x**|

*Note:* Speedup compares the fastest SIMD column against Classic. For
L1/L2-resident compute-bound lengths (`29`–`16411`), AVX2+FMA is up to **2.3x**
faster than 128-bit SSE3; at larger memory-bandwidth-bound lengths
(`>= 65536`), AVX2+FMA retains a modest edge near cache/memory bandwidth limits.

## API & Buffer Sizing Reference

FFTPACK-C99 never calls `malloc` or `free` internally. Instead, each transform
family `<fam>` (`drfft`, `cfft`, `dcosq`, `dsinq`, `dcost`, `dsint`, `ezfft`)
exposes an opaque plan struct `fftpack_<fam>_plan` initialized in a
caller-supplied, pointer-aligned `void *mem` buffer:

1. **Single-allocation plans (embedded scratch):**
   - `size_t bytes = fftpack_<fam>_plan_bytes(n);`
   - `fftpack_<fam>_plan *plan = fftpack_<fam>i(n, mem);`
   - `fftpack_<fam>f(plan, ...)` / `fftpack_<fam>b(plan, ...)`
   - The returned `plan` pointer equals `mem`, so `free(plan)` releases a
     `malloc`-allocated buffer directly. Because the plan embeds per-call
     scratch space, do not call `fftpack_<fam>f(plan, ...)` concurrently on the
     same plan from multiple threads without using `*_work`.
2. **Multi-threaded shared `const` plans (external per-thread scratch):**
   - `size_t pbytes = fftpack_<fam>_plan_bytes_no_work(n);`
   - `const fftpack_<fam>_plan *plan = fftpack_<fam>i_no_work(n, mem);`
   - `size_t wlen = fftpack_<fam>_work_len(plan);` (scratch length in `float`s)
   - `fftpack_<fam>f_work(plan, ..., float *work)` /
     `fftpack_<fam>b_work(plan, ..., float *work)`
   - After `*i_no_work()` returns, `plan` is 100% read-only and can be shared
     lock-free across any number of worker threads, each supplying its own
     `float *work` buffer of `wlen` floats (any `float`-aligned address is
     accepted and aligned to 32 bytes internally).

All families support lengths up to **`FFTPACK_MAX_N`** (or
**`FFTPACK_MAX_N - 1`** for `dsint`, which internally runs an RFFT of length
$n + 1$); out-of-range `n` returns `0` from `*_plan_bytes*` and `NULL` from
`*i*`:

* **64-bit platforms (`SIZE_MAX >= 2^64 - 1`):** $1 \le n \le 215{,}656{,}440$
  (bounded by signed 32-bit internal radix indexing).
* **32-bit platforms (`SIZE_MAX < 2^64 - 1`):** $1 \le n \le 64{,}800{,}036$
  (bounded so `fftpack_dsint_plan_bytes(n)` fits within a 4 GiB address space).

| Family | Plan / Prefix | Classic Bytes | Max Bytes | Scale |
| :--- | :--- | :--- | :--- | :--- |
| Real FFT | `drfft` (`drffti/f/b`) | `~8n` | $\le 68n + C$ | `/ n` |
| Complex FFT | `cfft` (`cffti/f/b`) | `~16n` | $\le 68n + C$ | `/ n` |
| Quarter Cosine | `dcosq` (`dcosqi/f/b`) | `~12n` | $\le 72n + C$ | `/ 4n` |
| Quarter Sine | `dsinq` (`dsinqi/f/b`) | `~12n` | $\le 72n + C$ | `/ 4n` |
| Even Cosine | `dcost` (`dcosti/dcost`) | `~12n` | $\le 72n + C$ | `/ 2(n-1)` |
| Odd Sine | `dsint` (`dsinti/dsint`) | `~14n` | $\le 76n + C$ | `/ 2(n+1)` |
| Simplified Real | `ezfft` (`ezffti/f/b`) | `~12n` | $\le 72n + C$ | Exact |

*Note:* Above, $C \le 1024$ bytes accounts for the plan struct header and
32-byte SIMD alignment padding.

## Usage Examples

### 1. Real Periodic FFT (`drfft`) — Single-Allocation Plan

```c
#include <stdlib.h>
#include "fftpack_c99.h"

void run_rfft(int n, float *data) {
    size_t bytes = fftpack_drfft_plan_bytes(n);
    if (!bytes) return;

    fftpack_drfft_plan *plan = fftpack_drffti(n, malloc(bytes));
    if (!plan) return;

    fftpack_drfftf(plan, data); /* Forward transform in-place */
    fftpack_drfftb(plan, data); /* Backward transform in-place */

    for (int i = 0; i < n; i++) {
        data[i] /= (float)n;
    }

    free(plan); /* plan == mem passed to fftpack_drffti */
}
```

### 2. Complex FFT (`cfft`) — Shared `const` Plan Across Threads

`c` holds `2 * n` floats arranged as interleaved `[real, imag]` pairs
(`c[2 * k]` = real, `c[2 * k + 1]` = imaginary). Build one immutable `_no_work`
plan up front, then allocate a lightweight `float *work` buffer per thread:

```c
#include <stdlib.h>
#include "fftpack_c99.h"

/* Thread worker sharing an immutable const plan */
void worker_cfft(const fftpack_cfft_plan *plan, int n, float *c) {
    size_t wlen = fftpack_cfft_work_len(plan);
    float *work = malloc(wlen * sizeof(float));
    if (!work) return;

    fftpack_cfftf_work(plan, c, work); /* Forward complex DFT in-place */
    fftpack_cfftb_work(plan, c, work); /* Backward complex DFT in-place */

    for (int i = 0; i < 2 * n; i++) {
        c[i] /= (float)n;
    }

    free(work);
}

void run_parallel_cfft(int n, float *c0, float *c1) {
    size_t pbytes = fftpack_cfft_plan_bytes_no_work(n);
    if (!pbytes) return;

    fftpack_cfft_plan *plan = fftpack_cffti_no_work(n, malloc(pbytes));
    if (!plan) return;

    /* Safe to invoke concurrently across OpenMP / pthreads workers */
    worker_cfft(plan, n, c0);
    worker_cfft(plan, n, c1);

    free(plan);
}
```

### 3. Simplified Real FFT (`ezfft`)

`ezfft` decomposes a real signal of length `n` directly into normalized Fourier
cosine (`a`) and sine (`b`) series coefficients without manual half-complex
unpacking or post-inverse scaling.

```c
#include <stdlib.h>
#include "fftpack_c99.h"

void run_ezfft(int n, const float *input, float *reconstructed) {
    size_t bytes = fftpack_ezfft_plan_bytes(n);
    if (!bytes) return;

    int half = n / 2 + 1;
    float azero = 0.0f;
    float *a = malloc((size_t)half * sizeof(float));
    float *b = malloc((size_t)half * sizeof(float));
    fftpack_ezfft_plan *plan = fftpack_ezffti(n, malloc(bytes));

    if (a && b && plan) {
        /* Forward: produces normalized DC (azero), cosine (a[]),
           and sine (b[]) terms */
        fftpack_ezfftf(plan, input, &azero, a, b);

        /* Backward: synthesizes the original signal directly with no
           scaling needed */
        fftpack_ezfftb(plan, reconstructed, azero, a, b);
    }

    free(a);
    free(b);
    free(plan);
}
```

## Building & Testing

### Make Targets

| Command | Action |
| :--- | :--- |
| `make` | Builds `libfft.a`, shared library, and `test_fft` |
| `make static` | Builds only the static library (`libfft.a`) |
| `make shared` | Builds only the shared library (`.so` / `.dylib` / `.dll`) |
| `make test` | Runs the 69-length (4-profile) numerical verification suite |
| `make test-avx2` | Builds and runs the test suite with `-mavx2 -mfma` |
| `make test-arm64` | Cross-compiles and runs tests under QEMU ARM64 |
| `make bench` | Runs `bench_fft` with Rader/Bluestein and default SIMD |
| `make bench-avx2` | Builds and runs `bench_fft_avx2` with `-mavx2 -mfma` |
| `make bench-scalar` | Runs `bench_fft_scalar` (`-DFFTPACK_NO_SIMD`) |
| `make bench-classic` | Runs `bench_fft_classic` (scalar, no Rader/Bluestein) |
| `make sanitize` | Builds and runs `test_fft_san` with ASan and UBSan |
| `make install` | Installs header and libraries into `$(PREFIX)` |
| `make uninstall` | Removes installed header and libraries from `$(PREFIX)` |
| `make clean` | Removes all compiled objects, libraries, and binaries |

### Windows (MSYS2 / MinGW-w64 / MSVC)

#### MSYS2 (UCRT64 / CLANG64)
* **Build static & shared libraries:** Run `make` from the **UCRT64** (or
  **CLANG64**) shell to generate `libfft.a`, `fft.dll`, and the import library
  `libfft.dll.a`.
* **Run sanitizers (`make sanitize`):** GCC under UCRT64/MINGW64 does not ship
  with `libasan`/`libubsan` runtimes. Run `make sanitize` from the **CLANG64**
  shell (which provides `clang`, `lld`, and `compiler-rt`).
* **Link against `fft.dll`:** Define `-DFFTPACK_USE_DLL` when compiling client
  code so `FFTPACK_API` expands to `__declspec(dllimport)`. Leave it undefined
  when linking statically against `libfft.a`.

#### Microsoft Visual C++ (MSVC `cl.exe`)
From an **x64 Native Tools Command Prompt for VS**:

* **Static library (`fft_static.lib`):**
  ```bat
  cl /nologo /TC /W4 /O2 /c fft.c cfft.c trigfft.c
  lib /nologo /OUT:fft_static.lib fft.obj cfft.obj trigfft.obj
  cl /nologo /TC /W4 /O2 test_fft.c /Fe:test_fft.exe /link fft_static.lib
  test_fft.exe
  ```

* **Shared DLL (`fft.dll` + import library `fft.lib`):**
  ```bat
  cl /nologo /TC /W4 /O2 /LD /DFFTPACK_BUILD_DLL ^
     fft.c cfft.c trigfft.c /Fe:fft.dll /link /IMPLIB:fft.lib
  cl /nologo /TC /W4 /O2 /DFFTPACK_USE_DLL ^
     test_fft.c /Fe:test_fft_dll.exe /link fft.lib
  test_fft_dll.exe
  ```

* **AddressSanitizer check:**
  ```bat
  cl /nologo /TC /W4 /O1 /Zi /fsanitize=address ^
     fft.c cfft.c trigfft.c test_fft.c /Fe:test_fft_asan.exe
  test_fft_asan.exe
  ```

* **SIMD acceleration:** 128-bit SSE2 is enabled automatically on x64 (`_M_X64`)
  and on x86 with `/arch:SSE2`. Pass `/arch:AVX` or `/arch:AVX2` to enable
  256-bit AVX/AVX2+FMA, or `/DFFTPACK_NO_SIMD` to compile pure scalar C.

## License

Based on Paul N. Swarztrauber's NCAR **FFTPACK** Fortran routines and Monty's
public-domain C port; released into the **public domain** under
[The Unlicense](LICENSE).
