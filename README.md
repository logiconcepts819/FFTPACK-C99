# FFTPACK-C99

[![CI][ci-badge]][ci-url]

[ci-badge]: ../../actions/workflows/ci.yml/badge.svg
[ci-url]: ../../actions/workflows/ci.yml

A complete, standalone, `goto`-free, thread-safe C99 port of Paul N.
Swarztrauber's public-domain **FFTPACK** library, modernized from Christopher
"Monty" Montgomery's 1996 OggSquish C translation and extended with
$O(n \log n)$ 5-smooth Bluestein transforms across all seven FFTPACK transform
families.

## Features

* **Full FFTPACK API coverage:** Real periodic (`rfft`), complex (`cfft`),
  simplified real (`ezfft`), even cosine (`cost`), odd sine (`sint`),
  quarter-wave cosine (`cosq`), and quarter-wave sine (`sinq`) transforms.
* **$O(n \log n)$ worst-case complexity for arbitrary lengths:** Specialized
  mixed-radix butterflies for radices `2`, `3`, `4`, and `5` (`dradf2`–`dradf5`,
  `dradb2`–`dradb5`, `pass2`–`pass5`), general prime-factor passes for small
  primes (`dradfg`, `dradbg`, `passg`), and automatic 5-smooth
  ($2^a \cdot 3^b \cdot 5^c$) Bluestein chirp-z convolution for prime factors
  $\ge 29$ with AVX, $\ge 37$ with 128-bit SIMD, or $\ge 47$ in scalar mode
  (including shifted sub-transform lengths $n - 1$ in `cost` and $n + 1$ in
  `sint`).
* **Thread-safe & portable:** No mutable `static` locals, zero `goto`
  statements, strict `-Wall -Wextra -pedantic` C99 compliance, and
  cross-platform shared library export macros (`FFTPACK_API`). Note that all
  transforms use the front portion of `wsave` as per-call scratch space, so each
  concurrent thread must use its own `wsave` buffer (while `ifac` is read-only
  after `*i()`).
* **128-bit & 256-bit SIMD acceleration (`fft_simd.h`):** Vectorized x86/x86-64
  SSE2/SSE3, AVX/AVX2+FMA, and ARMv7/AArch64 NEON kernels across all radix-2,
  -3, -4, and -5 passes, general prime passes, and Bluestein chirp/convolution
  loops, with automatic scalar C99 fallback (`-DFFTPACK_NO_SIMD`).

## Performance & Algorithm Architecture

- **Pure Prime Lengths (`n = p`)**: Uses classic $O(p^2)$ `passg` / `dradfg`
  for small primes (`p < BLUESTEIN_MIN_PRIME`) and switches to Bluestein's
  algorithm with 5-smooth zero-padded convolution ($M \ge 2p - 1$, factoring
  into $\lbrace 2, 3, 4, 5 \rbrace$) for larger primes. By default,
  `BLUESTEIN_MIN_PRIME` is `29` with 256-bit AVX, `37` with 128-bit SIMD, and
  `47` in scalar mode (overridable via `-DBLUESTEIN_MIN_PRIME=...`).
- **Odd Composite Lengths with Large Prime Factors (`n = r * p`)**:
  - For complex transforms (`cfft`), `cffti` emits Bluestein steps for any
    prime factor `p >= BLUESTEIN_MIN_PRIME` while keeping Stockham
    radix-`2, 3, 4, 5` passes for small factors.
  - For real transforms (`rfft`, `cosq`, `sinq`, `cost`, `sint`), classic
    `dradfg` is faster for `p < RFFT_COMPOSITE_MIN_PRIME` (`47` with 256-bit
    AVX, `59` with 128-bit SIMD, `79` in scalar mode; overridable via
    `-DRFFT_COMPOSITE_MIN_PRIME=...`), while larger odd composites run
    Bluestein's algorithm directly.
- **128-Bit & 256-Bit SIMD Acceleration (`fft_simd.h`)**: Vectorizes 4
  single-precision lanes (x86/x86-64 SSE2/SSE3, ARMv7/AArch64 NEON) or 8
  single-precision lanes (x86/x86-64 AVX / AVX2 + FMA) across Stockham
  `pass2`–`pass5` (`cfft.c`), real radix passes `dradf2`–`dradf5` /
  `dradb2`–`dradb5` (`fft.c`), general prime passes (`passg`, `dradfg`,
  `dradbg`), and Bluestein chirp/convolution/pack-unpack loops. The default
  x86-64 build targets portable `-msse3`; enable 256-bit SIMD with
  `make SIMD_CFLAGS="-mavx2 -mfma"` (or `-mavx` without FMA, or `/arch:AVX2`
  on MSVC), or define `-DFFTPACK_NO_SIMD` to force pure scalar C99.

## Project Layout

| File | Description |
| :--- | :--- |
| `fftpack_c99.h` | Public API, `*_wsave_len(n)` queries, and `FFTPACK_API` |
| `fft_internal.h` | Internal macros (`BLUESTEIN_MIN_PRIME`) & private helpers |
| `fft_simd.h` | 128-bit SSE2/SSE3, 256-bit AVX/AVX2+FMA & NEON SIMD helpers |
| `fft.c` | Real (`rfft`) and quarter-wave cosine (`cosq`) transforms |
| `cfft.c` | Complex (`cfft`) transforms and 5-smooth `passg_bluestein` |
| `trigfft.c` | Quarter-wave sine (`sinq`), `cost`, `sint`, and `ezfft` |
| `test_fft.c` | 60-length (4-profile) test suite vs. direct $O(N^2)$ DFT/DCT |
| `bench_fft.c` | Single forward `rfft` and `cfft` latency microbenchmark |
| `Makefile` | Builds static/shared libraries, tests, and benchmarks |

## Benchmark Summary

Single forward `rfft` latency measured on the same x86-64 machine (`-O2`,
pinned to a single performance core):

- **Classic**: `-DFFTPACK_NO_BLUESTEIN -DFFTPACK_NO_SIMD` (`make bench-classic`)
- **Scalar**: Bluestein enabled, `-DFFTPACK_NO_SIMD` (`make bench-scalar`)
- **128-bit SSE3**: Bluestein + `-msse3` (`make bench`)
- **256-bit AVX2+FMA**: Bluestein + `-mavx2 -mfma` (`make bench-avx2`)

| `n` | Category | Classic | Scalar | SSE3 | AVX2+FMA | Speedup |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
|`29`|Prime (AVX cross)|0.32 μs|0.32 μs|0.32 μs|**0.13 μs**|**2.5x**|
|`37`|Prime (SIMD cross)|0.55 μs|0.55 μs|0.23 μs|**0.18 μs**|**3.1x**|
|`47`|Prime (scalar cross)|0.91 μs|0.50 μs|0.23 μs|**0.14 μs**|**6.5x**|
|`53`|Prime (Bluestein)|1.18 μs|0.62 μs|0.28 μs|**0.17 μs**|**6.9x**|
|`61`|Prime (Bluestein)|1.58 μs|0.78 μs|0.38 μs|**0.26 μs**|**6.1x**|
|`127`|Prime (Bluestein)|7.18 μs|1.45 μs|0.61 μs|**0.35 μs**|**20.5x**|
|`141`|`3*47` (AVX cross)|1.22 μs|1.23 μs|1.19 μs|**0.54 μs**|**2.3x**|
|`177`|`3*59` (SIMD cross)|1.91 μs|1.90 μs|1.16 μs|**0.82 μs**|**2.3x**|
|`237`|`3*79` (scalar cross)|3.39 μs|2.88 μs|1.51 μs|**1.07 μs**|**3.2x**|
|`257`|Prime (Bluestein)|30.09 μs|3.75 μs|1.83 μs|**1.11 μs**|**27.1x**|
|`509`|Prime (Bluestein)|118.23 μs|7.09 μs|2.97 μs|**1.72 μs**|**68.7x**|
|`1009`|Prime (Bluestein)|466.82 μs|18.20 μs|8.56 μs|**5.42 μs**|**86.1x**|
|`4099`|Prime (Bluestein)|7.80 ms|83.34 μs|39.25 μs|**31.23 μs**|**250x**|
|`8198`|`2*4099` even blue|8.47 ms|90.44 μs|42.63 μs|**33.64 μs**|**252x**|
|`16411`|Prime (Bluestein)|125.15 ms|432.93 μs|208.52 μs|**169.38 μs**|**739x**|
|`65536`|Pow2 ($2^{16}$)|154.94 μs|157.02 μs|86.11 μs|**84.86 μs**|**1.8x**|
|`65537`|Prime ($2^{16}+1$)|1.99 s|1.77 ms|**897.19 μs**|924.55 μs|**2,218x**|

*Note:* Speedup compares the fastest SIMD column against Classic. For
L1/L2-resident compute-bound lengths (`29`–`16411`), AVX2+FMA adds
**1.2x–3.4x** over 128-bit SSE3; at larger memory-bandwidth-bound lengths
(`>= 65536`), SSE3 and AVX2+FMA converge near cache/memory bandwidth limits.

## API & Buffer Sizing Reference

Every transform family requires pre-initialized workspace (`wsave`) and
prime-factorization (`ifac`) buffers. The front portion of `wsave` is used as
scratch memory during forward and backward passes (so `wsave` is not thread-safe
to share concurrently without per-thread buffers), while `ifac` and the
precomputed twiddle/chirp tables remain read-only after `*i()`.  When all prime
factors of the underlying transform length are below `BLUESTEIN_MIN_PRIME`
(`29` with AVX, `37` with 128-bit SIMD, `47` in scalar mode), `wsave` matches
the classic FFTPACK sizes below; for arbitrary lengths that may include larger
prime factors, call the corresponding `fftpack_*_wsave_len(n)` helper to query
the exact required `float` element count (guaranteed $\le 19 \cdot n$ across all
seven transform families).

For all routines, `ifac` requires **`int ifac[FFTPACK_IFAC_LEN]`** (`140`
integers), supporting transform lengths up to **`FFTPACK_MAX_N`**:

* **64-bit platforms (`SIZE_MAX >= 2^64 - 1`):** $1 \le n \le 215{,}656{,}440$
  (bounded by `FFTPACK_IFAC_LEN` and signed 32-bit internal indexing).
* **32-bit platforms (`SIZE_MAX < 2^64 - 1`):** $1 \le n \le 64{,}800{,}036$
  (bounded so `wsave_len * sizeof(float)` fits within a 4 GiB address space).

| Family | `fftpack_*` | `*_wsave_len(n)` | Classic | Bluestein | Scale |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Real FFT** | `drffti/f/b` | `drffti` | `2*n` | $\le 17n$ | `/ n` |
| **Complex FFT** | `cffti/f/b` | `cffti` | `4*n` | $\le 17n$ | `/ n` |
| **Quarter Cosine** | `dcosqi/f/b` | `dcosqi` | `3*n` | $\le 18n$ | `/ 4n` |
| **Quarter Sine** | `dsinqi/f/b` | `dsinqi` | `3*n` | $\le 18n$ | `/ 4n` |
| **Even Cosine** | `dcosti/f` | `dcosti` | `3*n` | $\le 18n$ | `/ 2(n-1)` |
| **Odd Sine** | `dsinti/f` | `dsinti` | `(7n)/2+3` | $\le 19n$ | `/ 2(n+1)` |
| **Simplified Real** | `ezffti/f/b` | `ezffti` | `3*n` | $\le 18n$ | Exact |

## Usage Examples

### 1. Real Periodic FFT (`rfft`)

```c
#include <stdlib.h>
#include "fftpack_c99.h"

void run_rfft(int n, float *data) {
    float *wsave = malloc(fftpack_drffti_wsave_len(n) * sizeof(float));
    int ifac[FFTPACK_IFAC_LEN];

    fftpack_drffti(n, wsave, ifac);
    fftpack_drfftf(n, data, wsave, ifac); /* Forward transform in-place */
    fftpack_drfftb(n, data, wsave, ifac); /* Backward transform in-place */

    for (int i = 0; i < n; i++) {
        data[i] /= (float)n;
    }

    free(wsave);
}
```

### 2. Complex FFT (`cfft`)

`c` holds `2 * n` floats arranged as interleaved `[real, imag]` pairs
(`c[2 * k]` = real, `c[2 * k + 1]` = imaginary).

```c
#include <stdlib.h>
#include "fftpack_c99.h"

void run_cfft(int n, float *c) {
    float *wsave = malloc(fftpack_cffti_wsave_len(n) * sizeof(float));
    int ifac[FFTPACK_IFAC_LEN];

    fftpack_cffti(n, wsave, ifac);
    fftpack_cfftf(n, c, wsave, ifac); /* Forward complex DFT in-place */
    fftpack_cfftb(n, c, wsave, ifac); /* Backward complex DFT in-place */

    for (int i = 0; i < 2 * n; i++) {
        c[i] /= (float)n;
    }

    free(wsave);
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
    int half = n / 2 + 1;
    float azero = 0.0f;
    float *a     = malloc((size_t)half * sizeof(float));
    float *b     = malloc((size_t)half * sizeof(float));
    float *wsave = malloc(fftpack_ezffti_wsave_len(n) * sizeof(float));
    int ifac[FFTPACK_IFAC_LEN];

    fftpack_ezffti(n, wsave, ifac);

    /* Forward: produces normalized DC (azero), cosine (a[]),
       and sine (b[]) terms */
    fftpack_ezfftf(n, input, &azero, a, b, wsave, ifac);

    /* Backward: synthesizes the original signal directly with no
       scaling needed */
    fftpack_ezfftb(n, reconstructed, azero, a, b, wsave, ifac);

    free(a);
    free(b);
    free(wsave);
}
```

## Building & Testing

### Make Targets

| Command | Action |
| :--- | :--- |
| `make` | Builds `libfft.a`, shared library, and `test_fft` |
| `make static` | Builds only the static library (`libfft.a`) |
| `make shared` | Builds only the shared library (`.so` / `.dylib` / `.dll`) |
| `make test` | Runs the 60-length (4-profile) numerical verification suite |
| `make test-avx2` | Builds and runs the test suite with `-mavx2 -mfma` |
| `make test-arm64` | Cross-compile and run tests under QEMU ARM64 |
| `make bench` | Builds and runs `bench_fft` with Bluestein and SSE3 SIMD |
| `make bench-avx2` | Builds and runs `bench_fft_avx2` with `-mavx2 -mfma` |
| `make bench-scalar` | Runs `bench_fft_scalar` (`-DFFTPACK_NO_SIMD`) |
| `make bench-classic` | Runs `bench_fft_classic` (scalar, no Bluestein) |
| `make sanitize` | Builds and runs `test_fft_san` with ASan and UBSan |
| `make install` | Installs headers and libraries into `$(PREFIX)` |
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
