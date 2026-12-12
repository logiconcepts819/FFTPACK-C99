# FFTPACK-C99

[![CI][ci-badge]][ci-url]

[ci-badge]: ../../actions/workflows/ci.yml/badge.svg
[ci-url]: ../../actions/workflows/ci.yml

A complete, standalone, `goto`-free, thread-safe C99 port of Paul N.
Swarztrauber's public-domain **FFTPACK** library, modernized from Christopher
"Monty" Montgomery's 1996 OggSquish C translation and extended with
$O(n \log n)$ hybrid 5-smooth Rader and Bluestein transforms across all seven
FFTPACK transform families.

## Features

* **Full FFTPACK API coverage:** Real periodic (`rfft`), complex (`cfft`),
  simplified real (`ezfft`), even cosine (`cost`), odd sine (`sint`),
  quarter-wave cosine (`cosq`), and quarter-wave sine (`sinq`) transforms.
* **$O(n \log n)$ worst-case complexity for arbitrary lengths:** Specialized
  mixed-radix butterflies for radices `2`, `3`, `4`, and `5` (`dradf2`–`dradf5`,
  `dradb2`–`dradb5`, `pass2`–`pass5`), general prime-factor passes for small
  primes (`dradfg`, `dradbg`, `passg`), and automatic 5-smooth
  ($2^a \cdot 3^b \cdot 5^c$) Rader cyclic convolution (when $p - 1$ is
  5-smooth) or Bluestein chirp-z convolution for prime factors $\ge 29$ with
  AVX, $\ge 31$ with 128-bit SIMD, or $\ge 47$ in scalar mode (including
  shifted sub-transform lengths $n - 1$ in `cost` and $n + 1$ in `sint`).
* **Thread-safe & portable:** No mutable `static` locals, zero `goto`
  statements, strict `-Wall -Wextra -pedantic` C99 compliance, and
  cross-platform shared library export macros (`FFTPACK_API`). Note that all
  transforms use portions of `wsave` as per-call scratch space, so each
  concurrent thread must use its own `wsave` buffer (while `ifac` is read-only
  after `*i()`).
* **128-bit & 256-bit SIMD acceleration (`fft_simd.h`):** Vectorized x86/x86-64
  SSE2/SSE3, AVX/AVX2+FMA, and ARMv7/AArch64 NEON kernels across all radix-2,
  -3, -4, and -5 passes, general prime passes, and Bluestein chirp/convolution
  loops, with automatic scalar C99 fallback (`-DFFTPACK_NO_SIMD`).

## Performance & Algorithm Architecture

- **Pure Prime Lengths (`n = p`)**: Uses classic $O(p^2)$ `passg` / `dradfg`
  for small primes (`p < BLUESTEIN_MIN_PRIME`). For larger primes:
  - **5-Smooth Rader Fast Path** ($p - 1 = 2^a \cdot 3^b \cdot 5^c$,
    $p \le \text{1,048,576}$): Evaluates an exact cyclic convolution of length
    $m = p - 1$ with no zero-padding—using a single-real-RFFT Hartley kernel
    (`~4.5p` `wsave` floats) for `rfft` and a half-permutation/half-kernel
    complex convolution (`~7.5p` `wsave` floats) for `cfft`.
  - **5-Smooth Bluestein Fallback** (all other primes): Zero-pads to
    $M \ge 2p - 1$ decomposed into radices $\lbrace 2, 3, 4, 5 \rbrace$. By
    default, `BLUESTEIN_MIN_PRIME` is `29` with 256-bit AVX, `31` with 128-bit
    SIMD, and `47` in scalar mode (overridable via
    `-DBLUESTEIN_MIN_PRIME=...` and `-DRADER_MAX_PRIME=...`).
- **Composite Lengths with Large Prime Factors (`n = r * p`)**:
  - For complex transforms (`cfft`), `cffti` emits Rader or Bluestein steps
    (`passg_bluestein`) for any prime factor `p >= BLUESTEIN_MIN_PRIME` while
    keeping Stockham radix-`2, 3, 4, 5` passes for small factors.
  - For even real transforms (`n = 2k`) with a large prime factor, `rfft` runs
    an in-place length-`k` complex FFT directly on `r` followed by a vectorized
    real-unpack/pack pass.
  - For odd composite real transforms (`rfft`, `cosq`, `sinq`, `cost`, `sint`),
    `drftf1` / `drftb1` invoke native Hermitian-aware Rader/Bluestein passes
    (`dradfg_bluestein` / `dradbg_bluestein`) for `p >= BLUESTEIN_MIN_PRIME`
    while keeping real radix-`3, 5` and small-prime passes for all smaller
    factors, using the same unified `BLUESTEIN_MIN_PRIME` threshold.
- **128-Bit & 256-Bit SIMD Acceleration (`fft_simd.h`)**: Vectorizes 4
  single-precision lanes (x86/x86-64 SSE2/SSE3, ARMv7/AArch64 NEON) or 8
  single-precision lanes (x86/x86-64 AVX / AVX2 + FMA) across Stockham
  `pass2`–`pass5` (`cfft.c`), real radix passes `dradf2`–`dradf5` /
  `dradb2`–`dradb5` (`fft.c`), general prime passes (`passg`, `dradfg`,
  `dradbg`), and Bluestein chirp/convolution/pack-unpack loops. The default
  x86/x86-64 Make build targets portable `-msse3` (and `-mfpu=neon` on 32-bit
  ARM); enable 256-bit SIMD with `make SIMD_CFLAGS="-mavx2 -mfma"` (or `-mavx`
  without FMA, or `/arch:AVX2` on MSVC), or define `-DFFTPACK_NO_SIMD` to force
  pure scalar C99.

## Project Layout

| File | Description |
| :--- | :--- |
| `fftpack_c99.h` | Public API, `*_wsave_len(n)` queries, and `FFTPACK_API` |
| `fft_internal.h` | Internal macros (`BLUESTEIN_MIN_PRIME`) & private helpers |
| `fft_simd.h` | 128-bit SSE2/SSE3, 256-bit AVX/AVX2+FMA & NEON SIMD helpers |
| `fft.c` | Real (`rfft`), `cosq`, and Hermitian Rader/Bluestein passes |
| `cfft.c` | Complex (`cfft`) transforms and 5-smooth Rader/Bluestein |
| `trigfft.c` | Quarter-wave sine (`sinq`), `cost`, `sint`, and `ezfft` |
| `test_fft.c` | 69-length (4-profile) test suite vs. double DFT/DCT oracle |
| `bench_fft.c` | Single forward `rfft` and `cfft` latency microbenchmark |
| `Makefile` | Builds static/shared libraries, tests, and benchmarks |

## Benchmark Summary

Single forward `rfft` latency measured on the same x86-64 machine (`-O2`,
pinned to a single performance core):

- **Classic**: `-DFFTPACK_NO_BLUESTEIN -DFFTPACK_NO_SIMD` (`make bench-classic`)
- **Scalar**: Rader/Bluestein enabled, `-DFFTPACK_NO_SIMD` (`make bench-scalar`)
- **128-bit SSE3**: Rader/Bluestein + `-msse3` (`make bench`)
- **256-bit AVX2+FMA**: Rader/Bluestein + `-mavx2 -mfma` (`make bench-avx2`)

| `n` | Category | Classic | Scalar | SSE3 | AVX2+FMA | Speedup |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
|`29`|Prime (AVX cross)|0.34 μs|0.32 μs|0.32 μs|**0.13 μs**|**2.6x**|
|`31`|Prime (SIMD cross)|0.37 μs|0.37 μs|0.11 μs|**0.11 μs**|**3.4x**|
|`37`|Prime (SIMD Rader)|0.55 μs|0.56 μs|0.12 μs|**0.12 μs**|**4.6x**|
|`47`|Prime (scalar cross)|0.91 μs|0.50 μs|0.24 μs|**0.15 μs**|**6.1x**|
|`53`|Prime (Bluestein)|1.18 μs|0.62 μs|0.29 μs|**0.17 μs**|**6.9x**|
|`61`|Prime (Rader)|1.58 μs|0.21 μs|0.17 μs|**0.17 μs**|**9.3x**|
|`87`|`3*29` (AVX cross)|0.47 μs|0.47 μs|0.45 μs|**0.33 μs**|**1.4x**|
|`93`|`3*31` (SIMD cross)|0.55 μs|0.55 μs|0.28 μs|**0.25 μs**|**2.2x**|
|`111`|`3*37` (SIMD Rader)|0.76 μs|0.77 μs|0.30 μs|**0.24 μs**|**3.2x**|
|`127`|Prime (Bluestein)|7.18 μs|1.44 μs|0.63 μs|**0.37 μs**|**19.4x**|
|`141`|`3*47` (scalar cross)|1.22 μs|1.19 μs|0.58 μs|**0.39 μs**|**3.1x**|
|`177`|`3*59` odd comp|1.91 μs|1.50 μs|0.77 μs|**0.57 μs**|**3.4x**|
|`237`|`3*79` odd comp|3.40 μs|1.97 μs|1.02 μs|**0.73 μs**|**4.7x**|
|`257`|Prime (Rader)|30.07 μs|0.85 μs|0.55 μs|**0.49 μs**|**61.4x**|
|`509`|Prime (Bluestein)|118.20 μs|7.11 μs|3.03 μs|**1.74 μs**|**67.9x**|
|`1009`|Prime (Bluestein)|466.58 μs|18.21 μs|8.62 μs|**5.29 μs**|**88.2x**|
|`3149`|`47*67` odd comp|41.27 μs|40.19 μs|20.77 μs|**14.39 μs**|**2.9x**|
|`4099`|Prime (Bluestein)|7.80 ms|83.68 μs|39.59 μs|**31.73 μs**|**246x**|
|`8198`|`2*4099` even blue|8.29 ms|89.47 μs|42.08 μs|**33.25 μs**|**249x**|
|`16411`|Prime (Bluestein)|125.06 ms|431.22 μs|209.38 μs|**178.91 μs**|**699x**|
|`65536`|Pow2 ($2^{16}$)|156.65 μs|156.86 μs|85.78 μs|**85.13 μs**|**1.8x**|
|`65537`|$2^{16}+1$ (Rader)|1.99 s|459.49 μs|**305.77 μs**|306.47 μs|**6,508x**|

*Note:* Speedup compares the fastest SIMD column against Classic. For
L1/L2-resident compute-bound lengths (`29`–`16411`), AVX2+FMA is up to **2.5x**
faster than 128-bit SSE3; at larger memory-bandwidth-bound lengths
(`>= 65536`), SSE3 and AVX2+FMA converge near cache/memory bandwidth limits.

## API & Buffer Sizing Reference

Every transform family requires pre-initialized workspace (`wsave`) and
prime-factorization (`ifac`) buffers. Portions of `wsave` are used as per-call
scratch memory during forward and backward passes (so `wsave` is not thread-safe
to share concurrently without per-thread buffers), while `ifac` and the
precomputed twiddle/chirp tables remain read-only after `*i()`. When all prime
factors of the underlying transform length are below `BLUESTEIN_MIN_PRIME`
(`29` with AVX, `31` with 128-bit SIMD, `47` in scalar mode), `wsave` matches
the classic FFTPACK sizes below; for arbitrary lengths that may include larger
prime factors, call the corresponding `fftpack_*_wsave_len(n)` helper to query
the exact required `float` element count (as low as `~4.5n` for `rfft` and
`~7.5n` for `cfft` on 5-smooth Rader primes, and guaranteed $\le 19 \cdot n$
across all seven transform families).

For all routines, `ifac` requires **`int ifac[FFTPACK_IFAC_LEN]`** (`140`
integers), supporting transform lengths up to **`FFTPACK_MAX_N`** (or
**`FFTPACK_MAX_N - 1`** for `dsinti`/`dsint`, which internally runs a
length-$(n + 1)$ RFFT):

* **64-bit platforms (`SIZE_MAX >= 2^64 - 1`):** $1 \le n \le 215{,}656{,}440$
  (bounded by `FFTPACK_IFAC_LEN` and signed 32-bit internal indexing).
* **32-bit platforms (`SIZE_MAX < 2^64 - 1`):** $1 \le n \le 64{,}800{,}036$
  (bounded so `wsave_len * sizeof(float)` fits within a 4 GiB address space).

| Family | `fftpack_*` | `fftpack_*_wsave_len` | Classic | Bluestein | Scale |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Real FFT | `drffti/f/b` | `drffti` | `2*n` | $\le 17n$ | `/ n` |
| Complex FFT | `cffti/f/b` | `cffti` | `4*n` | $\le 17n$ | `/ n` |
| Quarter Cosine | `dcosqi/f/b` | `dcosqi` | `3*n` | $\le 18n$ | `/ 4n` |
| Quarter Sine | `dsinqi/f/b` | `dsinqi` | `3*n` | $\le 18n$ | `/ 4n` |
| Even Cosine | `dcosti/dcost` | `dcosti` | `3*n` | $\le 18n$ | `/ 2(n-1)` |
| Odd Sine | `dsinti/dsint` | `dsinti` | `(7n)/2+3` | $\le 19n$ | `/ 2(n+1)` |
| Simplified Real | `ezffti/f/b` | `ezffti` | `3*n` | $\le 18n$ | Exact |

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
| `make test` | Runs the 69-length (4-profile) numerical verification suite |
| `make test-avx2` | Builds and runs the test suite with `-mavx2 -mfma` |
| `make test-arm64` | Cross-compiles and runs tests under QEMU ARM64 |
| `make bench` | Builds and runs `bench_fft` with Bluestein and SSE3 SIMD |
| `make bench-avx2` | Builds and runs `bench_fft_avx2` with `-mavx2 -mfma` |
| `make bench-scalar` | Runs `bench_fft_scalar` (`-DFFTPACK_NO_SIMD`) |
| `make bench-classic` | Runs `bench_fft_classic` (scalar, no Bluestein) |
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
