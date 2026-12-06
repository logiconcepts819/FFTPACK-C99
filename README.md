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
  `dradb2`–`dradb5`, `pass2`–`pass5`), general prime-factor passes for primes
  `7`–`43` (`dradfg`, `dradbg`, `passg`), and automatic 5-smooth
  ($2^a \cdot 3^b \cdot 5^c$) Bluestein chirp-z convolution for prime factors
  $\ge 47$ (including shifted sub-transform lengths $n - 1$ in `cost` and
  $n + 1$ in `sint`).
* **Thread-safe & portable:** No mutable `static` locals, zero `goto`
  statements, strict `-Wall -Wextra -pedantic` C99 compliance, and
  cross-platform shared library export macros (`FFTPACK_API`). Note that all
  transforms use the front portion of `wsave` as per-call scratch space, so each
  concurrent thread must use its own `wsave` buffer (while `ifac` is read-only
  after `*i()`).

## Project Layout

| File | Description |
| :--- | :--- |
| `fftpack_c99.h` | Public API, `*_wsave_len(n)` queries, and `FFTPACK_API` |
| `fft_internal.h` | Internal macros (`BLUESTEIN_MIN_PRIME`) & private helpers |
| `fft.c` | Real (`rfft`) and quarter-wave cosine (`cosq`) transforms |
| `cfft.c` | Complex (`cfft`) transforms and 5-smooth `passg_bluestein` |
| `trigfft.c` | Quarter-wave sine (`sinq`), `cost`, `sint`, and `ezfft` |
| `test_fft.c` | 45-length (4-profile) test suite vs. direct $O(N^2)$ DFT/DCT |
| `bench_fft.c` | Single forward `rfft` and `cfft` latency microbenchmark |
| `Makefile` | Builds static/shared libraries, tests, and benchmarks |

## Benchmarks

Single forward transform latency measured on Ubuntu 24.04 (`-O2`, Intel
Core i9-12900KS) comparing classic $O(n^2)$ general-prime passes
(`make bench-classic`, `-DFFTPACK_NO_BLUESTEIN`) against the default 5-smooth
($2^a \cdot 3^b \cdot 5^c$) Bluestein implementation (`make bench`, dispatched
for prime factors $\ge 47$, or $\ge 79$ for odd composite real transforms):

### Real Periodic FFT (`rfft`) Latency ($\mu\text{s}$)

| $n$ | Factorization | Classic (μs) | Bluestein (μs) | Speedup |
| :--- | :--- | ---: | ---: | ---: |
| **31** | Prime (`passg`) | 0.43 | 0.43 | 1.0× |
| **43** | Prime (`passg`) | 0.62 | 0.62 | 1.0× |
| **47** | Prime (crossover) | 0.76 | 0.54 | **1.4×** |
| **53** | Prime | 0.98 | 0.67 | **1.5×** |
| **61** | Prime | 1.34 | 0.88 | **1.5×** |
| **84** | $2^2 \cdot 3 \cdot 7$ | 0.18 | 0.19 | 0.9× |
| **127** | Prime | 6.39 | 1.48 | **4.3×** |
| **219** | $3 \times 73$ | 2.98 | 3.01 | 1.0× |
| **237** | $3 \times 79$ (crossover) | 3.50 | 3.15 | **1.1×** |
| **249** | $3 \times 83$ | 3.88 | 3.74 | 1.0× |
| **257** | $2^8 + 1$ | 27.40 | 4.35 | **6.3×** |
| **267** | $3 \times 89$ | 4.38 | 3.78 | **1.2×** |
| **509** | Prime | 109.08 | 7.60 | **14.4×** |
| **1,009** | Prime | 438.38 | 19.10 | **23.0×** |
| **3,149** | $47 \times 67$ | 39.52 | 39.10 | 1.0× |
| **4,099** | Prime | 7,210.97 | 89.12 | **80.9×** |
| **8,198** | $2 \times 4{,}099$ | 8,124.83 | 97.94 | **83.0×** |
| **16,411** | Prime | 116,048.35 | 444.22 | **261.2×** |
| **65,536** | $2^{16}$ | 204.73 | 206.81 | 1.0× |
| **65,537** | $2^{16} + 1$ | 1,848,289.62 | 1,879.29 | **983.5×** |

### Complex FFT (`cfft`) Latency ($\mu\text{s}$)

| $n$ | Factorization | Classic (μs) | Bluestein (μs) | Speedup |
| :--- | :--- | ---: | ---: | ---: |
| **31** | Prime (`passg`) | 0.46 | 0.45 | 1.0× |
| **43** | Prime (`passg`) | 0.93 | 0.93 | 1.0× |
| **47** | Prime (crossover) | 1.11 | 0.62 | **1.8×** |
| **53** | Prime | 1.42 | 0.74 | **1.9×** |
| **61** | Prime | 1.87 | 0.97 | **1.9×** |
| **84** | $2^2 \cdot 3 \cdot 7$ | 0.35 | 0.33 | 1.1× |
| **127** | Prime | 8.17 | 1.63 | **5.0×** |
| **219** | $3 \times 73$ | 4.56 | 3.28 | **1.4×** |
| **237** | $3 \times 79$ | 5.34 | 3.08 | **1.7×** |
| **249** | $3 \times 83$ | 5.89 | 3.66 | **1.6×** |
| **257** | $2^8 + 1$ | 33.15 | 4.64 | **7.1×** |
| **267** | $3 \times 89$ | 6.63 | 3.70 | **1.8×** |
| **509** | Prime | 130.99 | 8.22 | **15.9×** |
| **1,009** | Prime | 513.98 | 20.16 | **25.5×** |
| **3,149** | $47 \times 67$ | 83.51 | 81.30 | 1.0× |
| **4,099** | Prime | 8,562.22 | 93.96 | **91.1×** |
| **8,198** | $2 \times 4{,}099$ | 10,707.12 | 193.16 | **55.4×** |
| **16,411** | Prime | 136,465.07 | 456.95 | **298.6×** |
| **65,536** | $2^{16}$ | 358.29 | 359.00 | 1.0× |
| **65,537** | $2^{16} + 1$ | 2,171,151.58 | 2,002.03 | **1,084.5×** |

## API & Buffer Sizing Reference

Every transform family requires pre-initialized workspace (`wsave`) and
prime-factorization (`ifac`) buffers. The front portion of `wsave` is used as
scratch memory during forward and backward passes (so `wsave` is not thread-safe
to share concurrently without per-thread buffers), while `ifac` and the
precomputed twiddle/chirp tables remain read-only after `*i()`. When all prime
factors of the underlying transform length are $\le 43$, `wsave` matches the
classic FFTPACK sizes below; for arbitrary lengths that may include prime
factors $\ge 47$, call the corresponding `fftpack_*_wsave_len(n)` helper to
query the exact required `float` element count (guaranteed $\le 27 \cdot n$
across all seven transform families).

For all routines, `ifac` requires **`int ifac[FFTPACK_IFAC_LEN]`** (`100`
integers), supporting transform lengths up to **`FFTPACK_MAX_N`**:

* **64-bit platforms (`SIZE_MAX >= 2^64 - 1`):** $1 \le n \le 213{,}778{,}462$
  (bounded by signed 32-bit internal indexing).
* **32-bit platforms (`SIZE_MAX < 2^64 - 1`):** $1 \le n \le 43{,}740{,}006$
  (bounded so `wsave_len * sizeof(float)` fits within a 4 GiB address space).

| Family | `fftpack_*` | `*_wsave_len(n)` | Classic | Bluestein | Scale |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Real FFT** | `drffti/f/b` | `drffti` | `2*n` | $\le 24n$ | `/ n` |
| **Complex FFT** | `cffti/f/b` | `cffti` | `4*n` | $\le 24n$ | `/ n` |
| **Quarter Cosine** | `dcosqi/f/b` | `dcosqi` | `3*n` | $\le 25n$ | `/ 4n` |
| **Quarter Sine** | `dsinqi/f/b` | `dsinqi` | `3*n` | $\le 25n$ | `/ 4n` |
| **Even Cosine** | `dcosti/f` | `dcosti` | `3*n` | $\le 25n$ | `/ 2(n-1)` |
| **Odd Sine** | `dsinti/f` | `dsinti` | `(9n)/2+4` | $\le 27n$ | `/ 2(n+1)` |
| **Simplified Real** | `ezffti/f/b` | `ezffti` | `3*n` | $\le 25n$ | Exact |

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
| `make test` | Runs the 45-length (4-profile) numerical verification suite |
| `make bench` | Builds and runs `bench_fft` with Bluestein enabled |
| `make bench-classic` | Runs `bench_fft_classic` (`-DFFTPACK_NO_BLUESTEIN`) |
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

## License

Based on Paul N. Swarztrauber's NCAR **FFTPACK** Fortran routines and Monty's
public-domain C port; released into the **public domain** under
[The Unlicense](LICENSE).
