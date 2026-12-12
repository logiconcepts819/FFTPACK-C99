CC      ?= cc
AR      ?= ar
ARFLAGS ?= rcs
CFLAGS  ?= -std=c99 -Wall -Wextra -pedantic -O2
LDFLAGS ?=
LDLIBS  ?= -lm

PREFIX  ?= /usr/local

ARM64_CC      ?= aarch64-linux-gnu-gcc
QEMU_ARM64    ?= qemu-aarch64
ARM64_SYSROOT ?= /usr/aarch64-linux-gnu

# Target architecture SIMD flags (overridable via make SIMD_CFLAGS=...)
TARGET_MACHINE := $(shell $(CC) -dumpmachine 2>/dev/null)
ifeq ($(SIMD_CFLAGS),)
  ifneq ($(filter x86_64% amd64%,$(TARGET_MACHINE)),)
    SIMD_CFLAGS := -msse3
  else ifneq ($(filter i386% i486% i586% i686%,$(TARGET_MACHINE)),)
    SIMD_CFLAGS := -msse3
  else ifneq ($(filter armv7% arm%,$(TARGET_MACHINE)),)
    ifeq ($(filter arm64% aarch64%,$(TARGET_MACHINE)),)
      SIMD_CFLAGS := -mfpu=neon
    endif
  endif
endif

ifeq ($(OS),Windows_NT)
  SHARED_LIB     := fft.dll
  IMPLIB         := libfft.dll.a
  SHARED_CFLAGS  := -DFFTPACK_BUILD_DLL
  SHARED_LDFLAGS := -shared -Wl,--out-implib,$(IMPLIB)
  EXE_EXT        := .exe
else
  UNAME_S       := $(shell uname -s)
  EXE_EXT       :=
  SHARED_CFLAGS := -fPIC -fvisibility=hidden -DFFTPACK_BUILD_DLL
  ifeq ($(UNAME_S),Darwin)
    SHARED_LIB     := libfft.dylib
    SHARED_LDFLAGS := -dynamiclib
  else
    SHARED_LIB     := libfft.so
    SHARED_LDFLAGS := -shared
  endif
endif

STATIC_LIB     := libfft.a
LIB_SRCS       := fft.c cfft.c trigfft.c
STATIC_OBJS    := $(LIB_SRCS:.c=.o)
SHARED_OBJS    := $(LIB_SRCS:.c=.pic.o)

TEST_BIN       := test_fft$(EXE_EXT)
TEST_ARM64_BIN := test_fft_arm64
TEST_SRC       := test_fft.c
TEST_OBJ       := $(TEST_SRC:.c=.o)

BENCH_BIN      := bench_fft$(EXE_EXT)
BENCH_SRC      := bench_fft.c
BENCH_OBJ      := $(BENCH_SRC:.c=.o)

SCALAR_BIN     := bench_fft_scalar$(EXE_EXT)
SCALAR_OBJS    := $(LIB_SRCS:.c=.scalar.o) $(BENCH_SRC:.c=.scalar.o)

CLASSIC_BIN    := bench_fft_classic$(EXE_EXT)
CLASSIC_OBJS   := $(LIB_SRCS:.c=.classic.o) $(BENCH_SRC:.c=.classic.o)

AVX2_CFLAGS     ?= -mavx2 -mfma
AVX2_LIB_OBJS   := $(LIB_SRCS:.c=.avx2.o)
TEST_AVX2_BIN   := test_fft_avx2$(EXE_EXT)
TEST_AVX2_OBJS  := $(AVX2_LIB_OBJS) $(TEST_SRC:.c=.avx2.o)
BENCH_AVX2_BIN  := bench_fft_avx2$(EXE_EXT)
BENCH_AVX2_OBJS := $(AVX2_LIB_OBJS) $(BENCH_SRC:.c=.avx2.o)

SAN_BIN        := test_fft_san$(EXE_EXT)
SAN_OBJS       := $(LIB_SRCS:.c=.san.o) $(TEST_SRC:.c=.san.o)
SAN_FLAGS      := -std=c99 -Wall -Wextra -pedantic -O1 -g \
                  -fsanitize=address,undefined

HDRS           := fftpack_c99.h
INTERNAL_HDRS  := fft_internal.h fft_simd.h

.PHONY: all lib static shared test test-arm64 test-avx2 bench bench-avx2 \
        bench-scalar bench-classic sanitize clean install uninstall

all: lib $(TEST_BIN)

lib: static shared

static: $(STATIC_LIB)

shared: $(SHARED_LIB)

$(STATIC_LIB): $(STATIC_OBJS)
	$(AR) $(ARFLAGS) $@ $^

$(SHARED_LIB): $(SHARED_OBJS)
	$(CC) $(LDFLAGS) $(SHARED_LDFLAGS) -o $@ $^ $(LDLIBS)

$(TEST_BIN): $(TEST_OBJ) $(STATIC_LIB)
	$(CC) $(LDFLAGS) -o $@ $(TEST_OBJ) $(STATIC_LIB) $(LDLIBS)

$(BENCH_BIN): $(BENCH_OBJ) $(STATIC_LIB)
	$(CC) $(LDFLAGS) -o $@ $(BENCH_OBJ) $(STATIC_LIB) $(LDLIBS)

$(SCALAR_BIN): $(SCALAR_OBJS)
	$(CC) $(LDFLAGS) -o $@ $^ $(LDLIBS)

$(CLASSIC_BIN): $(CLASSIC_OBJS)
	$(CC) $(LDFLAGS) -o $@ $^ $(LDLIBS)

$(TEST_AVX2_BIN): $(TEST_AVX2_OBJS)
	$(CC) $(LDFLAGS) -o $@ $^ $(LDLIBS)

$(BENCH_AVX2_BIN): $(BENCH_AVX2_OBJS)
	$(CC) $(LDFLAGS) -o $@ $^ $(LDLIBS)

$(SAN_BIN): $(SAN_OBJS)
	$(CC) $(LDFLAGS) -fsanitize=address,undefined -o $@ $^ $(LDLIBS)

%.pic.o: %.c $(HDRS) $(INTERNAL_HDRS)
	$(CC) $(CFLAGS) $(SIMD_CFLAGS) $(SHARED_CFLAGS) -c $< -o $@

%.o: %.c $(HDRS) $(INTERNAL_HDRS)
	$(CC) $(CFLAGS) $(SIMD_CFLAGS) -c $< -o $@

%.scalar.o: %.c $(HDRS) $(INTERNAL_HDRS)
	$(CC) $(CFLAGS) -DFFTPACK_NO_SIMD -c $< -o $@

%.classic.o: %.c $(HDRS) $(INTERNAL_HDRS)
	$(CC) $(CFLAGS) -DFFTPACK_NO_BLUESTEIN -DFFTPACK_NO_SIMD -c $< -o $@

%.avx2.o: %.c $(HDRS) $(INTERNAL_HDRS)
	$(CC) $(CFLAGS) $(AVX2_CFLAGS) -c $< -o $@

%.san.o: %.c $(HDRS) $(INTERNAL_HDRS)
	$(CC) $(SAN_FLAGS) $(SIMD_CFLAGS) -c $< -o $@

test: $(TEST_BIN)
	./$(TEST_BIN)

test-arm64: $(TEST_ARM64_BIN)
	$(QEMU_ARM64) -L $(ARM64_SYSROOT) ./$(TEST_ARM64_BIN)

$(TEST_ARM64_BIN): $(TEST_SRC) $(LIB_SRCS) $(HDRS) $(INTERNAL_HDRS)
	$(ARM64_CC) $(CFLAGS) $(LDFLAGS) $(TEST_SRC) $(LIB_SRCS) \
		-o $@ $(LDLIBS)

bench: $(BENCH_BIN)
	./$(BENCH_BIN)

test-avx2: $(TEST_AVX2_BIN)
	./$(TEST_AVX2_BIN)

bench-avx2: $(BENCH_AVX2_BIN)
	./$(BENCH_AVX2_BIN)

bench-scalar: $(SCALAR_BIN)
	./$(SCALAR_BIN)

bench-classic: $(CLASSIC_BIN)
	./$(CLASSIC_BIN)

sanitize: $(SAN_BIN)
	./$(SAN_BIN)

install: lib $(HDRS)
	install -d $(DESTDIR)$(PREFIX)/lib $(DESTDIR)$(PREFIX)/include
	install -m 644 $(STATIC_LIB) $(DESTDIR)$(PREFIX)/lib/
	install -m 755 $(SHARED_LIB) $(DESTDIR)$(PREFIX)/lib/
ifneq ($(IMPLIB),)
	install -m 644 $(IMPLIB) $(DESTDIR)$(PREFIX)/lib/
endif
	install -m 644 $(HDRS) $(DESTDIR)$(PREFIX)/include/

uninstall:
	rm -f $(DESTDIR)$(PREFIX)/lib/$(STATIC_LIB) \
	      $(DESTDIR)$(PREFIX)/lib/$(SHARED_LIB) \
	      $(DESTDIR)$(PREFIX)/lib/$(IMPLIB) \
	      $(DESTDIR)$(PREFIX)/include/$(HDRS)

clean:
	rm -f $(STATIC_OBJS) $(SHARED_OBJS) \
	      $(TEST_OBJ) $(BENCH_OBJ) $(SCALAR_OBJS) $(CLASSIC_OBJS) \
	      $(AVX2_LIB_OBJS) $(TEST_SRC:.c=.avx2.o) $(BENCH_SRC:.c=.avx2.o) \
	      $(SAN_OBJS) \
	      $(STATIC_LIB) $(SHARED_LIB) $(IMPLIB) \
	      $(TEST_BIN) $(TEST_ARM64_BIN) $(TEST_AVX2_BIN) $(BENCH_BIN) \
	      $(BENCH_AVX2_BIN) $(SCALAR_BIN) $(CLASSIC_BIN) $(SAN_BIN)
