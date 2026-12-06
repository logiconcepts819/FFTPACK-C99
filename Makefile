CC      ?= cc
AR      ?= ar
ARFLAGS ?= rcs
CFLAGS  ?= -std=c99 -Wall -Wextra -pedantic -O2
LDFLAGS ?=
LDLIBS  ?= -lm

PREFIX  ?= /usr/local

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

STATIC_LIB    := libfft.a
LIB_SRCS      := fft.c cfft.c trigfft.c
STATIC_OBJS   := $(LIB_SRCS:.c=.o)
SHARED_OBJS   := $(LIB_SRCS:.c=.pic.o)

TEST_BIN      := test_fft$(EXE_EXT)
TEST_SRC      := test_fft.c
TEST_OBJ      := $(TEST_SRC:.c=.o)

BENCH_BIN     := bench_fft$(EXE_EXT)
BENCH_SRC     := bench_fft.c
BENCH_OBJ     := $(BENCH_SRC:.c=.o)

CLASSIC_BIN   := bench_fft_classic$(EXE_EXT)
CLASSIC_OBJS  := $(LIB_SRCS:.c=.classic.o) $(BENCH_SRC:.c=.classic.o)

SAN_BIN       := test_fft_san$(EXE_EXT)
SAN_OBJS      := $(LIB_SRCS:.c=.san.o) $(TEST_SRC:.c=.san.o)
SAN_FLAGS     := -std=c99 -Wall -Wextra -pedantic -O1 -g \
                 -fsanitize=address,undefined

HDRS          := fftpack_c99.h
INTERNAL_HDRS := fft_internal.h

.PHONY: all lib static shared test bench bench-classic sanitize install \
        uninstall clean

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

$(CLASSIC_BIN): $(CLASSIC_OBJS)
	$(CC) $(LDFLAGS) -o $@ $^ $(LDLIBS)

$(SAN_BIN): $(SAN_OBJS)
	$(CC) $(LDFLAGS) -fsanitize=address,undefined -o $@ $^ $(LDLIBS)

%.pic.o: %.c $(HDRS) $(INTERNAL_HDRS)
	$(CC) $(CFLAGS) $(SHARED_CFLAGS) -c $< -o $@

%.o: %.c $(HDRS) $(INTERNAL_HDRS)
	$(CC) $(CFLAGS) -c $< -o $@

%.classic.o: %.c $(HDRS) $(INTERNAL_HDRS)
	$(CC) $(CFLAGS) -DFFTPACK_NO_BLUESTEIN -c $< -o $@

%.san.o: %.c $(HDRS) $(INTERNAL_HDRS)
	$(CC) $(SAN_FLAGS) -c $< -o $@

test: $(TEST_BIN)
	./$(TEST_BIN)

bench: $(BENCH_BIN)
	./$(BENCH_BIN)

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
	      $(TEST_OBJ) $(BENCH_OBJ) $(CLASSIC_OBJS) $(SAN_OBJS) \
	      $(STATIC_LIB) $(SHARED_LIB) $(IMPLIB) \
	      $(TEST_BIN) $(BENCH_BIN) $(CLASSIC_BIN) $(SAN_BIN)
