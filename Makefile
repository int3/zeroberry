UNAME_S := $(shell uname -s)
MAGPIE_DIR ?= third_party/MAGPIE
BUILD_DIR ?= build

ifeq ($(UNAME_S),Darwin)
  ifeq ($(origin CC),default)
    CC := clang
  endif
  LIB_OUT := $(BUILD_DIR)/libmagpie_rl.dylib
  CFLAGS := -O3 -flto -mcpu=native -DNDEBUG -fPIC -Wall -Wextra \
            -DBOARD_DIM=15 -DRACK_SIZE=7 \
            -I$(MAGPIE_DIR)/src -Icsrc
  LDFLAGS := -dynamiclib -flto -pthread -lm -ldl
else
  ifeq ($(origin CC),default)
    CC := gcc
  endif
  LIB_OUT := $(BUILD_DIR)/libmagpie_rl.so
  CFLAGS := -O3 -flto=auto -march=native -DNDEBUG -fPIC -Wall -Wextra \
            -DBOARD_DIM=15 -DRACK_SIZE=7 \
            -I$(MAGPIE_DIR)/src -Icsrc
  LDFLAGS := -shared -flto=auto -pthread -lm -ldl
endif

.PHONY: all clean test

all: $(LIB_OUT)

$(LIB_OUT): csrc/magpie_rl.c csrc/magpie_rl.h $(MAGPIE_DIR)/libmagpie_core.a
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) csrc/magpie_rl.c $(MAGPIE_DIR)/libmagpie_core.a $(LDFLAGS) -o $@

test: $(LIB_OUT)
	.venv/bin/pytest

clean:
	rm -rf $(BUILD_DIR)
