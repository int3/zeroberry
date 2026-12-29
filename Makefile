UNAME_S := $(shell uname -s)
BUILD_DIR ?= build

ifeq ($(UNAME_S),Darwin)
  ifeq ($(origin CC),default)
    CC := /usr/bin/clang
  endif
  LIB_OUT := $(BUILD_DIR)/libblood_endgame.dylib
  ANE_LIB_OUT := $(BUILD_DIR)/libcoreml_ane.dylib
else
  LIB_OUT := $(BUILD_DIR)/libblood_endgame.so
  ANE_LIB_OUT :=
endif

BLOOD_SRCS := $(wildcard solvers/blood_endgame/src/*.blood) solvers/blood_endgame/package.blood

.PHONY: all clean test

all: $(LIB_OUT) $(ANE_LIB_OUT)

$(LIB_OUT): $(BLOOD_SRCS)
	@mkdir -p $(BUILD_DIR)
	./solvers/blood_endgame/build.sh

ifeq ($(UNAME_S),Darwin)
$(ANE_LIB_OUT): csrc/coreml_ane.m
	@mkdir -p $(BUILD_DIR)
	$(CC) -O3 -Wall -Wextra -shared -fPIC -fobjc-arc -framework Foundation -framework CoreML csrc/coreml_ane.m -o $@
endif

test: $(LIB_OUT)
	.venv/bin/pytest

clean:
	rm -rf $(BUILD_DIR)
