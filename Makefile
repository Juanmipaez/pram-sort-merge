ARCH ?= sm_120
NVCC ?= /opt/cuda/bin/nvcc
ifeq ($(origin CC),default)
CC := gcc
endif

CFLAGS    := -std=c11 -O3 -march=native -Wall -Wextra -fopenmp -MMD -MP
NVCCFLAGS := -O3 -arch=$(ARCH) -MMD -MP

BUILD := build
# GPU objects go in a per-ARCH folder, so changing ARCH never reuses stale kernels.
C_OBJS    := $(patsubst src/%.c,$(BUILD)/%.o,$(wildcard src/*.c))
CUDA_OBJS := $(patsubst src/%.cu,$(BUILD)/$(ARCH)/%.cu.o,$(wildcard src/*.cu))

.PHONY: all test clean

PROGS := $(BUILD)/show
TESTS := $(BUILD)/test_keys

all: $(C_OBJS) $(CUDA_OBJS) $(PROGS)

$(BUILD)/show: $(BUILD)/show.o $(BUILD)/io.o
	$(CC) $(CFLAGS) $^ -o $@ -lm

$(BUILD)/test_%: tests/test_%.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -Isrc $< -o $@ -lm

$(BUILD)/%.o: src/%.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/$(ARCH)/%.cu.o: src/%.cu
	@mkdir -p $(@D)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

test: all $(TESTS)
	@for t in $(TESTS); do ./$$t || exit 1; done

clean:
	rm -rf $(BUILD)

-include $(C_OBJS:.o=.d) $(CUDA_OBJS:.o=.d) $(TESTS:=.d)
