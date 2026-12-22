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

PROGS := $(BUILD)/show $(BUILD)/seq $(BUILD)/omp $(BUILD)/bandwidth
TESTS := $(BUILD)/test_keys $(BUILD)/test_sort $(BUILD)/test_merge $(BUILD)/test_crew_merge
# Code under test.
TEST_OBJS := $(addprefix $(BUILD)/,check.o seq_merge.o seq_sort.o crew_merge_omp.o)

all: $(C_OBJS) $(CUDA_OBJS) $(PROGS)

$(BUILD)/show: $(BUILD)/show.o $(BUILD)/io.o
	$(CC) $(CFLAGS) $^ -o $@ -lm

$(BUILD)/seq: $(addprefix $(BUILD)/,seq_main.o bench.o check.o cli.o io.o seq_merge.o seq_sort.o)
	$(CC) $(CFLAGS) $^ -o $@ -lm

$(BUILD)/omp: $(addprefix $(BUILD)/,omp_main.o bench.o check.o cli.o crew_merge_omp.o io.o \
                                    seq_merge.o seq_sort.o)
	$(CC) $(CFLAGS) $^ -o $@ -lm

$(BUILD)/bandwidth: $(addprefix $(BUILD)/,bandwidth.o bench.o cli.o io.o)
	$(CC) $(CFLAGS) $^ -o $@ -lm

# Keep the probe's write/copy loops as loops (see bench/bandwidth.c).
$(BUILD)/bandwidth.o: bench/bandwidth.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -Isrc -fno-tree-loop-distribute-patterns -c $< -o $@

$(BUILD)/test_%: tests/test_%.c $(TEST_OBJS)
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -Isrc $< $(TEST_OBJS) -o $@ -lm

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

-include $(C_OBJS:.o=.d) $(CUDA_OBJS:.o=.d) $(TESTS:=.d) $(BUILD)/bandwidth.d
