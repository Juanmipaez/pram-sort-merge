ARCH ?= sm_120
CUDA_HOME ?= /opt/cuda
NVCC ?= $(CUDA_HOME)/bin/nvcc
ifeq ($(origin CC),default)
CC := gcc
endif

CPPFLAGS  := -Isrc -Ibench
CFLAGS    := -std=c11 -O3 -march=native -Wall -Wextra -fopenmp -MMD -MP
NVCCFLAGS := -O3 -arch=$(ARCH) -MMD -MP -DGPU_ARCH='"$(ARCH)"'
# nvcc objects also need the C++ runtime (static-init guards).
CUDA_LIBS := -L$(CUDA_HOME)/lib64 -Wl,-rpath,$(CUDA_HOME)/lib64 -lcudart -lstdc++

BUILD := build
# GPU objects go in a per-ARCH folder, so changing ARCH never reuses stale kernels.
C_OBJS    := $(patsubst src/%.c,$(BUILD)/%.o,$(wildcard src/*.c))
CUDA_OBJS := $(patsubst src/%.cu,$(BUILD)/$(ARCH)/%.cu.o,$(wildcard src/*.cu)) \
             $(BUILD)/$(ARCH)/bandwidth_gpu.cu.o

.PHONY: all cpu test test-cpu clean FORCE

# cpu / test-cpu build and run everything that needs no CUDA toolkit (used by CI).
CPU_PROGS := $(BUILD)/show $(BUILD)/seq $(BUILD)/omp $(BUILD)/bandwidth
PROGS     := $(CPU_PROGS) $(BUILD)/cuda
CPU_TESTS := $(BUILD)/test_keys $(BUILD)/test_sort $(BUILD)/test_merge $(BUILD)/test_crew_merge \
             $(BUILD)/test_crew_sort
TESTS     := $(CPU_TESTS) $(BUILD)/test_crew_merge_cuda $(BUILD)/test_crew_sort_cuda \
             $(BUILD)/test_baselines_gpu
# Code under test.
TEST_OBJS := $(addprefix $(BUILD)/,check.o seq_merge.o seq_sort.o crew_merge_omp.o crew_trace.o \
                                   crew_sort_trace.o crew_sort_omp.o)

all: $(C_OBJS) $(CUDA_OBJS) $(PROGS)

cpu: $(CPU_PROGS)

# Holds the ARCH of the last build, and changes only when ARCH does, so that
# programs with GPU code are relinked against the right build/<ARCH>/ objects.
$(BUILD)/arch.stamp: FORCE
	@mkdir -p $(@D)
	@echo $(ARCH) | cmp -s - $@ || echo $(ARCH) > $@

$(BUILD)/show: $(BUILD)/show.o $(BUILD)/io.o
	$(CC) $(CFLAGS) $^ -o $@ -lm

$(BUILD)/seq: $(addprefix $(BUILD)/,seq_main.o bench.o check.o cli.o io.o seq_merge.o seq_sort.o)
	$(CC) $(CFLAGS) $^ -o $@ -lm

$(BUILD)/omp: $(addprefix $(BUILD)/,omp_main.o bench.o check.o cli.o crew_merge_omp.o \
                                    crew_sort_omp.o crew_sort_trace.o crew_trace.o io.o \
                                    seq_merge.o seq_sort.o)
	$(CC) $(CFLAGS) $^ -o $@ -lm

$(BUILD)/bandwidth: $(addprefix $(BUILD)/,bandwidth.o bench.o cli.o io.o)
	$(CC) $(CFLAGS) $^ -o $@ -lm

$(BUILD)/cuda: $(addprefix $(BUILD)/,cuda_main.o bench.o check.o cli.o crew_trace.o \
                                     crew_sort_trace.o io.o seq_merge.o seq_sort.o) \
               $(addprefix $(BUILD)/$(ARCH)/,gpu.cu.o crew_merge_cuda.cu.o crew_sort_cuda.cu.o \
                                             baselines_gpu.cu.o bandwidth_gpu.cu.o) \
               $(BUILD)/arch.stamp
	$(CC) $(CFLAGS) $(filter %.o,$^) -o $@ $(CUDA_LIBS) -lm

# Keep the probe's write/copy loops as loops (see bench/bandwidth.c).
$(BUILD)/bandwidth.o: bench/bandwidth.c
	@mkdir -p $(@D)
	$(CC) $(CPPFLAGS) $(CFLAGS) -fno-tree-loop-distribute-patterns -c $< -o $@

$(BUILD)/test_crew_merge_cuda: tests/test_crew_merge_cuda.c $(TEST_OBJS) \
                               $(addprefix $(BUILD)/$(ARCH)/,gpu.cu.o crew_merge_cuda.cu.o) \
                               $(BUILD)/arch.stamp
	@mkdir -p $(@D)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(filter %.o,$^) -o $@ $(CUDA_LIBS) -lm

$(BUILD)/test_crew_sort_cuda: tests/test_crew_sort_cuda.c $(TEST_OBJS) \
                              $(addprefix $(BUILD)/$(ARCH)/,gpu.cu.o crew_sort_cuda.cu.o) \
                              $(BUILD)/arch.stamp
	@mkdir -p $(@D)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(filter %.o,$^) -o $@ $(CUDA_LIBS) -lm

$(BUILD)/test_baselines_gpu: tests/test_baselines_gpu.c $(TEST_OBJS) \
                             $(addprefix $(BUILD)/$(ARCH)/,gpu.cu.o baselines_gpu.cu.o) \
                             $(BUILD)/arch.stamp
	@mkdir -p $(@D)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(filter %.o,$^) -o $@ $(CUDA_LIBS) -lm

$(BUILD)/test_%: tests/test_%.c $(TEST_OBJS)
	@mkdir -p $(@D)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(TEST_OBJS) -o $@ -lm

$(BUILD)/%.o: src/%.c
	@mkdir -p $(@D)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(BUILD)/$(ARCH)/%.cu.o: src/%.cu
	@mkdir -p $(@D)
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -c $< -o $@

$(BUILD)/$(ARCH)/%.cu.o: bench/%.cu
	@mkdir -p $(@D)
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -c $< -o $@

# test_trace_json.py also checks build/cuda when it exists and a GPU is present.
define run_tests
	@for t in $(1); do ./$$t || exit 1; done
	@python3 tests/test_trace_json.py
	@python3 tests/check_segment_bound.py
endef

test: all $(TESTS)
	$(call run_tests,$(TESTS))

test-cpu: cpu $(CPU_TESTS)
	$(call run_tests,$(CPU_TESTS))

clean:
	rm -rf $(BUILD)

-include $(C_OBJS:.o=.d) $(CUDA_OBJS:.o=.d) $(TESTS:=.d) $(BUILD)/bandwidth.d
