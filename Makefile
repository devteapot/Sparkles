CUDA_HOME ?= /usr/local/cuda-13.5
NVCC      := $(CUDA_HOME)/bin/nvcc
ARCH_FLAG := -gencode arch=compute_121a,code=sm_121a
NVCCFLAGS := $(ARCH_FLAG) -O3 -lineinfo -std=c++17 --ptxas-options=--warn-on-local-memory-usage -Xcompiler "-Wall -Wextra -Wno-unused-parameter -pthread" -Isrc -I$(CUDA_HOME)/include
LDFLAGS   := -L$(CUDA_HOME)/lib64 -Xlinker -rpath,$(CUDA_HOME)/compat:$(CUDA_HOME)/lib64 -lcublasLt -lcublas -lpthread

BUILD_DIR := build
ENGINE    := $(BUILD_DIR)/qwen4_engine
TEST_BIN  := $(BUILD_DIR)/test_engine_parity

HOST_HEADERS   := src/q4gb10_format.h src/qwen4_config.h src/qwen4_kernels.h src/qwen4_tokenizer.h src/dflash2.h src/suffix_draft.h
KERNEL_HEADERS := src/q4gb10_format.h src/qwen4_kernels.h src/qwen4_common.cuh

KERNEL_SRCS := \
	src/kernels_decode.cu \
	src/kernels_moe.cu \
	src/kernels_gdn_ple.cu \
	src/kernels_qsa.cu \
	src/kernels_prefill_hc.cu

KERNEL_OBJS := $(patsubst src/%.cu,$(BUILD_DIR)/%.o,$(KERNEL_SRCS))
ENGINE_OBJS := $(BUILD_DIR)/qwen4_engine.o $(BUILD_DIR)/dflash2.o $(KERNEL_OBJS)

.PHONY: all clean test

all: $(ENGINE)

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/kernels_%.o: src/kernels_%.cu $(KERNEL_HEADERS) Makefile | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/dflash2.o: src/dflash2.cu src/dflash2.h src/qwen4_config.h $(KERNEL_HEADERS) Makefile | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/qwen4_engine.o: src/qwen4_engine.cu $(HOST_HEADERS) Makefile | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/main.o: src/main.cu src/q4gb10_format.h src/qwen4_config.h src/qwen4_tokenizer.h Makefile | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(ENGINE): $(ENGINE_OBJS) $(BUILD_DIR)/main.o
	$(NVCC) $(ARCH_FLAG) $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_engine_parity.o: tests/test_engine_parity.cu $(HOST_HEADERS) Makefile | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(TEST_BIN): $(BUILD_DIR)/test_engine_parity.o $(ENGINE_OBJS)
	$(NVCC) $(ARCH_FLAG) $^ -o $@ $(LDFLAGS)

test: $(TEST_BIN) $(ENGINE)
	./$(TEST_BIN)

clean:
	rm -rf $(BUILD_DIR)
