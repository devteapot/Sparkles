CUDA_HOME ?= /usr/local/cuda-13.5
NVCC      := $(CUDA_HOME)/bin/nvcc
ARCH_FLAG := -gencode arch=compute_121a,code=sm_121a
NVCCFLAGS := $(ARCH_FLAG) -O3 -lineinfo -std=c++17 --ptxas-options=--warn-on-local-memory-usage -Xcompiler "-Wall -Wextra -Wno-unused-parameter -pthread" -Isrc -I$(CUDA_HOME)/include
LDFLAGS   := -L$(CUDA_HOME)/lib64 -Xlinker -rpath,$(CUDA_HOME)/compat:$(CUDA_HOME)/lib64 -lcublasLt -lcublas -lpthread

BUILD_DIR := build
ENGINE    := $(BUILD_DIR)/qwen4_engine
TEST_BIN  := $(BUILD_DIR)/test_engine_parity

HEADERS   := src/q4gb10_format.h src/qwen4_config.h src/qwen4_kernels.cuh src/qwen4_tokenizer.h

.PHONY: all clean test

all: $(ENGINE)

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/qwen4_engine.o: src/qwen4_engine.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/main.o: src/main.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(ENGINE): $(BUILD_DIR)/qwen4_engine.o $(BUILD_DIR)/main.o
	$(NVCC) $(ARCH_FLAG) $^ -o $@ $(LDFLAGS)

$(TEST_BIN): tests/test_engine_parity.cu $(BUILD_DIR)/qwen4_engine.o $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) tests/test_engine_parity.cu $(BUILD_DIR)/qwen4_engine.o -o $@ $(LDFLAGS)

test: $(TEST_BIN)
	./$(TEST_BIN)

clean:
	rm -rf $(BUILD_DIR)
