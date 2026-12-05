CUDA_HOME ?= /usr/local/cuda-13.5
NVCC      := $(CUDA_HOME)/bin/nvcc
ARCH_FLAG := -gencode arch=compute_121a,code=sm_121a
NVCCFLAGS := $(ARCH_FLAG) -O3 -lineinfo -std=c++17 --ptxas-options=--warn-on-local-memory-usage -Xcompiler "-Wall -Wextra -Wno-unused-parameter -pthread" -Isrc -I$(CUDA_HOME)/include
LDFLAGS   := -L$(CUDA_HOME)/lib64 -Xlinker -rpath,$(CUDA_HOME)/compat:$(CUDA_HOME)/lib64 -lcublasLt -lcublas -lpthread

BUILD_DIR := build
ENGINE    := $(BUILD_DIR)/qwen4_engine
SERVER    := $(BUILD_DIR)/sparkles_server
TEST_BIN  := $(BUILD_DIR)/test_engine_parity
SERVING_TEST_BIN := $(BUILD_DIR)/test_serving_engine
CXX       := g++
CXXFLAGS  := -O3 -std=c++17 -Wall -Wextra -Wno-unused-parameter -pthread -Isrc

HOST_HEADERS   := src/q4gb10_format.h src/qwen4_config.h src/qwen4_kernels.h src/qwen4_tokenizer.h src/dflash2.h src/suffix_draft.h
KERNEL_HEADERS := src/q4gb10_format.h src/qwen4_kernels.h src/qwen4_common.cuh
SERVING_HEADERS := src/qwen4_config.h src/qwen4_bpe.h src/qwen4_unicode_tables.h src/sparkles_scheduler.h src/sparkles_json.h src/sparkles_jinja.h

KERNEL_SRCS := \
	src/kernels_decode.cu \
	src/kernels_moe.cu \
	src/kernels_gdn_ple.cu \
	src/kernels_qsa.cu \
	src/kernels_prefill_hc.cu \
	src/kernels_sampler.cu

KERNEL_OBJS  := $(patsubst src/%.cu,$(BUILD_DIR)/%.o,$(KERNEL_SRCS))
ENGINE_OBJS  := $(BUILD_DIR)/qwen4_engine.o $(BUILD_DIR)/dflash2.o $(KERNEL_OBJS)
SERVING_OBJS := $(BUILD_DIR)/sparkles_scheduler.o $(BUILD_DIR)/qwen4_bpe.o

.PHONY: all server clean test test-serving test-opencode-stress test-opencode-stress-quick test-opencode-stress-rex test-opencode-stress-quick-rex test-opencode-stress-selftest

all: $(ENGINE) $(SERVER)

server: $(SERVER)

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

$(BUILD_DIR)/sparkles_scheduler.o: src/sparkles_scheduler.cpp src/sparkles_scheduler.h src/qwen4_config.h src/qwen4_tokenizer.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/qwen4_bpe.o: src/qwen4_bpe.cpp src/qwen4_bpe.h src/qwen4_unicode_tables.h src/sparkles_json.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/sparkles_server.o: src/sparkles_server.cpp $(SERVING_HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(ENGINE): $(ENGINE_OBJS) $(BUILD_DIR)/main.o
	$(NVCC) $(ARCH_FLAG) $^ -o $@ $(LDFLAGS)

$(SERVER): $(ENGINE_OBJS) $(SERVING_OBJS) $(BUILD_DIR)/sparkles_server.o
	$(NVCC) $(ARCH_FLAG) $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_engine_parity.o: tests/test_engine_parity.cu $(HOST_HEADERS) Makefile | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(TEST_BIN): $(BUILD_DIR)/test_engine_parity.o $(ENGINE_OBJS)
	$(NVCC) $(ARCH_FLAG) $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_serving_engine.o: tests/test_serving_engine.cu $(HOST_HEADERS) $(SERVING_HEADERS) Makefile | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(SERVING_TEST_BIN): $(BUILD_DIR)/test_serving_engine.o $(ENGINE_OBJS) $(SERVING_OBJS)
	$(NVCC) $(ARCH_FLAG) $^ -o $@ $(LDFLAGS)

test: $(TEST_BIN) $(ENGINE)
	./$(TEST_BIN)

test-serving: $(SERVING_TEST_BIN)
	./$(SERVING_TEST_BIN)

SKILL_DIR       := .agents/skills/verify-sparkles-serving/scripts
STRESS_TIERS    ?= burst,128k,256k,1m
STRESS_SEED     ?= 42
STRESS_ARGS     ?=
SERVER_ARGS     ?= --max-batch 16 --max-ctx 1048576 --kv-pages 0
QUICK_SRV_ARGS  ?= --max-batch 8 --max-ctx 16384 --kv-pages 4096
BASELINE_URL    ?=
SAVE_BASELINE   ?=
COMPARE_BASELINE ?=
EVIDENCE_DIR    ?=
REX             ?= 0
REX_SESSION     ?= sparkles
WATCH_TUI       ?= 1
TUI_MODE        ?= full

test-opencode-stress-selftest:
	python3 $(SKILL_DIR)/opencode_stress.py --self-test

test-opencode-stress-quick: $(SERVER)
	flock /tmp/qwen4_gpu.lock bash -euo pipefail -c '\
	  RUN_ID="opencode-stress-quick-$$(date +%Y%m%d-%H%M%S)-$$$$"; \
	  STATE_DIR="/tmp/sparkles-verify-state/$${RUN_ID}"; \
	  EVID_DIR="$(if $(EVIDENCE_DIR),$(EVIDENCE_DIR),/tmp/sparkles-verify-evidence/$${RUN_ID})"; \
	  mkdir -p "$${STATE_DIR}" "$${EVID_DIR}"; \
	  CLEANED=0; \
	  RC=0; \
	  cleanup() { \
	    if [[ "$${CLEANED}" == "0" ]]; then \
	      CLEANED=1; \
	      CEXTRA=(); \
	      if [[ "$${RC}" != "0" ]]; then CEXTRA+=(--failed); fi; \
	      $(SKILL_DIR)/cleanup.sh --state-dir "$${STATE_DIR}" --evidence-dir "$${EVID_DIR}" $${CEXTRA[@]+"$${CEXTRA[@]}"} || true; \
	    fi; \
	  }; \
	  trap cleanup EXIT INT TERM; \
	  LAUNCH_EXTRA=(); \
	  EXTRA=(); \
	  if [[ "$(REX)" == "1" ]]; then \
	    LAUNCH_EXTRA+=(--rex --rex-session "$(REX_SESSION)"); \
	    EXTRA+=(--rex --rex-session "$(REX_SESSION)" --tui-mode "$(TUI_MODE)"); \
	    if [[ "$(WATCH_TUI)" == "0" ]]; then EXTRA+=(--no-watch-tui); else EXTRA+=(--watch-tui); fi; \
	  fi; \
	  $(SKILL_DIR)/launch.sh --state-dir "$${STATE_DIR}" --evidence-dir "$${EVID_DIR}" $${LAUNCH_EXTRA[@]+"$${LAUNCH_EXTRA[@]}"} $(QUICK_SRV_ARGS); \
	  URL="$$(cat "$${STATE_DIR}/server.url")"; \
	  if [[ -n "$(BASELINE_URL)" ]]; then EXTRA+=(--baseline-url "$(BASELINE_URL)"); fi; \
	  if [[ -n "$(SAVE_BASELINE)" ]]; then EXTRA+=(--save-baseline "$(SAVE_BASELINE)"); fi; \
	  if [[ -n "$(COMPARE_BASELINE)" ]]; then EXTRA+=(--compare-baseline "$(COMPARE_BASELINE)"); fi; \
	  python3 $(SKILL_DIR)/drive.py --url "$${URL}" --state-dir "$${STATE_DIR}" \
	    --feature opencode-stress --quick --seed "$(STRESS_SEED)" \
	    --evidence-dir "$${EVID_DIR}" $${EXTRA[@]+"$${EXTRA[@]}"} $(STRESS_ARGS) || RC=$$?; \
	  CLEANED=1; \
	  CEXTRA=(); \
	  if [[ "$${RC}" != "0" ]]; then CEXTRA+=(--failed); fi; \
	  $(SKILL_DIR)/cleanup.sh --state-dir "$${STATE_DIR}" --evidence-dir "$${EVID_DIR}" $${CEXTRA[@]+"$${CEXTRA[@]}"}; \
	  exit $${RC}'

test-opencode-stress-quick-rex:
	$(MAKE) test-opencode-stress-quick REX=1

test-opencode-stress: $(SERVER)
	flock /tmp/qwen4_gpu.lock bash -euo pipefail -c '\
	  RUN_ID="opencode-stress-$$(date +%Y%m%d-%H%M%S)-$$$$"; \
	  STATE_DIR="/tmp/sparkles-verify-state/$${RUN_ID}"; \
	  EVID_DIR="$(if $(EVIDENCE_DIR),$(EVIDENCE_DIR),/tmp/sparkles-verify-evidence/$${RUN_ID})"; \
	  mkdir -p "$${STATE_DIR}" "$${EVID_DIR}"; \
	  CLEANED=0; \
	  RC=0; \
	  cleanup() { \
	    if [[ "$${CLEANED}" == "0" ]]; then \
	      CLEANED=1; \
	      CEXTRA=(); \
	      if [[ "$${RC}" != "0" ]]; then CEXTRA+=(--failed); fi; \
	      $(SKILL_DIR)/cleanup.sh --state-dir "$${STATE_DIR}" --evidence-dir "$${EVID_DIR}" $${CEXTRA[@]+"$${CEXTRA[@]}"} || true; \
	    fi; \
	  }; \
	  trap cleanup EXIT INT TERM; \
	  LAUNCH_EXTRA=(); \
	  EXTRA=(); \
	  if [[ "$(REX)" == "1" ]]; then \
	    LAUNCH_EXTRA+=(--rex --rex-session "$(REX_SESSION)"); \
	    EXTRA+=(--rex --rex-session "$(REX_SESSION)" --tui-mode "$(TUI_MODE)"); \
	    if [[ "$(WATCH_TUI)" == "0" ]]; then EXTRA+=(--no-watch-tui); else EXTRA+=(--watch-tui); fi; \
	  fi; \
	  $(SKILL_DIR)/launch.sh --state-dir "$${STATE_DIR}" --evidence-dir "$${EVID_DIR}" $${LAUNCH_EXTRA[@]+"$${LAUNCH_EXTRA[@]}"} $(SERVER_ARGS); \
	  URL="$$(cat "$${STATE_DIR}/server.url")"; \
	  if [[ -n "$(BASELINE_URL)" ]]; then EXTRA+=(--baseline-url "$(BASELINE_URL)"); fi; \
	  if [[ -n "$(SAVE_BASELINE)" ]]; then EXTRA+=(--save-baseline "$(SAVE_BASELINE)"); fi; \
	  if [[ -n "$(COMPARE_BASELINE)" ]]; then EXTRA+=(--compare-baseline "$(COMPARE_BASELINE)"); fi; \
	  python3 $(SKILL_DIR)/drive.py --url "$${URL}" --state-dir "$${STATE_DIR}" \
	    --feature opencode-stress --tiers "$(STRESS_TIERS)" --seed "$(STRESS_SEED)" \
	    --evidence-dir "$${EVID_DIR}" $${EXTRA[@]+"$${EXTRA[@]}"} $(STRESS_ARGS) || RC=$$?; \
	  CLEANED=1; \
	  CEXTRA=(); \
	  if [[ "$${RC}" != "0" ]]; then CEXTRA+=(--failed); fi; \
	  $(SKILL_DIR)/cleanup.sh --state-dir "$${STATE_DIR}" --evidence-dir "$${EVID_DIR}" $${CEXTRA[@]+"$${CEXTRA[@]}"}; \
	  exit $${RC}'

test-opencode-stress-rex:
	$(MAKE) test-opencode-stress REX=1

clean:
	rm -rf $(BUILD_DIR)
