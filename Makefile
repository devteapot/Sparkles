CUDA_HOME ?= /usr/local/cuda-13.5
NVCC      := $(CUDA_HOME)/bin/nvcc
ARCH_FLAG := -gencode arch=compute_121a,code=sm_121a
NVCCFLAGS := $(ARCH_FLAG) -O3 -lineinfo -std=c++17 --ptxas-options=--warn-on-local-memory-usage -Xcompiler "-Wall -Wextra -Wno-unused-parameter -pthread" -Isrc -I$(CUDA_HOME)/include
LDFLAGS   := -L$(CUDA_HOME)/lib64 -Xlinker -rpath,$(CUDA_HOME)/compat:$(CUDA_HOME)/lib64 -lcublasLt -lcublas -lpthread

BUILD_DIR        := build
CORE_BUILD       := $(BUILD_DIR)/core
ENGINE           := $(BUILD_DIR)/qwen4_engine
SERVER           := $(BUILD_DIR)/sparkles_server
TEST_BIN         := $(BUILD_DIR)/test_engine_parity
SERVING_TEST_BIN := $(BUILD_DIR)/test_serving_engine
VISION_TEST_BIN  := $(BUILD_DIR)/test_qwen4_vision
CXX              := g++
CXXFLAGS         := -O3 -std=c++17 -Wall -Wextra -Wno-unused-parameter -pthread -Isrc

# Per-model bespoke backends (toggleable at build time; zero shared hot-path abstractions)
ENABLE_QWEN4    ?= 1
ENABLE_INKLING2 ?= 1

MODEL_BACKEND_OBJS  :=
MODEL_REGISTRY_DEPS :=
MODEL_REGISTRY_DEFS :=

ifeq ($(ENABLE_QWEN4),1)
include src/models/qwen4/model.mk
endif

ifeq ($(ENABLE_INKLING2),1)
include src/models/inkling2/model.mk
endif

CORE_HEADERS := \
	src/core/sparkles_types.h \
	src/core/sparkles_backend.h \
	src/core/sparkles_tokenizer.h \
	src/core/sparkles_registry.h \
	src/core/kv_disk_store.h

# Serving shell headers — strictly model-agnostic (ZERO model-specific includes allowed!)
SERVING_HEADERS := \
	$(CORE_HEADERS) \
	src/sparkles_scheduler.h \
	src/sparkles_json.h \
	src/sparkles_jinja.h \
	src/sparkles_protocol_adapters.h

CORE_OBJS    := $(CORE_BUILD)/sparkles_registry.o
SERVING_OBJS := $(BUILD_DIR)/sparkles_scheduler.o $(CORE_OBJS)

.PHONY: all server serve clean test test-serving test-opencode-stress test-opencode-stress-quick test-opencode-stress-rex test-opencode-stress-quick-rex test-opencode-stress-selftest rex-showcase

CANONICAL_MODEL ?= models/qwen4_recipe_b_plus_h2.q4gb10

all: $(ENGINE) $(SERVER)

server: $(SERVER)

serve: $(SERVER)
	./$(SERVER) --model $(CANONICAL_MODEL)

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(CORE_BUILD):
	@mkdir -p $(CORE_BUILD)

$(CORE_BUILD)/sparkles_registry.o: src/core/sparkles_registry.cpp $(CORE_HEADERS) $(MODEL_REGISTRY_DEPS) Makefile | $(CORE_BUILD)
	$(CXX) $(CXXFLAGS) $(MODEL_REGISTRY_DEFS) -c $< -o $@

# Compiled with ONLY -Isrc (no -Isrc/models/*) to enforce model-agnostic serving shell isolation!
$(BUILD_DIR)/sparkles_scheduler.o: src/sparkles_scheduler.cpp src/sparkles_scheduler.h src/core/sparkles_types.h src/core/sparkles_backend.h src/core/kv_disk_store.h Makefile | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/sparkles_server.o: src/sparkles_server.cpp $(SERVING_HEADERS) Makefile | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(SERVER): $(MODEL_BACKEND_OBJS) $(SERVING_OBJS) $(BUILD_DIR)/sparkles_server.o
	$(NVCC) $(ARCH_FLAG) $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_engine_parity.o: tests/test_engine_parity.cu $(QWEN4_HOST_HEADERS) Makefile $(QWEN4_MK) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $(QWEN4_INC) -c $< -o $@

$(TEST_BIN): $(BUILD_DIR)/test_engine_parity.o $(QWEN4_ENGINE_OBJS)
	$(NVCC) $(ARCH_FLAG) $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_serving_engine.o: tests/test_serving_engine.cu $(QWEN4_HOST_HEADERS) $(QWEN4_ADAPTER_HEADERS) $(SERVING_HEADERS) Makefile $(QWEN4_MK) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $(QWEN4_INC) -c $< -o $@

$(SERVING_TEST_BIN): $(BUILD_DIR)/test_serving_engine.o $(MODEL_BACKEND_OBJS) $(SERVING_OBJS)
	$(NVCC) $(ARCH_FLAG) $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_qwen4_vision.o: tests/test_qwen4_vision.cu $(QWEN4_HOST_HEADERS) $(QWEN4_TOKENIZER_HEADERS) src/sparkles_json.h Makefile $(QWEN4_MK) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $(QWEN4_INC) -c $< -o $@

$(VISION_TEST_BIN): $(BUILD_DIR)/test_qwen4_vision.o $(QWEN4_ENGINE_OBJS) $(QWEN4_TOKENIZER_OBJS)
	$(NVCC) $(ARCH_FLAG) $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/quant_helper: tools/quant_helper.cu src/models/qwen4/q4gb10_format.h Makefile | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(LDFLAGS)

test: $(TEST_BIN) $(ENGINE)
	./$(TEST_BIN)

test-serving: $(SERVING_TEST_BIN)
	./$(SERVING_TEST_BIN)

SKILL_DIR       := .agents/skills/verify-sparkles-serving/scripts
STRESS_TIERS    ?= burst,128k,256k,1m
STRESS_SEED     ?= 42
STRESS_ARGS     ?=
SERVER_ARGS     ?= --zero-flag
QUICK_SRV_ARGS  ?= --max-batch 8 --max-ctx 16384 --kv-pages 0
BASELINE_URL    ?=
SAVE_BASELINE   ?=
COMPARE_BASELINE ?=
EVIDENCE_DIR    ?=
REX             ?= 0
REX_SESSION     ?= sparkles
WATCH_TUI       ?= 1
TUI_MODE        ?= grid
SHOWCASE_URL    ?= http://127.0.0.1:8000
SHOWCASE_ARGS   ?=

rex-showcase:
	python3 tools/rex_showcase.py --server-url $(SHOWCASE_URL) $(SHOWCASE_ARGS)

test-opencode-stress-selftest:
	python3 $(SKILL_DIR)/opencode_stress.py --self-test
	python3 $(SKILL_DIR)/rex_orch.py --self-test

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
