#!/usr/bin/env bash
set -euo pipefail

# Record a reusable OpenCode Stress & Trace-Diff baseline bundle against:
#   - an existing OpenAI-compatible server (--url http://127.0.0.1:8000/v1),
#   - a local vLLM reference server (--backend vllm),
#   - a local SGLang reference server (--backend sglang), or
#   - a conservative local base sparkles_server (--backend sparkles-base: FP32 GDN, non-speculative).
#
# Usage examples:
#   # 1. Against an already-running vLLM / SGLang server:
#   ./run_vllm_baseline.sh --url http://127.0.0.1:8000/v1 \
#     --save-baseline /tmp/baselines/vllm_qwen4.json --tiers burst,128k --seed 42
#
#   # 2. Launch vLLM locally, record baseline, and tear down cleanly:
#   ./run_vllm_baseline.sh --backend vllm --hf-model models/Qwen4-35B-A3B \
#     --save-baseline /tmp/baselines/vllm_qwen4.json --tiers burst --max-batch 4 --seed 42
#
#   # 3. Record conservative local base sparkles_server (FP32 GDN, FP8 KV, non-speculative):
#   flock /tmp/qwen4_gpu.lock ./run_vllm_baseline.sh --backend sparkles-base \
#     --save-baseline /tmp/baselines/sparkles_base.json --tiers burst --max-batch 4 --seed 42

BACKEND="url"
TARGET_URL=""
HF_MODEL="${QWEN4_MODEL_DIR:-models/Qwen4-35B-A3B}"
SERVED_MODEL="Qwen4-35B-A3B"
SAVE_BASELINE=""
EVIDENCE_DIR=""
TIERS="burst"
SEED="42"
MAX_CTX="131072"
MAX_BATCH="8"
KV_PAGES="0"
PORT="0"
EXTRA_STRESS_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend)       BACKEND="$2"; shift 2 ;;
    --url)           TARGET_URL="$2"; BACKEND="url"; shift 2 ;;
    --hf-model)      HF_MODEL="$2"; shift 2 ;;
    --served-model)  SERVED_MODEL="$2"; shift 2 ;;
    --save-baseline) SAVE_BASELINE="$2"; shift 2 ;;
    --evidence-dir)  EVIDENCE_DIR="$2"; shift 2 ;;
    --tiers)         TIERS="$2"; shift 2 ;;
    --seed)          SEED="$2"; shift 2 ;;
    --max-ctx)       MAX_CTX="$2"; shift 2 ;;
    --max-batch)     MAX_BATCH="$2"; shift 2 ;;
    --kv-pages)      KV_PAGES="$2"; shift 2 ;;
    --port)          PORT="$2"; shift 2 ;;
    --)              shift; EXTRA_STRESS_ARGS+=("$@"); break ;;
    *)               EXTRA_STRESS_ARGS+=("$1"); shift 1 ;;
  esac
done

if [[ -z "${SAVE_BASELINE}" ]]; then
  echo "Usage: $0 --save-baseline <path.json> [--url <http://.../v1> | --backend vllm|sglang|sparkles-base] [options]" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_ID="baseline-$(date +%Y%m%d-%H%M%S)-$$"
if [[ -z "${EVIDENCE_DIR}" ]]; then
  EVIDENCE_DIR="/tmp/sparkles-verify-evidence/${RUN_ID}"
fi
mkdir -p "${EVIDENCE_DIR}" "$(dirname "${SAVE_BASELINE}")"

if [[ "${BACKEND}" == "url" ]]; then
  if [[ -z "${TARGET_URL}" ]]; then
    echo "ERROR: --url is required when --backend=url" >&2
    exit 2
  fi
  exec python3 "${SCRIPT_DIR}/opencode_stress.py" \
    --url "${TARGET_URL}" \
    --tiers "${TIERS}" \
    --seed "${SEED}" \
    --max-batch "${MAX_BATCH}" \
    --evidence-dir "${EVIDENCE_DIR}" \
    --save-baseline "${SAVE_BASELINE}" \
    ${EXTRA_STRESS_ARGS[@]+"${EXTRA_STRESS_ARGS[@]}"}
fi

if [[ "${PORT}" == "0" ]]; then
  PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
fi

if [[ "${BACKEND}" == "sparkles-base" ]]; then
  STATE_DIR="/tmp/sparkles-verify-state/${RUN_ID}"
  mkdir -p "${STATE_DIR}"
  cleanup_sparkles() {
    "${SCRIPT_DIR}/cleanup.sh" --state-dir "${STATE_DIR}" --evidence-dir "${EVIDENCE_DIR}" || true
  }
  trap cleanup_sparkles EXIT INT TERM

  # Conservative non-speculative base mode: FP32 GDN state, FP8 KV, no DFlash2/MTP
  "${SCRIPT_DIR}/launch.sh" \
    --state-dir "${STATE_DIR}" \
    --evidence-dir "${EVIDENCE_DIR}" \
    --port "${PORT}" \
    --max-batch "${MAX_BATCH}" \
    --max-ctx "${MAX_CTX}" \
    --kv-pages "${KV_PAGES}" \
    --kv-fp8 --gdn-state-fp32 --no-dflash2 --no-suffix-spec

  URL="$(cat "${STATE_DIR}/server.url")"
  python3 "${SCRIPT_DIR}/opencode_stress.py" \
    --url "${URL}" \
    --state-dir "${STATE_DIR}" \
    --tiers "${TIERS}" \
    --seed "${SEED}" \
    --max-batch "${MAX_BATCH}" \
    --evidence-dir "${EVIDENCE_DIR}" \
    --save-baseline "${SAVE_BASELINE}" \
    ${EXTRA_STRESS_ARGS[@]+"${EXTRA_STRESS_ARGS[@]}"}
  exit 0
fi

# External Python serving engines: vLLM or SGLang
SRV_PID=""
SRV_LOG="${EVIDENCE_DIR}/${BACKEND}_baseline.log"
cleanup_ext() {
  if [[ -n "${SRV_PID}" ]] && kill -0 "${SRV_PID}" 2>/dev/null; then
    kill -TERM "${SRV_PID}" 2>/dev/null || true
    for _ in $(seq 1 40); do
      kill -0 "${SRV_PID}" 2>/dev/null || break
      sleep 0.25
    done
    kill -KILL "${SRV_PID}" 2>/dev/null || true
  fi
}
trap cleanup_ext EXIT INT TERM

if [[ "${BACKEND}" == "vllm" ]]; then
  if ! command -v vllm >/dev/null 2>&1; then
    echo "ERROR: 'vllm' not found in PATH. Install vLLM or pass --url http://<vllm-host>:8000/v1" >&2
    exit 1
  fi
  echo "[baseline] Starting vLLM reference server on port ${PORT} (log: ${SRV_LOG})..."
  vllm serve "${HF_MODEL}" \
    --served-model-name "${SERVED_MODEL}" \
    --host 127.0.0.1 \
    --port "${PORT}" \
    --max-model-len "${MAX_CTX}" \
    --enable-prefix-caching \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --reasoning-parser qwen3 \
    >"${SRV_LOG}" 2>&1 &
  SRV_PID=$!
elif [[ "${BACKEND}" == "sglang" ]]; then
  if ! python3 -c "import sglang" >/dev/null 2>&1; then
    echo "ERROR: 'sglang' python package not installed. Pass --url http://<sglang-host>:30000/v1" >&2
    exit 1
  fi
  echo "[baseline] Starting SGLang reference server on port ${PORT} (log: ${SRV_LOG})..."
  python3 -m sglang.launch_server \
    --model-path "${HF_MODEL}" \
    --served-model-name "${SERVED_MODEL}" \
    --host 127.0.0.1 \
    --port "${PORT}" \
    --context-length "${MAX_CTX}" \
    --tool-call-parser qwen25 \
    --reasoning-parser qwen3 \
    >"${SRV_LOG}" 2>&1 &
  SRV_PID=$!
else
  echo "ERROR: Unsupported --backend '${BACKEND}' (expected url, vllm, sglang, sparkles-base)" >&2
  exit 2
fi

URL="http://127.0.0.1:${PORT}"
echo "[baseline] Waiting for ${BACKEND} readiness at ${URL}/v1/models..."
READY=0
for _ in $(seq 1 240); do
  if ! kill -0 "${SRV_PID}" 2>/dev/null; then
    echo "[baseline] ERROR: ${BACKEND} exited prematurely. Tail of ${SRV_LOG}:" >&2
    tail -n 40 "${SRV_LOG}" >&2 || true
    exit 1
  fi
  if curl -fsS "${URL}/v1/models" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 1
done
if [[ "${READY}" != "1" ]]; then
  echo "[baseline] ERROR: Timed out waiting for ${BACKEND} server; see ${SRV_LOG}" >&2
  exit 1
fi

python3 "${SCRIPT_DIR}/opencode_stress.py" \
  --url "${URL}" \
  --tiers "${TIERS}" \
  --seed "${SEED}" \
  --max-batch "${MAX_BATCH}" \
  --evidence-dir "${EVIDENCE_DIR}" \
  --save-baseline "${SAVE_BASELINE}" \
  ${EXTRA_STRESS_ARGS[@]+"${EXTRA_STRESS_ARGS[@]}"}
