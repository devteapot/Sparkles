#!/usr/bin/env bash
set -euo pipefail

# Launch an isolated build/sparkles_server instance for verification and wait until doctor.py passes.
# Automatically cleans up the launched process (preserving shutdown.json in --evidence-dir) on failure/timeout.

STATE_DIR=""
EVIDENCE_DIR=""
PORT="0"
MODEL=""
PLE_FP8=""
TOK_DIR="${QWEN4_TOKENIZER_DIR:-models/Qwen4-35B-A3B}"
MAX_BATCH="8"
MAX_CTX="8192"
KV_PAGES="2048"
PREFIX_CKPTS="16"
PREFILL_QUANTUM="256"
CHAT_TEMPLATE=""
KV_FP8="1"
KV_NVFP4="0"
INDEXER_FP8="1"
ZERO_FLAG="0"
USE_REX="0"
REX_SESSION="sparkles"
REX_WINDOW="server"
REX_HEALTH_PANE="1"
REX_WATCH_TUI="1"
REX_KEEP_OPEN_ON_FAIL="1"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --state-dir)       STATE_DIR="$2"; shift 2 ;;
    --evidence-dir)    EVIDENCE_DIR="$2"; shift 2 ;;
    --port)            PORT="$2"; shift 2 ;;
    --model)           MODEL="$2"; shift 2 ;;
    --ple-fp8-file)    PLE_FP8="$2"; shift 2 ;;
    --tokenizer-dir)   TOK_DIR="$2"; shift 2 ;;
    --max-batch)       MAX_BATCH="$2"; shift 2 ;;
    --max-ctx)         MAX_CTX="$2"; shift 2 ;;
    --kv-pages)        KV_PAGES="$2"; shift 2 ;;
    --prefix-ckpts)    PREFIX_CKPTS="$2"; shift 2 ;;
    --prefill-quantum) PREFILL_QUANTUM="$2"; shift 2 ;;
    --chat-template)   CHAT_TEMPLATE="$2"; shift 2 ;;
    --no-kv-fp8)       KV_FP8="0"; shift 1 ;;
    --kv-fp8)          KV_FP8="1"; KV_NVFP4="0"; shift 1 ;;
    --kv-nvfp4)        KV_NVFP4="1"; KV_FP8="0"; shift 1 ;;
    --no-kv-nvfp4)     KV_NVFP4="0"; shift 1 ;;
    --no-indexer-fp8)  INDEXER_FP8="0"; shift 1 ;;
    --gdn-state-bf16)  EXTRA_ARGS+=(--gdn-state-bf16); shift 1 ;;
    --gdn-state-fp32)  EXTRA_ARGS+=(--gdn-state-fp32); shift 1 ;;
    --dflash2)         EXTRA_ARGS+=(--dflash2 "$2"); shift 2 ;;
    --no-dflash2)      EXTRA_ARGS+=(--no-dflash2); shift 1 ;;
    --no-dflash2-tree) EXTRA_ARGS+=(--no-dflash2-tree); shift 1 ;;
    --dflash2-adaptive) EXTRA_ARGS+=(--dflash2-adaptive); shift 1 ;;
    --mtp)             EXTRA_ARGS+=(--mtp "$2"); shift 2 ;;
    --suffix-spec)     EXTRA_ARGS+=(--suffix-spec); shift 1 ;;
    --no-suffix-spec)  EXTRA_ARGS+=(--no-suffix-spec); shift 1 ;;
    --no-ple-fp8)      EXTRA_ARGS+=(--no-ple-fp8); shift 1 ;;
    --zero-flag)       ZERO_FLAG="1"; shift 1 ;;
    --rex)             USE_REX="1"; shift 1 ;;
    --rex-session)     REX_SESSION="$2"; USE_REX="1"; shift 2 ;;
    --rex-window)      REX_WINDOW="$2"; shift 2 ;;
    --health-pane)     REX_HEALTH_PANE="1"; shift 1 ;;
    --no-health-pane)  REX_HEALTH_PANE="0"; shift 1 ;;
    --watch-tui)       REX_WATCH_TUI="1"; shift 1 ;;
    --no-watch-tui)    REX_WATCH_TUI="0"; shift 1 ;;
    --keep-open-on-fail) REX_KEEP_OPEN_ON_FAIL="1"; shift 1 ;;
    --no-keep-open-on-fail) REX_KEEP_OPEN_ON_FAIL="0"; shift 1 ;;
    --extra-arg)       EXTRA_ARGS+=("$2"); shift 2 ;;
    --)                shift; EXTRA_ARGS+=("$@"); break ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "${STATE_DIR}" || -z "${EVIDENCE_DIR}" ]]; then
  echo "Usage: $0 --state-dir <dir> --evidence-dir <dir> [options]" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(git -C "${SCRIPT_DIR}" rev-parse --show-toplevel)"
MAIN_REPO="${SPARKLES_MAIN_REPO:-$(cd "$(git -C "${SCRIPT_DIR}" rev-parse --git-common-dir)/.." 2>/dev/null && pwd || echo "${REPO_ROOT}")}"

mkdir -p "${STATE_DIR}" "${EVIDENCE_DIR}"
STATE_REAL="$(realpath "${STATE_DIR}")"
EVID_REAL="$(realpath "${EVIDENCE_DIR}")"
if [[ "${EVID_REAL}" == "${STATE_REAL}" || "${EVID_REAL}" == "${STATE_REAL}/"* ]]; then
  echo "[launch] ERROR: --evidence-dir (${EVID_REAL}) must not be inside --state-dir (${STATE_REAL})" >&2
  exit 2
fi

if [[ -z "${MODEL}" ]]; then
  for cand in \
    "${REPO_ROOT}/models/qwen4_recipe_b_plus_h2.q4gb10" \
    "${REPO_ROOT}/models/qwen4_recipe_b_plus_h3.q4gb10" \
    "${REPO_ROOT}/models/qwen4_recipe_b_plus.q4gb10" \
    "${MAIN_REPO}/models/qwen4_recipe_b_plus_h2.q4gb10" \
    "${MAIN_REPO}/models/qwen4_recipe_b_plus_h3.q4gb10" \
    "${MAIN_REPO}/models/qwen4_recipe_b_plus.q4gb10"; do
    if [[ -f "${cand}" ]]; then
      MODEL="${cand}"
      break
    fi
  done
  if [[ -z "${MODEL}" ]]; then
    echo "Could not locate Recipe B+ checkpoint; pass --model" >&2
    exit 1
  fi
fi

if [[ -z "${PLE_FP8}" ]]; then
  if [[ -f "${REPO_ROOT}/models/qwen4_ple_fp8.bin" ]]; then
    PLE_FP8="${REPO_ROOT}/models/qwen4_ple_fp8.bin"
  elif [[ -f "${MAIN_REPO}/models/qwen4_ple_fp8.bin" ]]; then
    PLE_FP8="${MAIN_REPO}/models/qwen4_ple_fp8.bin"
  fi
fi

BIN="${REPO_ROOT}/build/sparkles_server"
if [[ ! -x "${BIN}" ]]; then
  echo "[launch] Building ${BIN}..." >&2
  make -C "${REPO_ROOT}" -j4 server
fi

if [[ "${PORT}" == "0" ]]; then
  PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
fi

URL="http://127.0.0.1:${PORT}"
LOG_FILE="${EVIDENCE_DIR}/server.log"
: > "${LOG_FILE}"

if [[ "${ZERO_FLAG}" == "1" ]]; then
  CMD=(
    "${BIN}"
    --model "${MODEL}"
    --host 127.0.0.1
    --port "${PORT}"
  )
  if [[ -n "${CHAT_TEMPLATE}" ]]; then
    CMD+=(--chat-template "${CHAT_TEMPLATE}")
  fi
else
  CMD=(
    "${BIN}"
    --model "${MODEL}"
    --tokenizer-dir "${TOK_DIR}"
    --host 127.0.0.1
    --port "${PORT}"
    --max-batch "${MAX_BATCH}"
    --max-ctx "${MAX_CTX}"
    --kv-pages "${KV_PAGES}"
    --prefix-cache-slots "${PREFIX_CKPTS}"
    --prefill-quantum "${PREFILL_QUANTUM}"
  )
  if [[ "${KV_NVFP4}" == "1" ]]; then
    CMD+=(--kv-nvfp4)
  elif [[ "${KV_FP8}" == "1" ]]; then
    CMD+=(--kv-fp8)
  else
    CMD+=(--no-kv-fp8)
  fi
  if [[ "${INDEXER_FP8}" == "1" ]]; then
    CMD+=(--indexer-fp8)
  else
    CMD+=(--no-indexer-fp8)
  fi
  if [[ -n "${PLE_FP8}" ]]; then
    CMD+=(--ple-fp8-file "${PLE_FP8}")
  fi
  if [[ -n "${CHAT_TEMPLATE}" ]]; then
    CMD+=(--chat-template "${CHAT_TEMPLATE}")
  fi
fi
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

echo "${URL}" > "${STATE_DIR}/server.url"
echo "${PORT}" > "${STATE_DIR}/server.port"

# Lightweight supervisor owns sparkles_server as a direct child, records exact PID +
# /proc/<pid>/stat starttime, reaps on startup failure, and captures the real exit code.
SUP_PID=""
REX_WIN_ID=""
REX_SRV_BID=""
REX_CREATED_WIN="0"

if [[ "${USE_REX}" == "1" ]]; then
  REX_OPEN_ARGS=(
    python3 "${SCRIPT_DIR}/rex_orch.py" open
    --session "${REX_SESSION}"
    --window "${REX_WINDOW}"
    --label "sparkles-server"
    --split below
    --ratio 50
    --cwd "${REPO_ROOT}"
  )
  if [[ "${REX_KEEP_OPEN_ON_FAIL}" == "1" ]]; then
    REX_OPEN_ARGS+=(--keep-open)
  fi
  REX_OPEN_ARGS+=(-- env SPARKLES_SUPERVISOR_TEE=1 python3 "${SCRIPT_DIR}/supervisor.py" "${STATE_DIR}" "${LOG_FILE}" "${CMD[@]}")
  REX_RES="$("${REX_OPEN_ARGS[@]}")"
  read -r REX_WIN_ID REX_SRV_BID REX_CREATED_WIN < <(python3 -c '
import json, sys
d = json.loads(sys.argv[1])
print(d.get("window_id",""), d.get("block_id",""), "1" if d.get("created_window") else "0")
' "${REX_RES}")
  python3 -c '
import sys, os
sys.path.insert(0, sys.argv[1])
import rex_orch
rex_orch.save_rex_state(sys.argv[2], {
    "session": sys.argv[3],
    "window_label": sys.argv[4],
    "window_id": sys.argv[5],
    "created_window": sys.argv[6] == "1",
    "server_block_id": sys.argv[7],
    "health_block_id": "",
    "watch_tui": sys.argv[8] == "1",
    "keep_open_on_fail": sys.argv[9] == "1",
})
' "${SCRIPT_DIR}" "${STATE_DIR}" "${REX_SESSION}" "${REX_WINDOW}" "${REX_WIN_ID}" "${REX_CREATED_WIN}" "${REX_SRV_BID}" "${REX_WATCH_TUI}" "${REX_KEEP_OPEN_ON_FAIL}"
else
  python3 "${SCRIPT_DIR}/supervisor.py" "${STATE_DIR}" "${LOG_FILE}" "${CMD[@]}" </dev/null >/dev/null 2>&1 &
  SUP_PID=$!

  # Record initial supervisor identity atomically (O_EXCL) as fallback if supervisor stalls before writing its own files
  if [[ ! -f "${STATE_DIR}/supervisor.pid" ]]; then
    python3 -c '
import os, sys
pid, state_dir = int(sys.argv[1]), sys.argv[2]
def write_if_missing(path, text):
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
    except FileExistsError:
        pass
try:
    s = open(f"/proc/{pid}/stat", "r", encoding="utf-8").read()
    st = s[s.rfind(")") + 2:].split()[19]
    write_if_missing(os.path.join(state_dir, "supervisor.starttime"), st + "\n")
    write_if_missing(os.path.join(state_dir, "supervisor.pid"), f"{pid}\n")
except OSError:
    pass
' "${SUP_PID}" "${STATE_DIR}"
  fi
fi

# Wait up to 10s for supervisor to spawn server and write server.pid + server.starttime
READY_SPAWN=0
for _ in $(seq 1 100); do
  if [[ -f "${STATE_DIR}/server.pid" && -f "${STATE_DIR}/server.starttime" ]]; then
    READY_SPAWN=1
    break
  fi
  if [[ -n "${SUP_PID}" ]] && ! kill -0 "${SUP_PID}" 2>/dev/null; then
    break
  fi
  sleep 0.1
done

if [[ "${READY_SPAWN}" != "1" ]]; then
  echo "[launch] Supervisor failed to start sparkles_server; see ${LOG_FILE}" >&2
  "${SCRIPT_DIR}/cleanup.sh" --state-dir "${STATE_DIR}" --evidence-dir "${EVIDENCE_DIR}" --failed || true
  exit 1
fi

PID="$(cat "${STATE_DIR}/server.pid")"

# Wait up to 90s for doctor.py to report ready; clean up server & preserve shutdown.json on failure/timeout!
for _ in $(seq 1 360); do
  if [[ -f "${STATE_DIR}/server.exit" ]] || ! kill -0 "${PID}" 2>/dev/null; then
    echo "[launch] sparkles_server (pid=${PID}) exited prematurely; see ${LOG_FILE}" >&2
    tail -n 30 "${LOG_FILE}" >&2 || true
    "${SCRIPT_DIR}/cleanup.sh" --state-dir "${STATE_DIR}" --evidence-dir "${EVIDENCE_DIR}" --failed || true
    exit 1
  fi
  if python3 "${SCRIPT_DIR}/doctor.py" --state-dir "${STATE_DIR}" --out "${EVIDENCE_DIR}/doctor.json" >/dev/null 2>&1; then
    if [[ "${USE_REX}" == "1" && "${REX_HEALTH_PANE}" == "1" && -n "${REX_WIN_ID}" ]]; then
      HEALTH_RES="$(python3 "${SCRIPT_DIR}/rex_orch.py" open \
        --session "${REX_SESSION}" \
        --window "${REX_WIN_ID}" \
        --anchor "${REX_SRV_BID}" \
        --split right \
        --ratio 42 \
        --label "sparkles-health" \
        --cwd "${REPO_ROOT}" \
        -- python3 "${SCRIPT_DIR}/rex_orch.py" watch-health \
           --url "${URL}" --state-dir "${STATE_DIR}" --interval 1.5 --exit-on-down || true)"
      if [[ -n "${HEALTH_RES}" ]]; then
        python3 -c '
import json, sys
sys.path.insert(0, sys.argv[1])
import rex_orch
st = rex_orch.load_rex_state(sys.argv[2]) or {}
d = json.loads(sys.argv[3])
st["health_block_id"] = d.get("block_id", "")
rex_orch.save_rex_state(sys.argv[2], st)
' "${SCRIPT_DIR}" "${STATE_DIR}" "${HEALTH_RES}" || true
      fi
    fi
    if [[ "${USE_REX}" == "1" ]]; then
      echo "[launch] Ready (Rex '${REX_SESSION}' window '${REX_WINDOW}'): pid=${PID} url=${URL} log=${LOG_FILE}"
    else
      echo "[launch] Ready: pid=${PID} url=${URL} log=${LOG_FILE}"
    fi
    exit 0
  fi
  sleep 0.25
done

echo "[launch] Timed out waiting for sparkles_server readiness; stopping pid=${PID} (see ${LOG_FILE})" >&2
"${SCRIPT_DIR}/cleanup.sh" --state-dir "${STATE_DIR}" --evidence-dir "${EVIDENCE_DIR}" --failed || true
exit 1
