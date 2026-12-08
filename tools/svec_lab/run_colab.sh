#!/usr/bin/env bash
# Optional Colab G4 (96 GB) remote BF16 activation extraction wrapper for tools/svec_lab.
#
# - Uses colab CLI (via $COLAB_BIN, PATH, or ~/.local/bin/colab) with the default tunnel API (never --public-api).
# - Acquires zero local GB10 GPU locks.
# - Always stops the Colab session on EXIT / INT / TERM so compute units never leak.
set -euo pipefail

# Enforce default tunnel API; never allow COLAB_CLI_PUBLIC_API to switch to --public-api.
unset COLAB_CLI_PUBLIC_API || true

COLAB_BIN="${COLAB_BIN:-$(command -v colab 2>/dev/null || printf '%s/.local/bin/colab' "${HOME}")}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SPEC_PATH=""
OUT_PATH=""
MODEL_ID="Qwen/Qwen4-35B-A3B"
GPU_TYPE="G4"
POSITION=""
MAX_SEQ_LEN=""
SESSION_NAME="svec-lab-$(date +%Y%m%d-%H%M%S)-$$"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: tools/svec_lab/run_colab.sh --spec <spec.json> --out <local_cache.npz> [options]

Options:
  --spec <path>         Local behavior spec JSON (required)
  --out <path>          Local destination path for extracted .npz activation cache (required)
  --model <id_or_dir>   HuggingFace model ID or remote path (default: Qwen/Qwen4-35B-A3B)
  --gpu <type>          Colab GPU variant (default: G4)
  --position <mode>     Override pooling position (last_prompt|mean_prompt|assistant_prefix|all_non_pad)
  --max-seq-len <int>   Override max sequence length
  --session <name>      Custom Colab session name
  --dry-run             Print planned Colab commands without allocating a VM
  -h, --help            Show this message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --spec) SPEC_PATH="$2"; shift 2 ;;
    --out) OUT_PATH="$2"; shift 2 ;;
    --model) MODEL_ID="$2"; shift 2 ;;
    --gpu) GPU_TYPE="$2"; shift 2 ;;
    --position) POSITION="$2"; shift 2 ;;
    --max-seq-len) MAX_SEQ_LEN="$2"; shift 2 ;;
    --session) SESSION_NAME="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "${SPEC_PATH}" || -z "${OUT_PATH}" ]]; then
  echo "Error: both --spec and --out are required." >&2
  usage >&2
  exit 2
fi

if [[ ! -f "${SPEC_PATH}" ]]; then
  echo "Error: spec file not found: ${SPEC_PATH}" >&2
  exit 2
fi

if [[ "${DRY_RUN}" -eq 0 && ! -x "${COLAB_BIN}" ]]; then
  echo "Error: colab CLI not found or not executable at ${COLAB_BIN}" >&2
  exit 2
fi

mkdir -p "$(dirname "${OUT_PATH}")"

REMOTE_ROOT="/content/svec_lab_work"
REMOTE_SPEC="${REMOTE_ROOT}/spec.json"
REMOTE_CACHE="${REMOTE_ROOT}/activations.npz"

EXTRA_EXTRACT_ARGS=()
if [[ -n "${POSITION}" ]]; then
  EXTRA_EXTRACT_ARGS+=(--position "${POSITION}")
fi
if [[ -n "${MAX_SEQ_LEN}" ]]; then
  EXTRA_EXTRACT_ARGS+=(--max-seq-len "${MAX_SEQ_LEN}")
fi

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[dry-run] Would create Colab ${GPU_TYPE} session '${SESSION_NAME}' via ${COLAB_BIN} (tunnel API)"
  echo "[dry-run] Would upload tools/svec_lab/{__init__.py,spec.py,extract.py} and ${SPEC_PATH}"
  echo "[dry-run] Would run remote extraction for model='${MODEL_ID}' -> ${REMOTE_CACHE} (--no-gpu-lock)"
  echo "[dry-run] Would download ${REMOTE_CACHE} -> ${OUT_PATH}"
  echo "[dry-run] Would stop session '${SESSION_NAME}' on exit trap"
  exit 0
fi

SESSION_CREATED=0
cleanup() {
  local rc=$?
  if [[ "${SESSION_CREATED}" -eq 1 && -n "${SESSION_NAME}" ]]; then
    echo "[run_colab] Stopping Colab session '${SESSION_NAME}'..." >&2
    "${COLAB_BIN}" stop -s "${SESSION_NAME}" >/dev/null 2>&1 || true
    SESSION_CREATED=0
  fi
  exit "${rc}"
}
trap cleanup EXIT INT TERM

echo "[run_colab] Allocating Colab ${GPU_TYPE} session '${SESSION_NAME}' (tunnel API, zero local GB10 lock)..."
"${COLAB_BIN}" new --gpu "${GPU_TYPE}" -s "${SESSION_NAME}"
SESSION_CREATED=1

echo "[run_colab] Preparing remote workspace ${REMOTE_ROOT}..."
"${COLAB_BIN}" exec -s "${SESSION_NAME}" --timeout 120 "import os; os.makedirs('${REMOTE_ROOT}/tools/svec_lab', exist_ok=True)"

for mod_file in "__init__.py" "spec.py" "extract.py"; do
  "${COLAB_BIN}" upload -s "${SESSION_NAME}" "${SCRIPT_DIR}/${mod_file}" "${REMOTE_ROOT}/tools/svec_lab/${mod_file}"
done
"${COLAB_BIN}" upload -s "${SESSION_NAME}" "${SPEC_PATH}" "${REMOTE_SPEC}"

REMOTE_RUNNER="$(mktemp /tmp/svec_colab_run_XXXXXX.py)"
cat > "${REMOTE_RUNNER}" <<EOF
import os
import subprocess
import sys

os.chdir(${REMOTE_ROOT@Q})
cmd = [
    sys.executable, "-m", "tools.svec_lab.extract",
    "--spec", ${REMOTE_SPEC@Q},
    "--model", ${MODEL_ID@Q},
    "--out", ${REMOTE_CACHE@Q},
    "--no-gpu-lock",
]
EOF

for arg in "${EXTRA_EXTRACT_ARGS[@]}"; do
  printf 'cmd.append(%q)\n' "${arg}" >> "${REMOTE_RUNNER}"
done

cat >> "${REMOTE_RUNNER}" <<'EOF'
print("Running:", " ".join(cmd), flush=True)
subprocess.run(cmd, check=True)
EOF

ENV_FLAGS=()
if [[ -n "${HF_TOKEN:-}" ]]; then
  ENV_FLAGS+=(--env "HF_TOKEN=${HF_TOKEN}")
fi

echo "[run_colab] Running remote BF16 activation extraction on ${GPU_TYPE}..."
"${COLAB_BIN}" exec -s "${SESSION_NAME}" --timeout 0 "${ENV_FLAGS[@]}" -f "${REMOTE_RUNNER}"
rm -f "${REMOTE_RUNNER}"

echo "[run_colab] Downloading ${REMOTE_CACHE} -> ${OUT_PATH}..."
"${COLAB_BIN}" download -s "${SESSION_NAME}" "${REMOTE_CACHE}" "${OUT_PATH}"

echo "[run_colab] Extraction complete: ${OUT_PATH}"
