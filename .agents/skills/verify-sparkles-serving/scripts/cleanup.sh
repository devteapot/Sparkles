#!/usr/bin/env bash
set -euo pipefail

# PID-scoped teardown of a sparkles_server verification instance.
# Removes STATE_DIR scratch files while preserving EVIDENCE_DIR proof artifacts.

STATE_DIR=""
EVIDENCE_DIR=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --state-dir)    STATE_DIR="$2"; shift 2 ;;
    --evidence-dir) EVIDENCE_DIR="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "${STATE_DIR}" ]]; then
  echo "Usage: $0 --state-dir <dir> [--evidence-dir <dir>]" >&2
  exit 2
fi

PID_FILE="${STATE_DIR}/server.pid"
EXIT_CODE="null"
CLEAN="false"

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if kill -0 "${PID}" 2>/dev/null; then
    kill -TERM "${PID}" 2>/dev/null || true
    for _ in $(seq 1 40); do
      if ! kill -0 "${PID}" 2>/dev/null; then
        CLEAN="true"
        break
      fi
      sleep 0.25
    done
    if [[ "${CLEAN}" != "true" ]]; then
      echo "[cleanup] PID ${PID} did not exit after SIGTERM; escalating to SIGKILL" >&2
      kill -KILL "${PID}" 2>/dev/null || true
    fi
  else
    CLEAN="true"
  fi
fi

rm -rf "${STATE_DIR}"

if [[ -n "${EVIDENCE_DIR}" ]]; then
  mkdir -p "${EVIDENCE_DIR}"
  cat > "${EVIDENCE_DIR}/shutdown.json" <<EOF
{
  "clean_sigterm": ${CLEAN},
  "state_dir_removed": true,
  "evidence_dir_preserved": true
}
EOF
  if [[ ! -d "${EVIDENCE_DIR}" ]]; then
    echo "[cleanup] ERROR: evidence directory missing after cleanup!" >&2
    exit 1
  fi
  echo "[cleanup] Stopped instance cleanly=${CLEAN}; evidence preserved at ${EVIDENCE_DIR}"
fi
