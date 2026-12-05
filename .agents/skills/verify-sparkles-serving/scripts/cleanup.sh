#!/usr/bin/env bash
set -euo pipefail

# Verified PID-scoped teardown of a sparkles_server verification instance.
# Verifies /proc/<pid>/stat start time & cmdline before signaling (prevents PID-reuse mishaps),
# captures the real server exit code from supervisor's server.exit, and verifies evidence preservation.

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

if [[ -n "${EVIDENCE_DIR}" && -d "${STATE_DIR}" && -e "${EVIDENCE_DIR}" ]]; then
  STATE_REAL="$(realpath "${STATE_DIR}")"
  EVID_REAL="$(realpath "${EVIDENCE_DIR}")"
  if [[ "${EVID_REAL}" == "${STATE_REAL}" || "${EVID_REAL}" == "${STATE_REAL}/"* ]]; then
    echo "[cleanup] ERROR: refusal to delete STATE_DIR (${STATE_REAL}) containing EVIDENCE_DIR (${EVID_REAL})" >&2
    exit 1
  fi
fi

verify_pid_identity() {
  local pid="$1"
  local want_start="$2"
  local want_port="$3"
  [[ -n "${pid}" && -n "${want_start}" && -r "/proc/${pid}/stat" && -r "/proc/${pid}/cmdline" ]] || return 1
  local cur_start
  cur_start="$(python3 -c '
import sys
s = open(sys.argv[1]).read()
rest = s[s.rfind(")") + 2:].split()
print(rest[19])
' "/proc/${pid}/stat" 2>/dev/null || true)"
  [[ "${cur_start}" == "${want_start}" ]] || return 1
  local cmdline
  cmdline="$(tr '\0' ' ' < "/proc/${pid}/cmdline" 2>/dev/null || true)"
  [[ "${cmdline}" == *"sparkles_server"* ]] || return 1
  if [[ -n "${want_port}" ]]; then
    [[ "${cmdline}" == *"--port ${want_port}"* ]] || return 1
  fi
  return 0
}

PID_FILE="${STATE_DIR}/server.pid"
START_FILE="${STATE_DIR}/server.starttime"
PORT_FILE="${STATE_DIR}/server.port"
EXIT_FILE="${STATE_DIR}/server.exit"

PID=""
WANT_START=""
WANT_PORT=""
[[ -f "${PID_FILE}" ]]   && PID="$(cat "${PID_FILE}")"
[[ -f "${START_FILE}" ]] && WANT_START="$(cat "${START_FILE}")"
[[ -f "${PORT_FILE}" ]]  && WANT_PORT="$(cat "${PORT_FILE}")"

PID_VERIFIED="false"
WAS_ALIVE="false"
SENT_SIGKILL="false"
EXIT_CODE="null"
CLEAN_SIGTERM="false"

if [[ -n "${PID}" ]] && verify_pid_identity "${PID}" "${WANT_START}" "${WANT_PORT}"; then
  PID_VERIFIED="true"
  WAS_ALIVE="true"
  kill -TERM "${PID}" 2>/dev/null || true
  for _ in $(seq 1 40); do
    if [[ -f "${EXIT_FILE}" ]]; then
      break
    fi
    if ! verify_pid_identity "${PID}" "${WANT_START}" "${WANT_PORT}"; then
      break
    fi
    sleep 0.25
  done
  if verify_pid_identity "${PID}" "${WANT_START}" "${WANT_PORT}"; then
    echo "[cleanup] Verified PID ${PID} did not exit after SIGTERM; escalating to SIGKILL" >&2
    kill -KILL "${PID}" 2>/dev/null || true
    SENT_SIGKILL="true"
    for _ in $(seq 1 20); do
      [[ -f "${EXIT_FILE}" ]] && break
      sleep 0.1
    done
  fi
fi

# Wait briefly for supervisor to flush server.exit if server just exited
for _ in $(seq 1 10); do
  [[ -f "${EXIT_FILE}" ]] && break
  sleep 0.05
done

if [[ -f "${EXIT_FILE}" ]]; then
  RAW_RC="$(tr -dc '0-9-' < "${EXIT_FILE}")"
  if [[ -n "${RAW_RC}" ]]; then
    EXIT_CODE="${RAW_RC}"
  fi
fi

if [[ "${WAS_ALIVE}" == "true" && "${SENT_SIGKILL}" == "false" && "${EXIT_CODE}" == "0" ]]; then
  CLEAN_SIGTERM="true"
fi

EVIDENCE_PREEXISTING="false"
EVIDENCE_FILE_COUNT=0
if [[ -n "${EVIDENCE_DIR}" && -d "${EVIDENCE_DIR}" ]]; then
  EVIDENCE_PREEXISTING="true"
  EVIDENCE_FILE_COUNT="$(find "${EVIDENCE_DIR}" -maxdepth 1 -type f | wc -l | tr -d ' ')"
fi

rm -rf "${STATE_DIR}"

if [[ -n "${EVIDENCE_DIR}" ]]; then
  if [[ "${EVIDENCE_PREEXISTING}" != "true" ]]; then
    echo "[cleanup] ERROR: evidence directory ${EVIDENCE_DIR} did not exist prior to cleanup!" >&2
    exit 1
  fi
  AFTER_COUNT="$(find "${EVIDENCE_DIR}" -maxdepth 1 -type f | wc -l | tr -d ' ')"
  PRESERVED="false"
  if [[ -d "${EVIDENCE_DIR}" && "${AFTER_COUNT}" -ge "${EVIDENCE_FILE_COUNT}" && "${AFTER_COUNT}" -gt 0 ]]; then
    PRESERVED="true"
  fi
  cat > "${EVIDENCE_DIR}/shutdown.json" <<EOF
{
  "pid_verified": ${PID_VERIFIED},
  "was_alive_before_stop": ${WAS_ALIVE},
  "sent_sigkill": ${SENT_SIGKILL},
  "exit_code": ${EXIT_CODE},
  "clean_sigterm": ${CLEAN_SIGTERM},
  "state_dir_removed": true,
  "evidence_files_before_cleanup": ${EVIDENCE_FILE_COUNT},
  "evidence_dir_preserved": ${PRESERVED}
}
EOF
  if [[ "${PRESERVED}" != "true" ]]; then
    echo "[cleanup] ERROR: evidence files missing after cleanup at ${EVIDENCE_DIR}!" >&2
    exit 1
  fi
  echo "[cleanup] Stopped instance cleanly=${CLEAN_SIGTERM} (exit_code=${EXIT_CODE}, pid_verified=${PID_VERIFIED}); evidence preserved (${EVIDENCE_FILE_COUNT} files) at ${EVIDENCE_DIR}"
fi
