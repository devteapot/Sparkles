#!/usr/bin/env bash
set -euo pipefail

# Verified pidfd-scoped teardown of a sparkles_server verification instance.
# Opens a kernel pidfd before verifying /proc/<pid>/stat starttime + cmdline + port,
# signals exclusively via signal.pidfd_send_signal (immune to PID-reuse races),
# captures the real server exit code, verifies evidence preservation, and exits
# non-zero whenever shutdown is not clean (clean_sigterm != true) or evidence is lost.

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

python3 - "${STATE_DIR}" "${EVIDENCE_DIR}" <<'PY'
import json
import os
import select
import shutil
import signal
import sys
import time


def read_text(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


def open_verified_pidfd(pid: int, want_start: str, must_contain: list[str]) -> int | None:
    """Open pidfd first, then verify /proc/<pid>/stat starttime, non-zombie state,
    and cmdline while holding pidfd open, then confirm pidfd still references this
    live kernel struct pid (zero PID-reuse TOCTOU window)."""
    if pid <= 0 or not want_start:
        return None
    try:
        pfd = os.pidfd_open(pid, 0)
    except OSError:
        return None
    try:
        with open(f"/proc/{pid}/stat", "r", encoding="utf-8") as f:
            s = f.read()
        rest = s[s.rfind(")") + 2:].split()
        state_char = rest[0]
        cur_start = rest[19]
        if state_char == "Z" or cur_start != want_start:
            os.close(pfd)
            return None
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            cmdline = f.read().replace(b"\x00", b" ").decode("utf-8", errors="replace")
        for needle in must_contain:
            if needle and needle not in cmdline:
                os.close(pfd)
                return None
        # Confirm pfd still points to a live process (not reaped/reused during /proc read)
        signal.pidfd_send_signal(pfd, 0)
        return pfd
    except OSError:
        try:
            os.close(pfd)
        except OSError:
            pass
        return None


def signal_and_wait_pidfd(pfd: int, exit_file: str | None, term_timeout_s: float = 10.0) -> bool:
    """Send SIGTERM via verified pidfd, wait for exit, escalate to SIGKILL via the SAME pidfd.
    Returns True if SIGKILL was required."""
    sent_sigkill = False
    try:
        signal.pidfd_send_signal(pfd, signal.SIGTERM)
    except ProcessLookupError:
        return False

    deadline = time.monotonic() + term_timeout_s
    while time.monotonic() < deadline:
        if exit_file and os.path.exists(exit_file):
            return False
        r, _, _ = select.select([pfd], [], [], 0.2)
        if r:
            return False
        try:
            signal.pidfd_send_signal(pfd, 0)
        except ProcessLookupError:
            return False

    # Still alive after SIGTERM timeout -> escalate through the SAME verified pidfd
    try:
        signal.pidfd_send_signal(pfd, signal.SIGKILL)
        sent_sigkill = True
    except ProcessLookupError:
        return False

    kill_deadline = time.monotonic() + 5.0
    while time.monotonic() < kill_deadline:
        if exit_file and os.path.exists(exit_file):
            break
        r, _, _ = select.select([pfd], [], [], 0.1)
        if r:
            break
        try:
            signal.pidfd_send_signal(pfd, 0)
        except ProcessLookupError:
            break
    return sent_sigkill


def main() -> int:
    state_dir = sys.argv[1]
    evidence_dir = sys.argv[2]

    if evidence_dir and os.path.isdir(state_dir) and os.path.exists(evidence_dir):
        st_real = os.path.realpath(state_dir)
        ev_real = os.path.realpath(evidence_dir)
        if ev_real == st_real or ev_real.startswith(st_real + os.sep):
            print(
                f"[cleanup] ERROR: refusal to delete STATE_DIR ({st_real}) containing EVIDENCE_DIR ({ev_real})",
                file=sys.stderr,
            )
            return 1

    pid_str = read_text(os.path.join(state_dir, "server.pid"))
    want_start = read_text(os.path.join(state_dir, "server.starttime"))
    want_port = read_text(os.path.join(state_dir, "server.port"))
    exit_file = os.path.join(state_dir, "server.exit")

    sup_pid_str = read_text(os.path.join(state_dir, "supervisor.pid"))
    sup_start = read_text(os.path.join(state_dir, "supervisor.starttime"))

    pid_verified = False
    was_alive = False
    sent_sigkill = False
    supervisor_stopped = False

    srv_pid = int(pid_str) if pid_str.isdigit() else 0
    must_contain = ["sparkles_server"]
    if want_port:
        must_contain.append(f"--port {want_port}")

    pfd = open_verified_pidfd(srv_pid, want_start, must_contain)
    if pfd is not None:
        try:
            pid_verified = True
            was_alive = True
            sent_sigkill = signal_and_wait_pidfd(pfd, exit_file, term_timeout_s=10.0)
            if sent_sigkill:
                print(
                    f"[cleanup] Verified PID {srv_pid} did not exit after SIGTERM; escalated via pidfd to SIGKILL",
                    file=sys.stderr,
                )
        finally:
            os.close(pfd)
    elif sup_pid_str.isdigit():
        # Server identity was never published (or already exited): if supervisor is still running
        # without having published server.pid, stop supervisor via verified pidfd so it reaps any child.
        sup_pid = int(sup_pid_str)
        if not pid_str:
            sup_pfd = open_verified_pidfd(sup_pid, sup_start, ["supervisor.py"])
            if sup_pfd is not None:
                try:
                    supervisor_stopped = True
                    sent_sigkill = signal_and_wait_pidfd(sup_pfd, exit_file, term_timeout_s=5.0)
                finally:
                    os.close(sup_pfd)

    # Wait briefly for supervisor to flush server.exit after reaping child
    for _ in range(25):
        if os.path.exists(exit_file):
            break
        time.sleep(0.05)

    exit_code: int | None = None
    raw_rc = read_text(exit_file)
    if raw_rc:
        try:
            exit_code = int(raw_rc)
        except ValueError:
            exit_code = None

    clean_sigterm = bool(was_alive and not sent_sigkill and exit_code == 0)

    evidence_preexisting = False
    evidence_files_before = 0
    if evidence_dir and os.path.isdir(evidence_dir):
        evidence_preexisting = True
        evidence_files_before = sum(
            1 for entry in os.scandir(evidence_dir) if entry.is_file()
        )

    shutil.rmtree(state_dir, ignore_errors=False) if os.path.exists(state_dir) else None

    preserved = True
    if evidence_dir:
        if not evidence_preexisting:
            print(f"[cleanup] ERROR: evidence directory {evidence_dir} did not exist prior to cleanup!", file=sys.stderr)
            return 1
        after_count = sum(1 for entry in os.scandir(evidence_dir) if entry.is_file()) if os.path.isdir(evidence_dir) else 0
        preserved = bool(os.path.isdir(evidence_dir) and after_count >= evidence_files_before and after_count > 0)
        shutdown_payload = {
            "pid_verified": pid_verified,
            "pidfd_signaling": True,
            "was_alive_before_stop": was_alive,
            "sent_sigkill": sent_sigkill,
            "supervisor_fallback_stopped": supervisor_stopped,
            "exit_code": exit_code,
            "clean_sigterm": clean_sigterm,
            "state_dir_removed": not os.path.exists(state_dir),
            "evidence_files_before_cleanup": evidence_files_before,
            "evidence_dir_preserved": preserved,
        }
        with open(os.path.join(evidence_dir, "shutdown.json"), "w", encoding="utf-8") as f:
            json.dump(shutdown_payload, f, indent=2)
            f.write("\n")

        if not preserved:
            print(f"[cleanup] ERROR: evidence files missing after cleanup at {evidence_dir}!", file=sys.stderr)
            return 1

    if not clean_sigterm:
        print(
            f"[cleanup] ERROR: unclean shutdown (clean_sigterm={clean_sigterm}, "
            f"was_alive={was_alive}, sent_sigkill={sent_sigkill}, exit_code={exit_code}, pid_verified={pid_verified})",
            file=sys.stderr,
        )
        return 1

    print(
        f"[cleanup] Stopped instance cleanly=true (exit_code={exit_code}, pid_verified={pid_verified}, pidfd=true); "
        f"evidence preserved ({evidence_files_before} files) at {evidence_dir or '(none)'}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
PY
