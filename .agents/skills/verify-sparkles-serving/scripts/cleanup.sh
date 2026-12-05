#!/usr/bin/env bash
set -euo pipefail

# Verified pidfd-scoped teardown of a sparkles_server verification instance.
# Opens a kernel pidfd first, then verifies /proc/<pid>/stat non-zombie state +
# exact starttime + exact executable + exact NUL-delimited argv (--port <port>)
# while holding the pidfd open, confirms pidfd still references the live process,
# signals exclusively via signal.pidfd_send_signal (immune to PID-reuse races),
# captures the real server exit code, verifies evidence preservation, and exits
# non-zero whenever shutdown is not clean (clean_sigterm != true) or evidence is lost.

STATE_DIR=""
EVIDENCE_DIR=""
CALLER_FAILED="0"
FORCE_CLOSE_REX="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --state-dir)       STATE_DIR="$2"; shift 2 ;;
    --evidence-dir)    EVIDENCE_DIR="$2"; shift 2 ;;
    --failed)          CALLER_FAILED="1"; shift 1 ;;
    --force-close-rex) FORCE_CLOSE_REX="1"; shift 1 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "${STATE_DIR}" ]]; then
  echo "Usage: $0 --state-dir <dir> [--evidence-dir <dir>] [--failed] [--force-close-rex]" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python3 - "${STATE_DIR}" "${EVIDENCE_DIR}" "${SCRIPT_DIR}" "${CALLER_FAILED}" "${FORCE_CLOSE_REX}" <<'PY'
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


def parse_proc_argv(raw: bytes) -> list[str]:
    if not raw:
        return []
    parts = raw.split(b"\x00")
    while parts and parts[-1] == b"":
        parts.pop()
    return [p.decode("utf-8", errors="surrogateescape") for p in parts]


def _clean_exe_basename(exe_path: str | None) -> str | None:
    if exe_path is None:
        return None
    if exe_path.endswith(" (deleted)"):
        exe_path = exe_path[:-10]
    return os.path.basename(exe_path)


def match_server_identity(argv: list[str], exe_path: str | None, want_port: str) -> bool:
    """Require exact executable name 'sparkles_server' (allowing Linux ' (deleted)' suffix
    if the binary was replaced/unlinked while running) and exact NUL-delimited
    ('--port', want_port) argument pair (refusing missing port or prefix matches)."""
    if not argv or not want_port or not want_port.isdigit():
        return False
    if os.path.basename(argv[0]) != "sparkles_server":
        return False
    exe_base = _clean_exe_basename(exe_path)
    if exe_base is not None and exe_base != "sparkles_server":
        return False
    for i in range(1, len(argv) - 1):
        if argv[i] == "--port" and argv[i + 1] == want_port:
            return True
    return False


def match_supervisor_identity(argv: list[str], exe_path: str | None, state_dir: str) -> bool:
    """Require Python executable running supervisor.py for this exact state_dir."""
    if len(argv) < 3:
        return False
    prog = os.path.basename(argv[0])
    if not prog.startswith("python"):
        return False
    exe_base = _clean_exe_basename(exe_path)
    if exe_base is not None and not exe_base.startswith("python"):
        return False
    if os.path.basename(argv[1]) != "supervisor.py":
        return False
    return os.path.realpath(argv[2]) == os.path.realpath(state_dir)


def open_verified_pidfd(pid: int, want_start: str, matcher) -> int | None:
    """Open pidfd first, then verify /proc/<pid>/stat non-zombie state + exact starttime,
    /proc/<pid>/exe, and exact NUL-delimited /proc/<pid>/cmdline while holding pidfd open,
    then confirm pidfd still references this live kernel struct pid."""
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
            argv = parse_proc_argv(f.read())
        try:
            exe_path = os.readlink(f"/proc/{pid}/exe")
        except OSError:
            exe_path = None
        if not matcher(argv, exe_path):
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


def read_validated_exit(exit_file: str, want_pid: int, want_start: str) -> int | None:
    """Validate structured server.exit JSON and tie it to this exact server launch (pid + starttime).
    Never trusts mere file existence, corrupt text, missing identity, or stale/mismatched PID records."""
    if want_pid <= 0 or not want_start:
        return None
    raw = read_text(exit_file)
    if not raw:
        return None
    try:
        obj = json.loads(raw)
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    rc = obj.get("exit_code")
    if not isinstance(rc, int) or isinstance(rc, bool):
        return None
    rec_pid = obj.get("pid")
    if not isinstance(rec_pid, int) or isinstance(rec_pid, bool) or rec_pid != want_pid:
        return None
    rec_start = obj.get("starttime")
    if not isinstance(rec_start, str) or rec_start != want_start:
        return None
    return rc


def signal_and_wait_pidfd(pfd: int, exit_check_fn=None, term_timeout_s: float = 10.0) -> tuple[bool, bool]:
    """Send SIGTERM via verified pidfd, wait for exit, escalate to SIGKILL via the SAME pidfd.
    Returns (sent_sigkill, exited_confirmed)."""
    sent_sigkill = False
    try:
        signal.pidfd_send_signal(pfd, signal.SIGTERM)
    except ProcessLookupError:
        return False, True

    deadline = time.monotonic() + term_timeout_s
    while time.monotonic() < deadline:
        if exit_check_fn is not None and exit_check_fn():
            return False, True
        r, _, _ = select.select([pfd], [], [], 0.2)
        if r:
            return False, True
        try:
            signal.pidfd_send_signal(pfd, 0)
        except ProcessLookupError:
            return False, True

    # Still alive after SIGTERM timeout -> escalate through the SAME verified pidfd
    try:
        signal.pidfd_send_signal(pfd, signal.SIGKILL)
        sent_sigkill = True
    except ProcessLookupError:
        return False, True

    kill_deadline = time.monotonic() + 5.0
    while time.monotonic() < kill_deadline:
        if exit_check_fn is not None and exit_check_fn():
            return sent_sigkill, True
        r, _, _ = select.select([pfd], [], [], 0.1)
        if r:
            return sent_sigkill, True
        try:
            signal.pidfd_send_signal(pfd, 0)
        except ProcessLookupError:
            return sent_sigkill, True
    return sent_sigkill, False


def main() -> int:
    state_dir = sys.argv[1]
    evidence_dir = sys.argv[2]
    script_dir = sys.argv[3] if len(sys.argv) > 3 else ""
    caller_failed = (sys.argv[4] == "1") if len(sys.argv) > 4 else False
    force_close_rex = (sys.argv[5] == "1") if len(sys.argv) > 5 else False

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
    server_exit_confirmed = False
    supervisor_exit_confirmed = False

    srv_pid = int(pid_str) if pid_str.isdigit() else 0
    exit_code: int | None = read_validated_exit(exit_file, srv_pid, want_start)
    if exit_code is not None:
        server_exit_confirmed = True

    pfd = open_verified_pidfd(
        srv_pid,
        want_start,
        lambda argv, exe: match_server_identity(argv, exe, want_port),
    )
    if pfd is not None:
        try:
            pid_verified = True
            was_alive = True
            sent_sigkill, server_exit_confirmed = signal_and_wait_pidfd(
                pfd,
                exit_check_fn=lambda: read_validated_exit(exit_file, srv_pid, want_start) is not None,
                term_timeout_s=10.0,
            )
            if sent_sigkill:
                print(
                    f"[cleanup] Verified PID {srv_pid} did not exit after SIGTERM; escalated via pidfd to SIGKILL (exited={server_exit_confirmed})",
                    file=sys.stderr,
                )
        finally:
            os.close(pfd)
    elif sup_pid_str.isdigit() and not server_exit_confirmed:
        # Stop verified supervisor via pidfd; track supervisor exit SEPARATELY from server exit!
        sup_pid = int(sup_pid_str)
        sup_pfd = open_verified_pidfd(
            sup_pid,
            sup_start,
            lambda argv, exe: match_supervisor_identity(argv, exe, state_dir),
        )
        if sup_pfd is not None:
            try:
                supervisor_stopped = True
                sent_sigkill, supervisor_exit_confirmed = signal_and_wait_pidfd(
                    sup_pfd,
                    exit_check_fn=None,
                    term_timeout_s=6.0,
                )
            finally:
                os.close(sup_pfd)

    # Re-read server.pid / server.starttime in case supervisor wrote them right before exiting,
    # and wait briefly for supervisor to flush a validated server.exit tied to this exact launch.
    if not pid_str:
        pid_str = read_text(os.path.join(state_dir, "server.pid"))
        want_start = read_text(os.path.join(state_dir, "server.starttime"))
        srv_pid = int(pid_str) if pid_str.isdigit() else 0

    for _ in range(25):
        exit_code = read_validated_exit(exit_file, srv_pid, want_start)
        if exit_code is not None:
            server_exit_confirmed = True
            break
        time.sleep(0.05)

    clean_sigterm = bool(was_alive and server_exit_confirmed and not sent_sigkill and exit_code == 0)

    # Tear down tracked Rex panes/window (if launched with --rex) before removing state_dir.
    rex_cleaned = False
    rex_state_path = os.path.join(state_dir, "rex.json")
    if os.path.isfile(rex_state_path) and script_dir:
        try:
            if script_dir not in sys.path:
                sys.path.insert(0, script_dir)
            import rex_orch

            rex_cleaned = rex_orch.cleanup_rex_state(
                state_dir,
                failed=(caller_failed or not clean_sigterm),
                keep_open_on_fail=(False if force_close_rex else None),
            )
        except Exception as exc:
            print(f"[cleanup] WARNING: failed to close Rex panes: {exc}", file=sys.stderr)

    evidence_preexisting = False
    evidence_files_before = 0
    if evidence_dir and os.path.isdir(evidence_dir):
        evidence_preexisting = True
        evidence_files_before = sum(
            1 for entry in os.scandir(evidence_dir) if entry.is_file()
        )

    # Require server-specific exit confirmation whenever server.pid exists on disk (even if empty,
    # whitespace-only, or unreadable); if server.pid does not exist, require supervisor exit confirmation
    # whenever supervisor.pid exists on disk.
    pid_file_path = os.path.join(state_dir, "server.pid")
    sup_pid_file_path = os.path.join(state_dir, "supervisor.pid")
    if os.path.lexists(pid_file_path):
        has_unconfirmed_live_state = not server_exit_confirmed
    elif os.path.lexists(sup_pid_file_path):
        has_unconfirmed_live_state = not supervisor_exit_confirmed
    else:
        has_unconfirmed_live_state = False

    if os.path.exists(state_dir) and not has_unconfirmed_live_state:
        shutil.rmtree(state_dir, ignore_errors=False)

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
            "rex_cleaned": rex_cleaned,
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
