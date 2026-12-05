#!/usr/bin/env python3
"""
Lightweight supervisor helper invoked by launch.sh to spawn sparkles_server,
retain direct child ownership with kernel PR_SET_PDEATHSIG(SIGKILL) so the child
can NEVER be orphaned even if supervisor stalls or receives SIGKILL, record exact
PID + /proc/<pid>/stat start time, and capture the real exit code.
"""
import ctypes
import json
import os
import signal
import subprocess
import sys
import threading
import time

PR_SET_PDEATHSIG = 1


def _make_pdeathsig_preexec(parent_pid: int):
    libc = ctypes.CDLL("libc.so.6", use_errno=True)

    def _preexec():
        if libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0:
            os._exit(127)
        # Close the fork-to-prctl race: if parent already died, exit immediately.
        if os.getppid() != parent_pid:
            os._exit(127)

    return _preexec


def read_proc_starttime(pid: int) -> str:
    with open(f"/proc/{pid}/stat", "r", encoding="utf-8") as f:
        s = f.read()
    rest = s[s.rfind(")") + 2:].split()
    return rest[19]


def atomic_write(path: str, content: str) -> None:
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
        f.flush()
    os.replace(tmp, path)


def stop_and_reap(proc: subprocess.Popen, timeout_s: float = 3.0) -> int:
    if proc.poll() is None:
        try:
            proc.terminate()
        except OSError:
            pass
        try:
            return proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except OSError:
                pass
            return proc.wait()
    return proc.wait()


def main() -> int:
    if len(sys.argv) < 4:
        print("Usage: supervisor.py <state_dir> <log_file> <cmd...>", file=sys.stderr)
        return 2

    state_dir = sys.argv[1]
    log_file = sys.argv[2]
    cmd = sys.argv[3:]

    tee_stdout = os.environ.get("SPARKLES_SUPERVISOR_TEE", "") == "1"

    # Put supervisor itself in its own session when detached; keep Rex PTY session when teeing.
    if not tee_stdout:
        try:
            os.setsid()
        except OSError:
            pass

    my_pid = os.getpid()
    atomic_write(os.path.join(state_dir, "supervisor.starttime"), read_proc_starttime(my_pid) + "\n")
    atomic_write(os.path.join(state_dir, "supervisor.pid"), f"{my_pid}\n")

    proc: subprocess.Popen | None = None
    publishing = False
    stop_requested_at: float | None = None

    def _on_signal(_signum, _frame):
        nonlocal stop_requested_at
        if stop_requested_at is None:
            stop_requested_at = time.monotonic()
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
        # If interrupted while publishing startup identity (e.g. stalled I/O before server.pid),
        # unwind immediately into the BaseException cleanup handler so stop_and_reap runs SIGKILL escalation!
        if publishing:
            raise SystemExit(1)

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    if tee_stdout:
        signal.signal(signal.SIGHUP, _on_signal)

    def write_exit_record(child_pid: int, child_start: str, rc: int) -> None:
        payload = json.dumps({"pid": child_pid, "starttime": child_start, "exit_code": rc}) + "\n"
        atomic_write(os.path.join(state_dir, "server.exit"), payload)

    start_time = ""
    tee_thread: threading.Thread | None = None
    try:
        with open(log_file, "wb") as lf:
            publishing = True
            proc = subprocess.Popen(
                cmd,
                stdout=(subprocess.PIPE if tee_stdout else lf),
                stderr=subprocess.STDOUT,
                preexec_fn=_make_pdeathsig_preexec(my_pid),
            )
            if tee_stdout and proc.stdout is not None:
                def _tee_loop(src, dst_file):
                    out_buf = sys.stdout.buffer
                    try:
                        while True:
                            chunk = src.read1(4096) if hasattr(src, "read1") else src.read(4096)
                            if not chunk:
                                break
                            try:
                                dst_file.write(chunk)
                                dst_file.flush()
                            except OSError:
                                pass
                            try:
                                out_buf.write(chunk)
                                out_buf.flush()
                            except OSError:
                                pass
                    finally:
                        try:
                            src.close()
                        except OSError:
                            pass

                tee_thread = threading.Thread(target=_tee_loop, args=(proc.stdout, lf), daemon=True)
                tee_thread.start()
            try:
                if stop_requested_at is not None:
                    raise SystemExit(1)
                start_time = read_proc_starttime(proc.pid)
                atomic_write(os.path.join(state_dir, "server.starttime"), start_time + "\n")
                atomic_write(os.path.join(state_dir, "server.pid"), f"{proc.pid}\n")
                publishing = False
            except BaseException:
                publishing = False
                rc = stop_and_reap(proc, timeout_s=3.0)
                if tee_thread is not None:
                    tee_thread.join(timeout=1.5)
                try:
                    write_exit_record(proc.pid, start_time, rc)
                except OSError:
                    pass
                raise

            while True:
                try:
                    rc = proc.wait(timeout=0.2)
                    break
                except subprocess.TimeoutExpired:
                    if stop_requested_at is not None and (time.monotonic() - stop_requested_at) >= 3.0:
                        try:
                            proc.kill()
                        except OSError:
                            pass
                        rc = proc.wait()
                        break

            if tee_thread is not None:
                tee_thread.join(timeout=2.0)
            write_exit_record(proc.pid, start_time, rc)
            return 0
    except BaseException:
        if proc is not None:
            rc = stop_and_reap(proc, timeout_s=3.0)
            if tee_thread is not None:
                tee_thread.join(timeout=1.5)
            try:
                write_exit_record(proc.pid, start_time, rc)
            except OSError:
                pass
        return 1


if __name__ == "__main__":
    sys.exit(main())
