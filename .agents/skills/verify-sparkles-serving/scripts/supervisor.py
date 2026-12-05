#!/usr/bin/env python3
"""
Lightweight supervisor helper invoked by launch.sh to spawn sparkles_server,
retain direct child ownership (reaping/stopping on any startup failure or signal),
record exact PID + /proc/<pid>/stat start time, and capture the real exit code.
"""
import os
import signal
import subprocess
import sys
import time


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


def stop_and_reap(proc: subprocess.Popen, timeout_s: float = 5.0) -> int:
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

    # Put supervisor itself in its own session so launch.sh's terminal signals don't interfere,
    # while keeping sparkles_server as a direct, non-detached child of supervisor.
    try:
        os.setsid()
    except OSError:
        pass

    my_pid = os.getpid()
    atomic_write(os.path.join(state_dir, "supervisor.starttime"), read_proc_starttime(my_pid) + "\n")
    atomic_write(os.path.join(state_dir, "supervisor.pid"), f"{my_pid}\n")

    proc: subprocess.Popen | None = None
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

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    try:
        with open(log_file, "wb") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
            try:
                if stop_requested_at is not None:
                    raise SystemExit(1)
                start_time = read_proc_starttime(proc.pid)
                atomic_write(os.path.join(state_dir, "server.starttime"), start_time + "\n")
                atomic_write(os.path.join(state_dir, "server.pid"), f"{proc.pid}\n")
            except BaseException:
                rc = stop_and_reap(proc)
                try:
                    atomic_write(os.path.join(state_dir, "server.exit"), f"{rc}\n")
                except OSError:
                    pass
                raise

            while True:
                try:
                    rc = proc.wait(timeout=0.2)
                    break
                except subprocess.TimeoutExpired:
                    if stop_requested_at is not None and (time.monotonic() - stop_requested_at) >= 5.0:
                        try:
                            proc.kill()
                        except OSError:
                            pass
                        rc = proc.wait()
                        break

            atomic_write(os.path.join(state_dir, "server.exit"), f"{rc}\n")
            return 0
    except BaseException:
        if proc is not None:
            rc = stop_and_reap(proc)
            try:
                atomic_write(os.path.join(state_dir, "server.exit"), f"{rc}\n")
            except OSError:
                pass
        return 1


if __name__ == "__main__":
    sys.exit(main())
