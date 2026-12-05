#!/usr/bin/env python3
"""
Lightweight supervisor helper invoked by launch.sh to spawn sparkles_server,
record exact PID + /proc/<pid>/stat start time, and capture the real exit code.
"""
import os
import subprocess
import sys


def read_proc_starttime(pid: int) -> str:
    s = open(f"/proc/{pid}/stat", "r", encoding="utf-8").read()
    rest = s[s.rfind(")") + 2:].split()
    return rest[19]


def main() -> int:
    state_dir = sys.argv[1]
    log_file = sys.argv[2]
    cmd = sys.argv[3:]
    with open(log_file, "wb") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        start_time = read_proc_starttime(proc.pid)
        tmp_st = os.path.join(state_dir, "server.starttime.tmp")
        with open(tmp_st, "w", encoding="utf-8") as f:
            f.write(start_time + "\n")
        os.replace(tmp_st, os.path.join(state_dir, "server.starttime"))
        tmp_pid = os.path.join(state_dir, "server.pid.tmp")
        with open(tmp_pid, "w", encoding="utf-8") as f:
            f.write(f"{proc.pid}\n")
        os.replace(tmp_pid, os.path.join(state_dir, "server.pid"))
        rc = proc.wait()
        tmp_ex = os.path.join(state_dir, "server.exit.tmp")
        with open(tmp_ex, "w", encoding="utf-8") as f:
            f.write(f"{rc}\n")
        os.replace(tmp_ex, os.path.join(state_dir, "server.exit"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
