#!/usr/bin/env python3
"""Read-only doctor check for an active sparkles_server verification instance."""
import argparse
import json
import os
import sys
import urllib.request


def http_get_json(url: str, timeout: float = 5.0):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-dir", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    pid_path = os.path.join(args.state_dir, "server.pid")
    url_path = os.path.join(args.state_dir, "server.url")
    if not os.path.exists(pid_path) or not os.path.exists(url_path):
        print("doctor FAIL: missing server.pid or server.url", file=sys.stderr)
        return 1

    pid = int(open(pid_path).read().strip())
    url = open(url_path).read().strip().rstrip("/")

    # 1. Verify PID alive and owned binary is sparkles_server
    try:
        os.kill(pid, 0)
        cmdline = open(f"/proc/{pid}/cmdline", "rb").read().decode("utf-8", errors="replace")
    except Exception as e:
        print(f"doctor FAIL: pid {pid} not alive ({e})", file=sys.stderr)
        return 1
    if "sparkles_server" not in cmdline:
        print(f"doctor FAIL: pid {pid} is not sparkles_server ({cmdline!r})", file=sys.stderr)
        return 1

    # 2. Check /health
    try:
        h_code, health = http_get_json(f"{url}/health")
        m_code, models = http_get_json(f"{url}/v1/models")
    except Exception as e:
        print(f"doctor FAIL: HTTP probe error ({e})", file=sys.stderr)
        return 1

    ok = (
        h_code == 200
        and health.get("status") == "ok"
        and health.get("kv_pages_total", 0) > 0
        and m_code == 200
        and models.get("object") == "list"
        and len(models.get("data", [])) >= 1
        and models["data"][0].get("id") == health.get("model")
    )

    report = {
        "ok": ok,
        "pid": pid,
        "url": url,
        "health_status": h_code,
        "health": health,
        "models_status": m_code,
        "models": models,
    }
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    if not ok:
        print(f"doctor FAIL: unhealthy payload: {report}", file=sys.stderr)
        return 1
    print(f"doctor OK: pid={pid} url={url} model={health['model']} "
          f"gpu_gb={health['gpu_allocated_gb']:.2f} kv_pages={health['kv_pages_used']}/{health['kv_pages_total']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
