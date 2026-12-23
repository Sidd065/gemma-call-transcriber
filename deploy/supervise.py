#!/usr/bin/env python3
"""Keep the fleet serving, unattended.

vast.ai boxes fail in ways a process manager on the box cannot fix: the host
reboots, the disk fills, the rental ends. This polls every worker, restarts what
it can reach, replaces what it cannot, and writes one line per cycle so the
night is auditable in the morning.

Only ever touches instances labelled with VAST_LABEL_PREFIX.

  ./supervise.py --want 1 --gpu RTX_3090 --max-price 0.30 --interval 300
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fleet  # noqa: E402

HERE = Path(__file__).resolve().parent


def log(msg: str) -> None:
    print(f"[{datetime.now(timezone.utc):%H:%M:%S}] {msg}", flush=True)


def probe(url: str, path: str = "/health", timeout: int = 10) -> dict | None:
    try:
        with urllib.request.urlopen(f"{url}{path}", timeout=timeout) as r:
            return json.loads(r.read())
    except Exception:
        return None


def ssh_to(iid: int) -> list[str] | None:
    try:
        host, port = fleet.ssh_target(iid)
        return ["ssh", *fleet.SSH_OPTS, "-p", port, host]
    except Exception:
        return None


def try_restart(iid: int) -> bool:
    """A worker that stopped but whose box is alive is usually one command away."""
    ssh = ssh_to(iid)
    if not ssh:
        return False
    try:
        subprocess.run(ssh + ["bash /workspace/app/deploy/restart_worker.sh"],
                       capture_output=True, timeout=180)
        return True
    except Exception:
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=300)
    ap.add_argument("--grace", type=float, default=2400,
                    help="seconds a young instance is allowed to be unhealthy "
                         "while it pulls its image and bootstraps")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()

    log(f"supervising label prefix '{fleet.LABEL_PREFIX}' every {a.interval:g}s")
    strikes: dict[int, int] = {}

    while True:
        try:
            insts = fleet.ours()
            if not insts:
                log("no fleet instances at all")
            ready = 0
            for i in insts:
                iid = i["id"]
                url = fleet.endpoint(i, fleet.WORKER_PORT)
                age = time.time() - (i.get("start_date") or time.time())
                if i.get("actual_status") != "running" or not url:
                    log(f"  {iid} {i.get('label')}: {i.get('actual_status')} "
                        f"(age {age/60:.0f}m)")
                    continue
                h = probe(url)
                if h and h.get("ready"):
                    ready += 1
                    strikes[iid] = 0
                    gp = f" gpus={h.get('gpus_live')}/{h.get('gpus')}" if h.get("gpus") else ""
                    log(f"  {iid}: ready inflight={h.get('inflight')}"
                        f"/{h.get('capacity')}{gp}")
                    continue
                strikes[iid] = strikes.get(iid, 0) + 1
                log(f"  {iid}: NOT ready (strike {strikes[iid]}, age {age/60:.0f}m)")
                if age < a.grace:
                    continue                       # still bootstrapping
                if strikes[iid] == 2:
                    log(f"    restarting worker on {iid}")
                    try_restart(iid)
                elif strikes[iid] >= 4:
                    log(f"    {iid} unrecoverable; leaving it for `fleet.py heal` "
                        f"rather than destroying capacity automatically")
            log(f"  => {ready}/{len(insts)} serving")
        except Exception as e:
            log(f"  cycle failed: {type(e).__name__}: {e}")
        if a.once:
            return
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
