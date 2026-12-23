#!/usr/bin/env python3
"""Watch the vast.ai market and move the fleet onto a better box when one appears.

The marketplace is a live auction: the two cheapest offers found at midnight
were gone twenty minutes later, and prices for the same card vary 2x across
hosts. Renting once and forgetting is leaving money on the table, so this polls
for a cheaper box, and swaps only when the saving is real.

Safety rules, in order of importance:

  * Provision and verify the replacement BEFORE destroying anything. There is
    never a moment with no healthy worker.
  * Only ever destroy instances labelled with LABEL_PREFIX.
  * Require a margin (default 12%) so the fleet does not churn for pennies -
    every swap costs a 20-40 minute image pull on the new box.
  * --dry-run by default. Swapping is opt-in with --swap.

  ./deal_watch.py --gpus 2 --interval 900 --swap
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fleet  # noqa: E402
from market import CANDIDATES, search  # noqa: E402


def now() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S")


def log(msg: str) -> None:
    print(f"[{now()}] {msg}", flush=True)


def price_of(offer: dict) -> float:
    """Dollars per thousand transcripts for a whole box."""
    n = offer.get("num_gpus") or 1
    rate, _ = fleet.estimate_calls_per_s(offer)
    box = rate * n
    return 1e9 if box <= 0 else 1000 * offer["dph_total"] / (box * 3600)


def best_offer(num_gpus: int, max_price: float) -> dict | None:
    offers: list[dict] = []
    for g in CANDIDATES:
        for o in search(g, num_gpus, interruptible=False):
            if (o.get("num_gpus") or 1) != num_gpus:
                continue
            if (o.get("dph_total") or 0) > max_price:
                continue
            # A box that cannot pull the image in reasonable time is not a deal.
            if (o.get("inet_down") or 0) < 500:
                continue
            if (o.get("cpu_cores_effective") or 0) / num_gpus < 6:
                continue
            offers.append(o)
    if not offers:
        return None
    return min(offers, key=price_of)


def current_boxes() -> list[dict]:
    return [i for i in fleet.ours()
            if (i.get("actual_status") or "") == "running"]


def current_cost(inst: dict) -> float:
    """Same metric for something already rented, so the two are comparable."""
    fake = {"gpu_name": inst.get("gpu_name"), "num_gpus": inst.get("num_gpus") or 1,
            "dlperf": inst.get("dlperf"), "dph_total": inst.get("dph_total") or 0,
            "cpu_cores_effective": inst.get("cpu_cores_effective") or 0}
    return price_of(fake)


def healthy(inst: dict) -> bool:
    url = fleet.endpoint(inst, fleet.WORKER_PORT)
    if not url:
        return False
    try:
        import urllib.request
        with urllib.request.urlopen(f"{url}/health", timeout=8) as r:
            return bool(json.loads(r.read()).get("ready"))
    except Exception:
        return False


def provision_and_wait(offer: dict, label: str, deploy_env: list[str],
                       timeout_s: int) -> int | None:
    """Rent, bootstrap and wait for ready. Returns the instance id, or None."""
    r = fleet.create(offer["id"], label)
    if not r.get("success"):
        log(f"  create failed: {r}")
        return None
    iid = r["new_contract"]
    log(f"  created {iid} ({label}) at ${offer['dph_total']:.3f}/hr")

    deadline = time.time() + timeout_s
    deployed = False
    destroy_on_failure = True
    while time.time() < deadline:
        time.sleep(45)
        inst = next((i for i in fleet.ours() if i["id"] == iid), None)
        if inst is None:
            log("  instance vanished")
            return None
        if not deployed and (inst.get("actual_status") == "running") \
                and fleet.endpoint(inst, fleet.WORKER_PORT):
            log("  running, deploying")
            subprocess.run([sys.executable, str(Path(__file__).parent / "fleet.py"),
                            "deploy", "--id", str(iid), *deploy_env],
                           timeout=1800, capture_output=True)
            deployed = True
            continue
        if deployed and healthy(inst):
            log(f"  {iid} is READY")
            return iid
    # Actually destroy it. The first version logged "cleaning up" and returned,
    # which leaked the rented box: two failed swaps sat in `loading` for hours
    # billing $0.30/hr each because the host could not pull the image.
    log(f"  {iid} did not become ready within {timeout_s}s - destroying it")
    if destroy_on_failure:
        try:
            fleet.vast("destroy", "instance", str(iid))
            log(f"  {iid} destroyed")
        except Exception as e:
            log(f"  FAILED to destroy {iid}: {e!r} - destroy it by hand")
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", type=int, default=2, help="GPUs per box to shop for")
    ap.add_argument("--max-price", type=float, default=0.60)
    ap.add_argument("--margin", type=float, default=0.12,
                    help="required improvement before swapping, e.g. 0.12 = 12%%")
    ap.add_argument("--interval", type=float, default=900)
    ap.add_argument("--swap", action="store_true",
                    help="actually swap; without it, only report")
    ap.add_argument("--ready-timeout", type=int, default=3600)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--max-swaps", type=int, default=3,
                    help="stop swapping after this many, so an unattended run "
                         "cannot thrash the fleet all night")
    a = ap.parse_args()
    swaps = 0

    deploy_env = ["--max-running", "40", "--mem-frac", "0.86", "--ctx", "20480"]
    log(f"watching for {a.gpus}-GPU boxes under ${a.max_price}/hr, "
        f"swap margin {a.margin:.0%}, every {a.interval:g}s"
        f"{'' if a.swap else '  (REPORT ONLY - pass --swap to act)'}")

    while True:
        try:
            # Only consider replacing boxes with the same GPU count, so a
            # 2-GPU deal never swaps out a single-GPU spare (or vice versa).
            boxes = [b for b in current_boxes()
                     if (b.get("num_gpus") or 1) == a.gpus]
            if not boxes:
                log(f"no running {a.gpus}-GPU fleet instance to compare against")
            else:
                worst = max(boxes, key=current_cost)
                have = current_cost(worst)
                log(f"holding {len(boxes)} box(es); most expensive is "
                    f"{worst['id']} {worst.get('gpu_name')} x{worst.get('num_gpus') or 1} "
                    f"at ${worst.get('dph_total', 0):.3f}/hr = ${have:.4f}/1k")

                o = best_offer(a.gpus, a.max_price)
                if not o:
                    log("  no qualifying offers right now")
                else:
                    cand = price_of(o)
                    saving = (have - cand) / have if have else 0
                    log(f"  best offer {o['id']} {o['gpu_name']} x{o.get('num_gpus')} "
                        f"${o['dph_total']:.3f}/hr = ${cand:.4f}/1k "
                        f"({saving:+.1%} vs held)")
                    if saving >= a.margin and swaps >= a.max_swaps:
                        log(f"  better box available but already swapped "
                            f"{swaps} times; holding")
                    elif saving >= a.margin:
                        if not a.swap:
                            log("  WOULD SWAP (report-only mode)")
                        else:
                            label = f"{fleet.LABEL_PREFIX}-swap-{int(time.time()) % 100000}"
                            log(f"  swapping in {o['id']}")
                            new_id = provision_and_wait(o, label, deploy_env,
                                                        a.ready_timeout)
                            if new_id:
                                log(f"  new box healthy; destroying {worst['id']}")
                                fleet.vast("destroy", "instance", str(worst["id"]))
                                swaps += 1
                                log(f"  swap complete ({swaps}/{a.max_swaps})")
                            else:
                                log("  replacement never became healthy; "
                                    "old box kept, replacement destroyed")
        except Exception as e:
            log(f"  watch iteration failed: {type(e).__name__}: {e}")
        if a.once:
            return
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
