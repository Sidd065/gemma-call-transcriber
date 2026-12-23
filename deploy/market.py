#!/usr/bin/env python3
"""Scan the whole vast.ai market for the cheapest way to buy this workload.

Ranks by dollars per thousand transcripts, not by dollars per hour: a card that
is twice the price and three times the speed is the cheaper card. Throughput is
anchored on the two GPUs measured end-to-end here and extrapolated for the rest
from vast's own dlperf benchmark - see MEASURED in deploy/fleet.py.

  ./market.py                      # on-demand, 1-8 GPUs per box
  ./market.py --interruptible      # spot bids as well
  ./market.py --hours 10           # size for a 10-hour working day
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fleet import (MIN_GPU_RAM_GB, estimate_calls_per_s)  # noqa: E402

# Every card on vast with >= 22 GB, which is the floor for 8.8 GB of weights
# plus a KV pool worth having. Cards below that cannot run the model at all.
CANDIDATES = [
    "RTX_3090", "RTX_3090_Ti", "RTX_4090", "RTX_4090D", "RTX_5090",
    "RTX_A5000", "RTX_A6000", "RTX_6000Ada", "RTX_PRO_6000",
    "A40", "A100_PCIE", "A100_SXM4", "A100X", "A10", "A10G",
    "L4", "L40", "L40S", "H100_PCIE", "H100_SXM", "H100_NVL", "H200",
    "Q_RTX_8000", "RTX_8000", "RTX_TITAN", "V100", "RTX_4000Ada",
    "RTX_5000Ada", "RTX_2000Ada", "RTX_A4500",
]


def search(gpu: str, max_gpus: int, interruptible: bool) -> list[dict]:
    q = (f"gpu_name={gpu} num_gpus<={max_gpus} rentable=true verified=true "
         f"reliability>0.97 gpu_ram>={MIN_GPU_RAM_GB} disk_space>110 "
         f"cuda_max_good>=12.8 inet_down>300")
    if interruptible:
        q += " type=bid"
    try:
        out = subprocess.run(["vastai", "search", "offers", q, "-o", "dph+", "--raw"],
                             capture_output=True, timeout=120, text=True).stdout
        data = json.loads(out)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-gpus", type=int, default=8)
    ap.add_argument("--interruptible", action="store_true")
    ap.add_argument("--calls-per-day", type=float, default=100_000)
    ap.add_argument("--hours", type=float, default=24.0)
    ap.add_argument("--utilisation", type=float, default=0.75)
    ap.add_argument("-n", type=int, default=25)
    a = ap.parse_args()

    print(f"scanning {len(CANDIDATES)} GPU types"
          f"{' (interruptible)' if a.interruptible else ''}...", file=sys.stderr)
    with cf.ThreadPoolExecutor(10) as ex:
        offers = [o for batch in
                  ex.map(lambda g: search(g, a.max_gpus, a.interruptible), CANDIDATES)
                  for o in batch]
    print(f"{len(offers)} offers", file=sys.stderr)

    required = a.calls_per_day / (a.hours * 3600)
    rows = []
    for o in offers:
        n = o.get("num_gpus") or 1
        per_gpu, measured = estimate_calls_per_s(o)
        box = per_gpu * n
        if box <= 0:
            continue
        price = o.get("dph_total") or 0
        if price <= 0:
            continue
        rows.append({
            "usd_per_1k": 1000 * price / (box * 3600),
            "box_rate": box, "measured": measured, "price": price,
            "boxes": max(1, math.ceil(required / (box * a.utilisation))),
            "o": o,
        })
    rows.sort(key=lambda r: r["usd_per_1k"])

    seen: set[str] = set()
    print(f"\n{'$/1k':>7} {'$/day':>8} {'boxes':>5} {'calls/s':>8} {'$/hr':>7} "
          f"{'gpu':>16} {'n':>2} {'vram':>5} {'cpu/gpu':>7} {'net':>6} {'src':>4}  id")
    shown = 0
    for r in rows:
        o = r["o"]
        key = f"{o['gpu_name']}x{o.get('num_gpus')}"
        if key in seen:                      # one line per configuration
            continue
        seen.add(key)
        n = o.get("num_gpus") or 1
        day = r["boxes"] * r["price"] * 24
        print(f"{r['usd_per_1k']:7.3f} {day:8.2f} {r['boxes']:5d} {r['box_rate']:8.2f} "
              f"{r['price']:7.3f} {o['gpu_name']:>16} {n:2d} "
              f"{o['gpu_ram']/1024:5.0f} {(o.get('cpu_cores_effective') or 0)/n:7.1f} "
              f"{o.get('inet_down') or 0:6.0f} {'meas' if r['measured'] else 'est':>4}  {o['id']}")
        shown += 1
        if shown >= a.n:
            break
    print(f"\ntarget {a.calls_per_day:,.0f} calls/day over {a.hours:g}h "
          f"= {required:.2f} calls/s, planned at {a.utilisation:.0%} of measured peak")
    print("'est' rows extrapolate from dlperf - rent one and run "
          "deploy/final_bench.sh before committing a fleet.")


if __name__ == "__main__":
    main()
