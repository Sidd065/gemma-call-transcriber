#!/usr/bin/env python3
"""Turn a measured per-GPU throughput into a fleet size and a daily bill.

Feed it what `bench/sweep.sh` measured and it answers the only two questions
that matter: how many boxes, and what does a day cost.

  ./sizing.py --calls-per-s 1.55 --price 0.33 --gpu RTX_4090
  ./sizing.py --calls-per-s 1.55 --price 0.33 --peak-hours 10
"""
from __future__ import annotations

import argparse
import math

# vast bills storage and traffic separately from the GPU hour.
STORAGE_USD_PER_GB_MONTH = 0.27
EGRESS_USD_PER_TB = 5.33
INGRESS_USD_PER_TB = 2.67


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls-per-day", type=float, default=100_000)
    ap.add_argument("--calls-per-s", type=float, required=True,
                    help="measured sustained throughput of ONE worker")
    ap.add_argument("--price", type=float, required=True,
                    help="$/hr for one worker, including disk")
    ap.add_argument("--gpu", default="RTX_4090")
    ap.add_argument("--peak-hours", type=float, default=24.0,
                    help="hours per day the load actually arrives in")
    ap.add_argument("--utilisation", type=float, default=0.75,
                    help="fraction of measured peak to plan against")
    ap.add_argument("--min-workers", type=int, default=2,
                    help="floor, so one preemption is not an outage")
    ap.add_argument("--disk-gb", type=int, default=70)
    ap.add_argument("--mean-call-mb", type=float, default=3.6,
                    help="mean recording size; 16 kHz stereo PCM is ~64 KB/s")
    ap.add_argument("--gateway-usd-month", type=float, default=5.0)
    a = ap.parse_args()

    required = a.calls_per_day / (a.peak_hours * 3600)
    per_worker = a.calls_per_s * a.utilisation
    n = max(a.min_workers, math.ceil(required / per_worker))

    gpu_day = n * a.price * 24
    disk_day = n * a.disk_gb * STORAGE_USD_PER_GB_MONTH / 30
    in_tb = a.calls_per_day * a.mean_call_mb / 1e6
    net_day = in_tb * INGRESS_USD_PER_TB + in_tb * 0.02 * EGRESS_USD_PER_TB
    gw_day = a.gateway_usd_month / 30
    total = gpu_day + disk_day + net_day + gw_day

    print(f"target        {a.calls_per_day:,.0f} calls/day over {a.peak_hours:g}h "
          f"= {required:.2f} calls/s sustained")
    print(f"one worker    {a.calls_per_s:.2f} calls/s measured, "
          f"planning at {a.utilisation:.0%} = {per_worker:.2f} calls/s")
    print(f"fleet         {n} x {a.gpu} @ ${a.price:.3f}/hr"
          + (f"   (floor of {a.min_workers} for redundancy)"
             if n == a.min_workers and required / per_worker < a.min_workers else ""))
    print(f"headroom      {n * per_worker / required:.2f}x required, "
          f"{n * a.calls_per_s * 86400:,.0f} calls/day at full tilt")
    print()
    print(f"  GPU         ${gpu_day:7.2f}/day")
    print(f"  disk        ${disk_day:7.2f}/day   ({n} x {a.disk_gb} GB)")
    print(f"  bandwidth   ${net_day:7.2f}/day   ({in_tb*1000:.0f} GB in)")
    print(f"  gateway     ${gw_day:7.2f}/day")
    print(f"  TOTAL       ${total:7.2f}/day  =  ${total*30:,.0f}/month")
    print()
    print(f"  per 1,000 transcripts: ${1000*total/a.calls_per_day:.3f}")
    print(f"  per hour of audio:     "
          f"${total/(a.calls_per_day*55.5/3600):.3f}   (mean call 55.5s)")


if __name__ == "__main__":
    main()
