#!/usr/bin/env python3
"""Cache real recordings on the load-generator box, once.

Production posts the audio bytes from a GCP host with a fat pipe; the recording
store used here caps out around 30 Mbps and adds ~2s to every call. Measuring
against it would benchmark their web server, not the GPU. So pull the sample
once, keep it on local disk, and let the load generator POST from there.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import random
import time
import urllib.request
from pathlib import Path

UA = {"User-Agent": "gemma-transcriber/1.0"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", default=str(Path(__file__).parent / "sample600.tsv"))
    ap.add_argument("--out", default="/workspace/audio")
    ap.add_argument("-n", type=int, default=300)
    ap.add_argument("-c", "--concurrency", type=int, default=12)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with open(args.tsv) as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t")]
    rows = random.Random(args.seed).sample(rows, min(args.n, len(rows)))

    def get(i_row):
        i, r = i_row
        dst = out / f"{i:05d}.wav"
        if dst.exists() and dst.stat().st_size > 1000:
            return {"path": str(dst), "duration": float(r["duration"]),
                    "title": r.get("title", ""), "bytes": dst.stat().st_size}
        try:
            req = urllib.request.Request(r["url"], headers=UA)
            with urllib.request.urlopen(req, timeout=120) as resp:
                dst.write_bytes(resp.read())
            return {"path": str(dst), "duration": float(r["duration"]),
                    "title": r.get("title", ""), "bytes": dst.stat().st_size}
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}

    t0 = time.time()
    with cf.ThreadPoolExecutor(args.concurrency) as ex:
        res = list(ex.map(get, enumerate(rows)))
    ok = [r for r in res if "path" in r]

    index = out / "index.json"
    index.write_text(json.dumps(ok, indent=1))
    total = sum(r["bytes"] for r in ok)
    print(f"{len(ok)}/{len(res)} cached, {total/1e6:.0f} MB, "
          f"{sum(r['duration'] for r in ok)/3600:.2f} audio-hours, "
          f"{time.time()-t0:.0f}s -> {index}")
    bad = [r["error"] for r in res if "error" in r]
    if bad:
        print(f"{len(bad)} failed, e.g. {bad[:3]}")


if __name__ == "__main__":
    main()
