#!/usr/bin/env python3
"""Exercise the audio pipeline on real recordings, with no model involved.

Answers three questions that decide the cost of the whole system:
  1. how much of a call is actually speech (audio costs 25 tokens/second of
     wall time, silent or not),
  2. how often the 29s budget forces a cut through someone's sentence,
  3. what capping internal silence would save in prefill tokens.
"""
from __future__ import annotations

import statistics
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from transcriber import audio as A  # noqa: E402


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "gemma-transcriber/1.0"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return r.read()


def main() -> None:
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "/workspace/sample_urls.tsv")
    rows = [l.rstrip("\n").split("\t") for l in open(src)]
    caps = [None, 2.0, 1.0]

    print(f"{'bucket':<10}{'dur':>7}{'speech':>8}{'sp%':>6}"
          + "".join(f"{('cap=' + (str(c) if c else 'off')):>22}" for c in caps))
    agg = {c: {"sent": 0.0, "chunks": 0, "hard": 0, "orig": 0.0} for c in caps}
    prep_ms: list[float] = []

    for bucket, dur, url, _title in rows:
        try:
            raw = fetch(url)
        except Exception as e:
            print(f"{bucket:<10} fetch failed: {type(e).__name__}")
            continue
        line = ""
        for cap in caps:
            t0 = time.perf_counter()
            p = A.prepare(raw, max_silence_sec=cap)
            prep_ms.append((time.perf_counter() - t0) * 1000)
            a = agg[cap]
            a["sent"] += p.sent_seconds
            a["orig"] += p.duration
            a["chunks"] += len(p.chunks)
            a["hard"] += p.hard_cuts
            if cap is None:
                head = (f"{bucket:<10}{p.duration:7.1f}{p.speech_seconds:8.1f}"
                        f"{100*p.speech_seconds/max(1e-9,p.duration):5.0f}%")
            line += (f"  {len(p.chunks):>2}x {p.sent_seconds:6.1f}s"
                     f" {p.audio_tokens:>5}tok{'!' if p.hard_cuts else ' '}")
        print(head + line)

    print()
    base = agg[None]["sent"]
    for cap, a in agg.items():
        print(f"cap={str(cap):<5} sent={a['sent']:8.1f}s  "
              f"({100*a['sent']/max(1e-9,a['orig']):5.1f}% of original, "
              f"{100*a['sent']/max(1e-9,base):5.1f}% of uncapped)  "
              f"chunks={a['chunks']:3d}  hard_cuts={a['hard']}  "
              f"audio_tokens={int(a['sent']*25):,}")
    if prep_ms:
        prep_ms.sort()
        print(f"\nprepare(): mean {statistics.fmean(prep_ms):.0f}ms  "
              f"p50 {prep_ms[len(prep_ms)//2]:.0f}ms  p90 "
              f"{prep_ms[int(.9*len(prep_ms))]:.0f}ms  max {prep_ms[-1]:.0f}ms")


if __name__ == "__main__":
    main()
