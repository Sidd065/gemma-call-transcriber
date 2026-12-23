#!/usr/bin/env python3
"""Does compressing the upload change what the model hears?

3.6 MB per call is 292 GB/day at 100k calls, so a codec is tempting. The model
is deterministic (see bench/determinism.py: identical bytes, cache flushed,
give identical transcripts), which means any difference a codec introduces is
real - but character similarity punishes harmless re-phrasing, so the metric
here is content-word overlap: the fraction of meaningful words shared, ignoring
word order, casing and stopwords. That is the same measure the original
evaluation used against the flash-lite reference.
"""
from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import urllib.request

WORKER = os.getenv("WORKER", "http://127.0.0.1:8000")
SGLANG = os.getenv("SGLANG", "http://127.0.0.1:30000")
STOP = set("""a an the and or but if of to in on at for with is are was were be been am
i you he she it we they this that these those my your his her its our their as by from
so no not yes ok okay hello hi um uh do does did have has had will would can could
me him them us there here what when where who how""".split())

CODECS = [
    ("opus 16k", ["-c:a", "libopus", "-b:a", "16k", "-application", "voip"], ".opus"),
    ("opus 24k", ["-c:a", "libopus", "-b:a", "24k", "-application", "voip"], ".opus"),
    ("opus 32k", ["-c:a", "libopus", "-b:a", "32k", "-application", "voip"], ".opus"),
    ("opus 64k", ["-c:a", "libopus", "-b:a", "64k", "-application", "audio"], ".opus"),
    ("mp3 64k", ["-c:a", "libmp3lame", "-b:a", "64k"], ".mp3"),
    ("flac", ["-c:a", "flac"], ".flac"),
    ("wav16 mono", ["-c:a", "pcm_s16le"], ".wav"),
]


def flush():
    try:
        urllib.request.urlopen(urllib.request.Request(
            f"{SGLANG}/flush_cache", method="POST"), timeout=30).read()
    except Exception:
        pass


def post(b: bytes) -> dict:
    req = urllib.request.Request(f"{WORKER}/v1/transcribe", data=b,
                                 headers={"Content-Type": "application/octet-stream"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


def words(d: dict) -> set[str]:
    t = " ".join(x["text"] for x in d["transcript"]).lower()
    return {w for w in re.findall(r"[a-z']{2,}", t) if w not in STOP}


def overlap(a: set[str], b: set[str]) -> float:
    return 1.0 if not a and not b else len(a & b) / max(1, len(a | b))


def enc(src: str, args: list[str], ext: str) -> str:
    o = tempfile.mktemp(suffix=ext)
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", src,
                    "-ac", "1", "-ar", "16000", *args, o], check=True, timeout=180)
    return o


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    rows = json.load(open("/workspace/audio/index.json"))[:n]
    res = {c[0]: [] for c in CODECS}
    size = {c[0]: 0 for c in CODECS}
    base = 0
    for r in rows:
        flush()
        ref = words(post(open(r["path"], "rb").read()))
        base += os.path.getsize(r["path"])
        for name, args, ext in CODECS:
            o = enc(r["path"], args, ext)
            size[name] += os.path.getsize(o)
            flush()
            res[name].append(overlap(ref, words(post(open(o, "rb").read()))))
            os.unlink(o)

    print(f"\n{len(rows)} calls, content-word overlap against the original WAV\n")
    print(f"{'codec':>12} {'mean':>7} {'p10':>7} {'min':>7} {'>=0.9':>7} {'smaller':>8}")
    for name, _, _ in CODECS:
        v = sorted(res[name])
        print(f"{name:>12} {statistics.fmean(v):7.3f} {v[len(v)//10]:7.3f} {v[0]:7.3f} "
              f"{sum(1 for x in v if x >= 0.9):4d}/{len(v):<3d} {base/size[name]:7.1f}x")


if __name__ == "__main__":
    main()
