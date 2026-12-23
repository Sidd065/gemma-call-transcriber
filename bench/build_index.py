#!/usr/bin/env python3
"""Build bench/index.json from whatever recordings are already on disk.

Durations come from ffprobe rather than the CSV column: the file is the thing
being transcribed, and the two disagree by a second or so.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import subprocess
import sys
from pathlib import Path


def duration(p: Path) -> float:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(p)],
            capture_output=True, timeout=30).stdout
        return round(float(out.decode().strip()), 2)
    except Exception:
        return 0.0


if __name__ == "__main__":
    d = Path(sys.argv[1] if len(sys.argv) > 1 else "/workspace/audio")
    files = sorted(f for f in d.glob("*.wav") if f.stat().st_size > 1000)
    with cf.ThreadPoolExecutor(16) as ex:
        durs = list(ex.map(duration, files))
    rows = [{"path": str(f), "duration": s, "title": "", "bytes": f.stat().st_size}
            for f, s in zip(files, durs) if s > 0]
    (d / "index.json").write_text(json.dumps(rows, indent=1))
    print(f"{len(rows)} recordings, {sum(r['duration'] for r in rows)/3600:.2f} audio-hours, "
          f"{sum(r['bytes'] for r in rows)/1e6:.0f} MB -> {d/'index.json'}")
