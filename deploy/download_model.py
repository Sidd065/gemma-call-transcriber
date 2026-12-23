#!/usr/bin/env python3
"""snapshot_download with a stable, greppable MODEL_PATH line on stdout.

Retried, because on a wiped box this is the one network step with no retry of
its own: pip and apt retry internally and the onstart loops on the clone, but a
single 5xx or timeout from the Hub here used to kill the bootstrap - and with
no snapshot on disk to fall back on, the box then stayed down until a human
restarted it. snapshot_download resumes, so a retry does not refetch what it
already has.
"""
import sys
import time

from huggingface_hub import snapshot_download

ATTEMPTS = 6

if __name__ == "__main__":
    for attempt in range(1, ATTEMPTS + 1):
        try:
            path = snapshot_download(sys.argv[1], max_workers=8)
            break
        except Exception as e:  # noqa: BLE001 - any failure is worth one more try
            if attempt == ATTEMPTS:
                raise
            wait = min(300, 15 * 2 ** (attempt - 1))
            print(f"download attempt {attempt}/{ATTEMPTS} failed: {e!r}; "
                  f"retrying in {wait}s", file=sys.stderr, flush=True)
            time.sleep(wait)
    print("MODEL_PATH", path)
