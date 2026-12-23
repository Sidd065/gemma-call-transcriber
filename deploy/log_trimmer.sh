#!/usr/bin/env bash
# Cap every $LOGS/*.log at LOG_CAP_MB, keeping the newest half when it trips.
#
# SGLang and the worker each log per request - measured 3 MB/hour at production
# load, 21 GB over a nine-month rental - so without this a long-lived box fills
# its disk. Truncating in place is safe because every writer opened its log with
# `>>`: O_APPEND recomputes the offset per write, so a truncated file is appended
# from 0 instead of leaving a sparse hole. (Renaming would be the broken version:
# the running process keeps writing to the old inode.)
#
# This is a script of its own, not a `( while ... ) &` subshell inside
# bootstrap.sh, on purpose: a forked subshell keeps its parent's argv, so it
# showed up as `bash deploy/bootstrap.sh` for the life of the container and
# `fleet.py heal`, which asks "is bootstrap still running?" with pgrep, never
# re-bootstrapped a box whose SGLang had died.
LOGS="${LOGS:-/workspace/logs}"
LOG_CAP_MB="${LOG_CAP_MB:-64}"
cap=$((LOG_CAP_MB * 1024 * 1024))
while true; do
  sleep 900
  for f in "$LOGS"/*.log; do
    [ -f "$f" ] || continue
    sz=$(stat -c %s "$f" 2>/dev/null || echo 0)
    if [ "$sz" -gt "$cap" ]; then
      tmp=$(mktemp) && tail -c $((cap / 2)) "$f" > "$tmp" && cat "$tmp" > "$f"
      rm -f "$tmp"
    fi
  done
done
