#!/usr/bin/env bash
# One-screen answer to "is it working and what is it costing me".
set -uo pipefail
cd "$(dirname "$0")/.."
export VAST_LABEL_PREFIX=${VAST_LABEL_PREFIX:-gemma-tx}

echo "=== fleet ($(date -u +%H:%M) UTC) ==="
python3 deploy/fleet.py status 2>/dev/null | grep -v '^$'

echo
echo "=== local loops ==="
for n in supervise deal_watch; do
  if pgrep -f "$n.py" >/dev/null; then
    echo "  $n: running   $(tail -1 logs/$n.log 2>/dev/null)"
  else
    echo "  $n: STOPPED"
  fi
done

echo
echo "=== recent swaps / incidents ==="
grep -aE 'swap|STOPPED|NOT ready|unrecoverable|failed' logs/deal_watch.log logs/supervise.log 2>/dev/null \
  | tail -6 || echo "  none"
