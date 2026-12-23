#!/usr/bin/env bash
# Stop any running benchmark on this box. In a file, not inline over ssh: the
# pattern would otherwise match the ssh session's own command line.
pkill -f 'bench/sweep' 2>/dev/null
pkill -f 'bench/bench.py' 2>/dev/null
sleep 1
pgrep -f 'bench/' >/dev/null && echo "still running: $(pgrep -af 'bench/' | head -2)" || echo "bench stopped"
