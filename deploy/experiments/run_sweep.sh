#!/usr/bin/env bash
# Stop any running benchmark and start a fresh sweep, detached.
#
# This lives in a file rather than inline over ssh on purpose: `pkill -f sweep`
# issued as an ssh command matches the ssh session's own command line and kills
# the connection before it does anything.
set -uo pipefail
TAG="${1:-worker}"
pkill -f 'bench/sweep' 2>/dev/null
pkill -f 'bench/bench.py' 2>/dev/null
sleep 1
cd /workspace/app
setsid nohup bash bench/sweep.sh "$TAG" </dev/null > /workspace/logs/sweep.log 2>&1 &
disown
sleep 2
echo "sweep '$TAG' started, pid $(pgrep -f 'bench/sweep' | head -1)"
