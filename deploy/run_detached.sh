#!/usr/bin/env bash
# Start a script on this box fully detached, writing to a named log.
#   run_detached.sh <script> <logfile> [args...]
set -uo pipefail
S=$1; L=$2; shift 2
cd /workspace/app
setsid nohup bash "$S" "$@" </dev/null > "$L" 2>&1 &
disown
sleep 1
echo "started $S -> $L"
