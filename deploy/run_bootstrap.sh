#!/usr/bin/env bash
# Start (or restart) the bootstrap detached. Kept in a file so the ssh command
# line does not contain the patterns the script itself pkills on.
set -uo pipefail
cd /workspace/app
setsid nohup bash deploy/bootstrap.sh </dev/null > /workspace/logs/bootstrap.log 2>&1 &
disown
sleep 2
echo "bootstrap started, pid $(pgrep -f 'deploy/bootstrap' | head -1)"
