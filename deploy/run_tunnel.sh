#!/usr/bin/env bash
# (Re)start the Cloudflare tunnel on this box, detached, and wait for it to connect.
#
# In a file, not inline over ssh: the kill pattern would otherwise match the
# ssh session's own command line and drop the connection.
set -uo pipefail
for pid in $(pgrep -f 'cloudflared tunnel' 2>/dev/null); do kill "$pid" 2>/dev/null; done
sleep 1
: > /workspace/logs/tunnel.log
cd /workspace/app
setsid nohup bash deploy/tunnel.sh </dev/null >>/workspace/logs/tunnel.log 2>&1 &
disown
for i in $(seq 1 60); do
  curl -sf -m 3 http://127.0.0.1:2000/ready >/dev/null 2>&1 && { echo "tunnel connected"; exit 0; }
  sleep 1
done
echo "tunnel not connected after 60s:"
grep -aiE 'ERR |error=' /workspace/logs/tunnel.log | tail -5
exit 1
