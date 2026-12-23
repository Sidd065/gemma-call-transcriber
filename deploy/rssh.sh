#!/usr/bin/env bash
# ssh with retries. The rented boxes drop connections often enough that a
# single failed push silently skips a deploy step.
#   deploy/rssh.sh <port> <user@host> '<command>'
set -uo pipefail
PORT=$1; HOST=$2; shift 2
# Only retry a *connection* failure. ssh exits 255 when it could not connect;
# anything else is the remote command's own exit status, and retrying that
# started a second copy of a benchmark once and interleaved two runs into one
# log file.
for i in 1 2 3 4; do
  timeout 90 ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    -o LogLevel=ERROR -o ConnectTimeout=20 -o ServerAliveInterval=15 \
    -p "$PORT" "$HOST" "$@"
  rc=$?
  [ $rc -eq 0 ] && exit 0
  [ $rc -ne 255 ] && exit $rc          # remote command ran and failed: do not repeat it
  echo "[rssh] connect attempt $i failed, retrying" >&2
  sleep $((i * 4))
done
echo "[rssh] gave up after 4 attempts" >&2
exit 1
