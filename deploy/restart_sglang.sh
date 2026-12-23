#!/usr/bin/env bash
# Restart SGLang with an arbitrary flag set. Used to sweep configs on a dev box
# without re-running the whole bootstrap.
set -Eeuo pipefail
LOGS=/workspace/logs
export HF_HOME=/workspace/hf
MODEL_PATH=$(grep -a '^MODEL_PATH ' "$LOGS/download.log" | tail -1 | cut -d' ' -f2)
pkill -f sglang.launch_server 2>/dev/null || true
pkill -f 'sglang::' 2>/dev/null || true
for i in $(seq 1 30); do pgrep -f 'sglang.launch_server|sglang::' >/dev/null || break; sleep 1; done
pkill -9 -f 'sglang.launch_server|sglang::' 2>/dev/null || true
for i in $(seq 1 30); do
  u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
  [ "${u:-9999}" -lt 1500 ] && break; sleep 2
done
echo "gpu after kill: ${u:-?} MiB"
mv "$LOGS/sglang.log" "$LOGS/sglang.$(date +%H%M%S).log" 2>/dev/null || true
echo "starting: $*"
nohup python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" --served-model-name gemma4-12b \
  --host 127.0.0.1 --port 30000 --enable-metrics --allow-auto-truncate \
  --grammar-backend xgrammar --watchdog-timeout "${WATCHDOG:-2400}" "$@" >>"$LOGS/sglang.log" 2>&1 &
echo $! > /workspace/sglang.pid
echo "pid $(cat /workspace/sglang.pid)"
