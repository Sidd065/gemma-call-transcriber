#!/usr/bin/env bash
# Wait for SGLang to answer a real generation, start the worker, smoke test it.
set -uo pipefail
LOGS=/workspace/logs
cd /workspace/app

echo "[wait] polling for sglang readiness"
for i in $(seq 1 360); do
  H=$(curl -s -o /dev/null -w '%{http_code}' -m 5 http://127.0.0.1:30000/health 2>/dev/null)
  if [ "$H" = "200" ]; then echo "[wait] sglang healthy after $((i*10))s"; break; fi
  if [ $((i % 6)) -eq 0 ]; then
    echo "[wait] ${i}0s health=$H cicc=$(pgrep -c cicc 2>/dev/null || echo 0) cache=$(du -sh /root/.cache/sglang 2>/dev/null | cut -f1)"
  fi
  sleep 10
done

[ "$(curl -s -o /dev/null -w '%{http_code}' -m 5 http://127.0.0.1:30000/health)" = "200" ] || {
  echo "[wait] FATAL sglang never healthy"; tail -20 "$LOGS/sglang.log"; exit 1; }

echo "[wait] text smoke test"
curl -s -m 120 http://127.0.0.1:30000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"gemma4-12b","messages":[{"role":"user","content":"Reply with exactly: OK"}],"max_tokens":16,"temperature":0}' \
  | head -c 600; echo

echo "[wait] starting worker"
pkill -f 'uvicorn transcriber.worker' 2>/dev/null
sleep 1
setsid nohup python3 -m uvicorn transcriber.worker:app --host 0.0.0.0 --port 8000 \
  --loop uvloop --http httptools --timeout-keep-alive 75 </dev/null >"$LOGS/worker.log" 2>&1 &
disown
for i in $(seq 1 30); do
  curl -sf -m 5 http://127.0.0.1:8000/health >/dev/null 2>&1 && { echo "[wait] WORKER READY"; break; }
  sleep 3
done
curl -s http://127.0.0.1:8000/health; echo
tail -5 "$LOGS/worker.log"

# publish the JIT cache for other boxes of this architecture
ARCH="sm$(python3 -c 'import torch;a,b=torch.cuda.get_device_capability();print(f"{a}{b}")' 2>/dev/null || echo unknown)"
[ -d "/root/.cache/sglang/jit/$ARCH" ] && \
  tar -C /root/.cache/sglang/jit -czf "/workspace/jitcache-$ARCH.tar.gz" "$ARCH" 2>/dev/null && \
  echo "[wait] jit cache -> /workspace/jitcache-$ARCH.tar.gz ($(du -h /workspace/jitcache-$ARCH.tar.gz | cut -f1))"
