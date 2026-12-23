#!/usr/bin/env bash
# Restart only the FastAPI worker (leaves SGLang and its warm KV cache alone).
set -uo pipefail
cd /workspace/app
pkill -9 -f 'uvicorn transcriber.worker' 2>/dev/null
sleep 2
# Written by bootstrap.sh. Carries SGLANG_BASE_URLS, which on a multi-GPU box
# is the difference between using every GPU and quietly using one.
[ -s /workspace/worker.env ] && { set -a; . /workspace/worker.env; set +a; }
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=1
setsid nohup python3 -m uvicorn transcriber.worker:app \
  --host "${WORKER_HOST:-0.0.0.0}" --port "${WORKER_PORT:-8000}" \
  --loop uvloop --http httptools --timeout-keep-alive 75 \
  </dev/null >>/workspace/logs/worker.log 2>&1 &
disown
for i in $(seq 1 30); do
  curl -sf -m 4 "http://127.0.0.1:${WORKER_PORT:-8000}/health" >/dev/null 2>&1 && break
  sleep 2
done
curl -s -m 5 "http://127.0.0.1:${WORKER_PORT:-8000}/stats"
echo
