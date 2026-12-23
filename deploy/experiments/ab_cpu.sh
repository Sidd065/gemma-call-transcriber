#!/usr/bin/env bash
# How many preparation threads should a worker run?
#
# ffmpeg + Silero VAD are not the only CPU consumers on the box: SGLang's own
# multimodal path pads and feature-extracts every audio part on the CPU too.
# Sizing the pool to "all cores minus two" may simply starve the server.
set -uo pipefail
cd /workspace/app
mkdir -p bench/results
for W in 6 12 22; do
  CPU_WORKERS=$W bash deploy/restart_worker.sh >/dev/null 2>&1
  sleep 3
  echo "=== CPU_WORKERS=$W ==="
  timeout 900 python3 bench/bench.py --url http://127.0.0.1:8000 --audio-dir /workspace/audio \
    -n 120 -c 24 --flush-cache --seed 9 --out "bench/results/cpu${W}.json" 2>/dev/null | python3 -c "
import json,sys
s=json.load(sys.stdin); x,l,st=s['throughput'],s['latency_s'],s['stage_ms_mean']
print('  %.2f calls/s  %d/day  %.0fx rt | prep=%dms infer=%dms | p50=%.1fs p90=%.1fs' % (
  x['calls_per_s'], x['calls_per_day'], x['audio_x_realtime'], st['prepare_ms'],
  st['infer_ms'], l['p50'], l['p90']))
"
done
bash deploy/restart_worker.sh >/dev/null 2>&1
echo "CPU AB DONE"
