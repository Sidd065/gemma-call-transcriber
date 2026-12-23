#!/usr/bin/env bash
# Concurrency sweep only. In a file so the ssh command line does not contain
# the patterns the benchmark scripts pkill on.
set -uo pipefail
TAG="${1:-worker}"
cd /workspace/app
mkdir -p bench/results
for C in 16 24 32 48; do
  echo "--- c=$C ---"
  timeout 900 python3 bench/bench.py --url http://127.0.0.1:8000 \
    --audio-dir /workspace/audio -n 150 -c "$C" --flush-cache \
    --out "bench/results/${TAG}_c${C}.json" 2>/dev/null | python3 -c "
import json,sys
try:
    s=json.load(sys.stdin)
    x,l,q,st=s['throughput'],s['latency_s'],s['quality'],s['stage_ms_mean']
    print('   %5.2f calls/s  %7d/day  %4.0fx rt  out=%4.0f tok/s | p50=%5.1fs p90=%6.1fs p99=%6.1fs | trunc=%.3f empty=%.3f fail=%d | prep=%dms infer=%dms' % (
      x['calls_per_s'], x['calls_per_day'], x['audio_x_realtime'], x['output_tok_per_s'],
      l['p50'], l['p90'], l['p99'], q['finish_length_rate'], q['empty_transcript_rate'],
      s['failed'], st['prepare_ms'], st['infer_ms']))
except Exception as e:
    print('   FAIL', type(e).__name__, e)
"
done
echo "conc sweep $TAG done"
