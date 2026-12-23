#!/usr/bin/env bash
# The headline number: same 200 calls, same seed, at this box's best
# concurrency, in the production configuration.
set -uo pipefail
TAG="${1:-worker}"; C="${2:-16}"
cd /workspace/app
mkdir -p bench/results
bash deploy/restart_worker.sh >/dev/null 2>&1
sleep 3
timeout 1500 python3 bench/bench.py --url http://127.0.0.1:8000 --audio-dir /workspace/audio \
  -n 200 -c "$C" --flush-cache --seed 42 --out "bench/results/final_${TAG}.json" 2>/dev/null \
  | python3 -c "
import json,sys
s=json.load(sys.stdin); x,l,q,a,t,st=(s['throughput'],s['latency_s'],s['quality'],
                                      s['audio'],s['tokens_per_call'],s['stage_ms_mean'])
print('== $TAG  c=$C  n=%d ==' % s['n'])
print('  %.2f calls/s   %d calls/day   %.0fx realtime   %.0f out-tok/s' % (
  x['calls_per_s'], x['calls_per_day'], x['audio_x_realtime'], x['output_tok_per_s']))
print('  latency p50=%.1fs p90=%.1fs p99=%.1fs   failed=%d' % (l['p50'],l['p90'],l['p99'],s['failed']))
print('  tokens: prompt=%d out=%d (p90 %d)   audio sent=%.3f of original' % (
  t['prompt_mean'], t['completion_mean'], t['completion_p90'], a['sent_vs_original']))
print('  truncated=%.3f  empty=%.3f  hard_cuts=%d  chunks=%.2f' % (
  q['finish_length_rate'], q['empty_transcript_rate'], a['hard_cuts_total'], a['chunks_mean']))
print('  stages: prepare=%dms infer=%dms' % (st['prepare_ms'], st['infer_ms']))
print('  has_customer by bucket:', {k: v['has_customer'] for k,v in sorted(q['by_bucket'].items())})
"
echo "FINAL $TAG DONE"
