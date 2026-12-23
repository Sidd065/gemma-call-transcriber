#!/usr/bin/env bash
# Does capping silence at 2s change what the model writes?
#
# It is the single biggest cost lever (roughly halves the audio sent), so it
# needs a quality answer, not just a throughput one. Same 150 calls each way,
# cache flushed, transcripts kept for a side-by-side diff.
set -uo pipefail
cd /workspace/app
mkdir -p bench/results
for MODE in on off; do
  ARG=""
  [ "$MODE" = "off" ] && ARG="--max-silence-sec -1"
  echo "=== silence cap: $MODE ==="
  timeout 1200 python3 bench/bench.py --url http://127.0.0.1:8000 \
    --audio-dir /workspace/audio -n 150 -c 24 --flush-cache --seed 5 $ARG \
    --out "bench/results/silence_${MODE}.json" 2>/dev/null | python3 -c "
import json,sys
s=json.load(sys.stdin)
x,l,q,a,t=s['throughput'],s['latency_s'],s['quality'],s['audio'],s['tokens_per_call']
print('  %.2f calls/s  %.0fx rt | sent=%.3f of original  chunks=%.2f  hard_cuts=%d' % (
  x['calls_per_s'], x['audio_x_realtime'], a['sent_vs_original'], a['chunks_mean'], a['hard_cuts_total']))
print('  prompt_tok=%d  out_tok=%d  trunc=%.3f  empty=%.3f  vm_machine=%.3f' % (
  t['prompt_mean'], t['completion_mean'], q['finish_length_rate'],
  q['empty_transcript_rate'], q['voicemail_mostly_machine']))
print('  by bucket:', json.dumps({k:{'n':v['n'],'cust':v['has_customer'],'chars/s':v['chars_per_audio_s'],'turns':v['turns_mean']} for k,v in q['by_bucket'].items()}))
"
done
echo "SILENCE AB DONE"
