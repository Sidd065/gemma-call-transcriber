#!/usr/bin/env bash
# Full measurement matrix for one worker box. Run detached; ~30-40 minutes.
#
#   bash bench/sweep.sh <tag>          e.g. bash bench/sweep.sh 4090
#
# Every run draws WITHOUT replacement from the 300 cached recordings and flushes
# SGLang's radix cache first, so no call is ever transcribed twice and a repeat
# never scores a prefix hit that production - where every call is new - would
# not get. (Disabling the radix cache outright is not an option: SGLang then
# sizes the hybrid SWA pool for the worst case and refuses to start.)
set -uo pipefail
TAG="${1:-worker}"
APP=/workspace/app
AUDIO=${AUDIO:-/workspace/audio}
R=$APP/bench/results
mkdir -p "$R"
cd "$APP"

N_UNIQUE=$(python3 -c "import json;print(len(json.load(open('$AUDIO/index.json'))))")
echo "=== sweep $TAG : $N_UNIQUE cached recordings ==="

restart() {  # $@ = extra sglang flags
  WATCHDOG=600 bash deploy/restart_sglang.sh \
    --context-length 20480 --mem-fraction-static 0.85 \
    --max-running-requests 40 --chunked-prefill-size 8192 \
    --attention-backend triton --cuda-graph-max-bs-decode 40 "$@" >/dev/null 2>&1
  for i in $(seq 1 120); do
    curl -sf -m 4 http://127.0.0.1:30000/health >/dev/null 2>&1 && { echo "  sglang up"; return 0; }
    sleep 5
  done
  echo "  SGLANG DID NOT COME UP"; return 1
}

run() {  # $1 = name, rest = bench args
  local name=$1; shift
  echo "--- $name ---"
  python3 bench/bench.py --url http://127.0.0.1:8000 --audio-dir "$AUDIO" \
    --out "$R/${TAG}_${name}.json" "$@" 2>&1 | \
    python3 -c "
import json,sys
t=sys.stdin.read()
try:
    s=json.loads(t[t.index('{'):])
    x,l,q,a=s['throughput'],s['latency_s'],s['quality'],s['audio']
    print(f\"    ok={s['ok']}/{s['n']} fail={s['failed']} {s['elapsed_s']}s\")
    print(f\"    {x['calls_per_s']:.2f} calls/s = {x['calls_per_day']:,}/day  \"
          f\"{x['audio_x_realtime']:.0f}x realtime  out={x['output_tok_per_s']:.0f} tok/s\")
    print(f\"    latency p50={l['p50']}s p90={l['p90']}s p99={l['p99']}s\")
    print(f\"    sent={a['sent_vs_original']:.3f} chunks={a['chunks_mean']} hard_cuts={a['hard_cuts_total']} \"
          f\"trunc={q['finish_length_rate']} empty={q['empty_transcript_rate']}\")
    print(f\"    stage_ms={s['stage_ms_mean']}  tokens={s['tokens_per_call']}\")
except Exception as e:
    print('    PARSE FAIL', e); print(t[-600:])
"
}

# ---------------------------------------------------------------- phase 1 ---
echo; echo "### phase 1: concurrency knee ###"
restart || exit 1
for C in 8 16 32 48; do
  run "c${C}" -n 120 -c "$C" --flush-cache
done

# ---------------------------------------------------------------- phase 2 ---
echo; echo "### phase 2: silence cap A/B (same 150 calls each way) ###"
run "silence_2s"  -n 150 -c 24 --flush-cache
run "silence_off" -n 150 -c 24 --flush-cache --max-silence-sec -1
echo "  (-1 sends the recording untouched; 0 would be maximum compaction)"

# ---------------------------------------------------------------- phase 3 ---
echo; echo "### phase 3: thinking mode ###"
ENABLE_THINKING=1 bash deploy/restart_worker.sh >/dev/null 2>&1
run "thinking_on" -n 100 -c 24 --flush-cache
bash deploy/restart_worker.sh >/dev/null 2>&1

echo; echo "=== sweep $TAG complete ==="
ls -la "$R"
