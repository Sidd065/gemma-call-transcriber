#!/usr/bin/env bash
# End-to-end checks against a running gateway on this box.
set -uo pipefail
GW="http://127.0.0.1:${GATEWAY_PORT:-8080}"
KEY="${API_KEY:-testsecret}"
A=$(python3 -c "import json;print(json.load(open('/workspace/audio/index.json'))[3]['path'])")
B=$(python3 -c "import json;print(json.load(open('/workspace/audio/index.json'))[7]['path'])")

echo "1) health"
curl -s "$GW/health"; echo

echo "2) missing token -> expect 401"
curl -s -o /dev/null -w "   status=%{http_code}\n" -X POST "$GW/v1/transcribe" \
  -H 'Content-Type: application/octet-stream' --data-binary "@$A"

echo "3) bytes POST with token"
curl -s -X POST "$GW/v1/transcribe" -H "Authorization: Bearer $KEY" \
  -H 'Content-Type: application/octet-stream' --data-binary "@$A" \
  | python3 -c "
import json,sys
d=json.load(sys.stdin)
print('   %.1fs -> %d turns on %s (%dms)' % (d['seconds'], len(d['transcript']), d['usage']['worker'], d['usage']['total_ms']))
for t in d['transcript'][:2]: print('     ', t['speaker'], ':', t['text'][:80])
"

echo "4) batch of 6 by parallel bytes posts, check both workers get used"
for i in $(seq 0 5); do
  P=$(python3 -c "import json;print(json.load(open('/workspace/audio/index.json'))[$i+10]['path'])")
  curl -s -X POST "$GW/v1/transcribe" -H "Authorization: Bearer $KEY" \
    -H 'Content-Type: application/octet-stream' --data-binary "@$P" \
    | python3 -c "import json,sys; d=json.load(sys.stdin); print('   worker', d['usage']['worker'], d['usage']['total_ms'], 'ms')" &
done
wait

echo "5) gateway stats"
curl -s "$GW/stats" | python3 -c "
import json,sys
d=json.load(sys.stdin)
print('   ok=%d failed=%d shed=%d retries=%d' % (d['ok'], d['failed'], d['shed'], d['retries']))
for w in d['workers']: print('   ', w['url'], 'healthy=%s ok=%d failed=%d' % (w['healthy'], w['ok'], w['failed']))
"
