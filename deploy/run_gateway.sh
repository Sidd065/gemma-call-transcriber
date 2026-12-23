#!/usr/bin/env bash
# (Re)start the gateway on this box, detached. Env it cares about:
#   WORKERS=url1,url2       static worker list
#   VAST_API_KEY=...        discover workers from the vast.ai API instead
#   VAST_LABEL_PREFIX=...   which instances count as workers
#   API_KEY=...             bearer token callers must present
#   GATEWAY_PORT=8080       where it listens
# Serves TLS when bootstrap.sh has written a certificate to /workspace/.tls.
set -uo pipefail
cd /workspace/app
# Written by bootstrap.sh. An ssh session does not see the instance's env, and a
# gateway restarted without its API_KEY would be open to the internet.
[ -s /workspace/instance.env ] && { set -a; . /workspace/instance.env; set +a; }
PORT="${GATEWAY_PORT:-8080}"; SCHEME=http; TLS=()
if [ -s /workspace/.tls/cert.pem ] && [ -s /workspace/.tls/key.pem ]; then
  SCHEME=https
  TLS=(--ssl-certfile /workspace/.tls/cert.pem --ssl-keyfile /workspace/.tls/key.pem)
fi
pkill -f 'transcriber.gateway' 2>/dev/null
sleep 1
setsid nohup python3 -m uvicorn transcriber.gateway:app \
  --host 0.0.0.0 --port "$PORT" "${TLS[@]}" \
  --loop uvloop --http httptools --timeout-keep-alive 75 \
  </dev/null >>/workspace/logs/gateway.log 2>&1 &
disown
for i in $(seq 1 20); do
  curl -sk -m 4 "$SCHEME://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
  sleep 1
done
curl -sk -m 5 "$SCHEME://127.0.0.1:$PORT/health"; rc=$?; echo
exit $rc
