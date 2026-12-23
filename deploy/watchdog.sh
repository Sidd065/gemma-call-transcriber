#!/usr/bin/env bash
# Keep this box serving with nobody watching it.
#
# bootstrap.sh starts everything with nohup, and nothing used to restart it: a
# replica killed by SGLang's own watchdog, or a crashed worker, stayed down until
# someone restarted the container. This checks each layer every INTERVAL seconds
# and restarts the smallest thing that is broken:
#
#   tunnel not connected      run_tunnel.sh
#   gateway not answering     run_gateway.sh
#   worker not answering      restart_worker.sh, then bootstrap.sh if that fails
#   an SGLang replica down    bootstrap.sh (reloads every GPU, ~3 minutes)
#
# A failure has to repeat before it counts, because a saturated box can be slow
# to answer /health. It does nothing while a bootstrap is running: a cold box
# compiles kernels for up to 30 minutes and has to be left alone to finish.
set -uo pipefail
cd /workspace/app
INTERVAL="${WATCHDOG_INTERVAL:-30}"
STRIKES="${WATCHDOG_STRIKES:-4}"
log() { echo "[watchdog $(date -u +%FT%TZ)] $*"; }

bootstrapping() {
  local pid
  pid=$(cat /workspace/.bootstrap.pid 2>/dev/null) && [ -n "$pid" ] \
    && grep -qa 'deploy/bootstrap.sh' "/proc/$pid/cmdline" 2>/dev/null
}

box=0 gw=0 tun=0          # consecutive failures of each layer
next_boot=0 backoff=600   # earliest next bootstrap, and the wait after it
log "watching every ${INTERVAL}s"
while sleep "$INTERVAL"; do
  bootstrapping && { box=0 gw=0 tun=0; continue; }
  [ -s /workspace/instance.env ] && . /workspace/instance.env
  now=$(date +%s)

  # "live total" GPUs, or "0 0" when the worker itself does not answer.
  read -r live total < <(curl -s -m 20 "http://127.0.0.1:${WORKER_PORT:-8000}/health" 2>/dev/null \
    | python3 -c 'import json,sys; h=json.load(sys.stdin); print(h["gpus_live"], h["gpus"])' 2>/dev/null \
    || echo "0 0")
  if [ "$total" -gt 0 ] && [ "$live" = "$total" ]; then
    box=0 backoff=600
  else
    box=$((box + 1))
    log "$live of $total GPUs serving (strike $box)"
    if [ "$total" = 0 ] && [ "$box" = 2 ]; then
      log "restarting the worker"
      bash deploy/restart_worker.sh >/dev/null 2>&1
    elif [ "$box" -ge "$STRIKES" ] && [ "$now" -ge "$next_boot" ]; then
      log "re-running bootstrap"
      setsid nohup bash deploy/bootstrap.sh </dev/null >>/workspace/logs/bootstrap.log 2>&1 &
      # A box with some GPUs up is still serving, and a GPU that is really gone
      # will not come back: retry that rarely, or each retry costs the others.
      if [ "$live" -gt 0 ]; then
        next_boot=$((now + 21600))
      else
        next_boot=$((now + backoff)); backoff=$((backoff * 2 > 3600 ? 3600 : backoff * 2))
      fi
      sleep 5
      continue
    fi
  fi

  if [ -n "${GATEWAY_PORT:-}" ]; then
    # Any answer will do: 503 means "no worker", which is handled above.
    scheme=http; [ -s /workspace/.tls/cert.pem ] && scheme=https
    if curl -sk -m 10 -o /dev/null "$scheme://127.0.0.1:$GATEWAY_PORT/health"; then gw=0; else gw=$((gw + 1)); fi
    if [ "$gw" -ge 2 ]; then
      log "gateway not answering, restarting it: $(bash deploy/run_gateway.sh 2>&1 | tail -1)"; gw=0
    fi
  fi

  if [ -s /workspace/.tunnel_token ] && [ "${ENABLE_TUNNEL:-1}" = 1 ]; then
    if curl -sf -m 5 -o /dev/null http://127.0.0.1:2000/ready; then tun=0; else tun=$((tun + 1)); fi
    if [ "$tun" -ge "$STRIKES" ]; then
      log "tunnel not connected, restarting it: $(bash deploy/run_tunnel.sh 2>&1 | tail -1)"; tun=0
    fi
  fi
done
