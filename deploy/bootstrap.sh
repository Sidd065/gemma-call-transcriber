#!/usr/bin/env bash
# Bring one vast.ai GPU box from a bare lmsysorg/sglang image to a ready
# transcription worker. Idempotent: safe to re-run on a box already serving.
set -Eeuo pipefail

MODEL="${MODEL:-google/gemma-4-12B-it-qat-w4a16-ct}"
SGLANG_PORT="${SGLANG_PORT:-30000}"
WORKER_PORT="${WORKER_PORT:-8000}"
CTX="${CTX:-20480}"
MAX_RUNNING="${MAX_RUNNING:-40}"
MEM_FRAC="${MEM_FRAC:-0.86}"
CHUNKED_PREFILL="${CHUNKED_PREFILL:-8192}"
APP=/workspace/app
LOGS=/workspace/logs
export HF_HOME=/workspace/hf
export HF_XET_HIGH_PERFORMANCE=1

mkdir -p "$APP" "$LOGS" "$HF_HOME"
log() { echo "[bootstrap $(date +%H:%M:%S)] $*"; }
# `set -e` alone ends the script without a word. To stderr: a command substitution inherits this trap.
trap 'log "FATAL: line $LINENO exited $?: $BASH_COMMAND" >&2' ERR

# deploy/watchdog.sh stays out of the way while this pid is alive.
echo $$ > /workspace/.bootstrap.pid

# --------------------------------------------------------------------------- #
# What belongs to this one instance - its bearer token, TLS certificate and
# tunnel token - comes in as instance-level env (`vastai create instance --env`),
# which vast re-applies on every container start, host wipes included. Keep a
# root-only copy on disk: an ssh session does not see that env, so re-running
# this script by hand would otherwise bring the box up open to the internet.
if [ -n "${GATEWAY_PORT:-}" ] && [ -n "${API_KEY:-}" ]; then
  # The gateway takes the public port; the worker moves behind it.
  [ "$WORKER_PORT" != "$GATEWAY_PORT" ] || WORKER_PORT=$((GATEWAY_PORT + 10))
  (umask 077; printf '%s\n' "API_KEY=$API_KEY" "GATEWAY_PORT=$GATEWAY_PORT" \
    "WORKER_PORT=$WORKER_PORT" "WORKERS=http://127.0.0.1:$WORKER_PORT" >/workspace/instance.env)
elif [ -s /workspace/instance.env ]; then
  set -a; . /workspace/instance.env; set +a
fi
if [ -n "${CF_TUNNEL_TOKEN:-}" ]; then
  (umask 077; printf '%s' "$CF_TUNNEL_TOKEN" >/workspace/.tunnel_token)
fi
if [ -n "${TLS_CERT_B64:-}" ] && [ -n "${TLS_KEY_B64:-}" ]; then
  # PEM is the base64 DER in a header and footer (an EC key, as `openssl ec` writes it).
  (umask 077; mkdir -p /workspace/.tls
   { echo '-----BEGIN CERTIFICATE-----'; fold -w 64 <<<"$TLS_CERT_B64"; echo '-----END CERTIFICATE-----'; } >/workspace/.tls/cert.pem
   { echo '-----BEGIN EC PRIVATE KEY-----'; fold -w 64 <<<"$TLS_KEY_B64"; echo '-----END EC PRIVATE KEY-----'; } >/workspace/.tls/key.pem)
fi
unset CF_TUNNEL_TOKEN TLS_CERT_B64 TLS_KEY_B64

# Started first, so that a bootstrap that dies half way (a Hub or PyPI outage)
# is retried rather than leaving the box down until someone looks at it.
if ! pgrep -f 'deploy/watchdog[.]sh' >/dev/null; then
  setsid nohup bash "$APP/deploy/watchdog.sh" </dev/null >>"$LOGS/watchdog.log" 2>&1 &
  disown
  log "watchdog started"
fi

# --------------------------------------------------------------------------- #
# SGLang forks `sglang::scheduler`, and that child is the one holding the 20 GB
# of weights and KV cache. `pkill -f sglang.launch_server` reaps only the
# parent, so a restart then fails with CUDA OOM against its own orphan. Kill
# the whole family and wait for the driver to actually release the memory.
kill_sglang() {
  pkill -f sglang.launch_server 2>/dev/null || true
  pkill -f 'sglang::' 2>/dev/null || true
  for _ in $(seq 1 30); do
    pgrep -f 'sglang.launch_server|sglang::' >/dev/null || break
    sleep 1
  done
  pkill -9 -f 'sglang.launch_server|sglang::' 2>/dev/null || true
  for _ in $(seq 1 30); do
    # The fullest GPU. Not `| head -1`: some drivers print one GPU at a time, head closes the
    # pipe after the first, and under `pipefail` that SIGPIPE ended the bootstrap (39 of 40 runs).
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ "${used:-9999}" -lt 1500 ] && break
    sleep 2
  done
  log "gpu after kill: ${used:-?} MiB used"
}

# --------------------------------------------------------------------------- #
log "system packages"
if ! command -v ffmpeg >/dev/null; then
  # A restart mid-install leaves dpkg "interrupted", and every later apt call
  # then refuses to run until someone finishes the configure by hand.
  (dpkg --configure -a; apt-get update -qq && apt-get install -y -qq --no-install-recommends ffmpeg) \
    >>"$LOGS/apt.log" 2>&1 || log "WARN: apt ffmpeg failed, see $LOGS/apt.log"
fi
command -v ffmpeg >/dev/null || { log "FATAL: no ffmpeg"; exit 1; }

log "python packages"
# The image's torch stack is load-bearing and must never be changed by pip: it
# ships torch/torchvision/triton built together for its CUDA, and SGLang will
# not import if they drift apart. On 2026-09-17 silero-vad 6.2.2 added
# `torchaudio<2.10`, which pip satisfied by installing torchaudio 2.9.1 - and
# torchaudio 2.9.1 pins torch==2.9.1, so pip silently downgraded the image's
# torch 2.13.0 and every fresh boot died with "operator torchvision::nms does
# not exist". Two defences: pin the torch stack as constraints (pip must now
# fail loudly rather than replace it), and pin silero-vad to the release that
# worked (6.2.1; it only needs *some* torchaudio, and 2.11 has no torch pin).
python3 -m pip freeze 2>/dev/null | grep -iE '^(torch|torchvision|triton)==' > "$LOGS/torch-constraints.txt"
log "torch stack pinned: $(tr '\n' ' ' < "$LOGS/torch-constraints.txt")"
pip install -q --no-input -c "$LOGS/torch-constraints.txt" \
  fastapi 'uvicorn[standard]' httpx python-multipart \
  'silero-vad==6.2.1' onnxruntime >>"$LOGS/pip.log" 2>&1 \
  || { log "FATAL: pip failed (see $LOGS/pip.log - a dependency may now demand a different torch)"; tail -30 "$LOGS/pip.log"; exit 1; }
# Prove it before loading 10 GB of weights: this is the exact import that broke.
python3 -c "import sglang, torchvision.ops, silero_vad" >>"$LOGS/pip.log" 2>&1 \
  || { log "FATAL: sglang/silero no longer import after pip - torch stack changed? see $LOGS/pip.log"; tail -15 "$LOGS/pip.log"; exit 1; }

# --------------------------------------------------------------------------- #
# Gemma4 in SGLang accepts only trtllm_mha / triton attention; on Ada and
# Ampere that means triton. Decode CUDA graphs are captured for every batch
# size up to MAX_RUNNING - worth roughly 3x on decode, and only 4s to capture
# once the kernels below are cached.

# SGLang JIT-compiles the Marlin w4a16 kernels with nvcc on first use. cicc is
# single-threaded and takes 15-30 minutes, during which the box serves nothing.
# The result depends only on the SM architecture, so one box compiles and every
# later box of the same arch restores the tarball and starts in ~3 minutes.
ARCH="sm$(python3 -c 'import torch;a,b=torch.cuda.get_device_capability();print(f"{a}{b}")' 2>/dev/null || echo unknown)"
# The kernels are built by this container's nvcc against this sglang. Keying the
# cache on the SM architecture alone would let a cu129-built .so be restored
# into a cu130 image, so the tag carries the CUDA and sglang versions too.
CUDA_TAG="cu$(python3 -c 'import torch;print(torch.version.cuda.replace(".",""))' 2>/dev/null || echo unknown)"
SGL_TAG="sgl$(python3 -c 'import sglang;print(sglang.__version__)' 2>/dev/null | tr -d '.' || echo unknown)"
CACHE_KEY="${ARCH}-${CUDA_TAG}-${SGL_TAG}"
JITCACHE="$APP/deploy/jitcache/$CACHE_KEY.tar.gz"
jit_ready() {
  # A directory is not enough: a watchdog kill leaves a half-built tree with
  # .staging dirs and object files but no linked .so, which is worthless.
  [ -d "/root/.cache/sglang/jit/$ARCH" ] || return 1
  [ "$(find "/root/.cache/sglang/jit/$ARCH" -name '*.so' 2>/dev/null | wc -l)" -ge 2 ] || return 1
  [ -z "$(find "/root/.cache/sglang/jit/$ARCH" -maxdepth 3 -name '.staging-*' 2>/dev/null)" ]
}
if ! jit_ready && [ -s "$JITCACHE" ]; then
  mkdir -p /root/.cache/sglang/jit
  rm -rf "/root/.cache/sglang/jit/$ARCH"
  tar -C /root/.cache/sglang/jit -xzf "$JITCACHE" && log "restored JIT cache for $ARCH" \
    || log "WARN: JIT cache restore failed, will compile from source"
fi
if jit_ready; then WARM=1; else WARM=0; rm -rf "/root/.cache/sglang/jit/$ARCH"; fi
log "gpu arch $ARCH, cache key $CACHE_KEY, jit warm=$WARM"

# --------------------------------------------------------------------------- #
log "model: $MODEL"
python3 "$APP/deploy/download_model.py" "$MODEL" >"$LOGS/download.log" 2>&1 \
  || { log "FATAL: download failed"; tail -20 "$LOGS/download.log"; exit 1; }
MODEL_PATH=$(grep -a '^MODEL_PATH ' "$LOGS/download.log" | tail -1 | cut -d' ' -f2)
[ -n "$MODEL_PATH" ] || { log "FATAL: no MODEL_PATH"; tail -20 "$LOGS/download.log"; exit 1; }
log "model at $MODEL_PATH"

# The w4a16 QAT export ships an incomplete audio_config; see patch_config.py.
python3 "$APP/deploy/patch_config.py" "$MODEL_PATH" 2>&1 | sed 's/^/[bootstrap]   /'

# SGLang 0.5.19's Gemma4Unified never sets lm_head_is_tied; see patch_sglang.py.
python3 "$APP/deploy/patch_sglang.py" 2>&1 | sed 's/^/[bootstrap]   /' \
  || { log "FATAL: sglang patch failed"; exit 1; }
log "model ready"

# --------------------------------------------------------------------------- #
# One server per GPU rather than one tensor-parallel server across them: this
# model has 8 KV heads, which do not divide by 3, and independent replicas mean
# one GPU falling over costs a third of the box rather than all of it.
NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
[ "${NUM_GPUS:-0}" -ge 1 ] 2>/dev/null || NUM_GPUS=1
# Built in bash on purpose: the first version shelled out to python and passed
# NUM_GPUS=.. SGLANG_PORT=.. *after* the -c script, which makes them argv, not
# environment. os.environ then raised KeyError, the fallback produced a single
# URL, and a two-GPU box quietly served from one GPU while paying for two.
SGLANG_URLS=""
for g in $(seq 0 $((NUM_GPUS - 1))); do
  SGLANG_URLS="${SGLANG_URLS:+$SGLANG_URLS,}http://127.0.0.1:$((SGLANG_PORT + g))"
done
export NUM_GPUS SGLANG_URLS

start_sglang() {                      # $1 = watchdog seconds, $2 = extra flags
  kill_sglang
  : > /workspace/sglang.pids
  log "starting $NUM_GPUS sglang server(s) (watchdog ${1}s ${2:-})"
  for g in $(seq 0 $((NUM_GPUS - 1))); do
  CUDA_VISIBLE_DEVICES=$g nohup python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --served-model-name gemma4-12b \
    --host 127.0.0.1 --port "$((SGLANG_PORT + g))" \
    --context-length "$CTX" \
    --mem-fraction-static "$MEM_FRAC" \
    --max-running-requests "$MAX_RUNNING" \
    --chunked-prefill-size "$CHUNKED_PREFILL" \
    --attention-backend triton \
    --cuda-graph-max-bs-decode "$MAX_RUNNING" \
    --grammar-backend xgrammar \
    --allow-auto-truncate \
    --watchdog-timeout "$1" \
    --enable-metrics \
    ${2:-} ${SGLANG_EXTRA:-} \
    >>"$LOGS/sglang.gpu${g}.log" 2>&1 &
  echo $! >> /workspace/sglang.pids
  done
}

wait_sglang() {                       # $1 = seconds to wait, $2 = probe path
  local n=$(( $1 / 5 )) probe="${2:-health}" up g
  for i in $(seq 1 "$n"); do
    up=0
    for g in $(seq 0 $((NUM_GPUS - 1))); do
      curl -sf "http://127.0.0.1:$((SGLANG_PORT + g))/${probe}" >/dev/null 2>&1 \
        && up=$((up + 1))
    done
    [ "$up" -eq "$NUM_GPUS" ] && { log "all $NUM_GPUS sglang ${probe} ok after $((i*5))s"; return 0; }
    if ! pgrep -f sglang.launch_server >/dev/null; then
      log "all sglang servers died"; tail -40 "$LOGS"/sglang.gpu0.log; return 1
    fi
    if [ $((i % 24)) -eq 0 ]; then
      log "  ...$((i*5))s waiting, ${up}/${NUM_GPUS} up, cicc=$(pgrep -c cicc 2>/dev/null || echo 0)"
    fi
    sleep 5
  done
  log "only ${up}/${NUM_GPUS} sglang servers healthy after $1s"
  [ "${up:-0}" -gt 0 ] && return 0 || return 1
}

# Cold box, in three steps, because the nvcc compile is booby-trapped by two
# separate deadlines and by *when* it is triggered:
#
#   * CUDA-graph capture triggers the compile, and capture runs BEFORE the HTTP
#     server binds - so a cold box with graphs on never opens its port at all.
#   * SGLang's own startup warmup POSTs to itself with a hard-coded 600s read
#     timeout, shorter than the compile on a slow CPU.
#   * The scheduler watchdog is 300s by default.
#
# So: come up with no graphs and no warmup (port opens in ~60s), trigger the
# compile with a request that has no deadline, then restart into the production
# configuration - where capture takes 4 seconds because the cache is warm.
if [ "$WARM" = "1" ]; then
  start_sglang "${WATCHDOG:-300}"
  wait_sglang 900 || { log "FATAL: warm start failed"; exit 1; }
else
  start_sglang 2400 "--skip-server-warmup --disable-cuda-graph"
  wait_sglang 900 "get_model_info" || { log "FATAL: sglang never listened"; exit 1; }
  log "compiling kernels via a warmup request (no deadline, 15-30 min on a slow CPU)"
  # Wait on the curl PIDs, never a bare `wait`: this shell also has the SGLang
  # servers as background jobs, and a bare wait blocks on those forever. A cold
  # box would finish its compile and then hang here permanently.
  warm_pids=()
  for g in $(seq 0 $((NUM_GPUS - 1))); do
    curl -s -m 2700 "http://127.0.0.1:$((SGLANG_PORT + g))/v1/chat/completions" \
      -H 'Content-Type: application/json' \
      -d '{"model":"gemma4-12b","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0}' \
      >"$LOGS/warmup.gpu${g}.json" 2>&1 &
    warm_pids+=($!)
  done
  for pid in "${warm_pids[@]}"; do wait "$pid" || true; done
  log "warmup done on all $NUM_GPUS GPUs"
  jit_ready && log "kernels compiled and cached" \
    || { log "FATAL: kernels still not cached"; tail -20 "$LOGS/sglang.log"; exit 1; }
  start_sglang "${WATCHDOG:-300}"
  wait_sglang 900 || { log "FATAL: warm restart failed"; exit 1; }
fi

# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# Cap the logs; see deploy/log_trimmer.sh. Replace any trimmer a previous run of
# this script left behind, so re-running bootstrap never stacks them up.
pkill -f 'deploy/log_trimmer[.]sh' 2>/dev/null || true
LOGS="$LOGS" LOG_CAP_MB="${LOG_CAP_MB:-64}" \
  setsid nohup bash "$APP/deploy/log_trimmer.sh" </dev/null >/dev/null 2>&1 &
disown
log "log trimmer running (cap ${LOG_CAP_MB:-64}MB per file)"

log "starting worker"
# TERM stops the server but not its preparation processes: they inherit uvicorn's
# handler, which only sets a flag. Each restart left a dozen of them behind, 3.8 GB.
pkill -f 'uvicorn transcriber.worker' 2>/dev/null || true
sleep 1
pkill -9 -f 'uvicorn transcriber.worker' 2>/dev/null || true
cd "$APP"
# onnxruntime and numpy each grab every core by default; with 32 preparation
# threads that is 32x oversubscription and VAD slows to a crawl.
# Persist the worker's environment. Without this a later
# `restart_worker.sh` - run by the supervisor, or by a benchmark - loses
# SGLANG_BASE_URLS and a two-GPU box silently serves from one GPU.
# Behind a gateway the worker listens on loopback only: it has no auth of its own.
WORKER_HOST=0.0.0.0; [ -z "${GATEWAY_PORT:-}" ] || WORKER_HOST=127.0.0.1
cat > /workspace/worker.env <<ENVEOF
SGLANG_BASE_URLS=$SGLANG_URLS
WORKER_HOST=$WORKER_HOST
WORKER_PORT=$WORKER_PORT
OMP_NUM_THREADS=1
MKL_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
${MAX_INFLIGHT:+MAX_INFLIGHT=$MAX_INFLIGHT}
${MAX_SILENCE_SEC:+MAX_SILENCE_SEC=$MAX_SILENCE_SEC}
${ENABLE_THINKING:+ENABLE_THINKING=$ENABLE_THINKING}
${REPETITION_PENALTY:+REPETITION_PENALTY=$REPETITION_PENALTY}
${API_KEY:+API_KEY=$API_KEY}
ENVEOF
set -a; . /workspace/worker.env; set +a
log "worker will use replicas: $SGLANG_URLS"
setsid nohup python3 -m uvicorn transcriber.worker:app \
  --host "$WORKER_HOST" --port "$WORKER_PORT" \
  --loop uvloop --http httptools --timeout-keep-alive 75 \
  </dev/null >>"$LOGS/worker.log" 2>&1 &
disown
for _ in $(seq 1 40); do
  curl -sf "http://127.0.0.1:${WORKER_PORT}/health" >/dev/null 2>&1 && break
  sleep 3
done
curl -sf "http://127.0.0.1:${WORKER_PORT}/health" >/dev/null && log "WORKER READY" \
  || { log "FATAL: worker unhealthy"; tail -40 "$LOGS/worker.log"; exit 1; }

# Publish the kernels so `fleet.py jitcache` can seed the next box of this arch.
if jit_ready; then
  tar -C /root/.cache/sglang/jit -czf "/workspace/jitcache-$CACHE_KEY.tar.gz" "$ARCH" 2>/dev/null \
    && log "JIT cache saved as $CACHE_KEY ($(du -h /workspace/jitcache-$CACHE_KEY.tar.gz | cut -f1))"
fi
# --------------------------------------------------------------------------- #
# The public front door: bearer token, TLS, backpressure and retries. It comes up
# before the tunnel and does not depend on it, so a Cloudflare outage cannot take
# the box's direct address down as well.
if [ -n "${GATEWAY_PORT:-}" ]; then
  bash "$APP/deploy/run_gateway.sh" >/dev/null && log "gateway ready on $GATEWAY_PORT" \
    || log "WARN: gateway not answering; the watchdog will retry it"
fi

# Cloudflare tunnel, if this instance was given a token. It needs no inbound port
# and no public address, so it still works when the direct one has moved. Which
# local port it forwards to is configured in Cloudflare, not here.
if [ "${ENABLE_TUNNEL:-1}" = "1" ] && [ -s /workspace/.tunnel_token ]; then
  log "$(bash "$APP/deploy/run_tunnel.sh" 2>&1 | tail -1)"
  # No GATEWAY_PORT given: put the gateway on whichever port the tunnel expects.
  TUNNEL_PORT=$(grep -aoE 'https?://(localhost|127\.0\.0\.1):[0-9]+' "$LOGS/tunnel.log" | tail -1 | grep -o '[0-9]*$' || true)
  if [ -z "${GATEWAY_PORT:-}" ] && [ -n "$TUNNEL_PORT" ] && [ "$TUNNEL_PORT" != "$WORKER_PORT" ]; then
    GATEWAY_PORT="$TUNNEL_PORT" WORKERS="http://127.0.0.1:${WORKER_PORT}" \
      bash "$APP/deploy/run_gateway.sh" >/dev/null && log "gateway ready on $TUNNEL_PORT" \
      || log "WARN: gateway not ready"
  fi
fi

log "BOOTSTRAP COMPLETE"
