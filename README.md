# gemma-transcriber

Speaker-tagged, English transcription of call recordings on rented GPUs.
Self-hosted `google/gemma-4-12B-it` (QAT 4-bit) behind SGLang, one HTTP endpoint,
sized for **100,000 calls / day**.

```
   your GCP caller                gateway                    vast.ai workers
  ┌───────────────┐   bytes   ┌──────────────┐   least-   ┌──────────────────┐
  │ main.py       │ ────────► │ transcriber. │   loaded   │ worker.py        │
  │ transcribe(b) │           │ gateway      │ ─────────► │  fetch/decode    │
  └───────────────┘  ◄──────  │  health      │            │  Silero VAD      │
                      turns   │  retry       │            │  chunk ≤29s      │
                              │  backpressure│            │       ↓          │
                              └──────────────┘            │  SGLang :30000   │
                                                          │  gemma-4-12B w4a16│
                                                          └──────────────────┘
```

## Why it is shaped this way

**The model takes at most 30.0s of audio per part.** `processor_config.json` gives
`audio_seq_length: 750` and `audio_ms_per_token: 40`; 750 × 40ms = 30.000s exactly.
A call is therefore several consecutive audio parts of one user message.

**Audio costs 25 tokens per second whether anyone is speaking or not.** That single
fact drives the cost model. On this corpus a fifth of the calls are ~120s of ring
tone wrapped around ~8 seconds of speech, so most of the prefill budget would be
spent transcribing silence. `MAX_SILENCE_SEC` caps every silent stretch (default
2s) and roughly halves the audio actually sent.

**Cut points come from VAD, not from a clock.** A fixed 25s grid lands mid-word on
most calls and the model cannot know the halves join up. Silero VAD supplies the
silences; each part ends at the latest silence inside the 29s budget. Only a
speech run longer than a whole part forces a mid-word cut, and that is counted and
reported (`usage.hard_cuts`) - 2 in 200 calls.

**Preparation runs in processes, not threads.** Decoding and VAD cost only ~0.45s
of CPU per call, but Silero steps through the recording 512 samples at a time in
Python, so the loop holds the GIL between ONNX calls. Sixteen concurrent calls in
one interpreter queued behind each other and preparation latency reached 4.8s
against 0.45s of work. Moving it to a `ProcessPoolExecutor` cut preparation to
547ms and lifted end-to-end throughput 11-43% depending on the box.

**Greedy decoding loops on near-silent audio.** 10% of calls degenerated into
repetition - one emitted 103 turns for a 68-second conversation. A
`repetition_penalty` of 1.05 is worth +26% throughput and -22% output tokens on
an identical sample. What still hits the cap is salvaged: complete turns are
recovered individually and the response carries `output_truncated: true`.

## API

One endpoint, three input shapes, picked by `Content-Type`:

```bash
# raw bytes - the production path
curl -X POST $URL/v1/transcribe \
     -H 'Content-Type: application/octet-stream' --data-binary @call.wav

# a URL the worker fetches itself
curl -X POST $URL/v1/transcribe \
     -H 'Content-Type: application/json' -d '{"audio_url":"https://..."}'

# multipart
curl -X POST $URL/v1/transcribe -F file=@call.wav
```

```jsonc
{
  "transcript": [{"speaker": "AGENT", "text": "Hello, am I speaking to ...?"}],
  "seconds": 11.11,            // original recording length
  "sent_seconds": 11.09,       // audio actually given to the model
  "speech_seconds": 9.05,      // VAD-detected speech
  "truncated": false,          // recording ran past MAX_TOTAL_SEC
  "output_truncated": false,   // generation hit max_tokens; turns are partial
  "customer_unreliable": true, // <=30s: a missing CUSTOMER turn means "unknown"
  "has_customer": false,
  "usage": { "prompt_tokens": 485, "completion_tokens": 46, "audio_tokens": 277,
             "chunks": 1, "hard_cuts": 0, "audio_fetch_ms": 1196,
             "prepare_ms": 152, "infer_ms": 2768, "total_ms": 4121,
             "finish_reason": "stop", "worker": "..." }
}
```

`POST /v1/transcribe/batch` takes `{"items":[{"id":"..","audio_url":".."}]}`, up to
256, and returns results in request order; one failure does not sink the batch.

Errors are JSON with a `detail`, and the status code says whose problem it is.
**422** means the bytes are not decodable audio - the gateway returns it as-is
rather than retrying, because a corrupt recording fails identically on every
worker. **502** is a recording the worker could not fetch. **429** with a
`Retry-After` is the fleet at capacity. Only 5xx is retried around the fleet.

`GET /health` and `GET /stats` on both the worker and the gateway.

`speaker` is one of `AGENT`, `CUSTOMER`, `MACHINE`. `text` is **always English** -
the model translates Hindi/Hinglish/other Indian languages as it transcribes.

### Client

`main.py` is a drop-in replacement for the old standalone module and keeps the
same `Transcript` shape:

```python
from main import transcribe, transcribe_url, transcribe_batch
t = transcribe(audio_bytes)          # TRANSCRIBER_URL points at the gateway
t.text(); t.customer_said(); t.has_customer; t.usage.completion_tokens
```

## Running the fleet

```bash
export VAST_LABEL_PREFIX=gemma-tx     # every destructive path filters on this

deploy/fleet.py search --gpu RTX_4090 --max-price 0.45
deploy/fleet.py up     --gpu RTX_4090 --max-price 0.45 -n 3
deploy/fleet.py deploy                      # push code + bootstrap, in parallel
deploy/fleet.py status
deploy/fleet.py logs   --file bootstrap.log
deploy/fleet.py jitcache                    # collect compiled kernels (see below)
deploy/fleet.py heal   --gpu RTX_4090 --max-price 0.45 -n 3
deploy/fleet.py down
```

Then the gateway, anywhere with network reach (their own box, or a $5 VPS):

```bash
VAST_API_KEY=...  VAST_LABEL_PREFIX=gemma-tx  API_KEY=<shared secret> \
  uvicorn transcriber.gateway:app --host 0.0.0.0 --port 8080
```

It discovers workers from the vast.ai API every 45s, health-checks every 10s,
routes to the least-loaded worker with a free slot, and retries elsewhere when one
dies mid-request. `WORKERS=url1,url2` pins a static list instead.

## Measured

**46-minute soak at the real production arrival rate** (1.157 calls/s, which is
100k/day): **3,200 calls, zero failures**, sustained 1.15 calls/s with 3-5
requests in flight and no queue growth. Latency at that load is much better than
at peak concurrency, because the queue is empty:

| | at production rate | at peak (c=32) |
|---|---|---|
| p50 | **3.0 s** | 5.2 s |
| p90 | **7.4 s** | 14.7 s |
| p99 | 29.1 s | 37.0 s |
| max | 61.2 s | — |

2.6% of generations hit their token budget and were salvaged; no transcript came
back empty.

Peak throughput, identical 200-call sample (`--seed 42`), per GPU:

| | calls/s | calls/day | p50 | p90 | prepare | infer | failed |
|---|---|---|---|---|---|---|---|
| RTX 3090 | 1.29 | 111,918 | 5.4s | 18.2s | 996ms | 8685ms | 0 |
| RTX 4090 | 1.87 | 161,353 | 5.5s | 18.6s | 547ms | 7842ms | 0 |

The 4090 figure is out of date: two of them, on a 128-core box fed 64 calls at a time, did 8.3 calls/s
(341 hours of audio per hour) on 2026-12-23, twice a 2x 3090 measured the same evening. See HANDOFF.md.

Same sample, same settings: audio sent is 44.1% of the original, 1.54 parts per
call, 2 mid-speech cuts in 200, 0 empty transcripts, ~4% truncated (repetition
loops, salvaged). Quality metrics are identical across the two cards - only
speed differs.

`deploy/market.py` ranks the whole vast.ai market by dollars per thousand
transcripts using those numbers. As measured, the RTX 3090 wins at
**$0.024-0.032 per 1,000** against $0.033-0.045 for the 4090 and $0.044+ for
everything larger. Two of them cover 100k calls/day with 2.2x headroom for
about **$9.60/day all-in**, or $0.096 per 1,000 transcripts.

## Audio format: send the original bytes

The model is **deterministic** - identical bytes with the prefix cache flushed
produce an identical transcript, ten times out of ten (`bench/determinism.py`).
It is also **chaotic with respect to its input**, and that is the part that
matters. Content-word overlap against the original recording, 12 calls:

| | mean | >=0.90 | size |
|---|---|---|---|
| opus 24 kbps | 0.798 | 6/12 | 35.4x smaller |
| opus 32 kbps | 0.785 | 6/12 | 29.1x |
| mp3 64 kbps | 0.781 | 7/12 | 8.0x |
| flac (lossless) | 0.802 | 9/12 | 9.0x |
| **wav16 mono (lossless)** | **0.802** | **9/12** | 2.0x |

`flac` and `wav16 mono` are bit-identical to each other, and they score the
same as Opus. So this is not lossy-codec damage: the only difference between
the reference path and the test path is that the test rounds the stereo->mono
downmix to int16 first. A perturbation of half a least-significant bit rewrites
a quarter of the transcripts, because one different token early cascades
through a long greedy generation.

Two consequences. **Send the original bytes** - any re-encode costs ~20% of
content-word agreement, and the codec you pick on top of that is second-order.
And **do not expect transcripts to be reproducible across pipeline changes**;
compare aggregates, not strings. `bench/codec_probe.py` re-runs the comparison.

## Robustness

An adversarial review (four independent reviewers, each finding then handed to a
separate agent whose job was to refute it) produced 31 candidates, 17 confirmed.
The ones worth knowing about, all fixed:

* **An empty `VAST_LABEL_PREFIX` disarmed the only guard on `destroy`.**
  `"anything".startswith("")` is True, so every instance on the account matched.
  `fleet.py` now refuses to run without one.
* **A dead SGLang replica attracted every request.** `_pick` chose purely by
  inflight, and a replica refusing connections returns to zero inflight
  instantly - so a box that lost one GPU failed nearly every request instead of
  serving at half capacity. Both `_pick` and the gateway's `acquire` now consider
  health, not just load. This is the same shape as the retry bug found in
  testing; it existed at two layers.
* **One dead preparation subprocess bricked a worker for ever.** A
  `ProcessPoolExecutor` is permanently unusable after any child dies (verified:
  3/3 later submits raise), `_pool` was never rebuilt, and `/health` never
  exercised it - so the box answered 500 to everything while advertising itself
  ready. It now rebuilds the pool and counts the event.
* **`heal` could destroy a box on one failed probe, and could restart a
  bootstrap already in progress** - on a 10-minute cron a cold box compiling
  kernels would be killed and restarted for ever, never finishing. It now
  requires consecutive strikes, never destroys the last instance, and leaves a
  running bootstrap alone.
* **A discovery blip reset in-flight counts.** `Pool.sync` rebuilt `Worker`
  objects, so a momentary vast.ai API hiccup made a busy box look idle and the
  gateway piled a second load onto it.

## Three bugs this had to work around

Each is patched idempotently at bootstrap, and each is a hard failure without the
patch. All verified against `lmsysorg/sglang:v0.5.19-cu129`.

1. **`google/gemma-4-12B-it-qat-w4a16-ct` ships an incomplete `audio_config`.**
   The QAT export dropped `hidden_size`, `output_proj_dims` and
   `audio_samples_per_token` (all 640 in the bf16 release). The audio projection
   is then built as `Linear(1536→3840)` and loading dies with
   `Attempted to load weight torch.Size([3840, 640]) into parameter torch.Size([3840, 1536])`.
   → `deploy/patch_config.py`

2. **SGLang's `Gemma4UnifiedForConditionalGeneration` never sets
   `lm_head_is_tied`.** It copied the parent's lm_head block minus that one line,
   and the inherited `forward()` reads it. The server loads, allocates KV, opens
   its port — and fails *every* request with `AttributeError`.
   → `deploy/patch_sglang.py`

3. **The first request on a new box triggers a 15–30 minute nvcc compile.**
   SGLang JIT-builds the Marlin w4a16 kernels for the local SM architecture;
   `cicc` is single-threaded. Two separate deadlines fire during it — the 300s
   scheduler watchdog and a hard-coded 600s startup-warmup read timeout — and both
   kill the server *before* the compile is cached, so a cold box loops forever.
   → cold boxes start with `--skip-server-warmup` and a 2400s watchdog, get a
   warmup request with no deadline, then restart into production settings.

   The result depends only on the SM architecture, so it is compiled **once per
   arch**: `fleet.py jitcache` pulls the tarball to `deploy/jitcache/smXX.tar.gz`
   and `deploy` ships it to every later box, which then starts in ~3 minutes.

Also worth knowing:

* Gemma-4 in SGLang accepts only `triton` or `trtllm_mha` attention — not
  flashinfer. On Ada/Ampere that means `--attention-backend triton`.
* Decode CUDA graphs are worth ~4x (90 → 400+ tok/s) and capture in 4 seconds
  once the kernels are cached. The apparent "capture hang" on a cold box is the
  nvcc compile, not the capture.
* `pkill -f sglang.launch_server` leaves `sglang::scheduler` alive holding 20 GB;
  a restart then OOMs against its own orphan.
* vast boxes report the **host's** core count, so `os.cpu_count()` said 126 on a
  15-core rental. The worker reads the cgroup quota instead.

## Configuration

Worker (`transcriber/worker.py`):

| env | default | what it does |
|---|---|---|
| `MAX_SILENCE_SEC` | `2.0` | cap on any silent stretch; `off` disables |
| `MAX_CHUNK_SEC` | `29.0` | audio part length; model hard limit is 30.0 |
| `MAX_TOTAL_SEC` | `360` | recordings longer than this are cut |
| `MAX_INFLIGHT` | `96` | calls allowed inside the box at once |
| `MAX_FETCHES` | `24` | concurrent pulls from the recording store |
| `CPU_WORKERS` | cgroup-derived | ffmpeg + VAD threads |
| `ENABLE_THINKING` | `0` | Gemma's reasoning mode; costs tokens, no ASR benefit |
| `SGLANG_BASE_URL` | `http://127.0.0.1:30000` | |

Gateway: `VAST_API_KEY`, `VAST_LABEL_PREFIX`, `WORKERS`, `API_KEY`,
`MAX_TRIES`, `QUEUE_SLACK`.

## Benchmarking

```bash
bench/prefetch.py --out /workspace/audio -n 300   # cache real recordings once
bench/bench.py --audio-dir /workspace/audio -n 200 -c 32   # bytes path
bench/audio_probe.py bench/sample600.tsv          # VAD/chunking only, no GPU
```

The sample is not in the repo: it points at real calls. Make your own, tab-separated with a header line:
`duration`, `url`, `title`.

`bench/bench.py` reports sustained calls/s, x-realtime, token rates, the latency
distribution, and two reference-free quality proxies: agreement with the
production `[VOICEMAIL DETECTED]` label, and CUSTOMER-turn recall by duration
bucket.
