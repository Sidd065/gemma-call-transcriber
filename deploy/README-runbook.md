# Runbook

## Bring the fleet up from nothing

```bash
export VAST_LABEL_PREFIX=gemma-tx          # every destructive path filters on this
export WORKER_IMAGE=lmsysorg/sglang:v0.5.19-cu129   # must match deploy/jitcache/*

./deploy/fleet.py up --gpu RTX_3090 --max-price 0.24 -n 3
# wait for `status` to show `running` (image pull, 5-20 min depending on the host)
./deploy/fleet.py status
./deploy/fleet.py deploy                    # pushes code + kernel cache, bootstraps
./deploy/fleet.py logs --file bootstrap.log --tail 20
./deploy/fleet.py status                    # each worker should read `ready`
```

With a matching kernel cache in `deploy/jitcache/`, bootstrap takes ~2 minutes
per box. Without one (a new SM architecture, or a different CUDA/SGLang image),
the first box compiles for 15-30 minutes; afterwards:

```bash
./deploy/fleet.py jitcache                  # pull the built kernels for reuse
```

## Gateway

Run it wherever the callers are - their GCP host, or any always-on box. It only
needs outbound HTTP to the workers and to the vast.ai API.

```bash
export VAST_API_KEY=...  VAST_LABEL_PREFIX=gemma-tx  API_KEY=<shared secret>
uvicorn transcriber.gateway:app --host 0.0.0.0 --port 8080
```

Workers are discovered from the vast.ai API every 45s, so a healed or scaled
fleet needs no gateway restart. `WORKERS=http://a:8000,http://b:8000` pins a
static list instead (and can be combined with discovery).

## Day-to-day

| symptom | check | fix |
|---|---|---|
| gateway returns 503 | `curl $GW/health` -> `healthy_workers: 0` | `fleet.py status`, then `fleet.py heal -n 3` |
| gateway returns 429 | `curl $GW/stats` -> `shed` climbing | add workers: `fleet.py up -n 1 && fleet.py deploy` |
| one worker never becomes ready | `fleet.py logs --id <id> --file bootstrap.log` | usually a slow image pull; `heal` replaces it |
| worker ready but slow | `curl $W/stats` -> `prepare_ms` >> `infer_ms` | box is CPU-starved; destroy it and rent one with more `cpu_cores_effective` |
| transcripts truncated | `/stats`, `output_truncated` in responses | raise `TOKENS_PER_SPEECH_SECOND`, or leave it: they are repetition loops |

`fleet.py heal --gpu RTX_3090 --max-price 0.24 -n 3` destroys anything not
serving and refills to three. Run it from cron every 10 minutes and preemption
becomes invisible:

```cron
*/10 * * * * cd /opt/gemma-transcriber && VAST_LABEL_PREFIX=gemma-tx \
  ./deploy/fleet.py heal --gpu RTX_3090 --max-price 0.24 -n 3 >> /var/log/gemma-heal.log 2>&1
```

## Scaling

Throughput is linear in worker count - workers share nothing. `deploy/sizing.py`
turns a measured per-worker rate into a fleet size and a bill:

```bash
./deploy/sizing.py --calls-per-s 1.0 --price 0.15 --gpu RTX_3090 --peak-hours 10
```

## Cost control

* `fleet.py status` prints the hourly and monthly burn of the labelled fleet.
* `fleet.py down` destroys all of it.
* Interruptible (spot) instances are roughly half price: add `--bid_price` to
  `create` in `fleet.py`. With `heal` on a cron the preemptions are survivable,
  but expect a worker to vanish every few hours.
