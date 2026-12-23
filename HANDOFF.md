# Handoff

Written 2026-09-06, overnight. Everything below is measured unless it says
"estimated".

## What is running right now

*Updated 2026-12-23. The 2x 3090 this replaced (52061762) died on 2026-11-09 and nobody noticed for six
weeks: the caller only logged the failures. The caller has since
gained a Slack alert, the second address and FLAC, live since 2026-12-24.*

| instance | what | $/hr |
|---|---|---|
| `gemma-tx-prod` (67544726) | **the whole fleet** - 2x RTX 4090, Quebec, static IP, from template 691120, contract to August 2028 | 0.849 |

    direct    static IP, self-signed certificate (callers pin its SHA-256)
    fallback  Cloudflare tunnel `gemma-tx`, same gateway on the same box

The addresses are not written here because this repo is public. They are in `~/.config/gemma-tx/tx.env` on
the dev machine, and in the caller's `.env` as `TRANSCRIBER_URL` and `TRANSCRIBER_FALLBACK_URL`. Both need
`Authorization: Bearer <API_KEY>`. $20.87/day all-in with ~75 GB/day of FLAC inbound.

Measured on it with real calls of 22-23 December (mean 44 s), sent from the GCP host, no errors:

| calls in flight | 24 | 48 | **64** | 72 | 96 |
|---|---|---|---|---|---|
| hours of audio per hour | 224 | 303 | **341** | 339 | 295 |
| p50 / p99 latency, s | 3.8 / 17 | 5.3 / 26 | 6.1 / 27 | 7.0 / 30 | 11.0 / 33 |

The 64 column went entirely through the tunnel, so the fallback costs no throughput. The load is
1,900-2,600 hours of audio a day, all between 09:00 and 20:30 IST; at 341 even the busiest day is done as
it ends. A 2x 3090 (Czechia, $12.12/day all-in) was measured the same evening: 175 at 48 in flight and
no more at 64. That finishes an ordinary day by 22:30, the busiest just after midnight, and leaves nothing
for growth.

## How it stays up

`deploy/bootstrap.sh` starts everything and `deploy/watchdog.sh` keeps it up. Each of these was tested on
2026-12-23 by breaking it and touching nothing else:

| what broke | what happened |
|---|---|
| gateway, worker and tunnel killed together | back after 56 s, 50 s and 119 s |
| one GPU's model server killed | the other GPU kept serving; both back after 187 s, the last 42 of them with neither (the repair reloads both) |
| `vastai reboot instance` | same IP and port, serving again after 97 s |
| direct address unreachable | the caller moves to the tunnel at full speed by itself |
| container wiped (`vastai recycle`, tried on another box) | IP kept, **port changed**, secrets re-applied, disk empty: it clones this repo again and starts |

After a wipe the direct address has a new port: read it with `vastai show instance <id>` and update the
caller's `TRANSCRIBER_URL`. Until then calls go through the tunnel, and the caller says so in Slack.

### `GH_TOKEN` in the vast account: leave it there

This repo is public, so cloning it needs no token, and the expired one does no harm (tried on the live box,
2026-12-24). But the onstart inside the running box and the template predates that: with no `GH_TOKEN` set at
all, it refuses to fill an empty disk. `deploy/template_onstart.sh` no longer does, once the template has it.

### If a wiped box does not come back

`/workspace/onstart.log` says why. The box still has its secrets; if it only lacks this repo, copy it over
from any clone and start it the way vast would:

```bash
read -r IP PORT < <(vastai show instance 67544726 --raw | python3 -c \
  "import json,sys; i=json.load(sys.stdin); print(i['public_ipaddr'], i['ports']['22/tcp'][0]['HostPort'])")
git archive HEAD | ssh -p $PORT root@$IP 'mkdir -p /workspace/app && tar -C /workspace/app -xf - &&
  while IFS= read -r -d "" kv; do export "$kv"; done </proc/1/environ && bash /workspace/app/deploy/template_onstart.sh'
```

It serves again about three minutes later. The same two commands put a new version on a running box, with
that pause.

`deploy/supervise.py`, `deploy/deal_watch.py --swap` and `fleet.py heal` still exist, but **do not use them
to provision**: they rent through `fleet.create`, which does not use the template, so a box they create
gets the old two-line onstart and will not come back after a restart. Point `fleet.create` at the template
before relying on any of them again.

## The gateway and its secrets

The gateway runs on the box itself, in front of the worker, which has no auth of its own and listens on
loopback only. Everything specific to the box is instance-level env, given once at creation:

| env | what it does |
|---|---|
| `GATEWAY_PORT=8000` | puts the gateway on the public port; the worker moves to `WORKER_PORT` (8010) |
| `API_KEY` | the bearer token callers must send |
| `TLS_CERT_B64`, `TLS_KEY_B64` | certificate and key as base64 DER (key as `openssl ec -outform der` writes it); the gateway then serves HTTPS |
| `CF_TUNNEL_TOKEN` | token of a remotely managed Cloudflare tunnel whose ingress points at `https://127.0.0.1:8000`, no TLS verification |

Without `GATEWAY_PORT` and `API_KEY` a box comes up the old way: worker on the public port, no auth.
bootstrap.sh keeps root-only copies in `/workspace` because an ssh session does not see that env.

Use a new set for every box, and never run two boxes on one tunnel: Cloudflare would split calls between them.

## Redeploying from scratch

The whole service is in a public repo, `Sidd065/gemma-call-transcriber`, and
a vast.ai template clones it on boot. Keep it free of anything about production:
no recording links, transcripts, addresses or keys. **Deploy from the template, not with
`fleet.py deploy`** - only the template sets up the self-healing onstart below.

    template id: 691120  (stable)
    hash_id:     304e2246afdd0a43924e4a3a4ffa8785  (changes on every edit - use the id to find it)

    ./deploy/tco.py --min-days 60           # pick an offer, ranked all-in; add static_ip=true
    vastai create instance <offer_id> \
      --template_hash 304e2246afdd0a43924e4a3a4ffa8785 --label gemma-tx-prod --disk 40 \
      --env "-p 8000:8000 -e HF_HOME=/workspace/hf -e HF_HUB_ENABLE_HF_TRANSFER=1 -e GATEWAY_PORT=8000 -e WORKER_PORT=8010 \
             -e API_KEY=... -e TLS_CERT_B64=... -e TLS_KEY_B64=... -e CF_TUNNEL_TOKEN=..."

**Vet the host before any recording goes to it** - see "Vet the host" in VASTAI-CLI.md. The first box
rented on 2026-12-23 was not where it said it was.

Pass `--disk 40` explicitly. Only offers with compute capability 8.0+ work (the
w4a16 weights run on Marlin kernels): a 22 GB-modded RTX 2080 Ti or a Quadro
RTX 8000 will look like a bargain in `tco.py` and then fail to serve.

Beware the vast console's "readme hash": it sits next to the template and looks
exactly like a template hash, but `vastai` will not find a template by it.

If the repo ever goes private again, GitHub access comes from the vast account
env var `GH_TOKEN` (`vastai show env-vars`), which vast injects into every
container it starts. It is deliberately not in the template - a template's env is
readable from every instance created from it.

**The onstart (`deploy/template_onstart.sh`) runs on every container start**,
because a restart is when this broke: on 2026-09-22 the host rebooted and vast
handed back a container with an *empty* disk - code, weights, pip packages, all
gone - and the old onstart only created two directories. Now:

| on container start | what happens |
|---|---|
| code on disk (ordinary restart) | update from GitHub if it can, then start it. Never needs GitHub or the token, so a rotated token cannot turn a restart into an outage |
| empty disk (first boot, host wipe) | clone, re-download the weights, start |
| empty disk and the clone fails five times | `FATAL` in `/workspace/onstart.log` |

Edit `deploy/template_onstart.sh`, then re-pass **every** template field with
`vastai update template` (see below) - the template embeds a copy of it.

**Without a static IP both the IP and the port can change on a restart.** The
2026-09-22 restart gave the box a new address and port, which alone would have
broken the prod poller. With one,
only a rebuilt container changes the port (see "How it stays up").

Ready when `https://<ip>:<port for 8000>/health` returns `{"ready": true}`. A
cold box takes 10-40 minutes; `/workspace/onstart.log` says what the onstart
decided, `/workspace/logs/bootstrap.log` follows the model load.

**40 GB of disk, not 70.** Measured usage on a serving box is 12 GB (9.6 GB of
weights plus pip), and `bootstrap.sh` caps each log file at 64 MB. Without that
cap the logs grow 3 MB/hour - 21 GB over a nine-month rental - which is what the
old 70 GB was really paying for. The `disk_space>60` offer filter excludes
nothing (every GPU box has TB-scale disks; measured 22 qualifying 2x3090 offers
at every threshold from 25 to 110), it is just honest about what gets used.

**`vastai update template` replaces, it does not patch.** Updating only
`--disk_space` silently wiped the name, image, env and onstart script. Re-pass
every field. The same goes for `vastai update instance`, which additionally
requires `--image` and takes `--env` as JSON in the shape of `extra_env`.

`.env`, `SampleLoad.csv` and `*.tsv` are gitignored - the first holds a live
tunnel token, the others are production call-recording URLs. None is needed to
deploy.

## Three things to know before changing anything

0. **Short recordings are the dangerous case.** With little speech to work
   from, the model stops transcribing and composes a plausible sales call
   instead: 2.2 seconds of audio became 17 turns of an invented credit-card
   cashback script, including a fabricated date of birth. Three things hold it
   down, and all three matter - the caller skips recordings under 10s, the
   prompt tells the model that one turn is a complete answer, and
   `max_tokens_floor` is 128 rather than 400 so there is no room to invent in.
   Behind them `engine.transcribe` discards any transcript whose character or
   turn rate is impossible for the detected speech
   (`MAX_CHARS_PER_SPEECH_SEC`, default 60; honest transcripts measured over 94
   calls never exceeded 39, confabulations ran 148-464). Measured 4.5% -> 0%
   over 110 calls with zero regressions. **Do not raise the token floor back
   up** without re-running that comparison.
1. **Send the original samples.** The model is deterministic but chaotic with
   respect to its input: a re-encode that changes the samples at all changes a
   quarter of transcripts as much as 24 kbps Opus does, and costs ~20%
   content-word agreement. FLAC of the untouched stereo recording is safe, and is
   what the poller sends: what this service decodes from it is bit-identical to the
   WAV (80 of 80 recordings, 2026-12-23), in an eighth of the bytes.
2. **Bandwidth is a real line item - check `inet_down_cost` before renting.**
   The recordings are uncompressed WAV at ~510 kbps (measured over 30 live
   recordings: 62 KB per second of call). At 100k calls/day averaging 55.5s that
   is **354 GB/day inbound**. Vast bills that per GB and hosts price it 20x
   apart, so the hourly rate alone is a misleading way to shop:

   | box | GPU $/hr | disk $/hr | rent $/day | inbound $/day | **all-in $/day** |
   |---|---|---|---|---|---|
   | 50026044 Quebec (in use) | 0.267 | 0.019 | 6.87 | 0.46 | **7.33** |
   | 49982050 Macao (retired) | 0.227 | 0.033 | 6.24 | 0.94 | **7.18** |
   | 48402310 Estonia | 0.269 | 0.019 | 6.91 | **9.21** | **16.12** |

   Two traps, both of which cost real money to learn:

   * **Bandwidth.** The Estonia box is 3% more per hour and 2.2x the total bill.
   * **Disk.** An *offer's* `dph_total` is the GPU rate alone; a *running
     instance's* `dph_total` is GPU + disk. Comparing the two directly makes
     every offer look ~$0.02/hr cheaper than it will actually bill. Disk is
     `storage_cost * WORKER_DISK_GB / 720` per hour ($/GB over a 720-hour
     month), verified against two live instances.

   `deploy/tco.py` accounts for both and is the one to use. Rank on **$ per
   1,000 transcripts**, not $/day: the Quebec box bills 2% more per day than the
   Macao one it replaced but is 15% faster, so it is 11% cheaper per transcript
   ($0.0259 vs $0.0292 per 1,000, both measured end-to-end at concurrency 48).

   Compressing to 24 kbps Opus would cut the 354 GB to 10.5 GB, but see (1):
   it saves only ~$13/month and costs transcript quality. Not worth it. Buy
   cheap bandwidth instead of degrading the audio.
3. **Silence capping is doing the heavy lifting.** `MAX_SILENCE_SEC=2.0` halves the
   audio sent and is worth +58% throughput. Turning it off costs money *and*
   quality.
4. **The docker image and the kernel cache must agree.** The cache is keyed by
   (SM architecture, CUDA version, SGLang version), because kernels built by one
   nvcc must not be dropped into a different CUDA runtime. `deploy/jitcache/`
   holds sm86 (3090) and sm89 (4090) for **`sglang:v0.5.19-cu129`**, which is
   why that is the default `WORKER_IMAGE`. Point it at a cu130 image and the
   first box of each architecture compiles for 15-30 minutes of paid GPU time
   before it serves anything - `fleet.py up` warns when it is about to do that.
   After any such compile, run `deploy/fleet.py jitcache` to collect the result.

## What has been proven, not just written

* **46-minute soak at the real arrival rate** (1.157 calls/s): 3,200 calls, zero
  failures, p50 3.0s / p90 7.4s, no queue growth.
* **Failover**: a worker killed mid-request had its calls retried elsewhere with
  no user-visible failure; a deliberately dead worker is excluded on health check.
* **Heal**: a healthy box was destroyed to simulate a host vanishing.
  `fleet.py heal` detected the shortfall, rented a replacement, bootstrapped it,
  and it was serving **57 seconds** after the bootstrap started (warm cache).
* **Bad input**: corrupt bytes -> 422, empty body -> 400, bad JSON -> 400,
  unreachable URL -> 502. The worker stays healthy throughout.
* **Multi-GPU**: both replicas serve, split 50/50 at production concurrency.
* **Code review**: 31 candidate defects from four independent reviewers, 17
  confirmed after adversarial verification, all fixed and re-verified
  (60/60 calls clean, zero retries). See the Robustness section of README.md.

## Rebuilding from scratch

```bash
export VAST_LABEL_PREFIX=gemma-tx
export WORKER_IMAGE=lmsysorg/sglang:v0.5.19-cu129   # must match deploy/jitcache/*
deploy/market.py                      # cheapest box per 1,000 transcripts, right now
deploy/fleet.py up --gpu RTX_3090 --max-price 0.30 -n 1
deploy/fleet.py deploy
deploy/fleet.py status                # wait for `ready`
```

See `README.md` for the design and `deploy/README-runbook.md` for operations.
