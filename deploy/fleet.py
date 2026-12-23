#!/usr/bin/env python3
"""Provision, bootstrap, monitor and tear down the vast.ai worker fleet.

Every instance this creates carries a label starting with LABEL_PREFIX, and
every destructive path filters on that prefix - the account has unrelated
instances on it and this must never touch them.

  ./fleet.py search  --gpu RTX_3090 --max-price 0.22
  ./fleet.py up      --n 3 --gpu RTX_3090 --max-price 0.22
  ./fleet.py deploy                       # copy code + bootstrap every box
  ./fleet.py status
  ./fleet.py heal    --gpu RTX_3090 --max-price 0.22
  ./fleet.py down
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LABEL_PREFIX = os.getenv("VAST_LABEL_PREFIX", "gemma-tx").strip()
if not LABEL_PREFIX:
    # This prefix is the ONLY thing standing between `down`/`heal` and every
    # other instance on the account - and `"anything".startswith("")` is True.
    # An empty value must never be treated as "match nothing"; refuse to run.
    sys.exit("VAST_LABEL_PREFIX is empty. It is the only guard preventing this "
             "tool from destroying unrelated instances on the account. Set it.")
# The image and the kernel cache in deploy/jitcache must agree: the cache is
# keyed by (SM arch, CUDA version, SGLang version), so a cu130 box cannot use a
# cu129 cache and will sit compiling for 15-30 minutes instead. cu130 is the
# smaller pull (15.1 GB vs 18.6) and is worth switching to once its cache
# exists - build it once, run `fleet.py jitcache`, then change this default.
IMAGE = os.getenv("WORKER_IMAGE", "lmsysorg/sglang:v0.5.19-cu129")
DISK_GB = int(os.getenv("WORKER_DISK_GB", "70"))
WORKER_PORT = int(os.getenv("WORKER_PORT", "8000"))
SGLANG_PORT = int(os.getenv("SGLANG_PORT", "30000"))
MIN_CPU_CORES = int(os.getenv("MIN_CPU_CORES", "12"))
# vast quirk: `cpu_ram` is GB when you filter on it, MB when it comes back.
MIN_CPU_RAM_GB = int(os.getenv("MIN_CPU_RAM_GB", "32"))
# 8.8 GB of w4a16 weights + ~11 GB of KV pool + CUDA graphs. A 20 GB card is
# already tight; anything smaller cannot hold the model at all, and vast will
# happily sell you an 11 GB 2080 Ti that looks like a bargain per dlperf.
MIN_GPU_RAM_GB = int(os.getenv("MIN_GPU_RAM_GB", "22"))
SSH_OPTS = ["-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=20",
            "-o", "ServerAliveInterval=20"]


def sh(cmd: list[str], timeout: int = 300, check: bool = True,
       stdin: str | None = None) -> str:
    p = subprocess.run(cmd, capture_output=True, timeout=timeout, text=True,
                       input=stdin)
    if check and p.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[:4])}... failed ({p.returncode}): "
                           f"{p.stderr.strip()[-500:]}")
    return p.stdout


def vast(*args: str, timeout: int = 180) -> object:
    # `vastai destroy instance` asks "are you sure? [y/N]" on stdin even with
    # --raw. Unattended (cron, the deal watcher) that blocks until the timeout
    # and the instance is never destroyed, so answer it up front.
    out = sh(["vastai", *args, "--raw"], timeout=timeout, stdin="y\n")
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        return out


# --------------------------------------------------------------------------- #
# offers
# --------------------------------------------------------------------------- #
def search(gpu: str, max_price: float, n: int = 20, extra: str = "") -> list[dict]:
    # cpu_cores_effective and cpu_ram matter as much as the GPU here: every
    # call is decoded and VAD-segmented on the CPU before it reaches the model,
    # and a 4090 sold with a 4-core slice starves on preparation.
    q = (f"gpu_name={gpu} num_gpus=1 rentable=true verified=true "
         f"reliability>0.98 disk_space>{DISK_GB + 30} cuda_max_good>=13.0 "
         f"inet_down>300 gpu_ram>={MIN_GPU_RAM_GB} "
         f"cpu_cores_effective>={MIN_CPU_CORES} "
         f"cpu_ram>{MIN_CPU_RAM_GB} dph_total<{max_price} {extra}").strip()
    offers = vast("search", "offers", q, "-o", "dph+")
    if not isinstance(offers, list):
        return []
    # Prefer fast disks and links: model pull and image extract dominate the
    # time from rent to first token, and a slow box costs the same per hour.
    offers.sort(key=lambda o: o["dph_total"]
                - 0.00003 * min(o.get("inet_down") or 0, 3000)
                - 0.000004 * min(o.get("disk_bw") or 0, 6000))
    return offers[:n]


# Measured end-to-end on the identical 200-call sample, production config, as
# calls/second for ONE GPU. Not raw model speed: a call is fetched, decoded and
# VAD-segmented on the CPU before the GPU sees it, which is why
# `cpu_cores_effective` is weighted alongside the card below.
#
# The per-GPU rate is a range, not a point. A 3090 measured 1.29 at 16 concurrent
# on a 24-core box and 1.57 at 16-per-GPU on a 26-core two-GPU box, because
# preparation and SGLang's own audio feature extraction share those cores. 1.40
# is the middle of that range and what the sizing below assumes; measure the
# specific box with deploy/final_bench.sh before committing a fleet to it.
MEASURED_CALLS_PER_S = {
    "RTX 3090": 1.40,
    "RTX 4090": 1.87,
}
# Everything else is estimated from vast's own dlperf benchmark, scaled through
# the two cards above. Treat it as a shortlist, then measure before committing:
#   fleet.py up --gpu <name> -n 1 && fleet.py deploy
#   ssh in and run deploy/final_bench.sh
DLPERF_REFERENCE = {"RTX 3090": 46.0, "RTX 4090": 98.5}


def estimate_calls_per_s(offer: dict) -> tuple[float, bool]:
    """(calls/s for one GPU of this offer, whether it was measured)."""
    name = offer.get("gpu_name") or ""
    if name in MEASURED_CALLS_PER_S:
        rate = MEASURED_CALLS_PER_S[name]
        measured = True
    else:
        dl = (offer.get("dlperf") or 0) / max(1, offer.get("num_gpus") or 1)
        # Fit through the two measured points, sub-linear because the CPU-bound
        # half of the pipeline does not get faster with a bigger card.
        lo_d, hi_d = DLPERF_REFERENCE["RTX 3090"], DLPERF_REFERENCE["RTX 4090"]
        lo_r, hi_r = MEASURED_CALLS_PER_S["RTX 3090"], MEASURED_CALLS_PER_S["RTX 4090"]
        if dl <= 0:
            return 0.0, False
        frac = (dl - lo_d) / (hi_d - lo_d)
        rate = max(0.25, lo_r + frac * (hi_r - lo_r) * (0.6 if frac > 1 else 1.0))
        measured = False
    # Preparation costs ~0.45 CPU-seconds per call and runs in subprocesses, so
    # a GPU needs roughly one core of preparation plus headroom for SGLang's own
    # audio feature extraction. Below ~6 usable cores per GPU the card starves.
    cores_per_gpu = (offer.get("cpu_cores_effective") or 0) / max(1, offer.get("num_gpus") or 1)
    return rate * min(1.0, cores_per_gpu / 6.0), measured


def cmd_value(a) -> None:
    """Rank every GPU type by cost per 1,000 transcripts."""
    gpus = (a.gpus.split(",") if a.gpus else
            ["RTX_3090", "RTX_4090", "RTX_5090", "RTX_A5000", "RTX_A6000",
             "L40S", "A100_PCIE", "A100_SXM4", "RTX_4000Ada", "RTX_A4500",
             "L4", "A40", "RTX_2080_Ti", "RTX_3090_Ti"])
    rows = []
    for g in gpus:
        for o in search(g, a.max_price, n=3, extra=f"num_gpus<={a.max_gpus}"):
            n = o.get("num_gpus") or 1
            rate, measured = estimate_calls_per_s(o)
            if rate <= 0:
                continue
            box_rate = rate * n
            usd_per_1k = 1000 * o["dph_total"] / (box_rate * 3600)
            rows.append((usd_per_1k, box_rate, measured, o))
    rows.sort(key=lambda r: r[0])
    print(f"{'$/1k':>7} {'calls/s':>8} {'/day':>9} {'$/hr':>7} {'gpu':>16} {'n':>2} "
          f"{'cpu/gpu':>8} {'src':>5}  id")
    for usd, rate, measured, o in rows[:a.n]:
        n = o.get("num_gpus") or 1
        print(f"{usd:7.3f} {rate:8.2f} {rate*86400:9,.0f} {o['dph_total']:7.3f} "
              f"{o['gpu_name']:>16} {n:2d} "
              f"{(o.get('cpu_cores_effective') or 0)/n:8.1f} "
              f"{'meas' if measured else 'est':>5}  {o['id']}")
    print("\n'est' rows are extrapolated from vast's dlperf; measure before committing.")


def cmd_search(a) -> None:
    for o in search(a.gpu, a.max_price, a.n):
        print(f"id={o['id']:<10} ${o['dph_total']:.3f}/hr vram={o['gpu_ram']/1024:.0f}GB "
              f"net={o['inet_down']:.0f}Mbps disk={o['disk_space']:.0f}GB "
              f"dbw={o.get('disk_bw', 0):.0f} cpu={o['cpu_cores_effective']:.0f}c/"
              f"{o['cpu_ram']/1024:.0f}GB rel={o['reliability']:.4f} {o['geolocation']}")


# --------------------------------------------------------------------------- #
# instances
# --------------------------------------------------------------------------- #
def ours() -> list[dict]:
    """Only instances this tool created. Everything destructive filters on this."""
    data = vast("show", "instances")
    if not isinstance(data, list):
        return []
    return [i for i in data
            if LABEL_PREFIX and str(i.get("label") or "").startswith(LABEL_PREFIX)]


def endpoint(inst: dict, port: int) -> str | None:
    mapped = (inst.get("ports") or {}).get(f"{port}/tcp") or []
    ip = inst.get("public_ipaddr")
    host_port = next((m["HostPort"] for m in mapped if m.get("HostIp") == "0.0.0.0"),
                     mapped[0]["HostPort"] if mapped else None)
    if not ip or not host_port:
        return None
    return f"http://{ip.strip()}:{host_port}"


def create(offer_id: int, label: str, env_extra: str = "") -> dict:
    env = (f"-p {WORKER_PORT}:{WORKER_PORT} -p {SGLANG_PORT}:{SGLANG_PORT} "
           f"-e HF_HOME=/workspace/hf -e HF_HUB_ENABLE_HF_TRANSFER=1 "
           f"-e WORKER_NAME={label} {env_extra}").strip()
    out = vast("create", "instance", str(offer_id), "--image", IMAGE,
               "--disk", str(DISK_GB), "--ssh", "--direct",
               "--env", env, "--label", label,
               "--onstart-cmd",
               "env >> /etc/environment; mkdir -p /workspace/app /workspace/logs")
    return out if isinstance(out, dict) else {"raw": out}


def _warn_cache_mismatch() -> None:
    """A cold box costs 15-30 minutes of paid GPU time compiling kernels. If the
    image about to be rented has no matching cache, say so before renting."""
    tag = IMAGE.rsplit(":", 1)[-1]
    cuda = "cu129" if "cu129" in tag else ("cu130" if "cu130" in tag else "cu130")
    have = sorted(f.name for f in (ROOT / "deploy" / "jitcache").glob("*.tar.gz"))
    if not any(cuda in h for h in have):
        print(f"NOTE: no kernel cache for {cuda} in deploy/jitcache "
              f"(have: {have or 'none'}). The first box of each GPU architecture "
              f"will compile for 15-30 minutes; run `fleet.py jitcache` afterwards "
              f"to make later boxes start in ~2 minutes.", file=sys.stderr)


def cmd_up(a) -> None:
    _warn_cache_mismatch()
    offers = search(a.gpu, a.max_price, n=a.n * 4)
    if len(offers) < a.n:
        print(f"only {len(offers)} offers under ${a.max_price}/hr for {a.gpu}",
              file=sys.stderr)
    made, used_hosts = [], {i.get("host_id") for i in ours()}
    for o in offers:
        if len(made) >= a.n:
            break
        # Spreading across hosts keeps one bad machine from taking the fleet.
        if o.get("host_id") in used_hosts and not a.allow_same_host:
            continue
        label = f"{LABEL_PREFIX}-{a.gpu.lower().replace('_','')}-{int(time.time()) % 100000}-{len(made)}"
        try:
            r = create(o["id"], label)
        except Exception as e:
            print(f"  offer {o['id']}: {e}", file=sys.stderr)
            continue
        if r.get("success"):
            made.append((r["new_contract"], label, o["dph_total"]))
            used_hosts.add(o.get("host_id"))
            print(f"created {r['new_contract']} {label} ${o['dph_total']:.3f}/hr")
        else:
            print(f"  offer {o['id']}: {r}", file=sys.stderr)
    print(f"\n{len(made)} instances, "
          f"${sum(m[2] for m in made):.3f}/hr = ${sum(m[2] for m in made)*24:.2f}/day")


def cmd_status(a) -> None:
    insts = ours()
    if not insts:
        print("no fleet instances")
        return
    total = 0.0
    for i in insts:
        total += i.get("dph_total") or 0
        url = endpoint(i, WORKER_PORT)
        health = str(i.get("status_msg") or "")[:38]
        if url and i.get("actual_status") == "running":
            try:
                import urllib.request
                with urllib.request.urlopen(f"{url}/health", timeout=6) as r:
                    b = json.loads(r.read())
                    health = f"ready inflight={b.get('inflight')}/{b.get('capacity')}"
            except Exception as e:
                health = f"down ({type(e).__name__})"
        # Fields are None while an instance is still being scheduled.
        print(f"{i['id']:<10} {str(i.get('label') or '-'):<30} "
              f"{str(i.get('gpu_name') or '?'):<10} "
              f"${(i.get('dph_total') or 0):.3f} "
              f"{str(i.get('actual_status') or 'pending'):<10} "
              f"{url or 'no-port':<32}  {health}")
    print(f"\n{len(insts)} instances  ${total:.3f}/hr  ${total*24:.2f}/day  "
          f"${total*24*30:.0f}/mo")


def cmd_urls(a) -> None:
    print(",".join(u for u in (endpoint(i, WORKER_PORT) for i in ours()
                               if i.get("actual_status") == "running") if u))


def cmd_down(a) -> None:
    insts = ours()
    if a.id:
        insts = [i for i in insts if str(i["id"]) in a.id.split(",")]
    if not insts:
        print("nothing to destroy")
        return
    for i in insts:
        print(f"destroying {i['id']} {i.get('label')}")
        try:
            print("  ", vast("destroy", "instance", str(i["id"])))
        except Exception as e:
            print("  failed:", e, file=sys.stderr)


# --------------------------------------------------------------------------- #
# deploy
# --------------------------------------------------------------------------- #
def ssh_target(inst_id: int) -> tuple[str, str]:
    url = sh(["vastai", "ssh-url", str(inst_id)], timeout=90).strip()
    # ssh://root@ssh5.vast.ai:12345
    rest = url.split("://", 1)[1]
    hostpart, port = rest.rsplit(":", 1)
    return hostpart, port


def _tunnel_token() -> str | None:
    """CLOUDFLARE_TUNNEL_TOKEN from .env, if present."""
    f = ROOT / ".env"
    if not f.exists():
        return None
    for line in f.read_text().splitlines():
        k, _, v = line.partition("=")
        if k.strip() == "CLOUDFLARE_TUNNEL_TOKEN" and v.strip():
            return v.strip().strip("'\"")
    return None


def deploy_one(inst: dict, env: dict[str, str], skip_code: bool = False) -> str:
    iid, label = inst["id"], inst.get("label")
    try:
        host, port = ssh_target(iid)
    except Exception as e:
        return f"{iid} {label}: no ssh url ({e})"
    ssh = ["ssh", *SSH_OPTS, "-p", port, host]
    try:
        if not skip_code:
            sh(ssh + ["mkdir -p /workspace/app /workspace/logs"], timeout=120)
            # Ship only the kernel cache this box can use. The uplink is the
            # slow part of a deploy and every architecture's cache is ~8 MB.
            arch = sh(ssh + ["python3 -c \"import torch;a,b=torch.cuda.get_device_capability();print(f'sm{a}{b}')\" 2>/dev/null"],
                      timeout=120, check=False).strip() or "sm00"
            excludes = [f"--exclude=jitcache/{f.name}"
                        for f in (ROOT / "deploy" / "jitcache").glob("*.tar.gz")
                        if not f.name.startswith(arch)]
            tar = subprocess.run(
                # bench/ rides along so a freshly rented box can be measured
                # in place with deploy/final_bench.sh; it is ~90 KB.
                ["tar", "-C", str(ROOT), *excludes, "--exclude=bench/results",
                 "--exclude=__pycache__", "-czf", "-",
                 "transcriber", "deploy", "bench"],
                capture_output=True, check=True, timeout=120)
            p = subprocess.run(ssh + ["tar -C /workspace/app -xzf -"],
                               input=tar.stdout, capture_output=True, timeout=300)
            if p.returncode != 0:
                return f"{iid} {label}: code push failed: {p.stderr.decode()[-300:]}"
        # The tunnel token goes over stdin into a root-only file. Passing it in
        # the command line would expose it in `ps` on a shared host.
        token = _tunnel_token() if os.getenv("ENABLE_TUNNEL") == "1" else None
        if token:
            p = subprocess.run(ssh + ["umask 077; cat > /workspace/.tunnel_token"],
                               input=token.encode(), capture_output=True, timeout=90)
            if p.returncode != 0:
                return f"{iid} {label}: tunnel token push failed"

        envs = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
        if token:
            envs += " ENABLE_TUNNEL=1"               # a flag, never the secret
        p = subprocess.run(
            # setsid + closed stdio, or ssh waits on the child's pipe and the
            # client times out long before the bootstrap is done.
            ssh + [f"cd /workspace/app && {envs} setsid nohup bash deploy/bootstrap.sh "
                   f"</dev/null > /workspace/logs/bootstrap.log 2>&1 & disown; echo started"],
            capture_output=True, timeout=180, text=True)
        if p.returncode != 0:
            return f"{iid} {label}: bootstrap launch failed: {p.stderr[-300:]}"
        return f"{iid} {label}: bootstrap started"
    except Exception as e:
        return f"{iid} {label}: {type(e).__name__}: {e}"


def cmd_deploy(a) -> None:
    insts = [i for i in ours() if i.get("actual_status") == "running"]
    if a.id:
        insts = [i for i in insts if str(i["id"]) in a.id.split(",")]
    if not insts:
        print("no running fleet instances")
        return
    env = {k: v for k, v in (
        ("MODEL", a.model), ("MAX_RUNNING", str(a.max_running)),
        ("MEM_FRAC", str(a.mem_frac)), ("CTX", str(a.ctx)),
        ("MAX_INFLIGHT", str(a.max_inflight)),
        ("ENABLE_THINKING", "1" if a.thinking else "0"),
        ("MAX_SILENCE_SEC", a.max_silence_sec or ""),
        ("SGLANG_EXTRA", a.sglang_extra or ""),
        ("API_KEY", os.getenv("API_KEY", "")),
    ) if v not in ("", None)}
    with cf.ThreadPoolExecutor(max_workers=min(16, len(insts))) as ex:
        for line in ex.map(lambda i: deploy_one(i, env, a.skip_code), insts):
            print(line)
    print("\nbootstrap runs in the background (model pull ~10 min the first time).")
    print("Watch:  ./fleet.py logs --id <id>")


def cmd_logs(a) -> None:
    for i in ours():
        if a.id and str(i["id"]) not in a.id.split(","):
            continue
        try:
            host, port = ssh_target(i["id"])
            out = sh(["ssh", *SSH_OPTS, "-p", port, host,
                      f"tail -n {a.tail} /workspace/logs/{a.file} 2>&1"], timeout=90)
        except Exception as e:
            out = f"({e})"
        print(f"===== {i['id']} {i.get('label')} : {a.file} =====\n{out}")


STRIKE_FILE = Path(os.getenv("STRIKE_FILE", "/tmp/gemma-tx-strikes.json"))


def _apply_strikes(dead: list[tuple[dict, str]], needed: int
                   ) -> list[tuple[dict, str]]:
    """Only return instances that have failed `needed` consecutive heal runs."""
    try:
        counts = json.loads(STRIKE_FILE.read_text())
    except Exception:
        counts = {}
    failing = {str(i["id"]) for i, _ in dead}
    counts = {k: v for k, v in counts.items() if k in failing}
    for k in failing:
        counts[k] = counts.get(k, 0) + 1
    try:
        STRIKE_FILE.write_text(json.dumps(counts))
    except Exception:
        pass
    out = []
    for i, why in dead:
        n = counts.get(str(i["id"]), 1)
        if n >= needed:
            out.append((i, f"{why} ({n} consecutive checks)"))
        else:
            print(f"  {i['id']}: {why} - strike {n}/{needed}, leaving it alone")
    return out


def cmd_heal(a) -> None:
    """Destroy anything not serving, refill to --n, bootstrap what is waiting.

    Designed for a 10-minute cron: each pass converges the fleet a step. A
    replacement cannot be bootstrapped in the same pass that rents it - the box
    spends 15-40 minutes pulling its image first - so the deploy happens on a
    later pass, once it is actually up.
    """
    import urllib.request
    insts = ours()
    dead = []
    for i in insts:
        url = endpoint(i, WORKER_PORT)
        if i.get("actual_status") != "running":
            dead.append((i, f"status={i.get('actual_status')}"))
            continue
        if not url:
            dead.append((i, "no port mapping"))
            continue
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=8) as r:
                if not json.loads(r.read()).get("ready"):
                    dead.append((i, "not ready"))
        except Exception as e:
            age = time.time() - (i.get("start_date") or 0)
            if age > a.grace:
                dead.append((i, f"unreachable for {age/60:.0f}m: {type(e).__name__}"))
    # A single failed probe is not evidence a box is gone: the health endpoint
    # is briefly unreachable during a worker restart, and the vast API blips.
    # Require the failure to persist across `--strikes` consecutive runs, which
    # on a 10-minute cron means ~20-30 minutes of genuine downtime.
    dead = _apply_strikes(dead, a.strikes)

    alive = [i for i in insts if i not in [d for d, _ in dead]]
    if dead and not alive:
        print("refusing to destroy the last instance(s) - nothing would be left "
              "serving while a replacement pulls its image. Rent one first, "
              "or destroy by hand with `down --id`.", file=sys.stderr)
        dead = []

    for i, why in dead:
        print(f"destroying {i['id']} {i.get('label')}: {why}")
        try:
            vast("destroy", "instance", str(i["id"]))
        except Exception as e:
            print("  failed:", e, file=sys.stderr)
    remaining = len(insts) - len(dead)
    want = a.n if a.n else len(insts)
    if remaining < want:
        print(f"refilling {want - remaining}")
        cmd_up(argparse.Namespace(gpu=a.gpu, max_price=a.max_price,
                                  n=want - remaining, allow_same_host=False))

    # Renting a box is not the same as having a worker. A replacement spends
    # 15-40 minutes pulling its image before it can be bootstrapped at all, so
    # heal cannot deploy the box it just created - it deploys whatever is ready
    # for it on this pass, and on a 10-minute cron the fleet converges. Only
    # boxes that are running, have a port, and are NOT already serving are
    # touched, so a healthy worker is never restarted underneath live traffic.
    pending = []
    for i in ours():
        if i.get("actual_status") != "running":
            continue
        url = endpoint(i, WORKER_PORT)
        if not url:
            continue
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=8) as r:
                if json.loads(r.read()).get("ready"):
                    continue
        except Exception:
            pass
        # Never restart a bootstrap that is already running. A cold box spends
        # 15-30 minutes compiling kernels; on a 10-minute cron this pass would
        # otherwise kill and restart it every cycle, throwing the compile away
        # each time, and the box would never finish becoming ready.
        try:
            host, port = ssh_target(i["id"])
            busy = sh(["ssh", *SSH_OPTS, "-p", port, host,
                       "pgrep -f 'deploy[/]bootstrap' >/dev/null && echo BUSY || echo FREE"],
                      timeout=90, check=False).strip()
            if "BUSY" in busy:
                print(f"  {i['id']}: bootstrap already running, leaving it alone")
                continue
        except Exception:
            pass
        pending.append(i)

    if pending:
        ids = ",".join(str(i["id"]) for i in pending)
        print(f"bootstrapping {len(pending)} instance(s) that are up but not serving: {ids}")
        cmd_deploy(argparse.Namespace(
            id=ids, model="google/gemma-4-12B-it-qat-w4a16-ct",
            max_running=40, mem_frac=0.86, ctx=20480, max_inflight=96,
            thinking=False, max_silence_sec=None, sglang_extra=None,
            skip_code=False))


def cmd_jitcache(a) -> None:
    """Move the compiled sgl-kernel cache between boxes.

    --pull copies /workspace/jitcache-<arch>.tar.gz off a box that has already
    compiled; --push is implicit, `deploy` ships whatever is in deploy/jitcache.
    """
    dest = ROOT / "deploy" / "jitcache"
    dest.mkdir(parents=True, exist_ok=True)
    for i in ours():
        if a.id and str(i["id"]) not in a.id.split(","):
            continue
        try:
            host, port = ssh_target(i["id"])
            names = sh(["ssh", *SSH_OPTS, "-p", port, host,
                        "ls /workspace/jitcache-*.tar.gz 2>/dev/null"], timeout=60,
                       check=False).split()
            for remote in names:
                key = Path(remote).name.replace("jitcache-", "").replace(".tar.gz", "")
                local = dest / f"{key}.tar.gz"
                subprocess.run(["scp", *SSH_OPTS, "-P", port,
                                f"{host}:{remote}", str(local)],
                               check=True, timeout=300, capture_output=True)
                print(f"{i['id']}: {key} -> {local} "
                      f"({local.stat().st_size/1e6:.1f} MB)")
        except Exception as e:
            print(f"{i['id']}: {type(e).__name__}: {e}", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def gpu_args(p):
        p.add_argument("--gpu", default="RTX_3090")
        p.add_argument("--max-price", type=float, default=0.25)

    s = sub.add_parser("search"); gpu_args(s); s.add_argument("-n", type=int, default=20)
    s.set_defaults(fn=cmd_search)

    s = sub.add_parser("up"); gpu_args(s)
    s.add_argument("-n", type=int, required=True)
    s.add_argument("--allow-same-host", action="store_true")
    s.set_defaults(fn=cmd_up)

    s = sub.add_parser("deploy")
    s.add_argument("--id", default=None, help="comma-separated instance ids")
    s.add_argument("--model", default="google/gemma-4-12B-it-qat-w4a16-ct")
    s.add_argument("--max-running", type=int, default=48)
    s.add_argument("--mem-frac", type=float, default=0.88)
    s.add_argument("--ctx", type=int, default=20480)
    s.add_argument("--max-inflight", type=int, default=96)
    s.add_argument("--thinking", action="store_true")
    s.add_argument("--max-silence-sec", default=None)
    s.add_argument("--sglang-extra", default=None)
    s.add_argument("--skip-code", action="store_true")
    s.set_defaults(fn=cmd_deploy)

    s = sub.add_parser("value", help="rank GPU types by $ per 1,000 transcripts")
    s.add_argument("--max-price", type=float, default=1.20)
    s.add_argument("--max-gpus", type=int, default=4)
    s.add_argument("--gpus", default=None, help="comma-separated gpu_name list")
    s.add_argument("-n", type=int, default=15)
    s.set_defaults(fn=cmd_value)

    s = sub.add_parser("status"); s.set_defaults(fn=cmd_status)
    s = sub.add_parser("urls"); s.set_defaults(fn=cmd_urls)

    s = sub.add_parser("logs")
    s.add_argument("--id", default=None)
    s.add_argument("--file", default="bootstrap.log",
                   choices=["bootstrap.log", "sglang.log", "worker.log",
                            "pip.log", "download.log", "apt.log"])
    s.add_argument("--tail", type=int, default=40)
    s.set_defaults(fn=cmd_logs)

    s = sub.add_parser("heal"); gpu_args(s)
    s.add_argument("-n", type=int, default=0)
    s.add_argument("--grace", type=float, default=1800)
    s.add_argument("--strikes", type=int, default=2,
                   help="consecutive failed checks before destroying a box")
    s.set_defaults(fn=cmd_heal)

    s = sub.add_parser("jitcache")
    s.add_argument("--id", default=None)
    s.add_argument("--pull", action="store_true", default=True)
    s.set_defaults(fn=cmd_jitcache)

    s = sub.add_parser("down")
    s.add_argument("--id", default=None)
    s.set_defaults(fn=cmd_down)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
