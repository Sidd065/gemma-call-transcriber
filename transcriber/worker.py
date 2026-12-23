"""Transcription worker. One per GPU box, in front of a local SGLang server.

Accepts a recording three ways - a URL to fetch, raw bytes in the request body,
or a multipart file - and returns speaker-tagged turns. All of the CPU work
(fetch, ffmpeg decode, Silero VAD, chunk planning, WAV encode) happens here on
the box's otherwise-idle cores; the GPU only ever sees prepared audio parts.

Run:  uvicorn transcriber.worker:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import asyncio
import logging
import os
import time
import subprocess
from concurrent.futures import BrokenExecutor, ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from . import audio as A
from .engine import EngineError, GemmaEngine
from .schema import Transcript

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("worker")


def _env_int(k: str, d: int) -> int:
    try:
        return int(os.getenv(k, str(d)))
    except ValueError:
        return d


def _env_float(k: str, d: float) -> float:
    try:
        return float(os.getenv(k, str(d)))
    except ValueError:
        return d


# How many recordings may be inside the box at once. SGLang does its own
# batching; this only bounds host memory (each in-flight call holds a few MB of
# PCM plus its base64) and keeps the SGLang queue from growing without limit.
# Scales with the number of SGLang replicas, i.e. with GPUs on the box.
_N_REPLICAS = max(1, len([u for u in (os.getenv("SGLANG_BASE_URLS") or "").split(",")
                          if u.strip()]) or 1)
MAX_INFLIGHT = _env_int("MAX_INFLIGHT", 48 * _N_REPLICAS)
def _usable_cpus() -> int:
    """Cores this container may actually use.

    `os.cpu_count()` reports the host's cores - 126 on a vast box where the
    rental is a 16-core slice - so sizing the thread pool from it oversubscribes
    by 8x and turns a 150ms VAD into seconds. cgroup v2 publishes the real
    quota; fall back through v1 and affinity before trusting cpu_count.
    """
    for path, parse in (
        ("/sys/fs/cgroup/cpu.max",
         lambda t: None if t.split()[0] == "max"
         else int(t.split()[0]) / int(t.split()[1])),
        ("/sys/fs/cgroup/cpu/cpu.cfs_quota_us",
         lambda t: None if int(t) <= 0 else int(t) / 100_000),
    ):
        try:
            q = parse(Path(path).read_text().strip())
            if q and q >= 1:
                return int(q)
        except Exception:
            pass
    try:
        return len(os.sched_getaffinity(0))
    except Exception:
        return os.cpu_count() or 8


# Threads for ffmpeg + VAD; each holds its own Silero session (~2 MB).
CPU_CORES = _usable_cpus()
CPU_WORKERS = _env_int("CPU_WORKERS", min(32, max(4, CPU_CORES - 2)))
# Subprocesses that do the decoding and VAD. Each is a separate interpreter, so
# they do not share a GIL. Set to 0 to use threads instead.
PREP_PROCESSES = _env_int("PREP_PROCESSES", min(12, max(2, CPU_CORES // 2)))
FETCH_TIMEOUT = _env_float("FETCH_TIMEOUT", 60.0)
MAX_AUDIO_BYTES = _env_int("MAX_AUDIO_BYTES", 200 * 1024 * 1024)
MAX_TOTAL_SEC = _env_float("MAX_TOTAL_SEC", 360.0)
# Separate, smaller limit on concurrent pulls from the recording store. It is
# someone else's service and it rate-limits: a burst of 96 parallel GETs from
# one IP came back 403 in testing, while 16 was fine.
MAX_FETCHES = _env_int("MAX_FETCHES", 24)
FETCH_RETRIES = _env_int("FETCH_RETRIES", 3)
MAX_CHUNK_SEC = _env_float("MAX_CHUNK_SEC", A.DEFAULT_MAX_CHUNK_SEC)
# None disables silence compaction; a float caps every silent stretch at that
# many seconds. Audio costs 25 tokens/second whether or not anyone is speaking.
# Cap every silent stretch at this many seconds. Audio costs 25 tokens/second
# whether or not anyone is speaking, and on this corpus that is the difference
# between 1817s and 792s of prefill for the same fourteen calls: a fifth of the
# calls are ~120s of ring tone wrapped around ~8s of speech. Set to "off" to
# send the recording untouched.
_ms = os.getenv("MAX_SILENCE_SEC", "2.0").strip().lower()
MAX_SILENCE_SEC: float | None = None if _ms in ("", "off", "none") else float(_ms)
WORKER_NAME = os.getenv("WORKER_NAME") or os.getenv("HOSTNAME") or "worker"

_sem = asyncio.Semaphore(MAX_INFLIGHT)
_fetch_sem = asyncio.Semaphore(MAX_FETCHES)


def _prepare_job(raw: bytes, opts: dict) -> A.PreparedAudio:
    """Runs in a preparation subprocess. Module level so it can be pickled."""
    return A.prepare(
        raw,
        max_chunk_sec=opts.get("max_chunk_sec", MAX_CHUNK_SEC),
        max_total_sec=opts.get("max_total_sec", MAX_TOTAL_SEC),
        max_silence_sec=opts.get("max_silence_sec", MAX_SILENCE_SEC),
        use_vad=opts.get("use_vad", True),
    )


def _prep_init() -> None:
    """Load the VAD once per subprocess, not once per call."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        A._load_vad()
    except Exception:                      # a cold model download can race
        pass


def _make_pool():
    """Preparation runs in processes, not threads.

    Decoding and VAD look like CPU work that a thread pool should absorb, and
    they only cost ~0.45s of CPU per call - but Silero steps through a 30s
    recording 512 samples at a time in Python, so the loop holds the GIL
    between ONNX calls. Sixteen concurrent calls in one interpreter therefore
    queued behind each other and preparation latency reached 4.8s against 0.45s
    of actual work. Separate interpreters remove the contention; the cost is
    pickling a few MB of audio per call, which is nothing next to the GPU.
    """
    if PREP_PROCESSES > 0:
        try:
            return ProcessPoolExecutor(max_workers=PREP_PROCESSES,
                                       initializer=_prep_init)
        except Exception as e:
            logger.warning("process pool unavailable (%r), falling back to threads", e)
    return ThreadPoolExecutor(max_workers=CPU_WORKERS, thread_name_prefix="prep")


_pool = None
_pool_lock = asyncio.Lock()


async def _rebuild_pool() -> None:
    """Replace a broken preparation pool. Serialised so concurrent requests
    that all hit the same broken pool rebuild it once, not once each."""
    global _pool
    async with _pool_lock:
        probe = _pool
        try:
            probe.submit(int).result(timeout=10)
            return                       # someone else already fixed it
        except Exception:
            pass
        try:
            probe.shutdown(wait=False)
        except Exception:
            pass
        _pool = _make_pool()
        STATS["pool_rebuilds"] += 1
        logger.warning("preparation pool rebuilt (%d so far)",
                       STATS["pool_rebuilds"])

STATS = {"ok": 0, "failed": 0, "inflight": 0, "audio_seconds": 0.0,
         "completion_tokens": 0, "pool_rebuilds": 0, "started": time.time()}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pool
    _pool = _make_pool()
    app.state.engine = GemmaEngine()
    app.state.http = httpx.AsyncClient(
        timeout=httpx.Timeout(FETCH_TIMEOUT, connect=15.0),
        limits=httpx.Limits(max_connections=MAX_INFLIGHT * 2,
                            max_keepalive_connections=64),
        follow_redirects=True,
        headers={"User-Agent": "gemma-transcriber/1.0"},
    )
    # Warm every preparation subprocess so the first requests are not slower.
    loop = asyncio.get_running_loop()
    await asyncio.gather(*(loop.run_in_executor(_pool, _prep_warm)
                           for _ in range(max(1, PREP_PROCESSES))),
                         return_exceptions=True)
    logger.info("worker %s up: inflight=%d fetches=%d prep_procs=%d cpu=%d/%d chunk=%.1fs "
                "silence_cap=%s thinking=%s", WORKER_NAME, MAX_INFLIGHT,
                MAX_FETCHES, PREP_PROCESSES, CPU_WORKERS, CPU_CORES,
                MAX_CHUNK_SEC, MAX_SILENCE_SEC, app.state.engine.enable_thinking)
    yield
    await app.state.http.aclose()
    await app.state.engine.aclose()
    _pool.shutdown(wait=False, cancel_futures=True)


app = FastAPI(title="gemma-transcriber worker", lifespan=lifespan)


@app.exception_handler(Exception)
async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
    """Always answer JSON. A bare "Internal Server Error" body is useless in a
    caller's logs when 100k calls a day means someone will hit this."""
    logger.exception("unhandled error on %s", request.url.path)
    return JSONResponse({"detail": f"{type(exc).__name__}: {exc}"}, status_code=500)


async def _fetch(client: httpx.AsyncClient, url: str) -> bytes:
    """Pull a recording, retrying throttles and transient faults.

    4xx other than 408/429 are permanent (a deleted or mistyped recording), so
    they fail immediately rather than burning three round trips.
    """
    last = "unknown"
    for attempt in range(1, FETCH_RETRIES + 1):
        try:
            async with _fetch_sem, client.stream("GET", url) as r:
                if r.status_code == 200:
                    buf = bytearray()
                    async for part in r.aiter_bytes():
                        buf += part
                        if len(buf) > MAX_AUDIO_BYTES:
                            raise HTTPException(413, "recording exceeds MAX_AUDIO_BYTES")
                    if not buf:
                        raise RuntimeError("empty body")
                    return bytes(buf)
                last = f"HTTP {r.status_code}"
                if 400 <= r.status_code < 500 and r.status_code not in (408, 429):
                    # Permanent: a deleted or mistyped recording fails the same
                    # way on every worker, so it must not come back as a 5xx
                    # that the gateway retries around the whole fleet.
                    raise HTTPException(422, f"recording unavailable ({last}) for {url}")
        except HTTPException:
            raise
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
        if attempt < FETCH_RETRIES:
            await asyncio.sleep(0.75 * attempt + 0.25)
    raise HTTPException(502, f"audio fetch failed after {FETCH_RETRIES}: {last}")


async def _run(raw: bytes | None, url: str | None, opts: dict) -> Transcript:
    t_start = time.perf_counter()
    loop = asyncio.get_running_loop()
    async with _sem:
        STATS["inflight"] += 1
        try:
            t0 = time.perf_counter()
            if raw is None:
                if not url:
                    raise HTTPException(400, "audio_url or a request body is required")
                raw = await _fetch(app.state.http, url)
            fetch_ms = int((time.perf_counter() - t0) * 1000)

            t0 = time.perf_counter()
            try:
                prepared = await loop.run_in_executor(_pool, _prepare_job, raw, opts)
            except BrokenProcessPool:
                # A preparation child died (the OOM killer during a large decode,
                # or a segfault in onnxruntime). ProcessPoolExecutor is unusable
                # for ever after that, and _pool was only built once - without
                # this the box answers 500 to every later request while still
                # advertising itself healthy, and least-loaded routing then
                # steers *more* traffic at it because it fails instantly.
                logger.error("preparation pool broken; rebuilding")
                await _rebuild_pool()
                prepared = await loop.run_in_executor(_pool, _prepare_job, raw, opts)
            except subprocess.TimeoutExpired as e:
                raise HTTPException(422, f"audio decode timed out: {e}") from None
            except A.AudioError as e:
                # The bytes are not audio we can decode. That is the caller's
                # problem, not this worker's, and it must not be a 5xx: the
                # gateway retries 5xx on another worker, so a corrupt recording
                # would burn three workers' capacity before failing anyway.
                raise HTTPException(422, f"undecodable audio: {e}") from None
            prep_ms = int((time.perf_counter() - t0) * 1000)

            engine: GemmaEngine = app.state.engine
            result = await engine.transcribe(prepared)
            result.usage.audio_fetch_ms = fetch_ms
            result.usage.prepare_ms = prep_ms
            result.usage.total_ms = int((time.perf_counter() - t_start) * 1000)
            result.usage.worker = WORKER_NAME

            STATS["ok"] += 1
            STATS["audio_seconds"] += result.seconds
            STATS["completion_tokens"] += result.usage.completion_tokens
            return result
        except Exception:
            STATS["failed"] += 1
            raise
        finally:
            STATS["inflight"] -= 1


def _opts_from(d) -> dict:
    """Per-request overrides, from a JSON body, a form, or the query string.

    A negative `max_silence_sec` means "send the recording untouched" - it has
    to be a distinct signal from 0, which is the most aggressive compaction
    setting rather than the absence of one.
    """
    out: dict = {}
    for k in ("max_chunk_sec", "max_total_sec", "max_silence_sec"):
        v = d.get(k)
        if v is None or v == "":
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            raise HTTPException(400, f"{k} must be a number")
        out[k] = None if (k == "max_silence_sec" and f < 0) else f
    v = d.get("use_vad")
    if v is not None and v != "":
        out["use_vad"] = str(v).lower() not in ("0", "false", "no")
    return out


@app.post("/v1/transcribe")
async def transcribe(request: Request):
    """Three input shapes, picked by Content-Type:

      application/json      {"audio_url": "...", ...options}
      multipart/form-data   file=<recording>
      anything else         the raw recording bytes as the body
    """
    ctype = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
    # Query-string options work on every input shape, including a raw-bytes
    # body that has nowhere else to carry them.
    q = _opts_from(request.query_params)

    if ctype == "application/json":
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(400, "malformed JSON body")
        if not isinstance(body, dict):
            raise HTTPException(400, "JSON body must be an object")
        t = await _run(None, body.get("audio_url"), {**q, **_opts_from(body)})

    elif ctype == "multipart/form-data":
        form = await request.form()
        f = form.get("file") or form.get("audio")
        if isinstance(f, UploadFile):
            raw = await f.read()
        elif form.get("audio_url"):
            raw = None
        else:
            raise HTTPException(400, "multipart needs a `file` part or `audio_url`")
        t = await _run(raw, form.get("audio_url"), {**q, **_opts_from(form)})

    else:
        raw = await request.body()
        if not raw:
            raise HTTPException(400, "empty request body")
        t = await _run(raw, None, q)

    return JSONResponse(t.to_dict())


@app.post("/v1/transcribe/batch")
async def transcribe_batch(request: Request):
    """{"items": [{"id": "...", "audio_url": "..."}, ...]}

    Runs them concurrently against the same SGLang queue and returns results in
    request order. One failure does not sink the batch.
    """
    try:
        body = await request.json()
        if not isinstance(body, dict):
            raise ValueError("body must be a JSON object")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(400, "malformed JSON body") from None
    items = body.get("items") or []
    if not isinstance(items, list) or not items:
        raise HTTPException(400, "items must be a non-empty list")
    if len(items) > 256:
        raise HTTPException(400, "at most 256 items per batch")
    shared = _opts_from(body)

    async def one(it: dict) -> dict:
        opts = {**shared, **_opts_from(it)}
        try:
            t = await _run(None, it.get("audio_url"), opts)
            return {"id": it.get("id"), "ok": True, **t.to_dict()}
        except HTTPException as e:
            return {"id": it.get("id"), "ok": False, "error": str(e.detail)}
        except Exception as e:
            return {"id": it.get("id"), "ok": False, "error": f"{type(e).__name__}: {e}"}

    return JSONResponse({"results": await asyncio.gather(*(one(i) for i in items))})


@app.get("/health")
async def health():
    """Ready while at least one SGLang replica answers.

    `capacity` is scaled by how many are actually alive, so on a multi-GPU box
    that loses one GPU the gateway routes proportionally less traffic here
    instead of either dropping the box or overloading it.
    """
    live = await app.state.engine.live_replicas()
    total = len(app.state.engine.replicas)
    return JSONResponse(
        {"ready": live > 0, "worker": WORKER_NAME, "inflight": STATS["inflight"],
         "capacity": max(1, MAX_INFLIGHT * live // max(1, total)),
         "gpus": total, "gpus_live": live},
        status_code=200 if live > 0 else 503)


@app.get("/stats")
async def stats():
    up = max(1e-9, time.time() - STATS["started"])
    return {**STATS, "uptime_s": round(up, 1),
            "replicas": app.state.engine.replica_stats(),
            "calls_per_s": round(STATS["ok"] / up, 4),
            "audio_x_realtime": round(STATS["audio_seconds"] / up, 2),
            "output_tok_per_s": round(STATS["completion_tokens"] / up, 1),
            "config": {"max_inflight": MAX_INFLIGHT, "max_fetches": MAX_FETCHES,
                       "repetition_penalty": app.state.engine.repetition_penalty,
                       "cpu_workers": CPU_WORKERS, "cpu_cores": CPU_CORES,
                       "prep_processes": PREP_PROCESSES,
                       "max_chunk_sec": MAX_CHUNK_SEC,
                       "max_silence_sec": MAX_SILENCE_SEC,
                       "thinking": app.state.engine.enable_thinking}}


def _prep_warm() -> str:
    """Touch the VAD in a preparation subprocess so the first call is not slow."""
    A._load_vad()
    return os.environ.get("HOSTNAME", "prep")
