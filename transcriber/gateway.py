"""One public endpoint in front of N vast.ai GPU workers.

vast.ai boxes disappear - a host reboots, a spot bid is outbid, a disk fills.
The gateway exists so callers never see that: it discovers workers from the
vast.ai API (or a static list), health-checks them, routes each call to the
least-loaded healthy one, and retries elsewhere when a worker dies mid-request.
Recordings are addressed by URL or sent as bytes, so a retry is always safe.

Run:  uvicorn transcriber.gateway:app --host 0.0.0.0 --port 8080
"""
from __future__ import annotations

import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("gateway")

VAST_API_KEY = os.getenv("VAST_API_KEY", "")
VAST_LABEL_PREFIX = os.getenv("VAST_LABEL_PREFIX", "gemma-tx")
WORKER_PORT = int(os.getenv("WORKER_PORT", "8000"))
STATIC_WORKERS = [u.strip().rstrip("/") for u in
                  os.getenv("WORKERS", "").split(",") if u.strip()]
DISCOVER_EVERY = float(os.getenv("DISCOVER_EVERY", "45"))
HEALTH_EVERY = float(os.getenv("HEALTH_EVERY", "10"))
UNHEALTHY_AFTER = int(os.getenv("UNHEALTHY_AFTER", "3"))
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "900"))
# One attempt gets a fraction of the overall budget so a retry can still happen.
ATTEMPT_TIMEOUT = float(os.getenv("ATTEMPT_TIMEOUT", "300"))
MAX_TRIES = int(os.getenv("MAX_TRIES", "3"))
# Requests allowed to wait for a slot before the gateway sheds load.
QUEUE_SLACK = int(os.getenv("QUEUE_SLACK", "256"))
API_KEY = os.getenv("API_KEY", "")


@dataclass
class Worker:
    url: str
    capacity: int = 64
    inflight: int = 0
    healthy: bool = False
    misses: int = 0
    ok: int = 0
    failed: int = 0
    last_seen: float = field(default_factory=time.time)

    @property
    def load(self) -> float:
        return self.inflight / max(1, self.capacity)


class Pool:
    def __init__(self) -> None:
        self.workers: dict[str, Worker] = {u: Worker(u) for u in STATIC_WORKERS}
        self._cv = asyncio.Condition()

    def healthy(self) -> list[Worker]:
        return [w for w in self.workers.values() if w.healthy]

    def capacity(self) -> int:
        return sum(w.capacity for w in self.healthy())

    def inflight(self) -> int:
        return sum(w.inflight for w in self.workers.values())

    def sync(self, urls: set[str]) -> None:
        """Reconcile the pool with discovery, preserving live Worker objects.

        Never rebuild a Worker that is still in the dict: its `inflight` is the
        only record of how many requests are in flight on that box, and a
        transient vast.ai API blip that dropped it from one discovery response
        would otherwise reset the count to zero. The gateway would then believe
        the box is idle and pile a second full load onto it.
        """
        for u in urls - set(self.workers):
            self.workers[u] = Worker(u)
            logger.info("worker discovered: %s", u)
        for u in set(self.workers) - urls - set(STATIC_WORKERS):
            w = self.workers[u]
            if w.inflight > 0:
                # Requests are still running on it; drop it from routing but
                # keep the object so the counter stays truthful.
                w.healthy = False
                logger.info("worker vanished with %d in flight: %s", w.inflight, u)
                continue
            self.workers.pop(u)
            logger.info("worker gone: %s (ok=%d failed=%d)", u, w.ok, w.failed)

    async def acquire(self, timeout: float,
                      exclude: set[str] | None = None) -> Worker:
        """Least-loaded healthy worker with a free slot, waiting if need be.

        Least-loaded rather than round-robin because call durations span 10s to
        300s; round-robin lets one worker accumulate all the long ones.

        `exclude` is the set of workers this request has already failed on, and
        it matters more than it looks: a worker that just dropped a connection
        has its inflight counter go *down*, which makes it the least loaded and
        therefore the most attractive target for the very retry it caused. Health
        checks take up to 30s to notice it is gone. Observed live during a
        rolling restart - both retries went straight back to the dying worker.
        """
        deadline = time.monotonic() + timeout
        exclude = exclude or set()
        async with self._cv:
            while True:
                free = [w for w in self.healthy() if w.inflight < w.capacity]
                fresh = [w for w in free if w.url not in exclude]
                # Fall back to a tried worker only if it is the only one left:
                # on a single-worker fleet a retry there still beats failing.
                pick_from = fresh or free
                if pick_from:
                    w = min(pick_from, key=lambda x: (x.load, x.inflight))
                    w.inflight += 1
                    return w
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise HTTPException(
                        503 if not self.healthy() else 429,
                        "no worker capacity" if self.healthy() else "no healthy workers",
                        headers={"Retry-After": "5"})
                try:
                    await asyncio.wait_for(self._cv.wait(), timeout=min(remaining, 1.0))
                except asyncio.TimeoutError:
                    pass

    async def release(self, w: Worker) -> None:
        async with self._cv:
            w.inflight = max(0, w.inflight - 1)
            self._cv.notify()


pool = Pool()


async def _discover(client: httpx.AsyncClient) -> None:
    """Ask vast.ai which of our instances are running and reachable."""
    if not VAST_API_KEY:
        return
    try:
        r = await client.get("https://console.vast.ai/api/v0/instances/",
                             headers={"Authorization": f"Bearer {VAST_API_KEY}"},
                             timeout=20)
        r.raise_for_status()
        found: set[str] = set()
        for inst in r.json().get("instances", []):
            if not str(inst.get("label") or "").startswith(VAST_LABEL_PREFIX):
                continue
            if inst.get("actual_status") != "running":
                continue
            ip = inst.get("public_ipaddr")
            mapped = (inst.get("ports") or {}).get(f"{WORKER_PORT}/tcp") or []
            # vast lists an IPv4 and an IPv6 binding, usually on the same host
            # port. Prefer the IPv4 one rather than trusting the order.
            host_port = next((m["HostPort"] for m in mapped
                              if m.get("HostIp") == "0.0.0.0"),
                             mapped[0]["HostPort"] if mapped else None)
            if not ip or not host_port:
                continue
            found.add(f"http://{ip.strip()}:{host_port}")
        pool.sync(found | set(STATIC_WORKERS))
    except Exception as e:
        logger.warning("vast discovery failed: %r", e)


async def _health(client: httpx.AsyncClient) -> None:
    async def check(w: Worker) -> None:
        try:
            r = await client.get(f"{w.url}/health", timeout=6)
            body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            if r.status_code == 200 and body.get("ready"):
                if not w.healthy:
                    logger.info("worker healthy: %s (capacity %s)",
                                w.url, body.get("capacity"))
                w.healthy, w.misses = True, 0
                w.capacity = int(body.get("capacity") or w.capacity)
                w.last_seen = time.time()
                return
            raise RuntimeError(f"status={r.status_code}")
        except Exception:
            w.misses += 1
            if w.healthy and w.misses >= UNHEALTHY_AFTER:
                w.healthy = False
                logger.warning("worker unhealthy: %s", w.url)
    await asyncio.gather(*(check(w) for w in list(pool.workers.values())),
                         return_exceptions=True)
    async with pool._cv:
        pool._cv.notify_all()


async def _loop(fn, every: float, client: httpx.AsyncClient) -> None:
    while True:
        try:
            await fn(client)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning("%s failed: %r", fn.__name__, e)
        await asyncio.sleep(every)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.http = httpx.AsyncClient(
        timeout=httpx.Timeout(REQUEST_TIMEOUT, connect=10.0),
        limits=httpx.Limits(max_connections=2048, max_keepalive_connections=512))
    await _discover(app.state.http)
    await _health(app.state.http)
    tasks = [asyncio.create_task(_loop(_discover, DISCOVER_EVERY, app.state.http)),
             asyncio.create_task(_loop(_health, HEALTH_EVERY, app.state.http))]
    logger.info("gateway up: %d workers known, %d healthy",
                len(pool.workers), len(pool.healthy()))
    yield
    for t in tasks:
        t.cancel()
    await app.state.http.aclose()


app = FastAPI(title="gemma-transcriber gateway", lifespan=lifespan)
STATS = {"ok": 0, "failed": 0, "shed": 0, "retries": 0, "started": time.time()}


def _auth(request: Request) -> None:
    if API_KEY and request.headers.get("authorization") != f"Bearer {API_KEY}":
        raise HTTPException(401, "bad or missing bearer token")


async def _forward(request: Request, path: str) -> Response:
    _auth(request)
    body = await request.body()
    ctype = request.headers.get("content-type") or "application/octet-stream"

    if pool.inflight() >= pool.capacity() + QUEUE_SLACK:
        STATS["shed"] += 1
        raise HTTPException(429, "gateway saturated", headers={"Retry-After": "5"})

    tried: list[str] = []
    last = None
    for attempt in range(MAX_TRIES):
        w = await pool.acquire(timeout=30.0, exclude=set(tried))
        tried.append(w.url)
        try:
            # Per-attempt bound: without it one wedged worker holds the whole
            # request for REQUEST_TIMEOUT and the retries are never reached.
            r = await app.state.http.post(
                f"{w.url}{path}", content=body,
                headers={"content-type": ctype},
                timeout=httpx.Timeout(ATTEMPT_TIMEOUT, connect=10.0))
            # 4xx is the caller's fault and identical on every worker, so it is
            # returned as-is rather than retried around the fleet.
            if r.status_code < 500:
                w.ok += 1
                STATS["ok" if r.status_code < 400 else "failed"] += 1
                return Response(content=r.content, status_code=r.status_code,
                                media_type=r.headers.get("content-type",
                                                         "application/json"))
            w.failed += 1
            # Count it against health too. A worker whose SGLang has died
            # answers 5xx instantly, which keeps its inflight at zero and makes
            # it the *preferred* target of least-loaded routing - it has to be
            # able to leave the pool on its answers, not only on health checks.
            w.misses += 1
            if w.healthy and w.misses >= UNHEALTHY_AFTER:
                w.healthy = False
                logger.warning("worker failing responses, dropped: %s", w.url)
            last = f"HTTP {r.status_code}: {r.text[:200]}"
        except Exception as e:
            w.failed += 1
            w.misses += 1
            last = f"{type(e).__name__}: {e}"
            if w.misses >= UNHEALTHY_AFTER:
                w.healthy = False
        finally:
            await pool.release(w)
        STATS["retries"] += 1
        logger.warning("attempt %d on %s failed: %s", attempt + 1, w.url, last)

    STATS["failed"] += 1
    raise HTTPException(502, f"all {MAX_TRIES} attempts failed ({tried}): {last}")


@app.post("/v1/transcribe")
async def transcribe(request: Request):
    return await _forward(request, "/v1/transcribe")


@app.post("/v1/transcribe/batch")
async def transcribe_batch(request: Request):
    return await _forward(request, "/v1/transcribe/batch")


@app.get("/health")
async def health():
    n = len(pool.healthy())
    return JSONResponse({"ready": n > 0, "healthy_workers": n,
                         "known_workers": len(pool.workers),
                         "capacity": pool.capacity(), "inflight": pool.inflight()},
                        status_code=200 if n else 503)


@app.get("/stats")
async def stats():
    up = max(1e-9, time.time() - STATS["started"])
    return {**STATS, "uptime_s": round(up, 1),
            "calls_per_s": round(STATS["ok"] / up, 3),
            "projected_per_day": int(STATS["ok"] / up * 86400),
            "workers": [{"url": w.url, "healthy": w.healthy, "inflight": w.inflight,
                         "capacity": w.capacity, "ok": w.ok, "failed": w.failed}
                        for w in pool.workers.values()]}
