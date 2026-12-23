#!/usr/bin/env python3
"""Load generator and quality probe against a worker or the gateway.

Drives real recordings from SampleLoad.csv at a fixed concurrency and reports
what actually matters for sizing: sustained calls/second, audio-seconds
transcribed per wall-second (x-realtime), output tokens/second, and the
latency distribution. Also reports two cheap quality proxies that need no
reference transcripts:

  * voicemail agreement - rows the production pipeline titled
    "[VOICEMAIL DETECTED]" should come back mostly MACHINE
  * customer recall by duration bucket - the known failure mode is a missing
    CUSTOMER turn on short calls
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json as _json
import json
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import httpx

CSV = Path(__file__).resolve().parent / "sample600.tsv"
BUCKETS = [(10, 20), (20, 40), (40, 80), (80, 130), (130, 200), (200, 330)]


def load_cached(audio_dir: Path) -> list[dict]:
    """Recordings already on local disk, from bench/prefetch.py."""
    index = audio_dir / "index.json"
    if not index.exists():
        raise SystemExit(f"{index} missing - run bench/prefetch.py first")
    rows = _json.loads(index.read_text())
    for r in rows:
        r["url"] = None
    return rows


def load_rows(path: Path) -> list[dict]:
    """Read either the raw export or a pre-sampled TSV.

    The TSV exists because the full 13 MB export is slow to push to a rented
    box on a domestic uplink, and the load generator wants to run on the same
    network as the worker so laptop latency stays out of the numbers.
    """
    delim = "\t" if path.suffix == ".tsv" else ","
    dur_key = "duration" if path.suffix == ".tsv" else "voip_data.call_duration"
    url_key = "url" if path.suffix == ".tsv" else "voip_data.call_recording_url"
    title_key = "title" if path.suffix == ".tsv" else "analysis.title"
    out = []
    with open(path) as f:
        for r in csv.DictReader(f, delimiter=delim):
            try:
                d = float(r[dur_key])
            except (TypeError, ValueError, KeyError):
                continue
            out.append({"duration": d, "url": r[url_key],
                        "title": (r.get(title_key) or "").strip()})
    return out


def sample(rows: list[dict], n: int, seed: int, stratified: bool) -> list[dict]:
    """Draw n calls. If n exceeds the cache, reshuffle and go round again -
    a long steady-state run matters more than every call being distinct, and
    --flush-cache / --disable-radix-cache keep the repeats honest."""
    rnd = random.Random(seed)
    if not stratified:
        if n <= len(rows):
            return rnd.sample(rows, n)
        out: list[dict] = []
        while len(out) < n:
            deck = rows[:]
            rnd.shuffle(deck)
            out += deck
        return out[:n]
    per = max(1, n // len(BUCKETS))
    out = []
    for lo, hi in BUCKETS:
        c = [r for r in rows if lo <= r["duration"] < hi]
        if c:
            out += rnd.sample(c, min(per, len(c)))
    rnd.shuffle(out)
    return out[:n]


def bucket_of(d: float) -> str:
    for lo, hi in BUCKETS:
        if lo <= d < hi:
            return f"{lo}-{hi}s"
    return f">{BUCKETS[-1][1]}s"


async def run(args) -> dict:
    if args.audio_dir:
        rows = sample(load_cached(Path(args.audio_dir)), args.n, args.seed,
                      args.stratified)
        mode = "bytes"
    else:
        rows = sample(load_rows(Path(args.csv)), args.n, args.seed, args.stratified)
        mode = "audio_url"
    print(f"# {len(rows)} calls, {sum(r['duration'] for r in rows)/3600:.2f} audio-hours, "
          f"mode={mode} concurrency={args.concurrency} -> {args.url}", file=sys.stderr)

    if args.flush_cache:
        # SGLang's radix cache keys on the token prefix, and audio tokens are
        # part of it. Re-running the same recordings would otherwise score a
        # prefix hit that production - where every call is new - never gets.
        try:
            async with httpx.AsyncClient(timeout=30) as c:
                await c.post(f"{args.sglang}/flush_cache")
            print("# flushed sglang radix cache", file=sys.stderr)
        except Exception as e:
            print(f"# flush_cache failed: {e}", file=sys.stderr)

    sem = asyncio.Semaphore(args.concurrency)
    results: list[dict] = []
    t_start = time.perf_counter()
    done = 0
    # A soak runs at a fixed arrival RATE, not a fixed concurrency: the
    # question is whether the service still behaves after an hour of the load
    # it will actually see, not what it peaks at.
    gap = 1.0 / args.rate if args.rate else 0.0

    opts = {}
    if args.max_silence_sec is not None:
        opts["max_silence_sec"] = args.max_silence_sec
    if args.no_vad:
        opts["use_vad"] = False
    # The bytes body has nowhere to put options, so they ride on the query
    # string; the worker reads them the same way from either.
    qs = ("?" + "&".join(f"{k}={v}" for k, v in opts.items())) if opts else ""

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(args.timeout, connect=20.0),
        limits=httpx.Limits(max_connections=args.concurrency + 16,
                            max_keepalive_connections=args.concurrency + 16),
    ) as client:
        async def one(row: dict, launch_at: float = 0.0):
            nonlocal done
            if launch_at:
                delay = launch_at - (time.perf_counter() - t_start)
                if delay > 0:
                    await asyncio.sleep(delay)
            async with sem:
                t0 = time.perf_counter()
                rec = {"duration": row["duration"], "title": row.get("title", ""),
                       "bucket": bucket_of(row["duration"])}
                try:
                    if mode == "bytes":
                        # The production path: raw bytes in the request body,
                        # exactly what the GCP caller will send.
                        body = await asyncio.to_thread(
                            Path(row["path"]).read_bytes)
                        r = await client.post(
                            f"{args.url}/v1/transcribe{qs}", content=body,
                            headers={"Content-Type": "application/octet-stream"})
                    else:
                        r = await client.post(f"{args.url}/v1/transcribe",
                                              json={"audio_url": row["url"], **opts})
                    rec["latency"] = time.perf_counter() - t0
                    if r.status_code != 200:
                        rec.update(ok=False, error=f"HTTP {r.status_code}: {r.text[:180]}")
                    else:
                        b = r.json()
                        turns = b.get("transcript") or []
                        u = b.get("usage") or {}
                        rec.update(
                            ok=True, turns=len(turns),
                            chars=sum(len(t.get("text", "")) for t in turns),
                            speakers={s: sum(1 for t in turns if t.get("speaker") == s)
                                      for s in ("AGENT", "CUSTOMER", "MACHINE")},
                            machine_chars=sum(len(t.get("text", "")) for t in turns
                                              if t.get("speaker") == "MACHINE"),
                            has_customer=bool(b.get("has_customer")),
                            sent_seconds=b.get("sent_seconds", 0.0),
                            speech_seconds=b.get("speech_seconds", 0.0),
                            prompt_tokens=u.get("prompt_tokens", 0),
                            completion_tokens=u.get("completion_tokens", 0),
                            audio_tokens=u.get("audio_tokens", 0),
                            chunks=u.get("chunks", 0), hard_cuts=u.get("hard_cuts", 0),
                            infer_ms=u.get("infer_ms", 0), prepare_ms=u.get("prepare_ms", 0),
                            fetch_ms=u.get("audio_fetch_ms", 0),
                            thinking_chars=u.get("thinking_chars", 0),
                            finish_reason=u.get("finish_reason", ""),
                            first_turns=[{"speaker": t.get("speaker"),
                                          "text": t.get("text", "")[:110]}
                                         for t in turns[:3]],
                        )
                except Exception as e:
                    rec.update(ok=False, latency=time.perf_counter() - t0,
                               error=f"{type(e).__name__}: {e}")
                results.append(rec)
                done += 1
                if done % max(1, args.n // 20) == 0:
                    el = time.perf_counter() - t_start
                    print(f"#   {done}/{len(rows)}  {done/el:.2f} calls/s  "
                          f"{sum(1 for r in results if not r['ok'])} failed",
                          file=sys.stderr)
        await asyncio.gather(*(one(r, i * gap) for i, r in enumerate(rows)))

    elapsed = time.perf_counter() - t_start
    return summarise(results, elapsed, vars(args))


def summarise(results: list[dict], elapsed: float, cfg: dict) -> dict:
    ok = [r for r in results if r["ok"]]
    bad = [r for r in results if not r["ok"]]
    lat = sorted(r["latency"] for r in ok) or [0.0]

    def p(q):
        return round(lat[min(len(lat) - 1, int(q * len(lat)))], 2)

    audio_s = sum(r["duration"] for r in ok)
    out_tok = sum(r.get("completion_tokens", 0) for r in ok)
    in_tok = sum(r.get("prompt_tokens", 0) for r in ok)

    by_bucket = defaultdict(list)
    for r in ok:
        by_bucket[r["bucket"]].append(r)

    vm = [r for r in ok if "VOICEMAIL" in r["title"].upper()]
    vm_agree = sum(1 for r in vm
                   if r["chars"] and r["machine_chars"] / max(1, r["chars"]) > 0.5)

    summary = {
        "config": {**cfg, "mode": "bytes" if cfg.get("audio_dir") else "audio_url"},
        "elapsed_s": round(elapsed, 1),
        "n": len(results), "ok": len(ok), "failed": len(bad),
        "throughput": {
            "calls_per_s": round(len(ok) / elapsed, 3),
            "calls_per_day": int(len(ok) / elapsed * 86400),
            "audio_x_realtime": round(audio_s / elapsed, 1),
            "output_tok_per_s": round(out_tok / elapsed, 1),
            "prefill_tok_per_s": round(in_tok / elapsed, 1),
        },
        "latency_s": {"p50": p(.50), "p75": p(.75), "p90": p(.90),
                      "p99": p(.99), "max": round(lat[-1], 2),
                      "mean": round(statistics.fmean(lat), 2)},
        "tokens_per_call": {
            "prompt_mean": round(in_tok / max(1, len(ok))),
            "completion_mean": round(out_tok / max(1, len(ok))),
            "completion_p90": sorted(r.get("completion_tokens", 0) for r in ok)[
                min(len(ok) - 1, int(.9 * len(ok)))] if ok else 0,
            "completion_max": max((r.get("completion_tokens", 0) for r in ok), default=0),
            "thinking_chars_mean": round(
                sum(r.get("thinking_chars", 0) for r in ok) / max(1, len(ok))),
        },
        "audio": {
            "sent_vs_original": round(
                sum(r.get("sent_seconds", 0) for r in ok) / max(1e-9, audio_s), 3),
            "speech_fraction": round(
                sum(r.get("speech_seconds", 0) for r in ok) / max(1e-9, audio_s), 3),
            "chunks_mean": round(sum(r.get("chunks", 0) for r in ok) / max(1, len(ok)), 2),
            "hard_cuts_total": sum(r.get("hard_cuts", 0) for r in ok),
        },
        "stage_ms_mean": {
            k: round(sum(r.get(k, 0) for r in ok) / max(1, len(ok)))
            for k in ("fetch_ms", "prepare_ms", "infer_ms")},
        "quality": {
            "voicemail_n": len(vm),
            "voicemail_mostly_machine": round(vm_agree / max(1, len(vm)), 3),
            "finish_length_rate": round(
                sum(1 for r in ok if r.get("finish_reason") == "length") / max(1, len(ok)), 4),
            "empty_transcript_rate": round(
                sum(1 for r in ok if r.get("turns", 0) == 0) / max(1, len(ok)), 4),
            "by_bucket": {
                b: {"n": len(v),
                    "has_customer": round(sum(1 for r in v if r["has_customer"]) / len(v), 3),
                    "chars_per_audio_s": round(
                        sum(r["chars"] for r in v) / max(1e-9, sum(r["duration"] for r in v)), 2),
                    "turns_mean": round(sum(r["turns"] for r in v) / len(v), 1),
                    "latency_p50": round(sorted(r["latency"] for r in v)[len(v) // 2], 2)}
                for b, v in sorted(by_bucket.items())},
        },
        "errors": [r["error"] for r in bad][:10],
    }
    return {"summary": summary, "results": results}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--csv", default=str(CSV))
    ap.add_argument("--audio-dir", default=None,
                    help="POST cached bytes from this dir (production path)")
    ap.add_argument("-n", type=int, default=60)
    ap.add_argument("-c", "--concurrency", type=int, default=8)
    ap.add_argument("--rate", type=float, default=None,
                    help="arrivals per second; soak mode. Omit for a peak test.")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--stratified", action="store_true")
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--max-silence-sec", type=float, default=None)
    ap.add_argument("--no-vad", action="store_true")
    ap.add_argument("--flush-cache", action="store_true",
                    help="drop SGLang's prefix cache first (honest repeat runs)")
    ap.add_argument("--sglang", default="http://127.0.0.1:30000")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    res = asyncio.run(run(args))
    print(json.dumps(res["summary"], indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2))
        print(f"# full results -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
