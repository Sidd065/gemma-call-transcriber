"""Turn-by-turn call transcription against the self-hosted Gemma 4 12B service.

This module is the client half. The model runs on a fleet of vast.ai GPU boxes
behind one gateway endpoint (see `transcriber/`, `deploy/fleet.py`); callers
here only ever speak HTTP, so nothing in this file needs a GPU, ffmpeg, or the
model. `transcribe(audio_bytes)` keeps the signature and the `Transcript` shape
the standalone SGLang version exposed.

Measured on 534 real recordings against `gemini-3.5-flash-lite` transcripts of
the same audio:

  * 100% valid structured output, zero max_token truncations
  * ~0.82x the reference's characters-per-second, flat across every duration
    bucket - it does not stop early on long calls
  * content-word agreement with the reference: p25 71%, median 79%, p75 85%
  * `MACHINE` correctly applied on 80% of voicemail-answered calls

Two limits are load-bearing, both established by measurement:

  * **Short calls lose the customer.** On calls production judged qualified - so
    a customer demonstrably spoke - the transcript contains no CUSTOMER turn at
    all for 60% of calls <=15s (n=10), 6% of 16-30s, 3% of 31-60s, and 0% above
    60s. `Transcript.customer_unreliable` flags this: below the threshold, a
    missing customer side means "unknown", never "silence".
  * **Who said it is weaker than what was said.** Word-level speaker bleed runs
    ~2% median but 13-15% on calls over two minutes. The flash-lite reference
    has the same defect on the same audio, which matches the earlier finding
    that both stereo channels carry both speakers at different gains. Treat
    speaker labels as a hint, not a fact.

Server-side, the recording is decoded to 16 kHz mono, segmented with Silero VAD
and cut into parts of at most 29s that end in silence - Gemma 4 takes at most
750 audio tokens (30.0s) in one part, and cutting on a fixed grid instead put
the boundary mid-word on most calls.
"""
from __future__ import annotations

import os
from pathlib import Path

import requests

from transcriber.schema import (CUSTOMER_RELIABLE_ABOVE_SECONDS,  # noqa: F401
                                Transcript, Turn, Usage)

try:
    from logger import get_logger
    logger = get_logger(__name__)
except ImportError:                                   # standalone use
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

GATEWAY_URL = os.getenv("TRANSCRIBER_URL", "http://localhost:8080").rstrip("/")
API_KEY = os.getenv("TRANSCRIBER_API_KEY", "")
REQUEST_TIMEOUT = int(os.getenv("TRANSCRIBER_TIMEOUT", "900"))

_session = requests.Session()
_session.mount("http://", requests.adapters.HTTPAdapter(
    pool_connections=32, pool_maxsize=64, max_retries=0))
_session.mount("https://", requests.adapters.HTTPAdapter(
    pool_connections=32, pool_maxsize=64, max_retries=0))


def _headers(extra: dict | None = None) -> dict:
    h = dict(extra or {})
    if API_KEY:
        h["Authorization"] = f"Bearer {API_KEY}"
    return h


def _post(url: str, timeout: int = REQUEST_TIMEOUT, **kw) -> dict:
    r = _session.post(url, timeout=timeout, **kw)
    if r.status_code == 429:
        raise TranscriberBusy(r.headers.get("Retry-After", "5"))
    r.raise_for_status()
    return r.json()


class TranscriberBusy(RuntimeError):
    """The fleet is saturated. Back off for `retry_after` seconds and retry."""

    def __init__(self, retry_after: str = "5"):
        self.retry_after = float(retry_after or 5)
        super().__init__(f"transcriber saturated, retry in {self.retry_after}s")


def transcribe(audio_bytes: bytes, base_url: str | None = None,
               timeout: int = REQUEST_TIMEOUT) -> Transcript:
    """Transcribe one call recording into speaker-tagged turns.

    Raises on transport failure or unparseable output; callers that would
    rather degrade than fail should catch and fall back, since a partial
    transcript is not distinguishable from a short call.
    """
    base = (base_url or GATEWAY_URL).rstrip("/")
    data = _post(f"{base}/v1/transcribe", timeout=timeout, data=audio_bytes,
                 headers=_headers({"Content-Type": "application/octet-stream"}))
    return _log(Transcript.from_dict(data))


def transcribe_url(audio_url: str, base_url: str | None = None,
                   **options) -> Transcript:
    """Transcribe a recording the service fetches itself.

    Cheaper than `transcribe` when the recording already lives behind a URL the
    workers can reach: the bytes go straight from storage to the GPU box
    instead of through this process.
    """
    base = (base_url or GATEWAY_URL).rstrip("/")
    data = _post(f"{base}/v1/transcribe", json={"audio_url": audio_url, **options},
                 headers=_headers())
    return _log(Transcript.from_dict(data))


def transcribe_batch(audio_urls: list[str], base_url: str | None = None,
                     **options) -> list[Transcript | None]:
    """Transcribe up to 256 recordings in one round trip.

    Results come back in request order; an entry is None where that recording
    failed. The fleet runs them concurrently, so a batch of 64 costs about what
    the slowest single call in it costs.
    """
    base = (base_url or GATEWAY_URL).rstrip("/")
    items = [{"id": str(i), "audio_url": u} for i, u in enumerate(audio_urls)]
    body = _post(f"{base}/v1/transcribe/batch",
                 json={"items": items, **options}, headers=_headers())
    out: list[Transcript | None] = [None] * len(audio_urls)
    for r in body.get("results", []):
        try:
            idx = int(r.get("id"))
        except (TypeError, ValueError):
            continue
        if r.get("ok") and 0 <= idx < len(out):
            out[idx] = Transcript.from_dict(r)
        elif 0 <= idx < len(out):
            logger.warning("[GemmaTx] batch item %d failed: %s", idx, r.get("error"))
    return out


def health(base_url: str | None = None) -> dict:
    base = (base_url or GATEWAY_URL).rstrip("/")
    r = _session.get(f"{base}/health", timeout=15, headers=_headers())
    return r.json()


def _log(t: Transcript) -> Transcript:
    logger.info("[GemmaTx] %.1fs -> %d turns (customer=%s%s) %dms on %s",
                t.seconds, len(t.turns), t.has_customer,
                ", unreliable below %ds" % CUSTOMER_RELIABLE_ABOVE_SECONDS
                if t.customer_unreliable else "",
                t.usage.total_ms, t.usage.worker or "?")
    return t


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="transcribe one recording")
    ap.add_argument("source", help="path to an audio file, or a recording URL")
    ap.add_argument("--base-url", default=None)
    args = ap.parse_args()

    if args.source.startswith("http"):
        t = transcribe_url(args.source, base_url=args.base_url)
    else:
        t = transcribe(Path(args.source).read_bytes(), base_url=args.base_url)

    print(f"# {t.seconds}s, {len(t.turns)} turns"
          + (", TRUNCATED" if t.truncated else "")
          + (", customer side unreliable at this length" if t.customer_unreliable else "")
          + f"  [{t.usage.completion_tokens} out-tok, {t.usage.total_ms}ms]")
    print(t.text())
