"""Async client for the local SGLang server running Gemma 4 12B Unified.

One instance per worker process; it holds the connection pool and the model id.
Everything here is I/O bound - the GPU work happens in SGLang - so the worker
can keep many of these in flight and let the SGLang scheduler batch them.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import time

import httpx

from .audio import PreparedAudio
from .schema import (CUSTOMER_RELIABLE_ABOVE_SECONDS, TRANSCRIPT_SCHEMA,
                     Transcript, Turn, Usage)

logger = logging.getLogger(__name__)

PROMPT = """Transcribe this recorded outbound sales call, completely, from the first second to the last.

The audio arrives as consecutive parts of one continuous call, cut at pauses in the speech. Transcribe every part. Do not stop early, do not summarise, and do not skip anything that was said.

Rules:
- One entry per turn, in the order spoken.
- `speaker` is AGENT for the outbound caller who delivers the sales pitch, CUSTOMER for the person they called, MACHINE for a voicemail greeting, IVR, caller tune or automated announcement.
- `text` is ALWAYS in English. The calls are in Hindi, Hinglish, English and other Indian languages; translate every turn into natural English no matter what was spoken. Never output Hindi, Romanised Hindi or any other language - translate it. Keep names, places, project names and numbers as they are.
- Translate faithfully and completely: one entry per turn spoken, saying what that turn said. Do not condense several turns into one, and do not add anything that was not said.
- Use [inaudible] for speech you cannot make out, and [silence] for a gap longer than about three seconds.
- A ringing tone, hold music, an IVR loop or a long silence gets ONE line, as MACHINE - for example "[ringing]" or "[hold music]". Never repeat the same line over and over; say it once and move on.
- Transcribe ONLY what is audibly there. Many of these recordings are very short - a ring tone, a greeting, a wrong number, somebody hanging up after two seconds. If that is all the audio contains then one or two turns IS the complete and correct answer, and you should stop there. Never carry the conversation on past what you can actually hear, and never fall back on how a sales call usually goes. An invented turn is far worse than a short transcript.

Transcribe what is in the recording, in English, and nothing else."""


_TURN = re.compile(
    r'\{\s*"speaker"\s*:\s*"(AGENT|CUSTOMER|MACHINE)"\s*,\s*"text"\s*:\s*'
    r'("(?:[^"\\]|\\.)*")\s*\}', re.S)
# The turn that was still being written when the token budget ran out.
_OPEN_TURN = re.compile(
    r'\{\s*"speaker"\s*:\s*"(AGENT|CUSTOMER|MACHINE)"\s*,\s*"text"\s*:\s*"', re.S)


def _extract_json(text: str) -> dict | None:
    if not text:
        return None
    try:
        return json.loads(text[text.index("{"):text.rindex("}") + 1])
    except Exception:
        pass
    m = re.search(r"\{.*\"transcript\".*\}", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return None


def _salvage(text: str) -> dict | None:
    """Recover what can be recovered from a generation cut off at max_tokens.

    A truncated response ends mid-object, so the whole document fails to parse
    and an otherwise good four-minute transcript is thrown away. Two passes:

    1. Every *complete* turn before the break is still valid JSON - the
       schema-constrained decoder guarantees it - so pull them out one by one.
    2. The turn that was in flight when the budget ran out is worth keeping
       too, and it is the interesting one when a call ends in a repetition
       loop. Close the document by hand, trimming a character at a time until
       it parses, which handles a break landing inside a backslash escape.

    Callers see `output_truncated=True` and can tell this from a short call.
    """
    text = text or ""
    turns = [{"speaker": m.group(1), "text": json.loads(m.group(2))}
             for m in _TURN.finditer(text)
             if _loads_ok(m.group(2))]

    tail_at = max((m.end() for m in _TURN.finditer(text)), default=0)
    m = _OPEN_TURN.search(text, tail_at)
    if m:
        frag = text[m.end():]
        for cut in range(len(frag), max(-1, len(frag) - 8), -1):
            try:
                partial = json.loads('"' + frag[:cut] + '"')
            except Exception:
                continue
            if partial.strip():
                turns.append({"speaker": m.group(1), "text": partial})
            break
    return {"transcript": turns} if turns else None


def _loads_ok(raw: str) -> bool:
    try:
        json.loads(raw)
        return True
    except Exception:
        return False


class EngineError(RuntimeError):
    pass


class _Replica:
    """One SGLang server. On a multi-GPU box there is one per GPU."""

    __slots__ = ("url", "inflight", "ok", "failed", "misses", "healthy")

    def __init__(self, url: str):
        self.url = url.rstrip("/")
        self.inflight = 0
        self.ok = 0
        self.failed = 0
        self.misses = 0
        self.healthy = True


class GemmaEngine:
    def __init__(self,
                 base_url: str | None = None,
                 *,
                 enable_thinking: bool | None = None,
                 temperature: float = 0.0,
                 repetition_penalty: float | None = None,
                 max_tokens_floor: int = 128,
                 max_tokens_ceiling: int = 6144,
                 tokens_per_speech_second: float = 30.0,
                 timeout: float = 900.0,
                 max_connections: int = 512):
        # A multi-GPU box runs one SGLang server per GPU rather than one
        # tensor-parallel server: this model's 8 KV heads do not divide by 3,
        # and independent replicas fail one GPU at a time instead of all at
        # once. SGLANG_BASE_URLS lists them.
        urls = base_url or os.getenv("SGLANG_BASE_URLS") or os.getenv(
            "SGLANG_BASE_URL", "http://127.0.0.1:30000")
        if isinstance(urls, str):
            urls = [u.strip() for u in urls.split(",") if u.strip()]
        self.replicas = [_Replica(u) for u in urls]
        self.base = self.replicas[0].url
        self.enable_thinking = (
            enable_thinking if enable_thinking is not None
            else os.getenv("ENABLE_THINKING", "0").lower() in ("1", "true", "yes"))
        self.temperature = temperature
        # Greedy decoding on near-silent audio degenerates into repetition:
        # 10% of calls looped, one emitting 103 turns for a 68s conversation.
        # A mild penalty over the whole context breaks the loop; anything
        # stronger starts suppressing words a caller legitimately repeats.
        self.repetition_penalty = (
            repetition_penalty if repetition_penalty is not None
            else float(os.getenv("REPETITION_PENALTY", "1.05")))
        # Confabulation thresholds; see the guard in transcribe(). The
        # character rate does the work - it caught every confabulation measured
        # (148-464 chars/speech-second against a limit of 60, where honest
        # transcripts over 294 calls never passed 39). The turn rate is a
        # second net for a short but absurdly subdivided answer, and is set at
        # 2.0 rather than tighter because real two-word exchanges ("Hello
        # there." / "Hello.") legitimately reach 1.19 turns per second.
        self.max_chars_per_speech_second = float(
            os.getenv("MAX_CHARS_PER_SPEECH_SEC", "60"))
        self.max_turns_per_speech_second = float(
            os.getenv("MAX_TURNS_PER_SPEECH_SEC", "2.0"))
        self.max_tokens_floor = max_tokens_floor
        self.max_tokens_ceiling = max_tokens_ceiling
        self.tokens_per_speech_second = tokens_per_speech_second
        self._model: str | None = None
        self._rr = 0
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=15.0),
            limits=httpx.Limits(max_connections=max_connections,
                                max_keepalive_connections=max_connections),
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def model(self) -> str:
        if self._model is None:
            last: Exception | None = None
            for rep in self.replicas:
                try:
                    r = await self._client.get(f"{rep.url}/v1/models", timeout=30)
                    r.raise_for_status()
                    self._model = r.json()["data"][0]["id"]
                    return self._model
                except Exception as e:
                    last = e
            raise EngineError(f"no SGLang replica answered /v1/models: {last!r}")
        return self._model

    async def _replica_healthy(self, rep: _Replica) -> bool:
        try:
            r = await self._client.get(f"{rep.url}/health", timeout=5)
            ok = r.status_code == 200
        except Exception:
            ok = False
        # The probe is also how a replica gets back into rotation after the
        # request path marked it down.
        rep.healthy = ok
        rep.misses = 0 if ok else rep.misses + 1
        return ok

    async def healthy(self) -> bool:
        """Ready if at least one replica answers. A box with one dead GPU keeps
        serving at reduced capacity rather than dropping out of the fleet."""
        results = await asyncio.gather(
            *(self._replica_healthy(r) for r in self.replicas),
            return_exceptions=True)
        return any(r is True for r in results)

    async def live_replicas(self) -> int:
        results = await asyncio.gather(
            *(self._replica_healthy(r) for r in self.replicas),
            return_exceptions=True)
        return sum(1 for r in results if r is True)

    def _pick(self) -> _Replica:
        """Least busy *live* replica, ties broken round-robin.

        Two traps here, both learned the hard way.

        Round-robin on ties: at production rates the queue is usually empty and
        every replica ties on zero, and `min` always returns the first - over an
        hour of soak the split was 421/353 instead of even.

        Health, not just load: a replica whose SGLang has died refuses
        connections instantly, so its inflight returns to zero immediately while
        the live replica carries real work. Purely least-loaded then picks the
        dead one every single time, and a box that lost one GPU fails nearly
        every request instead of serving at half capacity. This is the same
        shape as the gateway's retry bug (see Pool.acquire) one level down.
        """
        n = len(self.replicas)
        if n == 1:
            return self.replicas[0]
        self._rr = (self._rr + 1) % n
        order = self.replicas[self._rr:] + self.replicas[:self._rr]
        live = [r for r in order if r.healthy]
        return min(live or order, key=lambda r: r.inflight)

    def replica_stats(self) -> list[dict]:
        return [{"url": r.url, "inflight": r.inflight, "ok": r.ok,
                 "failed": r.failed} for r in self.replicas]

    def budget(self, audio: PreparedAudio) -> int:
        """Output cap scaled to how much speech there is.

        Measured over 108 real calls: the median transcript costs 8.1 output
        tokens per second of detected speech, the 90th percentile 15. The
        outliers are not long calls - they are *short* ones, 6-8s of speech
        emitting 400-982 tokens, which is the model looping on a ring tone. So
        the budget is 30 tokens/speech-second (2x the p90 of honest
        transcripts) over a floor.

        That floor was 400, which on a 2-second recording handed the model 460
        tokens of room to invent a conversation in - and it used them. It is
        now 128. Measured over 94 real calls the most demanding honest short
        transcript (3.8s of speech, 148 characters) cost about 67 tokens
        against a budget of 210, so the floor is still ~3x what a real
        transcript of that length needs.
        """
        speech = audio.speech_seconds or audio.sent_seconds
        n = int(self.max_tokens_floor + self.tokens_per_speech_second * speech)
        return max(self.max_tokens_floor, min(self.max_tokens_ceiling, n))

    @staticmethod
    def _encode(chunks: list[bytes]) -> list[dict]:
        """base64 of several MB is tens of milliseconds of pure CPU. Called via
        a thread so it does not stall the event loop - at 1.16 calls/second that
        is otherwise a steady tax on every other request's latency, /health
        included."""
        return [{"type": "audio_url",
                 "audio_url": {"url": "data:audio/wav;base64,"
                                      + base64.b64encode(w).decode()}}
                for w in chunks]

    async def _payload(self, model: str, audio: PreparedAudio,
                       max_tokens: int) -> dict:
        content: list[dict] = [{"type": "text", "text": PROMPT}]
        content += await asyncio.to_thread(self._encode, audio.chunks)
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens,
            # Greedy. At temperature 1.0 two runs of an identical prompt
            # disagreed on ~17% of calls, which is larger than most effects
            # worth measuring.
            "temperature": self.temperature,
            "top_p": 1.0,
            "top_k": 1,
            "repetition_penalty": self.repetition_penalty,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "transcript",
                                "schema": TRANSCRIPT_SCHEMA, "strict": True},
            },
        }
        if self.enable_thinking:
            payload["separate_reasoning"] = True
        return payload

    async def transcribe(self, audio: PreparedAudio, *, attempts: int = 3
                         ) -> Transcript:
        model = await self.model()
        max_tokens = self.budget(audio)
        payload = await self._payload(model, audio, max_tokens)

        last: Exception | None = None
        for attempt in range(1, attempts + 1):
            rep = self._pick()
            rep.inflight += 1
            t0 = time.perf_counter()
            try:
                r = await self._client.post(f"{rep.url}/v1/chat/completions",
                                            json=payload)
                r.raise_for_status()
                body = r.json()
                rep.ok += 1
                rep.misses = 0
                rep.healthy = True
            except Exception as e:                       # transport / 5xx
                rep.failed += 1
                rep.misses += 1
                if rep.misses >= 2 and any(r.healthy for r in self.replicas
                                           if r is not rep):
                    # Take it out of rotation, but never the last live replica -
                    # a single-GPU box would then have nowhere to send anything.
                    rep.healthy = False
                    logger.warning("replica %s marked down after %d failures",
                                   rep.url, rep.misses)
                last = e
                if attempt < attempts:
                    await asyncio.sleep(0.5 * attempt)
                    continue
                raise EngineError(f"sglang request failed: {e!r}") from e
            finally:
                rep.inflight -= 1

            infer_ms = int((time.perf_counter() - t0) * 1000)
            # Destructure defensively: an unexpected 200 body (an error object,
            # a truncated proxy response) would otherwise raise a bare KeyError
            # straight out of transcribe() past the retry loop.
            try:
                choice = body["choices"][0]
                message = choice["message"]
            except (KeyError, IndexError, TypeError):
                last = EngineError(f"unexpected response shape: {str(body)[:200]}")
                if attempt < attempts:
                    continue
                raise last
            finish = choice.get("finish_reason", "")
            reasoning = message.get("reasoning_content") or ""
            content = message.get("content") or ""

            # With separate_reasoning the model sometimes writes the whole
            # answer inside the thinking block and returns an empty `content`.
            data = _extract_json(content) or _extract_json(reasoning)
            out_truncated = False

            if data is None and finish == "length":
                # Do not retry. Hitting a budget this generous means a
                # repetition loop, and a retry at double just buys a longer
                # loop while holding a scheduler slot the whole time - which is
                # what collapsed throughput at concurrency 8 in testing. Keep
                # whatever real turns were produced and move on.
                data = _salvage(content) or _salvage(reasoning)
                out_truncated = data is not None
                logger.warning("output hit %d-token budget (%s); salvaged %d turns",
                               max_tokens, "recovered" if data else "nothing",
                               len(data["transcript"]) if data else 0)

            if data is None:
                last = EngineError(
                    f"no parseable transcript (finish_reason={finish}, "
                    f"content={len(content)}c, reasoning={len(reasoning)}c)")
                if attempt < attempts and finish != "length":
                    continue
                raise last

            usage = body.get("usage") or {}
            turns = [Turn(speaker=t.get("speaker", ""), text=t.get("text", ""))
                     for t in (data.get("transcript") or [])]

            # Confabulation guard. Given very little speech the model stops
            # transcribing and starts *composing*: the worst case measured here
            # turned 2.2 seconds of audio into 17 turns of an invented credit
            # card cashback script, complete with a fabricated date of birth,
            # on a real estate company's call. Nothing in the transcript was
            # said. That is far worse than having no transcript at all, so it
            # is discarded rather than returned.
            #
            # The test is physical, not semantic: speech has a maximum rate.
            # Measured over 294 real calls, honest transcripts run ~19
            # characters per second of detected speech and never exceeded 39;
            # the confabulations ran 148 to 464. The threshold sits in that
            # gap. Turn rate is the same argument, and is the looser of the two
            # because real two-word exchanges reach 1.19 turns/second.
            #
            # It catches runaway repetition as well, which was not the intent
            # but is welcome: a loop is also far more output than the audio can
            # justify. What it cannot catch is a confabulation of plausible
            # *length* - nothing in 294 calls looked like that, but it is the
            # gap to watch if reports of invented transcripts come back.
            if turns and (audio.speech_seconds or 0) > 0:
                chars = sum(len(t.text) for t in turns)
                cps = chars / audio.speech_seconds
                tps = len(turns) / audio.speech_seconds
                if cps > self.max_chars_per_speech_second or \
                        tps > self.max_turns_per_speech_second:
                    logger.warning(
                        "discarding confabulated transcript: %.1fs speech -> "
                        "%d turns / %d chars (%.0f chars/s, %.2f turns/s)",
                        audio.speech_seconds, len(turns), chars, cps, tps)
                    turns = []
            return Transcript(
                turns=turns,
                seconds=audio.duration,
                sent_seconds=audio.sent_seconds,
                speech_seconds=audio.speech_seconds,
                truncated=audio.truncated,
                output_truncated=out_truncated,
                customer_unreliable=audio.duration <= CUSTOMER_RELIABLE_ABOVE_SECONDS,
                usage=Usage(
                    prompt_tokens=usage.get("prompt_tokens", 0),
                    completion_tokens=usage.get("completion_tokens", 0),
                    audio_tokens=audio.audio_tokens,
                    chunks=len(audio.chunks),
                    hard_cuts=audio.hard_cuts,
                    infer_ms=infer_ms,
                    attempts=attempt,
                    thinking_chars=len(reasoning),
                    finish_reason=finish,
                ),
            )
        raise last or EngineError("unreachable")
