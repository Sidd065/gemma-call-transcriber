"""Decode, voice-activity-segment and chunk call recordings for Gemma 4.

Gemma 4 accepts at most `audio_seq_length` = 750 audio tokens in one part, and
`audio_ms_per_token` = 40, so one part is a hard 30.0s of audio. A call is
therefore sent as several consecutive parts of a single user message.

Where those parts are cut matters. Cutting on a fixed 25s grid lands mid-word on
most calls, and the model has no way to know the two halves join up - it either
drops the fragment or invents an ending for it. So the cut points come from
Silero VAD instead: chunks end in silence, as late as the 30s budget allows.
A speech run longer than the budget still has to be cut mid-word (rare - see
`_quietest_split`), and only then is a small overlap added so the word survives
in at least one part.

Everything is in-memory. ffmpeg reads the encoded bytes on stdin and writes raw
f32 mono 16k on stdout; there are no temp files and no per-call disk I/O.
"""
from __future__ import annotations

import io
import logging
import os
import struct
import subprocess
import threading
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000

# Gemma 4: processor_config.json -> audio_seq_length 750, audio_ms_per_token 40.
MODEL_MAX_CHUNK_SEC = 30.0
# Cut a hair early: the feature extractor pads up to a token boundary and a
# 30.000s part occasionally lands on 751 tokens and is rejected.
DEFAULT_MAX_CHUNK_SEC = 29.0
# Mid-speech cuts get this much overlap so a split word survives in one part.
HARD_CUT_OVERLAP_SEC = 0.25
# Audio kept from a recording VAD finds no speech in at all (pure ring tone).
NO_SPEECH_KEEP_SEC = 5.0

# One Silero session per worker thread. A single shared session behind a lock
# serialises VAD across the whole box: at concurrency 32 that turned a 150ms
# job into a 3.7s queue and made preparation, not the GPU, the bottleneck.
# Each session is ~2 MB, so a session per thread is free.
_vad_local = threading.local()
_vad_lock = threading.Lock()          # guards first-load only (weight download)


class AudioError(RuntimeError):
    """Audio could not be decoded or was empty."""


# --------------------------------------------------------------------------- #
# decode
# --------------------------------------------------------------------------- #
def decode(audio_bytes: bytes, timeout: int = 120) -> np.ndarray:
    """Any container ffmpeg understands -> float32 mono 16 kHz, in memory.

    The recordings are stereo but both channels carry both speakers at
    different gains, so the downmix loses no speaker information that was
    reliably there to begin with.
    """
    if not audio_bytes:
        raise AudioError("empty audio payload")

    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
         "-i", "pipe:0", "-map", "0:a:0",
         "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1"],
        input=audio_bytes, capture_output=True, timeout=timeout,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode(errors="replace").strip()[-400:]
        raise AudioError(f"ffmpeg decode failed (exit {proc.returncode}): {err}")

    wave = np.frombuffer(proc.stdout, dtype=np.float32)
    if wave.size == 0:
        raise AudioError("ffmpeg produced no samples")
    return wave


# --------------------------------------------------------------------------- #
# voice activity
# --------------------------------------------------------------------------- #
def _load_vad():
    """Silero VAD (ONNX, CPU) for the calling thread."""
    model = getattr(_vad_local, "model", None)
    if model is None:
        from silero_vad import load_silero_vad
        with _vad_lock:               # first call may fetch the weights
            try:
                model = load_silero_vad(onnx=True, opset_version=16)
            except TypeError:
                model = load_silero_vad(onnx=True)
        _vad_local.model = model
        logger.info("silero-vad session created for %s",
                    threading.current_thread().name)
    return model


def speech_segments(wave: np.ndarray,
                    min_silence_ms: int = 240,
                    min_speech_ms: int = 120,
                    speech_pad_ms: int = 60) -> list[tuple[int, int]]:
    """Speech spans as (start_sample, end_sample), merged and padded.

    Silero runs on CPU, in the worker's thread pool. A rented GPU box has tens
    of idle cores, so this costs nothing that the GPU wanted.
    """
    import torch
    from silero_vad import get_speech_timestamps

    model = _load_vad()               # thread-local session, no cross-thread lock
    model.reset_states()
    ts = get_speech_timestamps(
        torch.from_numpy(np.ascontiguousarray(wave.copy())),
        model,
        sampling_rate=SAMPLE_RATE,
        min_silence_duration_ms=min_silence_ms,
        min_speech_duration_ms=min_speech_ms,
        speech_pad_ms=speech_pad_ms,
        return_seconds=False,
    )
    segs = [(int(t["start"]), int(t["end"])) for t in ts]
    return _merge(segs, wave.size)


def _merge(segs: list[tuple[int, int]], n: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for s, e in segs:
        s, e = max(0, s), min(n, e)
        if e <= s:
            continue
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


# --------------------------------------------------------------------------- #
# chunk planning
# --------------------------------------------------------------------------- #
@dataclass
class Chunk:
    start: int          # sample index into the (possibly compacted) waveform
    end: int
    hard_cut: bool      # True if this chunk ends mid-speech

    @property
    def seconds(self) -> float:
        return (self.end - self.start) / SAMPLE_RATE


def _quietest_split(wave: np.ndarray, lo: int, hi: int) -> int:
    """Least damaging sample index in [lo, hi) to cut a long speech run.

    20 ms RMS frames; pick the quietest. Better than cutting on the clock even
    when the whole window is speech, because it lands between syllables.
    """
    lo, hi = max(0, lo), min(wave.size, hi)
    if hi - lo < 2:
        return hi
    frame = SAMPLE_RATE // 50                       # 20 ms
    seg = wave[lo:hi]
    nf = seg.size // frame
    if nf < 2:
        return hi
    rms = np.sqrt((seg[:nf * frame].reshape(nf, frame).astype(np.float32) ** 2).mean(1))
    return lo + int(np.argmin(rms)) * frame + frame // 2


def plan_chunks(wave: np.ndarray,
                segments: list[tuple[int, int]],
                max_chunk_sec: float = DEFAULT_MAX_CHUNK_SEC) -> list[Chunk]:
    """Greedy: end each part at the latest instant of silence it can reach.

    A silence is an interval, not a point. Taking only its midpoint - the
    obvious first implementation - breaks on this corpus, where a fifth of the
    calls are 120s of ring tone around eight seconds of speech: the single
    midpoint sits 60s away, outside the 29s budget, and every part gets cut as
    though it were mid-sentence. Treating the whole gap as cuttable finds a
    legal boundary at `limit` itself whenever `limit` lands in dead air.

    `hard_cut` therefore means what it says: nobody stopped talking for a whole
    part's worth of audio, and `_quietest_split` has to break a sentence.
    """
    n = int(wave.size)
    budget = int(max_chunk_sec * SAMPLE_RATE)
    if n <= budget:
        return [Chunk(0, n, False)]

    # Silences, as intervals. Leading and trailing dead air count.
    gaps: list[tuple[int, int]] = []
    prev_end = 0
    for s, e in segments:
        if s > prev_end:
            gaps.append((prev_end, s))
        prev_end = max(prev_end, e)
    if prev_end < n:
        gaps.append((prev_end, n))

    def latest_silent_cut(cur: int, limit: int) -> int:
        """Latest point in (cur, limit] that falls inside a silence, or -1."""
        best = -1
        for a, b in gaps:
            if a >= limit:
                break
            p = min(b, limit)
            if p > cur and p > best:
                best = p
        return best

    chunks: list[Chunk] = []
    cur = 0
    while n - cur > budget:
        limit = cur + budget
        cut = latest_silent_cut(cur, limit)
        if cut > cur:
            chunks.append(Chunk(cur, cut, False))
            cur = cut
        else:
            # Nobody drew breath for a whole part. Break at the quietest frame
            # near the deadline and overlap slightly so the split word survives.
            cut = _quietest_split(wave, limit - int(1.5 * SAMPLE_RATE), limit)
            cut = max(cut, cur + budget // 2)
            chunks.append(Chunk(cur, cut, True))
            cur = max(cur + 1, cut - int(HARD_CUT_OVERLAP_SEC * SAMPLE_RATE))
    chunks.append(Chunk(cur, n, False))
    return chunks


# --------------------------------------------------------------------------- #
# silence compaction (optional, token-saving)
# --------------------------------------------------------------------------- #
def compact_silence(wave: np.ndarray,
                    segments: list[tuple[int, int]],
                    max_gap_sec: float,
                    edge_sec: float = 0.30
                    ) -> tuple[np.ndarray, list[tuple[int, int]], float]:
    """Cap every silent stretch at `max_gap_sec`, keeping speech untouched.

    Audio costs 25 tokens per second whether anyone is talking or not, and a
    third of this corpus is voicemail with long dead air. Capping gaps is the
    single largest lever on prefill cost. Returns the new waveform, the
    segments remapped onto it, and the seconds removed.
    """
    if not segments:
        # Nothing but ring tone or dead air. Keep a few seconds so the model can
        # still hear what it was and label the turn MACHINE, rather than being
        # handed 0.6s and inventing an empty call.
        keep = min(wave.size, int(NO_SPEECH_KEEP_SEC * SAMPLE_RATE))
        return wave[:keep].copy(), [], (wave.size - keep) / SAMPLE_RATE

    gap = int(max_gap_sec * SAMPLE_RATE)
    edge = int(edge_sec * SAMPLE_RATE)
    pieces: list[np.ndarray] = []
    out_segs: list[tuple[int, int]] = []
    pos = 0

    lead = max(0, segments[0][0] - edge)
    prev_end = lead
    for s, e in segments:
        silence = s - prev_end
        if silence > 0:
            keep = min(silence, gap)
            pieces.append(wave[s - keep:s])
            pos += keep
        pieces.append(wave[s:e])
        out_segs.append((pos, pos + (e - s)))
        pos += e - s
        prev_end = e

    tail = min(wave.size, prev_end + edge)
    if tail > prev_end:
        pieces.append(wave[prev_end:tail])
        pos += tail - prev_end

    out = np.concatenate(pieces) if pieces else wave[:0]
    return out, out_segs, (wave.size - out.size) / SAMPLE_RATE


# --------------------------------------------------------------------------- #
# wav encoding
# --------------------------------------------------------------------------- #
def to_wav16(wave: np.ndarray) -> bytes:
    """float32 [-1,1] -> 16-bit PCM WAV bytes. Header written by hand; the
    `wave` module costs ~3x as much for a 44-byte prefix."""
    pcm = np.clip(wave, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype("<i2").tobytes()
    n = len(pcm)
    hdr = b"RIFF" + struct.pack("<I", 36 + n) + b"WAVEfmt " + \
        struct.pack("<IHHIIHH", 16, 1, 1, SAMPLE_RATE, SAMPLE_RATE * 2, 2, 16) + \
        b"data" + struct.pack("<I", n)
    return hdr + pcm


# --------------------------------------------------------------------------- #
# top level
# --------------------------------------------------------------------------- #
@dataclass
class PreparedAudio:
    chunks: list[bytes]           # WAV bytes, in order, each <= 30s
    duration: float               # original recording length, seconds
    sent_seconds: float           # audio actually sent to the model
    speech_seconds: float         # VAD-detected speech in the original
    silence_removed: float
    hard_cuts: int
    truncated: bool               # recording ran past max_total_sec

    @property
    def audio_tokens(self) -> int:
        return int(self.sent_seconds * 1000 / 40)


def prepare(audio_bytes: bytes,
            max_chunk_sec: float = DEFAULT_MAX_CHUNK_SEC,
            max_total_sec: float = 360.0,
            max_silence_sec: float | None = None,
            use_vad: bool = True) -> PreparedAudio:
    """Recording bytes -> the list of WAV parts to hand the model."""
    wave = decode(audio_bytes)
    duration = wave.size / SAMPLE_RATE

    truncated = False
    if duration > max_total_sec:
        wave = wave[:int(max_total_sec * SAMPLE_RATE)]
        truncated = True

    segments: list[tuple[int, int]] = []
    speech = 0.0
    removed = 0.0
    if use_vad:
        segments = speech_segments(wave)
        speech = sum(e - s for s, e in segments) / SAMPLE_RATE
        if max_silence_sec is not None:
            wave, segments, removed = compact_silence(wave, segments, max_silence_sec)

    plan = plan_chunks(wave, segments, max_chunk_sec)
    return PreparedAudio(
        chunks=[to_wav16(wave[c.start:c.end]) for c in plan],
        duration=round(duration, 2),
        sent_seconds=round(wave.size / SAMPLE_RATE, 2),
        speech_seconds=round(speech, 2),
        silence_removed=round(removed, 2),
        hard_cuts=sum(1 for c in plan if c.hard_cut),
        truncated=truncated,
    )
