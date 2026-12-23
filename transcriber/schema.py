"""Wire and domain types. `Turn`/`Transcript` keep the shape the original
standalone script exposed so existing callers do not have to change."""
from __future__ import annotations

from dataclasses import dataclass, field

# Below this, a missing customer side is not evidence the customer was silent.
# Measured: no CUSTOMER turn on 60% of <=15s calls that production judged
# qualified, 6% of 16-30s, 3% of 31-60s, 0% above.
CUSTOMER_RELIABLE_ABOVE_SECONDS = 30

SPEAKERS = ("AGENT", "CUSTOMER", "MACHINE")

TRANSCRIPT_SCHEMA = {
    "type": "object",
    "properties": {
        "transcript": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "speaker": {"type": "string", "enum": list(SPEAKERS)},
                    "text": {"type": "string"},
                },
                "required": ["speaker", "text"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["transcript"],
    "additionalProperties": False,
}


@dataclass
class Turn:
    speaker: str
    text: str

    def to_dict(self) -> dict:
        return {"speaker": self.speaker, "text": self.text}


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    audio_tokens: int = 0
    chunks: int = 0
    hard_cuts: int = 0
    queue_ms: int = 0
    audio_fetch_ms: int = 0
    prepare_ms: int = 0
    infer_ms: int = 0
    total_ms: int = 0
    attempts: int = 1
    thinking_chars: int = 0
    finish_reason: str = ""
    worker: str = ""

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class Transcript:
    turns: list[Turn] = field(default_factory=list)
    seconds: float = 0.0                 # original recording length
    sent_seconds: float = 0.0            # audio actually given to the model
    speech_seconds: float = 0.0
    truncated: bool = False              # recording ran past the cap and was cut
    output_truncated: bool = False       # generation hit max_tokens; turns are partial
    customer_unreliable: bool = False    # too short to trust a missing customer side
    usage: Usage = field(default_factory=Usage)

    @property
    def has_customer(self) -> bool:
        return any(t.speaker == "CUSTOMER" for t in self.turns)

    def text(self, speaker: str | None = None) -> str:
        return "\n".join(f"{t.speaker}: {t.text}" for t in self.turns
                         if speaker is None or t.speaker == speaker)

    def customer_said(self) -> str:
        """Only the called party's words. An empty string is ambiguous when
        `customer_unreliable` is set."""
        return " ".join(t.text for t in self.turns
                        if t.speaker == "CUSTOMER").strip()

    def to_dict(self) -> dict:
        return {
            "transcript": [t.to_dict() for t in self.turns],
            "seconds": self.seconds,
            "sent_seconds": self.sent_seconds,
            "speech_seconds": self.speech_seconds,
            "truncated": self.truncated,
            "output_truncated": self.output_truncated,
            "customer_unreliable": self.customer_unreliable,
            "has_customer": self.has_customer,
            "usage": self.usage.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Transcript":
        u = d.get("usage") or {}
        known = Usage().__dict__.keys()
        return cls(
            turns=[Turn(speaker=t.get("speaker", ""), text=t.get("text", ""))
                   for t in (d.get("transcript") or [])],
            seconds=d.get("seconds", 0.0),
            sent_seconds=d.get("sent_seconds", 0.0),
            speech_seconds=d.get("speech_seconds", 0.0),
            truncated=bool(d.get("truncated")),
            output_truncated=bool(d.get("output_truncated")),
            customer_unreliable=bool(d.get("customer_unreliable")),
            usage=Usage(**{k: v for k, v in u.items() if k in known}),
        )
