#!/usr/bin/env python3
"""Repair the audio_config of google/gemma-4-12B-it-qat-w4a16-ct.

The QAT export dropped three fields that the bf16 release carries:

    audio_samples_per_token: 640
    hidden_size:             640
    output_proj_dims:        640

Without `hidden_size` the audio config falls back to its class default, the
encoder-free audio projection is built as Linear(1536 -> 3840) instead of
Linear(640 -> 3840), and loading dies with

    Attempted to load weight (torch.Size([3840, 640]))
    into parameter (torch.Size([3840, 1536]))

Values are taken from the matching un-quantized repo when it is reachable, and
fall back to `audio_embed_dim` (640 on every Gemma 4 audio model) otherwise.
Idempotent; a no-op on a config that is already complete.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

NEEDED = ("audio_samples_per_token", "hidden_size", "output_proj_dims")
REFERENCE = os.getenv("REFERENCE_MODEL", "google/gemma-4-12B-it")


def reference_audio_config() -> dict:
    try:
        import urllib.request
        url = f"https://huggingface.co/{REFERENCE}/resolve/main/config.json"
        with urllib.request.urlopen(url, timeout=30) as r:
            return (json.loads(r.read()).get("audio_config") or {})
    except Exception as e:
        print(f"  (reference {REFERENCE} unreachable: {e}; using audio_embed_dim)")
        return {}


def patch(config_path: Path) -> bool:
    cfg = json.loads(config_path.read_text())
    audio = cfg.get("audio_config")
    if not audio:
        print("  no audio_config; nothing to patch")
        return False

    missing = [k for k in NEEDED if k not in audio]
    if not missing:
        print("  audio_config already complete")
        return False

    ref = reference_audio_config()
    fallback = audio.get("audio_embed_dim") or ref.get("audio_embed_dim") or 640
    for k in missing:
        audio[k] = ref.get(k, fallback)
    print(f"  added {({k: audio[k] for k in missing})}")

    # snapshot_download leaves config.json as a symlink into the blob store;
    # replacing it in place would corrupt the shared blob.
    if config_path.is_symlink():
        config_path.unlink()
    config_path.write_text(json.dumps(cfg, indent=2))
    return True


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: patch_config.py <model-dir-or-config.json>")
    p = Path(sys.argv[1])
    p = p if p.name == "config.json" else p / "config.json"
    print(f"patching {p}")
    patch(p)
