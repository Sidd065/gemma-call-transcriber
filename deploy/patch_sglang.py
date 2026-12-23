#!/usr/bin/env python3
"""Fix SGLang's Gemma4Unified model so it can run a forward pass at all.

`Gemma4UnifiedForConditionalGeneration` subclasses
`Gemma4ForConditionalGeneration` and reuses its `forward`, but its `__init__`
copied the parent's lm_head block while dropping one line:

    # gemma4_mm.py                       # gemma4_unified.py
    self.lm_head_is_tied = (             text_tie = getattr(...)
        self.pp_group.world_size == 1    if self.pp_group.world_size == 1 and text_tie:
        and text_tie ...)                    self.lm_head = ...
    if self.lm_head_is_tied: ...

The inherited `forward` then reads `self.lm_head_is_tied` and the very first
decode dies with

    AttributeError: 'Gemma4UnifiedForConditionalGeneration' object
                    has no attribute 'lm_head_is_tied'

so the server loads the weights, allocates the KV cache, reports its port, and
fails every request. Verified against sglang 0.5.19.

The patch inserts the missing assignment after the `text_tie = ...` line, which
is a far more stable anchor than the whole block. Idempotent; exits 0 and says
so if the installed version has already been fixed upstream.
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

ANCHOR = re.compile(
    r"^(?P<indent>[ \t]+)text_tie = getattr\(text_config, \"tie_word_embeddings\", True\)$",
    re.M)
ASSIGN = "self.lm_head_is_tied ="


def locate() -> Path:
    spec = importlib.util.find_spec("sglang.srt.models.gemma4_unified")
    if spec is None or not spec.origin:
        sys.exit("sglang.srt.models.gemma4_unified not importable")
    return Path(spec.origin)


def patch(path: Path) -> int:
    src = path.read_text()
    if ASSIGN in src:
        print(f"  {path.name}: already sets lm_head_is_tied, no change")
        return 0

    m = ANCHOR.search(src)
    if not m:
        print(f"  {path.name}: anchor line not found - source has changed. "
              f"Check whether the upstream bug is fixed before removing this patch.",
              file=sys.stderr)
        return 1

    indent = m.group("indent")
    insert = (f"\n{indent}# patched: the inherited forward() reads this attribute\n"
              f"{indent}self.lm_head_is_tied = self.pp_group.world_size == 1 and text_tie")
    out = src[:m.end()] + insert + src[m.end():]

    backup = path.with_suffix(path.suffix + ".orig")
    if not backup.exists():
        backup.write_text(src)
    path.write_text(out)

    # Byte-compile so a syntax error surfaces here, not at server start.
    import py_compile
    try:
        py_compile.compile(str(path), doraise=True)
    except py_compile.PyCompileError as e:
        path.write_text(src)
        sys.exit(f"patch produced invalid Python, reverted: {e}")
    print(f"  {path.name}: inserted lm_head_is_tied (backup at {backup.name})")
    return 0


if __name__ == "__main__":
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else locate()
    print(f"patching {p}")
    sys.exit(patch(p))
