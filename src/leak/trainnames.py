"""Which name tokens did az-ner see as PER in its training data? (read-only look at the az-ner CoNLL file, analysis only)

The az-ner checkpoint was trained on azWikiNER (Wikipedia), the dev documents of this project use names compiled for this project.
If R2 finds a name more often when the exact (case-folded) token occurs as a PER token in the az-ner training file, part of its
recall is memorisation of names and not generalisation. `seen_per_tokens` returns that set; the file is only read.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

DEFAULT_TRAIN = os.path.expanduser("~/Projects/az-ner/data/resplit/train_gold.conll")
_WORD = re.compile(r"\w+", re.UNICODE)


def az_lower(s: str) -> str:
    return s.replace("İ", "i").replace("I", "ı").lower()


def seen_per_tokens(path: str | os.PathLike | None = None) -> set[str] | None:
    """Case-folded tokens tagged B-PER/I-PER in the az-ner training file; None if the file is not there."""
    p = Path(path or os.environ.get("AZ_NER_TRAIN_CONLL") or DEFAULT_TRAIN)
    if not p.exists():
        return None
    out = set()
    for line in p.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) == 2 and parts[1] in ("B-PER", "I-PER"):
            out.add(az_lower(parts[0]))
    return out


def is_seen(surface: str, seen: set[str]) -> bool:
    """True if every word of `surface` occurs as a PER token in the training file (exact, case-folded)."""
    words = _WORD.findall(az_lower(surface))
    return bool(words) and all(w in seen for w in words)
