"""R3: LocalDoc/pii-ner-azerbaijani-v4 with its own post-processing (`PiiNer.predict`, postprocess=True).

The model is loaded from the local HF cache with the `pii_ner.py` shipped in the snapshot, exactly like
`scripts/00_pii_smoke.py` (no download). Every entity the model returns (any of its 16 labels, including TIME and AGE)
is a redaction span: a deployed redactor replaces everything the model finds, so over-redaction on non-PII labels is
part of what is measured.

Long pages: `PiiNer` tokenizes the whole page text, cuts it into 512-token windows with a 128-token overlap (built by
hand in `PiiNer._windows`), averages the token probabilities of overlapping windows and maps the tokens back to
character offsets of the text it was given. Offsets therefore refer to the text passed to `redact`, however long it is.
`tests/test_redact_v4.py` checks this on a text of several windows (an entity in the last window is found at the right
offset) and `window_count` reports how many windows a page needs.
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

from .base import Redactor, Span, validate_spans

SNAPSHOT_GLOB = os.path.expanduser("~/.cache/huggingface/hub/models--LocalDoc--pii-ner-azerbaijani-v4/snapshots/*")


def snapshot_path() -> str:
    hits = sorted(glob.glob(SNAPSHOT_GLOB))
    if not hits:
        raise FileNotFoundError("LocalDoc/pii-ner-azerbaijani-v4 is not in the local HF cache (no download is attempted)")
    return hits[-1]


_NER_CACHE: dict = {}


def load_ner(device: str | None = None):
    """Load (once per device) the PiiNer of the cached v4 snapshot."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    key = device or "auto"
    if key not in _NER_CACHE:
        path = snapshot_path()
        if path not in sys.path:
            sys.path.append(path)
        from pii_ner import PiiNer  # noqa: WPS433 (module lives in the model snapshot)
        _NER_CACHE[key] = PiiNer.from_pretrained(Path(path), device=device, postprocess=True)
    return _NER_CACHE[key]


class V4Redactor(Redactor):
    name = "R3"

    def __init__(self, device: str | None = None):
        self.device = device
        self.ner = load_ner(device)
        self._memo: dict[str, list[Span]] = {}

    def _to_spans(self, text, ents):
        spans = [Span(int(e["start"]), int(e["end"]), e["label"], float(e["score"])) for e in ents if e["end"] > e["start"]]
        validate_spans(text, spans)
        return spans

    def redact(self, text: str) -> list[Span]:
        return self.redact_many([text])[0]

    def redact_many(self, texts: list[str]) -> list[list[Span]]:
        todo = [t for t in dict.fromkeys(texts) if t not in self._memo]
        if todo:
            for t, ents in zip(todo, self.ner.predict(todo)):
                self._memo[t] = self._to_spans(t, ents)
        return [list(self._memo[t]) for t in texts]

    def clear_cache(self):
        self._memo.clear()

    def window_count(self, text: str) -> int:
        """Number of 512-token windows the model needs for this text (1 = fits in one window)."""
        n = len(self.ner.tok(text, add_special_tokens=False, truncation=False)["input_ids"])
        body = self.ner.max_len - 2
        step = body - self.ner.stride
        return 1 if n <= body else 1 + -(-(n - body) // step)
