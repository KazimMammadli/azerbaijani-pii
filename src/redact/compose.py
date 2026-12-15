"""Compositions of redactors: homoglyph-folded variants (R1h, R3h, R4h) and the union (R4)."""
from __future__ import annotations

from .base import Redactor, Span, validate_spans
from .homoglyph import fold_homoglyphs


class Homoglyph(Redactor):
    """Fold look-alike characters (1:1, length preserving) before detection; offsets are valid on the original text."""

    def __init__(self, inner: Redactor, name: str):
        self.inner = inner
        self.name = name

    def redact(self, text: str) -> list[Span]:
        return self.redact_many([text])[0]

    def redact_many(self, texts: list[str]) -> list[list[Span]]:
        out = self.inner.redact_many([fold_homoglyphs(t) for t in texts])
        for t, sp in zip(texts, out):
            validate_spans(t, sp)
        return out


class Union(Redactor):
    """R4 = union of the spans of its parts (spans of different parts may overlap; coverage is the union)."""

    def __init__(self, parts: list[Redactor], name: str):
        self.parts = parts
        self.name = name

    def redact(self, text: str) -> list[Span]:
        return self.redact_many([text])[0]

    def redact_many(self, texts: list[str]) -> list[list[Span]]:
        per_part = [p.redact_many(texts) for p in self.parts]
        out = []
        for i in range(len(texts)):
            sp = [s for part in per_part for s in part[i]]
            sp.sort(key=lambda s: (s.start, s.end))
            out.append(sp)
        return out


class Memo(Redactor):
    """Cache by text so that R4 and R4h reuse the (expensive) model runs of R3 and R3h."""

    def __init__(self, inner: Redactor):
        self.inner = inner
        self.name = inner.name
        self._m: dict[str, list[Span]] = {}

    def __getattr__(self, item):          # e.g. window_count of the wrapped V4Redactor
        if item in ("inner", "_m"):
            raise AttributeError(item)
        return getattr(self.inner, item)

    def redact(self, text: str) -> list[Span]:
        return self.redact_many([text])[0]

    def redact_many(self, texts: list[str]) -> list[list[Span]]:
        todo = [t for t in dict.fromkeys(texts) if t not in self._m]
        if todo:
            for t, sp in zip(todo, self.inner.redact_many(todo)):
                self._m[t] = sp
        return [list(self._m[t]) for t in texts]
