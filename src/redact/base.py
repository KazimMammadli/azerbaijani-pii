"""Common types for the redactors.

A redactor maps the text of one page to a list of `Span(start, end, label, score)`. Offsets are Python `str` indices
into the text that was passed in (start inclusive, end exclusive). Spans of one redactor may overlap (a union of two
redactors keeps both); consumers take the union of covered characters.
"""
from __future__ import annotations

from typing import NamedTuple


class Span(NamedTuple):
    start: int
    end: int
    label: str
    score: float = 1.0


def validate_spans(text: str, spans) -> None:
    """Raise ValueError if a span is empty or outside the text."""
    for s in spans:
        if not (0 <= s.start < s.end <= len(text)):
            raise ValueError(f"span {tuple(s)} outside text of length {len(text)}")


def union_intervals(spans) -> list[tuple[int, int]]:
    """Sorted, merged (start, end) intervals covered by `spans` (touching intervals are merged)."""
    iv = sorted((s.start, s.end) for s in spans)
    out: list[list[int]] = []
    for a, b in iv:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


class Redactor:
    """Base class. Subclasses implement `redact(text)`; `redact_many` may be overridden for batching."""

    name = "base"
    needs_alignment = False        # only the analysis-only oracle needs the GT alignment

    def redact(self, text: str) -> list[Span]:
        raise NotImplementedError

    def redact_many(self, texts: list[str]) -> list[list[Span]]:
        return [self.redact(t) for t in texts]


class R0(Redactor):
    """No redaction: the upper bound of leakage."""

    name = "R0"

    def redact(self, text: str) -> list[Span]:
        return []
