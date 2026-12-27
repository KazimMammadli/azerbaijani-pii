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


WORD_LABELS = frozenset({"GIVENNAME", "SURNAME", "PATRONYMIC", "CITY", "STREET"})
_WORD_TAIL = "'’ʼ-"


def extend_to_word_end(text: str, spans, labels=WORD_LABELS) -> list:
    """Stretch name / place spans over a trailing case suffix ("[Bakı]da" -> "[Bakıda]") so masking hides it.

    Models trained on the stem-span convention (v7+) stop before Azerbaijani case suffixes; this keeps the masked
    output identical to a whole-word mask. Spans of other labels are returned unchanged.
    """
    out = []
    n = len(text)
    for s in spans:
        if s.label in labels:
            e = s.end
            while e < n and (text[e].isalpha() or (text[e] in _WORD_TAIL and e + 1 < n and text[e + 1].isalpha())):
                e += 1
            if e != s.end:
                s = s._replace(end=e)
        out.append(s)
    return out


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
