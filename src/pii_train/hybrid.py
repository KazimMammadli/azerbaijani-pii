"""Calibrated hybrid redactor combining token-classification and GLiNER with deterministic guards."""
from __future__ import annotations

import re
from typing import Sequence

from ..redact.base import Redactor, Span, validate_spans
from ..redact.rules import iban_mod97_ok, luhn_ok
from .bio import resolve_overlapping_spans

_NAME_OR_LOC_GUARD_LABELS = frozenset({"GIVENNAME", "SURNAME", "CITY", "STREET"})


def _overlap(a: Span, b: Span) -> bool:
    return a.start < b.end and b.start < a.end


def _is_capitalized_word(snippet: str) -> bool:
    for ch in snippet.strip():
        if ch.isalpha():
            return ch.isupper()
    return False


class CalibratedHybridRedactor(Redactor):
    """Fuses token-classification and GLiNER spans using calibrated thresholds and checksum guards."""

    name = "pii_hybrid"

    def __init__(
        self,
        token_redactor: Redactor,
        gliner_redactor: Redactor,
        *,
        gliner_label_thresholds: dict[str, float] | None = None,
        gliner_default_threshold: float = 0.4,
        token_weight: float = 0.55,
        gliner_weight: float = 0.45,
        guard_creditcard_luhn: bool = True,
        guard_iban_mod97: bool = True,
        guard_low_conf_name_score: float = 0.65,
    ) -> None:
        self.token_redactor = token_redactor
        self.gliner_redactor = gliner_redactor
        self.gliner_label_thresholds = dict(gliner_label_thresholds or {})
        self.gliner_default_threshold = float(gliner_default_threshold)
        self.token_weight = float(token_weight)
        self.gliner_weight = float(gliner_weight)
        self.guard_creditcard_luhn = bool(guard_creditcard_luhn)
        self.guard_iban_mod97 = bool(guard_iban_mod97)
        self.guard_low_conf_name_score = float(guard_low_conf_name_score)

    def _keep_gliner_only(self, text: str, sp: Span) -> bool:
        th = self.gliner_label_thresholds.get(sp.label, self.gliner_default_threshold)
        if sp.score < th:
            return False
        snippet = text[sp.start : sp.end]
        if sp.label == "CREDITCARDNUMBER" and self.guard_creditcard_luhn:
            digits = re.sub(r"\D", "", snippet)
            if 13 <= len(digits) <= 19 and not luhn_ok(digits):
                return False
            if len(digits) < 13:
                return False
        if sp.label == "IBAN" and self.guard_iban_mod97 and sp.score < 0.90:
            alnum = re.sub(r"[^A-Za-z0-9]", "", snippet).upper()
            if len(alnum) == 28 and alnum.startswith("AZ") and not iban_mod97_ok(alnum):
                return False
        if sp.label in _NAME_OR_LOC_GUARD_LABELS and sp.score < self.guard_low_conf_name_score:
            if not _is_capitalized_word(snippet):
                return False
        return True

    def fuse_spans(
        self,
        text: str,
        tok_spans: Sequence[Span],
        gl_spans: Sequence[Span],
    ) -> list[Span]:
        """Fuse token-model and GLiNER spans for a single document."""
        accepted: list[Span] = []

        for tsp in tok_spans:
            matching_gl = [g for g in gl_spans if g.label == tsp.label and _overlap(tsp, g)]
            if matching_gl:
                best_gl = max(matching_gl, key=lambda g: g.score)
                fused_score = self.token_weight * tsp.score + self.gliner_weight * best_gl.score + 0.15
                accepted.append(Span(tsp.start, tsp.end, tsp.label, min(1.0, fused_score)))
            else:
                accepted.append(Span(tsp.start, tsp.end, tsp.label, tsp.score * self.token_weight + 0.25))

        for gsp in gl_spans:
            if any(_overlap(gsp, tsp) for tsp in tok_spans):
                continue
            if self._keep_gliner_only(text, gsp):
                accepted.append(Span(gsp.start, gsp.end, gsp.label, gsp.score * self.gliner_weight + 0.20))

        resolved = resolve_overlapping_spans(accepted)
        validate_spans(text, resolved)
        return resolved

    def redact(self, text: str) -> list[Span]:
        tok_spans = self.token_redactor.redact(text)
        gl_spans = self.gliner_redactor.redact(text)
        return self.fuse_spans(text, tok_spans, gl_spans)

    def redact_many(self, texts: list[str]) -> list[list[Span]]:
        if not texts:
            return []
        tok_all = self.token_redactor.redact_many(texts)
        gl_all = self.gliner_redactor.redact_many(texts)
        return [self.fuse_spans(t, ts, gs) for t, ts, gs in zip(texts, tok_all, gl_all)]
