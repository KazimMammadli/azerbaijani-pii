"""R_oracle (analysis only): redacts exactly the aligned OCR span of every GT PII mention.

It is not a text-to-spans function: it needs the alignment that the scorer computes (src/leak/align.py), so
`needs_alignment` is True and the runner hands it the aligned spans of the page. By construction it leaves no aligned
mention leaked (and the `ocr_lost` share equals that of every other redactor), so it is a sanity check of the scoring
path (coverage rule, status logic, page aggregation) and of the over-redaction accounting, not a model.
"""
from __future__ import annotations

from .base import Redactor, Span


class OracleRedactor(Redactor):
    name = "R_oracle"
    needs_alignment = True

    def redact(self, text: str) -> list[Span]:
        raise TypeError("R_oracle needs the alignment: use spans_from_alignment")

    @staticmethod
    def spans_from_alignment(aligned_pii) -> list[Span]:
        """`aligned_pii`: iterable of (ocr_start, ocr_end, label) for the aligned PII mentions (sim >= T)."""
        return [Span(s, e, lab, 1.0) for s, e, lab in aligned_pii]
