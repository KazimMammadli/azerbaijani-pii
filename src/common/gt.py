"""Ground-truth access helpers with the scoring conventions made explicit.

Conventions (see also reports/01_corpus.md, "How to score"):

* Count ONE level only. Entities form a shallow tree (`parent` is the mention id of the enclosing entity,
  `top_level` is `parent is None`). ADDRESS contains STREET, BUILDINGNUM, CITY; PATRONYMIC contains the
  father's GIVENNAME (role "patronymic_part"). Score top-level mentions; children are for diagnostics.
* Only `is_pii` mentions are PII. Distractors (`kind == "distractor"`) share PII label names on purpose.
* Single-letter initials have their own label GIVENNAME_INITIAL and are excluded by default.
* LEAKAGE MUST BE SPAN-ALIGNED, not a substring search over the page: the same string (a city name, a
  surname) can legitimately occur as a non-PII mention elsewhere. Match predicted/remaining spans against
  the ground-truth span with `overlaps` (inflected spans include the case suffix, so exact equality is too
  strict; use overlap or normalized stem matching).
* A BUILDINGNUM alone is never a page-leak trigger (it is a child of ADDRESS, never top-level).
"""
from __future__ import annotations

INITIAL_LABEL = "GIVENNAME_INITIAL"


def top_level(doc: dict, page_no: int | None = None):
    for pg in doc["pages"]:
        if page_no is not None and pg["page_no"] != page_no:
            continue
        for e in pg["entities"]:
            if e["parent"] is None:
                yield pg["page_no"], e


def pii_mentions(doc: dict, include_initials: bool = False, page_no: int | None = None):
    """Top-level PII mentions as (page_no, entity). Initials excluded unless include_initials."""
    for p, e in top_level(doc, page_no):
        if not e["is_pii"]:
            continue
        if e["label"] == INITIAL_LABEL and not include_initials:
            continue
        yield p, e


def children(doc: dict):
    """Nested mentions (STREET/BUILDINGNUM/CITY under ADDRESS, patronymic_part under PATRONYMIC): diagnostics only."""
    for pg in doc["pages"]:
        for e in pg["entities"]:
            if e["parent"] is not None:
                yield pg["page_no"], e


def distractors(doc: dict):
    for p, e in top_level(doc):
        if not e["is_pii"]:
            yield p, e


def overlaps(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start < b_end and b_start < a_end


def name_mentions_for_balance(doc: dict):
    """Base-form given-name and surname mentions (the unit of the mention-level diacritic balance)."""
    for pg in doc["pages"]:
        for e in pg["entities"]:
            if e["label"] in ("GIVENNAME", "SURNAME") and e["role"] in ("given", "surname") and e["surface"] == "base":
                yield e
