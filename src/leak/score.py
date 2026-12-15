"""Status of every aligned GT mention under one redactor, and the over-redaction accounting of a page.

Status of a top-level GT mention (see align.py for how the OCR span is found):

* `ocr_lost`  : no aligned OCR span with similarity >= T (the entity is not readable in the OCR text, or was not found).
* `redacted`  : the redaction spans cover >= COVER_MIN (50%) of the non-whitespace characters of the aligned OCR span.
* `leaked`    : otherwise (the entity is readable in the OCR text and not (sufficiently) redacted).

"Redacted" means detected as ANY PII label; whether the label is the right one is stored separately (`label_ok`, with
`ACCEPT`: v4 has no FIN/IBAN/patronymic label and confuses ID card and passport, so a compatible-label map is used).
Distractors (non-PII mentions with PII-like labels) go through the same code; for them `redacted` means "falsely flagged".

PATRONYMIC ("Vəli oğlundan"): v4 tags the father's name and leaves the case-inflected "oğlundan/qızına" visible, so the
50% rule on the whole span would call a redacted name "leaked". A patronymic is therefore scored by its father's-name
child (the nested GIVENNAME, `role="patronymic_part"`) when that child is found inside the aligned span (child similarity
>= 0.5); otherwise by the whole span. `cover_frac_whole` keeps the whole-span coverage so that both ways are reportable.

Over-redaction: every redacted non-whitespace character of a page is attributed to (a) an aligned PII mention,
(b) an aligned distractor, (c) neither ("neutral"). Initials are not aligned, so a redacted initial counts as neutral
(101 initials in dev, one character each).
"""
from __future__ import annotations

import bisect
from collections import Counter

from rapidfuzz.distance import Levenshtein

from ..common import gt as gtmod
DIACRITICS = frozenset("əığşçöüƏİĞŞÇÖÜ")  # Azerbaijani letters with diacritics
from ..redact.base import union_intervals
from ..redact.homoglyph import LOOKALIKE_CHARS, fold_homoglyphs, is_cyrillic_or_greek
from . import align as A

COVER_MIN = 0.5
DEFAULT_T = 0.7          # fixed on dev by the hand check and the null-alignment check (the earlier OCR leakage report (not included), "Threshold T"); changed only there

# GT label -> predicted labels that count as "the right label" (any-PII detection is the headline, this is secondary)
_ID = {"FIN", "IDCARDNUM", "PASSPORTNUM", "DRIVERLICENSENUM"}
_NAME = {"GIVENNAME", "SURNAME"}
ACCEPT = {
    "GIVENNAME": _NAME, "SURNAME": _NAME, "PATRONYMIC": {"PATRONYMIC"} | _NAME,
    "FIN": _ID, "IDCARDNUM": _ID, "PASSPORTNUM": _ID, "TAXNUM": {"TAXNUM"},
    "IBAN": {"IBAN"}, "CREDITCARDNUMBER": {"CREDITCARDNUMBER"},
    "TELEPHONENUM": {"TELEPHONENUM"}, "EMAIL": {"EMAIL"}, "DATE": {"DATE"},
    "ADDRESS": {"STREET", "BUILDINGNUM", "CITY", "ADDRESS", "ZIPCODE"}, "CITY": {"CITY"},
    "STREET": {"STREET"}, "BUILDINGNUM": {"BUILDINGNUM"},
}


def status_at(sim, cover_frac, T: float, cover_min: float = COVER_MIN) -> str:
    if sim is None or sim < T:
        return "ocr_lost"
    return "redacted" if cover_frac >= cover_min else "leaked"


# ------------------------------------------------------------------ coverage
def _in(intervals, starts, i: int) -> bool:
    k = bisect.bisect_right(starts, i) - 1
    return k >= 0 and i < intervals[k][1]


def coverage(text: str, intervals, start: int, end: int) -> tuple[int, int]:
    """(covered non-whitespace characters, non-whitespace characters) of text[start:end] under merged `intervals`."""
    starts = [a for a, _ in intervals]
    tot = cov = 0
    for i in range(start, end):
        if text[i].isspace():
            continue
        tot += 1
        if _in(intervals, starts, i):
            cov += 1
    return cov, tot


def best_overlap_label(spans, start: int, end: int):
    best, lab = 0, None
    for s in spans:
        ov = min(end, s.end) - max(start, s.start)
        if ov > best:
            best, lab = ov, s.label
    return lab


# ------------------------------------------------------------------ corruption analysis
def corruption(gt_text: str, ocr_text: str) -> dict:
    """Classify how the aligned OCR string differs from the GT string (raw characters).

    Per differing character pair (Levenshtein opcodes; the optimal alignment is not unique, so a cluster of adjacent
    errors can be split differently by another tie-break):
      lookalike    : OCR char is a Cyrillic/Greek/schwa look-alike whose fold equals the GT char
      digit_letter : digit <-> letter substitution (0/O, 1/l, 5/S, 8/B ...), excluding look-alikes
      diacritic    : a GT diacritic letter (ə ı ğ ş ç ö ü ...) replaced by anything else or deleted
      other        : any other substitution, deletion or insertion
    `cat` is exact | <class>_only | mixed. `lookalike_any` is True if the OCR string contains any look-alike character
    (even where the GT character also differs)."""
    flags: Counter = Counter()
    if gt_text == ocr_text:
        return {"cat": "exact", "flags": [], "lookalike_any": False}
    for tag, i1, i2, j1, j2 in Levenshtein.opcodes(gt_text, ocr_text):
        if tag == "equal":
            continue
        n = max(i2 - i1, j2 - j1)
        for k in range(n):
            gc = gt_text[i1 + k] if i1 + k < i2 else None
            oc = ocr_text[j1 + k] if j1 + k < j2 else None
            if gc is not None and oc is not None:
                if oc in LOOKALIKE_CHARS and fold_homoglyphs(oc) == gc:
                    flags["lookalike"] += 1
                elif (gc.isdigit() and oc.isalpha()) or (gc.isalpha() and oc.isdigit()):
                    flags["digit_letter"] += 1
                elif gc in DIACRITICS:
                    flags["diacritic"] += 1
                else:
                    flags["other"] += 1
            elif gc is not None:
                flags["diacritic" if gc in DIACRITICS else "other"] += 1
            else:
                flags["other"] += 1
    kinds = sorted(flags)
    cat = f"{kinds[0]}_only" if len(kinds) == 1 else "mixed"
    return {"cat": cat, "flags": kinds,
            "lookalike_any": any(c in LOOKALIKE_CHARS or is_cyrillic_or_greek(c) for c in ocr_text)}


# ------------------------------------------------------------------ page scoring
def _mention_meta(e: dict) -> dict:
    return {"mention_id": e["mention_id"], "label": e["label"], "group": e["group"], "surface": e["surface"],
            "kind": e["kind"], "role": e.get("role"), "has_diacritic": e.get("has_diacritic"),
            "gt_text": e["text"], "gt_start": e["start"], "gt_end": e["end"]}


def score_page(doc: dict, page_no: int, ocr_text: str, aligned, spans, T: float = DEFAULT_T, with_children: bool = True):
    """Return (mention_records, page_record) for one page, one redactor, threshold T.

    `aligned` comes from `align.align_page` (or `identity_alignment` for C0); `spans` are the redactor's spans on `ocr_text`.
    Mention records keep `sim`, `sim_raw` and `cover_frac` so that other thresholds can be evaluated without re-running."""
    page = next(p for p in doc["pages"] if p["page_no"] == page_no)
    ents = {e["mention_id"]: e for e in page["entities"]}
    iv = union_intervals(spans)
    recs = []
    kind_at = {}                                     # ocr char index -> 1 PII / 2 distractor (aligned, sim >= T)
    for a in aligned:
        e = ents[a.mention_id]
        r = _mention_meta(e)
        r.update(doc_id=doc["doc_id"], page_no=page_no, ocr_start=a.ocr_start, ocr_end=a.ocr_end, ocr_text=None,
                 sim=a.sim, sim_raw=a.sim_raw, ctx=a.ctx, n_candidates=a.n_candidates, cover_frac=None, span_chars=None,
                 cover_chars=None, cover_frac_whole=None, pred_label=None, label_ok=None, exact=None, exact_folded=None, lookalike=None,
                 corruption=None, flags=None, children=None)
        if a.aligned:
            o = ocr_text[a.ocr_start:a.ocr_end]
            cov, tot = coverage(ocr_text, iv, a.ocr_start, a.ocr_end)
            r["ocr_text"] = o
            r["span_chars"], r["cover_chars"] = tot, cov
            r["cover_frac"] = r["cover_frac_whole"] = (cov / tot) if tot else 0.0
            r["pred_label"] = best_overlap_label(spans, a.ocr_start, a.ocr_end)
            r["label_ok"] = bool(r["pred_label"] and r["pred_label"] in ACCEPT.get(a.label, {a.label}))
            r["exact"] = o == a.gt_text
            r["exact_folded"] = fold_homoglyphs(o) == a.gt_text
            c = corruption(a.gt_text, o)
            r["corruption"], r["flags"], r["lookalike"] = c["cat"], c["flags"], c["lookalike_any"]
        if a.aligned and with_children and e["is_pii"] and a.label in ("ADDRESS", "PATRONYMIC"):
            r["children"] = _children(doc, page_no, e, a, ocr_text, iv, T)
            if a.label == "PATRONYMIC":
                ch = [c for c in r["children"] if c["sim"] is not None and c["sim"] >= 0.5]
                if ch:
                    r["cover_frac"] = ch[0]["cover_frac"]
        r["status"] = status_at(a.sim if a.aligned else None, r["cover_frac"], T)
        if a.aligned and a.sim >= T:
            tag = 1 if e["is_pii"] else 2
            for i in range(a.ocr_start, a.ocr_end):
                kind_at[i] = tag
        recs.append(r)

    nonws = sum(1 for c in ocr_text if not c.isspace())
    red = pii = dis = neu = 0
    starts = [a for a, _ in iv]
    for i, ch in enumerate(ocr_text):
        if ch.isspace() or not _in(iv, starts, i):
            continue
        red += 1
        k = kind_at.get(i, 0)
        pii += k == 1
        dis += k == 2
        neu += k == 0
    neutral = []
    for s in spans:
        if not any(kind_at.get(i, 0) for i in range(s.start, s.end)):
            neutral.append([s.label, ocr_text[s.start:s.end]])
    page_rec = {"doc_id": doc["doc_id"], "page_no": page_no, "n_chars": len(ocr_text), "n_nonws": nonws,
                "red_chars": red, "red_on_pii": pii, "red_on_distractor": dis, "red_neutral": neu,
                "n_spans": len(spans), "n_neutral_spans": len(neutral), "neutral_spans": neutral[:60]}
    return recs, page_rec


def _children(doc, page_no, parent_e, parent_a, ocr_text, iv, T):
    out = []
    for p, c in gtmod.children(doc):
        if p != page_no or c["parent"] != parent_e["mention_id"]:
            continue
        hit = A.align_child(c["text"], ocr_text, parent_a)
        rec = {"label": c["label"], "role": c.get("role"), "gt_text": c["text"], "sim": None, "cover_frac": None,
               "status": "ocr_lost"}
        if hit:
            st, en, sim = hit
            cov, tot = coverage(ocr_text, iv, st, en)
            rec.update(sim=sim, cover_frac=(cov / tot) if tot else 0.0)
            rec["status"] = status_at(sim, rec["cover_frac"], T)
        out.append(rec)
    return out
