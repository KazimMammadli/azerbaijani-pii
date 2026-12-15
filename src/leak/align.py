"""Alignment of ground-truth mentions to the OCR text of the same page.

Problem: the OCR text differs from the GT text (errors, other line breaks, sometimes another reading order, sometimes
missing parts), and the same string (a surname, a city) occurs several times on a page. One global alignment of the
two texts would break under reordering, so the alignment is done per mention:

1. CANDIDATES. For a mention string s the OCR text is searched with Sellers' semi-global edit-distance DP (free start
   and end in the OCR text; insertions, deletions and substitutions cost 1; comparison is case-sensitive and
   whitespace-insensitive in the sense that every whitespace character of the OCR text counts as one space). The
   best-scoring non-overlapping end positions give up to MAX_CANDS candidate spans, each with the normalized
   Levenshtein similarity sim = 1 - dist / max(len(s), len(span)) (rapidfuzz). Candidates below CAND_FLOOR are dropped.
2. CONTEXT. A candidate also gets a context similarity: the GT text just before/after the mention (up to CTX_W characters,
   not beyond the GT block's line break) against the OCR text just before/after the candidate (not beyond the OCR line
   break), on folded text; only the common length is compared and missing evidence counts as neutral. Context beyond a
   line is not used because the reading order can differ. Context is a tie-breaker for repeated strings, never a gate:
   status is decided by `sim` only.
3. ONE-TO-ONE. All (mention, candidate) pairs of a page are sorted by
       score = sim + CTX_WEIGHT * ctx - BOUNDARY_PENALTY * (number of word boundaries the candidate violates)
   and assigned greedily; a mention takes its best still-free candidate and an OCR location is used by at most one
   mention. PII mentions and distractors (non-PII mentions with PII-like labels) compete in the same assignment, so a
   distractor cannot lose its location to a PII mention or the other way round. Initials (single letters) are not aligned.

SIMILARITY IS VISUAL. The OCR text is homoglyph-folded (src/redact/homoglyph.py, 1:1, so offsets are unchanged) before
the search and before `sim` is computed: a Cyrillic letter that looks identical to the Latin one is not an edit, because a
reader sees the same name. Counting it as an edit would move look-alike-corrupted mentions to `ocr_lost` and hide exactly
the leakage the study asks about. The raw similarity (no folding) is stored as `sim_raw` and the report gives the headline
numbers with it as a sensitivity row.

The alignment does not depend on the redactor and not on the threshold T (candidates are kept down to CAND_FLOOR; T only
decides which alignments count as "present" in `score.py`).
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
from rapidfuzz.distance import Levenshtein

from ..common import gt as gtmod
from ..redact.homoglyph import fold_homoglyphs

CAND_FLOOR = 0.4
CTX_W = 20
CTX_WEIGHT = 0.25
BOUNDARY_PENALTY = 0.10
MAX_CANDS = 8
_BIG = 10 ** 6
_WS = re.compile(r"\s")


def norm_ws(s: str) -> str:
    """Every whitespace character -> one space (length preserving)."""
    return _WS.sub(" ", s)


def _codes(s: str) -> np.ndarray:
    return np.fromiter((ord(c) for c in s), dtype=np.int32, count=len(s))


def sellers_matrix(s_codes: np.ndarray, o_codes: np.ndarray) -> np.ndarray:
    """D[i, j] = minimal edit distance between s[:i] and any substring of o ending at j (free start)."""
    L, n = len(s_codes), len(o_codes)
    D = np.empty((L + 1, n + 1), dtype=np.int32)
    D[0, :] = 0
    idx = np.arange(n + 1, dtype=np.int32)
    T = np.empty(n + 1, dtype=np.int32)
    for i in range(1, L + 1):
        prev = D[i - 1]
        cost = (o_codes != s_codes[i - 1]).astype(np.int32)
        T[0] = i
        T[1:] = np.minimum(prev[:-1] + cost, prev[1:] + 1)
        D[i] = np.minimum.accumulate(T - idx) + idx
    return D


def _trace_start(D, s_codes, o_codes, j: int) -> int:
    i = len(s_codes)
    while i > 0:
        d = D[i, j]
        if j > 0 and d == D[i - 1, j - 1] + (1 if s_codes[i - 1] != o_codes[j - 1] else 0):
            i -= 1
            j -= 1
        elif d == D[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return j


def find_spans(s: str, o: str, floor: float = CAND_FLOOR, max_cands: int = MAX_CANDS, lo: int = 0, hi: int | None = None):
    """Candidate OCR spans for the string `s` inside o[lo:hi]: list of (start, end, sim), absolute offsets in `o`."""
    o = norm_ws(o)
    hi = len(o) if hi is None else hi
    seg = o[lo:hi]
    if not s or not seg:
        return []
    sc, oc = _codes(s), _codes(seg)
    L = len(sc)
    D = sellers_matrix(sc, oc)
    work = D[L].copy()
    maxcost = int(np.floor(L * (1.0 - floor) + 1e-9))
    out: list[tuple[int, int, float]] = []
    tries = 0
    while len(out) < max_cands and tries < 4 * max_cands + 16:
        j = int(work.argmin())
        if work[j] > maxcost:
            break
        tries += 1
        st = _trace_start(D, sc, oc, j)
        # equal-cost alternatives for the same location: prefer the longest span (the extra characters are aligned,
        # not inserted: e.g. a 7-character FIN whose last character the OCR changed is taken whole)
        for j2 in range(j + 1, min(len(work), j + L + 1)):
            if work[j2] == work[j] and _trace_start(D, sc, oc, j2) < j:
                j = j2
                st = _trace_start(D, sc, oc, j2)
        if j <= st or any(st < b and a < j for a, b, _ in out):
            work[j] = _BIG
            continue
        sim = Levenshtein.normalized_similarity(s, seg[st:j])
        if sim >= floor:
            out.append((st, j, sim))
        work[st + 1:j + 1] = _BIG
        work[j] = _BIG
    return [(a + lo, b + lo, sim) for a, b, sim in out]


def _side(a: str, b: str, left: bool) -> tuple[float, float]:
    """(similarity, weight) of one context side. `a` = GT side (to the block edge), `b` = OCR side (to the line edge).
    Only the common length is compared (a line wrap shortens one of them); weight = common length / CTX_W."""
    n = min(len(a), len(b))
    if n == 0:
        return 0.5, 0.0
    a2, b2 = (a[-n:], b[-n:]) if left else (a[:n], b[:n])
    return Levenshtein.normalized_similarity(a2, b2), min(n, CTX_W) / CTX_W


def _ctx_sim(gt_raw: str, gs: int, ge: int, ocr_raw: str, st: int, en: int, w: int = CTX_W) -> float:
    """Context similarity of a candidate, computed inside the GT block (text between line breaks of the GT page) and the OCR
    line of the candidate, on homoglyph-folded, whitespace-folded text. Missing evidence counts as neutral 0.5.

    Reading order may differ between GT and OCR, so context beyond the line is not trusted."""
    gl = gt_raw[max(gt_raw.rfind("\n", 0, gs) + 1, gs - w):gs]
    gr = gt_raw[ge:min(ge + w, gt_raw.find("\n", ge) if "\n" in gt_raw[ge:] else len(gt_raw))]
    ol = ocr_raw[max(ocr_raw.rfind("\n", 0, st) + 1, st - w):st]
    orr = ocr_raw[en:min(en + w, ocr_raw.find("\n", en) if "\n" in ocr_raw[en:] else len(ocr_raw))]
    f = lambda x: fold_homoglyphs(norm_ws(x))   # noqa: E731
    (sl, wl), (sr, wr) = _side(f(gl), f(ol), True), _side(f(gr), f(orr), False)
    return (wl * sl + wr * sr + 0.5 * ((1 - wl) + (1 - wr))) / 2


def _boundary_violations(g: str, gs: int, ge: int, o: str, st: int, en: int) -> int:
    v = 0
    if (gs == 0 or not g[gs - 1].isalnum()) and st > 0 and o[st - 1].isalnum() and o[st].isalnum():
        v += 1
    if (ge >= len(g) or not g[ge].isalnum()) and en < len(o) and o[en].isalnum() and o[en - 1].isalnum():
        v += 1
    return v


@dataclass
class Aligned:
    """Alignment of one GT mention. ocr_start/ocr_end/sim are None when no candidate reached CAND_FLOOR."""
    mention_id: str
    label: str
    kind: str                       # "pii" | "distractor"
    gt_start: int
    gt_end: int
    gt_text: str
    ocr_start: int | None = None
    ocr_end: int | None = None
    sim: float | None = None        # normalized Levenshtein on homoglyph-folded text (decides present/lost)
    sim_raw: float | None = None    # normalized Levenshtein on the raw text
    ctx: float | None = None
    n_candidates: int = 0

    @property
    def aligned(self) -> bool:
        return self.ocr_start is not None


def page_mentions(doc: dict, page_no: int, include_initials: bool = False):
    """Top-level mentions of a page to align: PII mentions (initials only on request) and distractors."""
    out = []
    for p, e in gtmod.top_level(doc, page_no):
        if e["label"] == gtmod.INITIAL_LABEL and not include_initials:
            continue
        out.append(e)
    return out


def identity_alignment(mentions) -> list[Aligned]:
    """C0: the 'OCR text' is the GT text, every mention sits at its own span (no search needed or wanted)."""
    return [Aligned(e["mention_id"], e["label"], e["kind"], e["start"], e["end"], e["text"],
                    e["start"], e["end"], 1.0, 1.0, 1.0, 1) for e in mentions]


def align_page(gt_text: str, ocr_text: str, mentions, floor: float = CAND_FLOOR) -> list[Aligned]:
    """Align the top-level `mentions` (GT entity dicts of one page) to `ocr_text`, one-to-one, greedily by score."""
    g = norm_ws(gt_text)
    o_raw = norm_ws(ocr_text)
    o = fold_homoglyphs(o_raw)
    res = [Aligned(e["mention_id"], e["label"], e["kind"], e["start"], e["end"], e["text"]) for e in mentions]
    pairs = []
    dup = Counter(gt_text[e["start"]:e["end"]] for e in mentions)
    for mi, e in enumerate(mentions):
        s = gt_text[e["start"]:e["end"]]
        # a string that occurs k times needs at least k candidates, or the k-th mention would find them all taken
        cands = find_spans(s, o, floor, max_cands=max(MAX_CANDS, dup[s] + 4))
        res[mi].n_candidates = len(cands)
        for ci, (st, en, sim) in enumerate(cands):
            ctx = _ctx_sim(gt_text, e["start"], e["end"], ocr_text, st, en)
            bv = _boundary_violations(g, e["start"], e["end"], o, st, en)
            score = sim + CTX_WEIGHT * ctx - BOUNDARY_PENALTY * bv
            pairs.append((score, mi, st, en, sim, ctx))
    pairs.sort(key=lambda p: (-p[0], p[1], p[2]))
    taken: list[tuple[int, int]] = []
    for score, mi, st, en, sim, ctx in pairs:
        if res[mi].aligned:
            continue
        if any(st < b and a < en for a, b in taken):
            continue
        taken.append((st, en))
        res[mi].ocr_start, res[mi].ocr_end, res[mi].sim, res[mi].ctx = st, en, sim, ctx
        res[mi].sim_raw = Levenshtein.normalized_similarity(res[mi].gt_text, o_raw[st:en])
    return res


def align_child(child_text: str, ocr_text: str, parent: Aligned, floor: float = CAND_FLOOR):
    """Best span of a child mention (STREET, BUILDINGNUM, CITY, father's name) inside its parent's aligned OCR span.

    Returns (start, end, sim) or None. Diagnostics only: no one-to-one assignment among children."""
    if not parent.aligned:
        return None
    c = find_spans(child_text, fold_homoglyphs(ocr_text), floor, max_cands=1, lo=parent.ocr_start, hi=parent.ocr_end)
    return c[0] if c else None
