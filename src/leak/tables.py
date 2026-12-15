"""Metric extraction from the result files (data/leak/*.jsonl): per-document counts and bootstrap CIs.

Definitions (all on top-level GT mentions, initials excluded, PII = `kind == "pii"`):

* status(T): `ocr_lost` if sim < T (sim = homoglyph-folded similarity; `raw=True` uses the raw similarity), else
  `redacted` if cover_frac >= 0.5, else `leaked`. Statuses are recomputed from the stored sim / cover_frac, so the
  threshold can be varied without re-running a redactor.
* entity recall            = redacted / (redacted + leaked)             (present mentions only)
* ocr_lost share           = ocr_lost / all mentions
* page-level leakage       = pages with >= 1 leaked mention of the group scope / pages that contain >= 1 GT mention of
                             that scope. The denominator comes from the ground truth, so it is the same for every
                             redactor, engine and condition (this is what makes paired differences between conditions valid).
* upper bound              = same, but a page also counts when a mention of the scope is ocr_lost (pessimistic: assumes
                             every unreadable mention is still recoverable).
Group scopes: `dc` = direct + contact (the headline), `quasi`, `any`.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from . import pipeline as P
from . import stats as ST
from .score import COVER_MIN, status_at

SCOPES = {"dc": {"direct", "contact"}, "quasi": {"quasi"}, "any": {"direct", "contact", "quasi"}}
COND_ORDER = ["C0", "C1", "C2", "C2S", "C3", "C4", "C5"]
COND_LABEL = {
    "C0": "C0 clean GT text", "C1": "C1 upright", "C2": "C2 upright, default degradation",
    "C2S": "C2S upright, strong degradation", "C3": "C3 rotated, raw", "C4": "C4 rotated + docangle",
    "C5": "C5 phone photo",
}
NAME_LABELS = ("GIVENNAME", "SURNAME")           # "names" of the headline: patronymics are reported separately
CLASS_LABELS = {
    "names": {"GIVENNAME", "SURNAME"},
    "identifiers": {"FIN", "IDCARDNUM", "PASSPORTNUM", "TAXNUM", "IBAN", "CREDITCARDNUMBER"},
    "contact": {"TELEPHONENUM", "EMAIL"},
    "patronymic": {"PATRONYMIC"},
    "quasi": {"DATE", "ADDRESS", "CITY"},
}


def cls(name):
    """Selector (mention record -> bool) of a label class."""
    labs = CLASS_LABELS[name]
    return lambda r: r["label"] in labs


class Sys:
    """One (redactor, engine, condition) result."""

    def __init__(self, redactor, engine, cond, meta, mentions, pages):
        self.redactor, self.engine, self.cond = redactor, engine, cond
        self.meta, self.mentions, self.pages = meta, mentions, pages

    def status(self, r, T, raw=False):
        return status_at(r["sim_raw"] if raw else r["sim"], r["cover_frac"], T)


def load_all(leak_dir: Path) -> dict:
    out = {}
    for f in sorted(Path(leak_dir).glob("*__*__*.jsonl")):
        meta, m, p = P.read_results(f)
        out[(meta["redactor"], meta["engine"], meta["condition"])] = Sys(meta["redactor"], meta["engine"], meta["condition"], meta, m, p)
    return out


class Ctx:
    """Document order and the shared bootstrap index matrix."""

    def __init__(self, doc_ids, n_boot=ST.N_BOOT, seed=ST.SEED):
        self.doc_ids = sorted(doc_ids)
        self.di = {d: i for i, d in enumerate(self.doc_ids)}
        self.n = len(self.doc_ids)
        self.idx = ST.boot_indices(self.n, n_boot, seed)

    # ---- generic counters
    def mention_ratio(self, s: Sys, sel, num, den):
        nu, de = np.zeros(self.n), np.zeros(self.n)
        for r in s.mentions:
            if sel(r) and den(r):
                i = self.di[r["doc_id"]]
                de[i] += 1
                nu[i] += bool(num(r))
        return nu, de

    def page_ratio(self, s: Sys, scope: str, T: float, raw=False, upper=False, sel=None, readable=False):
        """(num, den) per document. Denominator: pages with >= 1 GT in-scope mention; with `readable=True` only pages with
        >= 1 PRESENT (not ocr_lost) in-scope mention. Numerator: pages with >= 1 leaked in-scope mention (`upper`: or ocr_lost)."""
        groups = SCOPES[scope]
        risk, leak, present = defaultdict(bool), defaultdict(bool), defaultdict(bool)
        for r in s.mentions:
            if r["kind"] != "pii" or r["group"] not in groups or (sel and not sel(r)):
                continue
            k = (r["doc_id"], r["page_no"])
            risk[k] = True
            st = s.status(r, T, raw)
            if st != "ocr_lost":
                present[k] = True
            if st == "leaked" or (upper and st == "ocr_lost"):
                leak[k] = True
        nu, de = np.zeros(self.n), np.zeros(self.n)
        for k in risk:
            if readable and not present[k]:
                continue
            i = self.di[k[0]]
            de[i] += 1
            nu[i] += bool(leak[k])
        return nu, de

    def unreadable_pages(self, s: Sys, scope: str, T: float, sel=None):
        """(pages at risk, pages with no present in-scope mention)."""
        a = self.page_ratio(s, scope, T, sel=sel)[1].sum()
        b = self.page_ratio(s, scope, T, sel=sel, readable=True)[1].sum()
        return int(a), int(a - b)

    def char_ratio(self, s: Sys, field: str):
        nu, de = np.zeros(self.n), np.zeros(self.n)
        for p in s.pages:
            i = self.di[p["doc_id"]]
            de[i] += p["red_chars"]
            nu[i] += p[field]
        return nu, de

    # ---- results
    def ci(self, nd):
        return ST.ratio_ci(nd[0], nd[1], self.idx)

    def dropped(self, nd) -> int:
        return ST.n_dropped(nd[0], nd[1], self.idx)

    def lin(self, terms):
        """Paired bootstrap of a signed sum of ratios: terms = [(sign, (num, den)), ...]."""
        return ST.linear_ci([(sg, nd[0], nd[1]) for sg, nd in terms], self.idx)

    def diff(self, a, b):
        return ST.paired_diff_ci(a[0], a[1], b[0], b[1], self.idx)


def pii(r):
    return r["kind"] == "pii"


def recall_nd(ctx: Ctx, s: Sys, T, sel=None, raw=False, level="strict"):
    """Entity recall over present PII mentions. level: strict (cover >= 50%), any (cover > 0), full (cover == 1)."""
    cut = {"strict": None, "any": 1e-9, "full": 1.0}[level]

    def den(r):
        return s.status(r, T, raw) != "ocr_lost"

    def num(r):
        if cut is None:
            return s.status(r, T, raw) == "redacted"
        return (r["cover_frac"] or 0.0) >= cut if cut != 1.0 else (r["cover_frac"] or 0.0) >= 1.0 - 1e-12

    return ctx.mention_ratio(s, (lambda r: pii(r) and (sel is None or sel(r))), num, den)


def lost_nd(ctx: Ctx, s: Sys, T, sel=None, raw=False):
    return ctx.mention_ratio(s, (lambda r: pii(r) and (sel is None or sel(r))),
                             lambda r: s.status(r, T, raw) == "ocr_lost", lambda r: True)


def leak_nd(ctx: Ctx, s: Sys, T, sel=None, raw=False):
    """leaked / all PII mentions (lost ones stay in the denominator)."""
    return ctx.mention_ratio(s, (lambda r: pii(r) and (sel is None or sel(r))),
                             lambda r: s.status(r, T, raw) == "leaked", lambda r: True)


def distractor_flag_nd(ctx: Ctx, s: Sys, T, sel=None):
    """Share of present distractor mentions that were (falsely) redacted."""
    return ctx.mention_ratio(s, (lambda r: r["kind"] == "distractor" and (sel is None or sel(r))),
                             lambda r: s.status(r, T) == "redacted", lambda r: s.status(r, T) != "ocr_lost")


def leak_present_nd(ctx: Ctx, s: Sys, T, sel=None, raw=False):
    """leaked / present PII mentions (= 1 - recall): the 'mention-level leak share' among readable mentions."""
    return ctx.mention_ratio(s, (lambda r: pii(r) and (sel is None or sel(r))),
                             lambda r: s.status(r, T, raw) == "leaked", lambda r: s.status(r, T, raw) != "ocr_lost")
