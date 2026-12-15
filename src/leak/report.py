"""Leakage report tables from data/leak/*.jsonl (no model is loaded here); used by the detector comparisons in scripts/05_*.

Only the block between GEN_BEGIN and GEN_END is written; text outside the markers (the hand-written discussion) is kept.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..redact import rules
from ..redact.homoglyph import count_combining, count_lookalikes, fold_homoglyphs, is_cyrillic_or_greek
from . import pipeline as P
from . import score as S
from . import stats as ST
from . import tables as TB
from . import validation as V
from .tables import COND_LABEL, COND_ORDER, Ctx

GEN_BEGIN = "<!-- GENERATED:BEGIN (generated; do not edit by hand) -->"
GEN_END = "<!-- GENERATED:END -->"
HEAD_BEGIN = "<!-- GENERATED-HEADLINE:BEGIN -->"
HEAD_END = "<!-- GENERATED-HEADLINE:END -->"
T_GRID = [0.5, 0.6, 0.7, 0.8, 0.9]
RED_NAME = {
    "R0": "R0 none", "R1": "R1 rules", "R1h": "R1h rules+fold", "R1l": "R1l rules, no checksum", "R3": "R3 v4",
    "R3h": "R3h v4+fold", "R4": "R4 v4+rules", "R4h": "R4h v4+rules+fold", "R4np": "R4np v4+rules, no passport rule",
    "R4hnp": "R4hnp v4+rules+fold, no passport rule", "R1np": "R1np rules, no passport rule", "R1hnp": "R1hnp rules+fold, no passport rule",
    "R_oracle": "R_oracle",
}
MAIN4 = ["R3", "R3h", "R4np", "R4hnp"]
MAIN6 = ["R3", "R3h", "R4", "R4h", "R4np", "R4hnp"]
LABELS = ["GIVENNAME", "SURNAME", "PATRONYMIC", "FIN", "IDCARDNUM", "PASSPORTNUM", "TAXNUM", "IBAN", "CREDITCARDNUMBER",
          "TELEPHONENUM", "EMAIL", "DATE", "ADDRESS", "CITY"]
ENGINE_ORDER = ["tess_psm6", "tess_psm6_eng", "tess_osd"]
ENGINE_NOTE = {
    "tess_psm6": "Tesseract `aze`, psm 6 (headline engine)",
    "tess_psm6_eng": "Tesseract `aze+eng`, psm 6 (this row was added AFTER the first dev results, see section 6)",
    "tess_osd": "OSD, rotate, psm 3 (confounded with tess_psm6: it differs in orientation handling AND in page segmentation mode)",
}
GROUPS = ["direct", "contact", "quasi"]
IDENT = {"FIN", "IDCARDNUM", "PASSPORTNUM", "TAXNUM", "IBAN", "CREDITCARDNUMBER"}
LABEL_CLASSES = {
    "names (GIVENNAME, SURNAME, PATRONYMIC)": {"GIVENNAME", "SURNAME", "PATRONYMIC"},
    "identifiers (FIN, IDCARDNUM, PASSPORTNUM, TAXNUM)": {"FIN", "IDCARDNUM", "PASSPORTNUM", "TAXNUM"},
    "financial (IBAN, CREDITCARDNUMBER)": {"IBAN", "CREDITCARDNUMBER"},
    "contact (TELEPHONENUM, EMAIL)": {"TELEPHONENUM", "EMAIL"},
    "quasi (DATE, ADDRESS, CITY)": {"DATE", "ADDRESS", "CITY"},
}
CATS = ["exact", "lookalike_only", "digit_letter_only", "diacritic_only", "other_only", "mixed"]


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _unstable(ctx, nd) -> str:
    k = ctx.dropped(nd)
    return f" (unstable: {k} of {ST.N_BOOT} resamples undefined and ignored)" if k else ""


def rate(ctx, nd, digits=1):
    p, lo, hi, n = ctx.ci(nd)
    if n == 0:
        return "n/a (unreadable)"
    return ST.fmt_rate(p, lo, hi, digits) + _unstable(ctx, nd)


def rate_n(ctx, nd):
    p, lo, hi, n = ctx.ci(nd)
    if n == 0:
        return "n/a (unreadable)"
    return f"{100 * p:.0f} [{100 * lo:.0f}-{100 * hi:.0f}] (n={n})" + _unstable(ctx, nd)


def pcell(ctx, s, T, scope="dc", sel=None, upper=False, readable_only=False):
    """Page-level leakage cell. Rate over the pages at risk (GT-defined), with CI. When some at-risk pages are unreadable (no present
    in-scope mention) the readable-only rate and the count are appended; if more than half are unreadable the cell is
    'n/a (unreadable)'. `readable_only=True` makes the readable-only rate the primary one."""
    nu, de = ctx.page_ratio(s, scope, T, upper=upper, sel=sel)
    nr, dr = ctx.page_ratio(s, scope, T, upper=upper, sel=sel, readable=True)
    risk, unread = int(de.sum()), int(de.sum() - dr.sum())
    if risk == 0:
        return "n/a (no such pages)"
    if unread / risk > 0.5:
        return f"n/a (unreadable: {unread} of {risk} pages)"
    main = rate(ctx, (nr, dr) if readable_only else (nu, de))
    if unread:
        alt = f"{100 * nr.sum() / dr.sum():.1f}%" if not readable_only else f"{100 * nu.sum() / de.sum():.1f}%"
        main += f"; {'all-at-risk' if readable_only else 'readable-only'} {alt} ({unread} of {risk} pages unreadable)"
    return main


READABILITY_NOTE = ("Pages at risk = pages with >= 1 GT mention of the scope (the same for every redactor, engine and condition). "
                    "A page whose mentions are all `ocr_lost` counts as not leaking in the first rate; when pages are unreadable the cell adds the "
                    "readable-only rate (denominator: pages with >= 1 present in-scope mention) and the count of unreadable pages; "
                    "a cell with more than half of its pages unreadable reads 'n/a (unreadable)'.")
DAGGER_NOTE = ("\u2020 = the 95% CI of the difference excludes 0; EXPLORATORY and uncorrected for multiple comparisons (only the four contrasts "
               "of the section 'Primary contrasts' are pre-declared). The marker is suppressed when readability differs between the two "
               "conditions (ocr_lost above 50% in one, or ocr_lost differing by more than 5 pp).")


class Rep:
    def __init__(self, docs, split, leak_dir, T, ocr_dir):
        self.docs, self.split, self.T, self.ocr_dir = docs, split, T, Path(ocr_dir)
        self.S = TB.load_all(leak_dir)
        self.ctx = Ctx([d["doc_id"] for d in docs])
        found = {k[1] for k in self.S if k[1] != P.GT_ENGINE}
        self.engines = [e for e in ENGINE_ORDER if e in found] + sorted(found - set(ENGINE_ORDER))
        self.head = "tess_psm6" if "tess_psm6" in found else (self.engines[0] if self.engines else None)
        self.reds = [r for r in RED_NAME if any(k[0] == r for k in self.S)]
        self.leak_dir = Path(leak_dir)

    def conds(self, eng, with_c0=True):
        cs = sorted({k[2] for k in self.S if k[1] == eng}, key=COND_ORDER.index)
        return (["C0"] if with_c0 and any(k[2] == "C0" for k in self.S) else []) + cs

    def get(self, red, eng, cond):
        return self.S.get((red, P.GT_ENGINE if cond == "C0" else eng, cond))

    def etitle(self, eng):
        return f"{eng}: {ENGINE_NOTE[eng]}" if eng in ENGINE_NOTE else eng

    def guard(self, eng, x, y):
        """True when two conditions are comparable for a marker: neither is mostly unreadable and ocr_lost differs by <= 5 pp."""
        lx = TB.lost_nd(self.ctx, self.get("R0", eng, x), self.T)
        ly = TB.lost_nd(self.ctx, self.get("R0", eng, y), self.T)
        fx, fy = lx[0].sum() / lx[1].sum(), ly[0].sum() / ly[1].sum()
        return fx <= 0.5 and fy <= 0.5 and abs(fx - fy) <= 0.05

    def pages_at_risk(self):
        s = self.get("R0", P.GT_ENGINE, "C0")
        out = {}
        for sc in TB.SCOPES:
            nd = self.ctx.page_ratio(s, sc, self.T)
            out[sc] = int(nd[1].sum())
        return out

    # ------------------------------------------------------------------------------------------ sections
    def summary(self):
        s0 = self.get("R0", P.GT_ENGINE, "C0")
        pii = [r for r in s0.mentions if r["kind"] == "pii"]
        dis = [r for r in s0.mentions if r["kind"] == "distractor"]
        risk = self.pages_at_risk()
        lines = [
            f"- Split: **{self.split}**, {len(self.docs)} documents, {sum(len(d['pages']) for d in self.docs)} pages. "
            f"The frozen test split was not loaded.",
            f"- Scoring unit: {len(pii)} top-level PII mentions (initials excluded; ADDRESS is one unit; children not counted) and "
            f"{len(dis)} aligned distractor mentions (non-PII values with PII-like labels, used for over-redaction).",
            f"- Similarity threshold **T = {self.T}** (homoglyph-folded normalized Levenshtein), redaction coverage rule >= "
            f"{int(100 * S.COVER_MIN)}% of the aligned span's non-whitespace characters.",
            f"- Bootstrap: {ST.N_BOOT} resamples of the {self.ctx.n} documents, seed {ST.SEED}, percentile 95% CI; one index matrix "
            f"is shared by all systems, so differences are paired.",
            f"- Pages at risk (>= 1 GT mention of the scope; denominators of the page-level rates, defined from the ground truth): "
            f"direct+contact {risk['dc']}, quasi {risk['quasi']}, any {risk['any']}.",
            f"- Engines found: {', '.join(self.engines) or 'none'}. Conditions per engine: "
            + "; ".join(f"{e}: {', '.join(c for c in self.conds(e, False))}" for e in self.engines)
            + ". Redactors: " + ", ".join(self.reds) + ".",
            "- Rotated (C3, C4) and upright (C1, C2, C2S) conditions are separate rows everywhere; no number averages them.",
        ]
        return "\n".join(lines)

    HEAD_CONDS = ("C0", "C1", "C2S", "C3", "C4")

    def _head_rows(self, eng):
        return [c for c in self.HEAD_CONDS if c in self.conds(eng)]

    def headline_mentions(self):
        """HEADLINE A: share of readable mentions that leak, by label class, with document-bootstrap CIs."""
        out = []
        ctx = self.ctx
        for eng in self.engines:
            rows, same = [], True
            for c in self._head_rows(eng):
                s0 = self.get("R0", eng, c)
                row = [COND_LABEL[c], rate(ctx, TB.lost_nd(ctx, s0, self.T))]
                for cname, reds in (("names", ("R3",)), ("identifiers", ("R3", "R4np", "R4hnp")), ("contact", ("R3", "R4np")),
                                    ("patronymic", ("R3", "R4np"))):
                    for red in reds:
                        row.append(rate_n(ctx, TB.leak_present_nd(ctx, self.get(red, eng, c), self.T, TB.cls(cname))))
                a = TB.leak_present_nd(ctx, self.get("R3", eng, c), self.T, TB.cls("names"))
                b = TB.leak_present_nd(ctx, self.get("R4np", eng, c), self.T, TB.cls("names"))
                same &= bool((a[0] == b[0]).all() and (a[1] == b[1]).all())
                rows.append(row)
            out.append(f"**{self.etitle(eng)}**\n\nShare of the READABLE mentions of the class that are leaked (leaked / (leaked + redacted)), % [95% CI] (n = readable "
                       f"mentions); `ocr_lost` mentions are outside the denominator and shown in the first column. Names = GIVENNAME + SURNAME; identifiers = FIN, "
                       f"ID card, passport, VOEN, IBAN, card (passport included: the np variants only lack the passport RULE); contact = phone, e-mail; "
                       f"patronymic scored by the father's-name child. R4np/R4hnp have no name rule, so their name column equals R3's "
                       f"(checked on every row: {'identical' if same else 'NOT identical'}).\n\n"
                       + md_table(["condition", "ocr_lost (all PII mentions)", "names R3 (=R4np)", "identifiers R3", "identifiers R4np", "identifiers R4hnp",
                                   "contact R3", "contact R4np", "patronymic R3", "patronymic R4np"], rows))
        return "\n\n".join(out)

    def headline_pages(self):
        """HEADLINE B: page-level leakage, names only, plus the full direct+contact rate."""
        out = []
        ctx = self.ctx
        for eng in self.engines:
            rows = []
            for c in self._head_rows(eng):
                s0 = self.get("R0", eng, c)
                risk, unread = ctx.unreadable_pages(s0, "dc", self.T)
                nrisk, nunread = ctx.unreadable_pages(s0, "any", self.T, sel=TB.cls("names"))
                row = [COND_LABEL[c], f"{unread} of {risk}", pcell(ctx, self.get("R3", eng, c), self.T, "any", TB.cls("names")),
                       pcell(ctx, self.get("R3", eng, c), self.T), pcell(ctx, self.get("R4np", eng, c), self.T),
                       pcell(ctx, self.get("R4hnp", eng, c), self.T), pcell(ctx, self.get("R4np", eng, c), self.T, upper=True)]
                rows.append(row)
            out.append(f"**{self.etitle(eng)}**\n\n" + READABILITY_NOTE + "\n\n"
                       + md_table(["condition", "unreadable direct+contact pages", "pages with a leaked name (R3 = R4np)", "direct+contact pages R3",
                                   "direct+contact pages R4np", "direct+contact pages R4hnp", "R4np upper bound (leaked or ocr_lost)"], rows))
        return "\n\n".join(out)

    def headline_combined(self):
        """The headline table (reviewer's form): one row per condition, mention-level and page-level columns, per engine."""
        ctx = self.ctx
        out = []
        for eng in self.engines:
            rows = []
            for c in self._head_rows(eng):
                s0 = self.get("R0", eng, c)
                r3, r4, r4h = self.get("R3", eng, c), self.get("R4np", eng, c), self.get("R4hnp", eng, c)
                ub = ctx.page_ratio(r4, "dc", self.T, upper=True)
                unread_c = ctx.unreadable_pages(s0, "dc", self.T)[1]
                ubtxt = "n/a" if unread_c / 90 > 0.5 else f"{100 * ub[0].sum() / ub[1].sum():.1f}%"
                rows.append([COND_LABEL[c], rate(ctx, TB.lost_nd(ctx, s0, self.T)),
                             rate_n(ctx, TB.leak_present_nd(ctx, r3, self.T, TB.cls("names"))),
                             pcell(ctx, r3, self.T, "any", TB.cls("names")),
                             rate_n(ctx, TB.leak_present_nd(ctx, r4, self.T, TB.cls("identifiers"))) + " / "
                             + rate_n(ctx, TB.leak_present_nd(ctx, r4h, self.T, TB.cls("identifiers"))),
                             rate_n(ctx, TB.leak_present_nd(ctx, r4, self.T, TB.cls("contact"))),
                             pcell(ctx, r3, self.T), pcell(ctx, r4, self.T) + f"; upper bound {ubtxt}"])
            out.append(f"**{self.etitle(eng)}**\n\n"
                       + md_table(["condition", "ocr_lost (PII mentions)", "name mentions leaked (R3 = R4np)", "pages with a leaked name",
                                   "identifier mentions leaked, R4np / R4hnp", "contact mentions leaked, R4np", "direct+contact pages, R3",
                                   "direct+contact pages, R4np (upper bound: leaked or ocr_lost)"], rows))
        return ("Mention columns: share of the READABLE (not ocr_lost) mentions that are leaked, % [95% CI] (n = readable mentions). Page columns: share of pages "
                "at risk with a leaked mention of the scope, % [95% CI]; unreadable pages are reported, never counted as safe (see the note under HEADLINE B). "
                "Names = given name + surname; identifiers = FIN, ID card, passport, VOEN, IBAN, card (the passport mentions are in the denominator; R4np/R4hnp lack the "
                "passport RULE, which is a spec oracle); contact = phone, e-mail. R4np/R4hnp = v4 plus the rules without the passport rule (hnp: with look-alike folding).\n\n"
                + "\n\n".join(out))

    def saturation_table(self):
        """Why the direct+contact page rate saturates: names, not the labels v4 lacks."""
        rows = []
        for eng in self.engines:
            for c in [c for c in ("C0", "C1") if c in self.conds(eng)]:
                if c == "C0" and eng != self.engines[0]:
                    continue
                for red in ("R3", "R4np"):
                    s = self.get(red, eng, c)
                    lk = defaultdict(set)
                    risk = set()
                    for r in s.mentions:
                        if r["kind"] == "pii" and r["group"] in ("direct", "contact"):
                            risk.add((r["doc_id"], r["page_no"]))
                            if s.status(r, self.T) == "leaked":
                                lk[(r["doc_id"], r["page_no"])].add(r["label"])
                    nm = sum(1 for v in lk.values() if v & {"GIVENNAME", "SURNAME"})
                    only = sum(1 for v in lk.values() if v and v <= {"FIN", "IBAN", "PATRONYMIC"})
                    ign = self.ctx.page_ratio(s, "dc", self.T, sel=lambda r: r["label"] not in ("FIN", "IBAN", "PATRONYMIC"))
                    rows.append([("C0" if c == "C0" else f"{eng} {c}"), RED_NAME[red], f"{len(lk)} of {len(risk)}", nm, only,
                                 f"{100 * ign[0].sum() / ign[1].sum():.1f}%"])
        return ("Anatomy of the direct+contact page rate (pages with a leaked mention, out of the pages at risk). Names (given name or surname) are the "
                "reason the rate is high; only a few pages leak solely through FIN, IBAN or patronymic mentions (labels v4 lacks), and ignoring those three labels "
                "lowers the R3 rate only modestly.\n\n"
                + md_table(["system", "redactor", "pages with a leaked direct/contact mention", "of them with a leaked given name or surname",
                            "of them leaking ONLY via FIN, IBAN or patronymic", "page rate if FIN, IBAN and patronymic were ignored"], rows))

    # ------------------------------------------------------------------------------------------ primary contrasts
    def _contrast(self, eng, red, cls_name, x, y):
        ctx = self.ctx
        a = TB.leak_present_nd(ctx, self.get(red, eng, x), self.T, TB.cls(cls_name))
        b = TB.leak_present_nd(ctx, self.get(red, eng, y), self.T, TB.cls(cls_name))
        return ctx.lin([(1, a), (-1, b)]), a, b

    def primary_contrasts(self):
        ctx = self.ctx
        out = []
        for eng, tag in ((self.head, "PRIMARY (headline engine)"), ("tess_psm6_eng", "POST HOC (this engine was added after the first dev results; exploratory)")):
            if eng not in self.engines or not self.head:
                continue
            specs = [
                ("1", "R3 name mentions leaked, C1 - C0", ("R3", "names", "C1", "C0")),
                ("2", "R4np identifier mentions leaked, C1 - C0", ("R4np", "identifiers", "C1", "C0")),
                ("3a", "R3 name mentions leaked, C4 - C1", ("R3", "names", "C4", "C1")),
                ("3b", "R4np identifier mentions leaked, C4 - C1", ("R4np", "identifiers", "C4", "C1")),
            ]
            rows = []
            for k, label, (red, cn, x, y) in specs:
                if x not in self.conds(eng) or y not in self.conds(eng):
                    continue
                (d, lo, hi), a, b = self._contrast(eng, red, cn, x, y)
                rows.append([k, label, f"{100 * a[0].sum() / max(a[1].sum(), 1):.1f}% (n={int(a[1].sum())})", f"{100 * b[0].sum() / max(b[1].sum(), 1):.1f}% (n={int(b[1].sum())})",
                             ST.fmt_diff(d, lo, hi, mark=""), "yes" if (lo > 0 or hi < 0) else "no"])
            if "C1" in self.conds(eng):
                sa, sb = self.get("R4hnp", eng, "C1"), self.get("R4np", eng, "C1")
                a, b = TB.leak_present_nd(ctx, sa, self.T, TB.cls("identifiers")), TB.leak_present_nd(ctx, sb, self.T, TB.cls("identifiers"))
                d, lo, hi = ctx.lin([(1, a), (-1, b)])
                rows.append(["4", "identifier mentions leaked, R4hnp - R4np (folding), C1", f"{100 * a[0].sum() / a[1].sum():.1f}% (n={int(a[1].sum())})",
                             f"{100 * b[0].sum() / b[1].sum():.1f}% (n={int(b[1].sum())})", ST.fmt_diff(d, lo, hi, mark=""), "yes" if (lo > 0 or hi < 0) else "no"])
            out.append(f"**{eng}, {tag}**\n\n" + md_table(["#", "contrast (share of readable mentions that leak)", "first condition", "second condition", "difference [95% CI]", "CI excludes 0"], rows))
        return "\n\n".join(out)

    def counterfactual_table(self):
        """C1 - C0 changes of page-level leakage: original rules vs no passport rule, Tesseract aze vs aze+eng (exploratory)."""
        ctx = self.ctx
        rows = []
        for eng in self.engines:
            if eng == "tess_osd" or "C1" not in self.conds(eng):
                continue
            for red in ("R4", "R4np", "R4h", "R4hnp"):
                row = [eng, RED_NAME[red]]
                for scope, sel in (("dc", None), ("any", TB.cls("identifiers")), ("any", TB.cls("contact")), ("any", TB.cls("names"))):
                    a = ctx.page_ratio(self.get(red, eng, "C1"), scope, self.T, sel=sel)
                    b = ctx.page_ratio(self.get(red, eng, "C0"), scope, self.T, sel=sel)
                    d = ctx.lin([(1, a), (-1, b)])
                    mark = "\u2020" if self.guard(eng, "C1", "C0") else ""
                    row.append(f"{100 * b[0].sum() / b[1].sum():.1f}% -> {100 * a[0].sum() / a[1].sum():.1f}%; {ST.fmt_diff(*d, mark=mark)}")
                rows.append(row)
        return ("Page-level leakage on clean text (C0) -> OCR (C1) and the paired difference, in pages with a leaked mention of the class (pages at risk = pages with "
                "a GT mention of the class). R4/R4h contain the passport rule, which matches the format INVENTED by the generator; R4np/R4hnp do not. "
                "`aze+eng` is Tesseract with the English model added, which can output W, @ and +. Exploratory. " + DAGGER_NOTE + "\n\n"
                + md_table(["engine", "redactor", "direct+contact pages", "identifier pages", "contact pages", "name pages"], rows))

    def all_redactors_table(self):
        out = []
        for eng in self.engines:
            rows = []
            for c in self.conds(eng):
                row = [COND_LABEL[c]]
                for red in self.reds:
                    s = self.get(red, eng, c)
                    row.append(pcell(self.ctx, s, self.T) if s else "n/a")
                rows.append(row)
            out.append(f"**{self.etitle(eng)}**, direct+contact page-level leakage, every redactor. " + READABILITY_NOTE + "\n\n"
                       + md_table(["condition"] + [RED_NAME[r] for r in self.reds], rows))
        return "\n\n".join(out)

    def scopes_table(self):
        out = []
        for eng in self.engines:
            rows = []
            for c in self.conds(eng):
                for red in ("R3", "R4np", "R4hnp"):
                    s = self.get(red, eng, c)
                    if not s:
                        continue
                    rows.append([COND_LABEL[c], RED_NAME[red], pcell(self.ctx, s, self.T), pcell(self.ctx, s, self.T, upper=True),
                                 pcell(self.ctx, s, self.T, "quasi"), pcell(self.ctx, s, self.T, "any")])
            out.append(f"**{self.etitle(eng)}**. " + READABILITY_NOTE + "\n\n" + md_table(["condition", "redactor", "direct+contact", "direct+contact, upper bound (leaked or ocr_lost)",
                                                    "quasi", "any group"], rows))
        return "\n\n".join(out)

    def label_scope_table(self):
        scopes = {
            "names": {"GIVENNAME", "SURNAME", "PATRONYMIC"},
            "identifiers (FIN, ID, passport, VOEN, IBAN, card)": {"FIN", "IDCARDNUM", "PASSPORTNUM", "TAXNUM", "IBAN", "CREDITCARDNUMBER"},
            "contact (phone, e-mail)": {"TELEPHONENUM", "EMAIL"},
            "quasi (date, address, city)": {"DATE", "ADDRESS", "CITY"},
        }
        out = []
        for eng in self.engines:
            rows = []
            for c in self.conds(eng):
                for name, labs in scopes.items():
                    sel = lambda r, labs=labs: r["label"] in labs   # noqa: E731
                    row = [COND_LABEL[c], name]
                    for red in MAIN4:
                        s = self.get(red, eng, c)
                        row.append(pcell(self.ctx, s, self.T, "any", sel))
                    rows.append(row)
            out.append(f"**{self.etitle(eng)}**: page-level leakage when only the mentions of one label class count (pages at risk = pages with a GT mention of the class). " + READABILITY_NOTE + "\n\n"
                       + md_table(["condition", "label class"] + [RED_NAME[r] for r in MAIN4], rows))
        return "\n\n".join(out)

    def recall_lost_table(self):
        out = []
        for eng in self.engines:
            rows = []
            for c in self.conds(eng):
                s0 = self.get("R0", eng, c)
                row = [COND_LABEL[c], rate(self.ctx, TB.lost_nd(self.ctx, s0, self.T))]
                for red in ("R1", "R1h", "R3", "R3h", "R4", "R4h", "R4np"):
                    s = self.get(red, eng, c)
                    row.append(rate(self.ctx, TB.recall_nd(self.ctx, s, self.T)) if s else "n/a")
                rows.append(row)
            out.append(f"**{eng}**: entity recall = redacted / (redacted + leaked) over all PII mentions; the ocr_lost share "
                       f"(identical for every redactor) is reported separately\n\n"
                       + md_table(["condition", "ocr_lost share", "R1", "R1h", "R3", "R3h", "R4", "R4h", "R4np"], rows))
        return "\n\n".join(out)

    def coverage_levels_table(self):
        out = []
        for eng in self.engines:
            rows = []
            for c in self.conds(eng):
                for red in ("R3", "R4np", "R4hnp"):
                    s = self.get(red, eng, c)
                    if not s or not any(r["cover_frac"] is not None for r in s.mentions):
                        continue
                    rows.append([COND_LABEL[c], RED_NAME[red]] + [rate(self.ctx, TB.recall_nd(self.ctx, s, self.T, level=lv))
                                                                  for lv in ("any", "strict", "full")])
            out.append(f"**{eng}**: entity recall at three coverage levels over present mentions: any overlap (> 0 characters), the headline rule "
                       f"(>= 50% of the aligned span) and full coverage (every character)\n\n"
                       + md_table(["condition", "redactor", "any overlap", ">= 50% (headline)", "full"], rows))
        return "\n\n".join(out)

    def checksum_table(self):
        rows = []
        for eng in self.engines:
            for c in self.conds(eng):
                for lab in ("IBAN", "CREDITCARDNUMBER"):
                    sel = lambda r, lab=lab: r["label"] == lab   # noqa: E731
                    row = [COND_LABEL[c] if c == "C0" else f"{eng} {COND_LABEL[c]}", lab]
                    for red in ("R1", "R1h", "R1l"):
                        s = self.get(red, eng, c)
                        row.append(rate_n(self.ctx, TB.recall_nd(self.ctx, s, self.T, sel)))
                    rows.append(row)
                if c == "C0" and eng != self.engines[0]:
                    rows = rows[:-2]
        return ("Effect of the checksum validators (mod-97, Luhn): R1l accepts the same shapes without the checksum. Recall of the IBAN and card "
                "rules, % [95% CI] (n = present mentions)\n\n" + md_table(["condition", "label", "R1 (checksum)", "R1h (checksum, fold)", "R1l (no checksum)"], rows))

    def label_tables(self, conds=("C0", "C1", "C4")):
        out = []
        for eng in self.engines:
            for c in conds:
                if c != "C0" and c not in self.conds(eng, False):
                    continue
                if c == "C0" and eng != self.engines[0]:
                    continue
                s0 = self.get("R0", eng, c)
                rows = []
                for lab in LABELS:
                    sel = lambda r, lab=lab: r["label"] == lab   # noqa: E731
                    row = [lab, rate_n(self.ctx, TB.lost_nd(self.ctx, s0, self.T, sel))]
                    for red in ("R1", "R1h", "R3", "R3h", "R4", "R4h", "R4np"):
                        s = self.get(red, eng, c)
                        row.append(rate_n(self.ctx, TB.recall_nd(self.ctx, s, self.T, sel)))
                    rows.append(row)
                title = "C0 (clean GT text)" if c == "C0" else f"{eng} / {COND_LABEL[c]}"
                out.append(f"**{title}**: entity recall per label, % [95% CI] (n = present mentions); ocr_lost share = % of mentions. R1/R1h have no rule for names, "
                           f"ADDRESS and CITY (recall 0 by design)\n\n"
                           + md_table(["label", "ocr_lost %", "R1", "R1h", "R3", "R3h", "R4", "R4h", "R4np"], rows))
        return "\n\n".join(out)

    def group_table(self):
        out = []
        for eng in self.engines:
            rows = []
            for c in self.conds(eng):
                for g in GROUPS:
                    sel = lambda r, g=g: r["group"] == g   # noqa: E731
                    row = [COND_LABEL[c], g]
                    for red in ("R1h", "R3", "R3h", "R4", "R4h", "R4np"):
                        s = self.get(red, eng, c)
                        row.append(rate_n(self.ctx, TB.recall_nd(self.ctx, s, self.T, sel)) if s else "n/a")
                    rows.append(row)
            out.append(f"**{eng}**: entity recall by group, % [95% CI] (n = present mentions)\n\n"
                       + md_table(["condition", "group", "R1h", "R3", "R3h", "R4", "R4h", "R4np"], rows))
        return "\n\n".join(out)

    def diacritic_table(self):
        out = []
        ctx = self.ctx
        isname = lambda r: r["label"] in TB.NAME_LABELS   # noqa: E731
        dia = lambda r: isname(r) and r["has_diacritic"]    # noqa: E731
        plain = lambda r: isname(r) and not r["has_diacritic"]    # noqa: E731
        for eng in self.engines:
            rows = []
            for c in self.conds(eng):
                s0 = self.get("R0", eng, c)
                s = self.get("R3", eng, c)
                a, b = TB.recall_nd(ctx, s, self.T, dia), TB.recall_nd(ctx, s, self.T, plain)
                a0, b0 = TB.recall_nd(ctx, self.get("R3", eng, "C0"), self.T, dia), TB.recall_nd(ctx, self.get("R3", eng, "C0"), self.T, plain)
                ok = a[1].sum() > 0 and b[1].sum() > 0 and self.guard(eng, c, "C0") if c != "C0" else True
                diff = ST.fmt_diff(*ctx.lin([(1, a), (-1, b)]), mark="\u2020" if ok else "") if a[1].sum() and b[1].sum() else "n/a (unreadable)"
                did = (ST.fmt_diff(*ctx.lin([(1, a), (-1, b), (-1, a0), (1, b0)]), mark="") if (c != "C0" and a[1].sum() and b[1].sum()) else "-")
                pres = [r for r in s.mentions if dia(r) and s.status(r, self.T) != "ocr_lost"]
                n_dia_err = sum(1 for r in pres if "diacritic" in (r["flags"] or []))
                dia_only_leaks = sum(1 for r in s.mentions if isname(r) and s.status(r, self.T) == "leaked" and r["corruption"] == "diacritic_only")
                dia_only_all = sum(1 for r in s.mentions if r["kind"] == "pii" and s.status(r, self.T) == "leaked" and r["corruption"] == "diacritic_only")
                rows.append([COND_LABEL[c], rate_n(ctx, a), rate_n(ctx, b), diff, did, f"{n_dia_err} of {len(pres)}", f"{dia_only_leaks} (all PII labels: {dia_only_all})",
                             rate(ctx, TB.lost_nd(ctx, s0, self.T, dia)), rate(ctx, TB.lost_nd(ctx, s0, self.T, plain))])
            out.append(f"**{self.etitle(eng)}**: GIVENNAME + SURNAME mentions, redactor R3 (R4/R4np add no name rule: same numbers; the h variants differ by < 1 pp, see the homoglyph section). "
                       f"`has_diacritic` is a property of the GT name (any of ə ı ğ ş ç ö ü, upper or lower case). 'Diacritic errors' = present diacritic names whose aligned "
                       f"OCR string loses or replaces a diacritic letter (not counting look-alike glyphs); 'diacritic_only leaks' = leaked name mentions whose only error is of that type. "
                       f"Difference = recall(diacritic) - recall(plain); difference-in-differences = that difference minus the same difference on clean text (C0), paired bootstrap. "
                       + DAGGER_NOTE + "\n\n"
                       + md_table(["condition", "recall, diacritic names", "recall, plain names", "difference", "difference-in-differences vs C0",
                                   "diacritic errors in present diacritic names", "diacritic_only leaked names (R3)", "ocr_lost, diacritic", "ocr_lost, plain"], rows))
        return "\n\n".join(out)

    def patronymic_table(self):
        ctx = self.ctx
        rows = []
        for eng in self.engines:
            for c in self.conds(eng):
                if c in ("C0",) and eng != self.engines[0]:
                    continue
                for red in ("R3", "R4np"):
                    s = self.get(red, eng, c)
                    if not s:
                        continue
                    sel = TB.cls("patronymic")
                    pres = lambda r: s.status(r, self.T) != "ocr_lost"   # noqa: E731
                    whole = ctx.mention_ratio(s, lambda r: TB.pii(r) and sel(r), lambda r: (r["cover_frac_whole"] or 0) >= S.COVER_MIN, pres)
                    child = TB.recall_nd(ctx, s, self.T, sel)
                    rows.append([("C0" if c == "C0" else f"{eng} {c}"), RED_NAME[red], rate_n(ctx, whole), rate_n(ctx, child)])
        return ("Patronymic recall (redacted share of readable patronymic mentions) scored two ways: whole span with the 50% rule, and by the father's-name child "
                "(the primary scoring). v4 tags the father's name and leaves 'oğlundan' or 'qızına' visible, so the whole-span rule undercounts what v4 covers; "
                "the father's name is still personal data, the case-inflected word is not.\n\n"
                + md_table(["system", "redactor", "whole span, >= 50% rule", "father's-name child (primary)"], rows))

    def char_error_table(self):
        from rapidfuzz.distance import Levenshtein
        out = []
        for eng in [e for e in ("tess_psm6", "tess_psm6_eng") if e in self.engines]:
            c = "C1"
            s = self.get("R0", eng, c)
            cnt = defaultdict(lambda: [0, 0, 0])
            for r in s.mentions:
                if r["kind"] != "pii" or r["label"] not in ("FIN", "IBAN", "IDCARDNUM", "PASSPORTNUM") or s.status(r, self.T) == "ocr_lost":
                    continue
                g, o = r["gt_text"], r["ocr_text"]
                errs = []
                for oo in (o, fold_homoglyphs(o)):
                    err = [False] * len(g)
                    for tag, i1, i2, j1, j2 in Levenshtein.opcodes(g, oo):
                        if tag in ("replace", "delete"):
                            for i in range(i1, i2):
                                err[i] = True
                    errs.append(err)
                for ch, e, ef in zip(g, errs[0], errs[1]):
                    if ch.isdigit():
                        k = "digits"
                    elif ch == "W":
                        k = "W"
                    elif ch == "J":
                        k = "J"
                    elif ch in "QXZ":
                        k = "Q, X, Z"
                    elif ch.isalpha():
                        k = "other letters"
                    else:
                        continue
                    cnt[k][0] += 1
                    cnt[k][1] += e
                    cnt[k][2] += ef
            rows = [[k, cnt[k][0], cnt[k][1], f"{100 * cnt[k][1] / cnt[k][0]:.1f}%" if cnt[k][0] else "n/a",
                     f"{100 * cnt[k][2] / cnt[k][0]:.1f}%" if cnt[k][0] else "n/a"] for k in ("W", "J", "Q, X, Z", "other letters", "digits")]
            em = [r for r in s.mentions if r["kind"] == "pii" and r["label"] == "EMAIL" and s.status(r, self.T) != "ocr_lost"]
            ph = [r for r in s.mentions if r["kind"] == "pii" and r["label"] == "TELEPHONENUM" and r["gt_text"].startswith("+")
                  and s.status(r, self.T) != "ocr_lost"]
            out.append(f"**{eng} / C1**: per-character error rate on the readable FIN, IBAN, ID-card and passport values (a GT character is in error when the "
                       f"alignment replaces or deletes it; the last column forgives Cyrillic/Greek look-alike glyphs by folding the OCR string first). "
                       f"Readable e-mails whose OCR string contains '@': {sum('@' in r['ocr_text'] for r in em)} of {len(em)}. Readable phone numbers written with a leading '+' "
                       f"whose OCR string contains '+': {sum('+' in r['ocr_text'] for r in ph)} of {len(ph)}.\n\n"
                       + md_table(["GT character class", "characters", "in error", "error rate", "error rate, look-alike glyphs forgiven"], rows))
        return "\n\n".join(out)

    def w_table(self):
        ctx = self.ctx
        rows = []
        for eng in [e for e in ("tess_psm6", "tess_psm6_eng") if e in self.engines]:
            for c in ("C1", "C4"):
                if c not in self.conds(eng):
                    continue
                for red in ("R4np", "R4hnp"):
                    s = self.get(red, eng, c)
                    row = [eng, c, RED_NAME[red]]
                    for hasw in (True, False):
                        m = [r for r in s.mentions if r["kind"] == "pii" and r["label"] in TB.CLASS_LABELS["identifiers"] and ("W" in r["gt_text"]) == hasw
                             and s.status(r, self.T) != "ocr_lost"]
                        lk = sum(s.status(r, self.T) == "leaked" for r in m)
                        row.append(f"{lk} of {len(m)} ({100 * lk / len(m):.0f}%)" if m else "n/a")
                    rows.append(row)
        return ("Identifier mentions (FIN, ID card, passport, VOEN, IBAN, card) that are LEAKED among the readable ones, split by whether the GT value contains the letter W. "
                "The generator's FIN alphabet and fictional IBAN bank codes (`src/generator/pii.py`: FICTIONAL_BANK_CODES, _FIN_ALPHA) are rich in W, Q, X, Z; a v2 corpus "
                "should use real bank-code letters. Descriptive counts, no test.\n\n"
                + md_table(["engine", "condition", "redactor", "values with a W", "values without a W"], rows))

    def exact_fuzzy_table(self):
        out = []
        for eng in self.engines:
            rows = []
            for c in self.conds(eng):
                s0 = self.get("R0", eng, c)
                for red in ("R3", "R3h", "R4np", "R4hnp"):
                    s = self.get(red, eng, c)
                    if not s:
                        continue
                    ex = lambda r: r["exact"] is True   # noqa: E731
                    fz = lambda r: r["exact"] is False  # noqa: E731
                    a, b = TB.recall_nd(self.ctx, s, self.T, ex), TB.recall_nd(self.ctx, s, self.T, fz)
                    # exact share among leaked mentions
                    nd = self.ctx.mention_ratio(s, lambda r: r["kind"] == "pii" and s.status(r, self.T) == "leaked",
                                                lambda r: r["exact"] is True, lambda r: True)
                    rows.append([COND_LABEL[c], RED_NAME[red], rate_n(self.ctx, a), rate_n(self.ctx, b), ST.fmt_diff(*self.ctx.diff(a, b)),
                                 rate_n(self.ctx, nd)])
            out.append(f"**{self.etitle(eng)}**: exact = the aligned OCR string equals the GT string character for character; fuzzy = present with "
                       f"similarity >= T but not equal. Difference = recall(exact) - recall(fuzzy). " + DAGGER_NOTE + "\n\n"
                       + md_table(["condition", "redactor", "recall, exact", "recall, fuzzy", "difference", "exact share of leaked mentions"], rows))
        return "\n\n".join(out)

    def cause_tables(self, picks=None):
        picks = picks or [(e, c) for e in self.engines for c in ("C1", "C4") if c in self.conds(e, False)][:4]
        out = []
        for eng, c in picks:
            for cname, labs in LABEL_CLASSES.items():
                rows = []
                for cat in CATS:
                    sel = lambda r, cat=cat, labs=labs: r["label"] in labs and r["corruption"] == cat   # noqa: E731
                    n_present = None
                    row = [cat]
                    for red in ("R3", "R3h", "R4np", "R4hnp"):
                        s = self.get(red, eng, c)
                        nd = TB.recall_nd(self.ctx, s, self.T, sel)
                        if n_present is None:
                            n_present = int(nd[1].sum())
                        row.append(rate(self.ctx, nd, 0) if nd[1].sum() else "-")
                    if n_present:
                        rows.append([row[0], n_present] + row[1:])
                out.append(f"**{eng} / {COND_LABEL[c]}, {cname}**: entity recall (%) by how the aligned OCR string differs from the GT string\n\n"
                           + md_table(["corruption of the aligned string", "present mentions", "R3", "R3h", "R4np", "R4hnp"], rows))
        return "\n\n".join(out)

    def confusion_table(self, red="R4hnp", top=12):
        from rapidfuzz.distance import Levenshtein
        out = []
        classes = {"identifiers and financial": IDENT, "contact (phone, e-mail)": {"TELEPHONENUM", "EMAIL"}}
        for eng, c in [(e, "C1") for e in self.engines if "C1" in self.conds(e, False)]:
            s = self.get(red, eng, c)
            rows = []
            for cname, labs in classes.items():
                cnt, n = Counter(), 0
                for r in s.mentions:
                    if r["kind"] == "pii" and r["label"] in labs and s.status(r, self.T) == "leaked" and r["exact"] is False:
                        n += 1
                        g, o = r["gt_text"], r["ocr_text"]
                        block = None
                        for tag, i1, i2, j1, j2 in Levenshtein.opcodes(g, o):
                            if tag == "equal":
                                if block:
                                    cnt[(block[0], block[1])] += 1
                                block = None
                            else:
                                block = (g[i1:i2] if block is None else block[0] + g[i1:i2], (o[j1:j2] if block is None else block[1] + o[j1:j2]))
                        if block:
                            cnt[(block[0], block[1])] += 1
                for (a, b), k in cnt.most_common(top):
                    rows.append([cname, n, f"`{a or '(none)'}` -> `{b or '(deleted)'}`", k])
            out.append(f"**{eng} / {COND_LABEL[c]} / {RED_NAME[red]}**: most frequent edit blocks (GT characters -> OCR characters) in the leaked, non-exact mentions\n\n"
                       + md_table(["label class", "leaked non-exact mentions", "edit block", "count"], rows))
        return "\n\n".join(out)

    def homoglyph_table(self):
        out = []
        ids = lambda r: r["label"] in IDENT   # noqa: E731
        for eng in self.engines:
            rows = []
            for c in self.conds(eng):
                for a, b in (("R1", "R1h"), ("R3", "R3h"), ("R4", "R4h"), ("R4np", "R4hnp")):
                    sa, sb = self.get(a, eng, c), self.get(b, eng, c)
                    if not (sa and sb):
                        continue
                    lo = TB.lost_nd(self.ctx, self.get("R0", eng, c), self.T)
                    if lo[0].sum() / lo[1].sum() > 0.5:
                        rows.append([COND_LABEL[c], f"{a} -> {b}"] + ["n/a (unreadable)"] * 4)
                        continue
                    pa, pb = self.ctx.page_ratio(sa, "dc", self.T), self.ctx.page_ratio(sb, "dc", self.T)
                    ia, ib = self.ctx.page_ratio(sa, "any", self.T, sel=ids), self.ctx.page_ratio(sb, "any", self.T, sel=ids)
                    ra, rb = TB.recall_nd(self.ctx, sa, self.T), TB.recall_nd(self.ctx, sb, self.T)
                    rows.append([COND_LABEL[c], f"{a} -> {b}", ST.fmt_diff(*self.ctx.diff(pb, pa)),
                                 f"{rate(self.ctx, ia, 0)} -> {rate(self.ctx, ib, 0)}", ST.fmt_diff(*self.ctx.diff(ib, ia)),
                                 ST.fmt_diff(*self.ctx.diff(rb, ra))])
            out.append(f"**{self.etitle(eng)}**: effect of folding look-alike characters before detection (paired bootstrap over documents; "
                       f"difference = folded - unfolded). " + DAGGER_NOTE + " Identifier pages = pages with a FIN, ID card, passport, VOEN, IBAN or card mention\n\n"
                       + md_table(["condition", "pair", "page leakage (direct+contact), difference", "identifier-page leakage, unfolded -> folded",
                                   "identifier-page leakage, difference", "entity-recall difference (all PII)"], rows))
        return "\n\n".join(out)

    def condition_effect_table(self):
        pairs = [("C1", "C0"), ("C2", "C1"), ("C2S", "C1"), ("C3", "C1"), ("C4", "C1"), ("C3", "C4")]
        ctx = self.ctx
        out = []
        for eng in self.engines:
            rows = []
            have = set(self.conds(eng))
            for x, y in pairs:
                if x not in have or y not in have:
                    continue
                lx = TB.lost_nd(ctx, self.get("R0", eng, x), self.T)
                ly = TB.lost_nd(ctx, self.get("R0", eng, y), self.T)
                fx, fy = lx[0].sum() / lx[1].sum(), ly[0].sum() / ly[1].sum()
                unread = fx > 0.5 or fy > 0.5
                ok = self.guard(eng, x, y)
                for red in ("R3", "R3h", "R4np", "R4hnp"):
                    sx, sy = self.get(red, eng, x), self.get(red, eng, y)
                    cells = [f"{x} - {y}", f"{100 * fx:.1f}% / {100 * fy:.1f}%", RED_NAME[red]]
                    for sel in (None, TB.cls("names"), TB.cls("identifiers")):
                        if unread:
                            cells.append("n/a (unreadable)")
                            continue
                        sc = "any" if sel else "dc"
                        px = ctx.page_ratio(sx, sc, self.T, sel=sel)
                        py = ctx.page_ratio(sy, sc, self.T, sel=sel)
                        cells.append(ST.fmt_diff(*ctx.lin([(1, px), (-1, py)]), mark="\u2020" if ok else ""))
                    rows.append(cells)
            out.append(f"**{self.etitle(eng)}**: difference in page-level leakage between two conditions on the same documents (paired bootstrap, "
                       f"pages at risk as in the other page-level tables). Rotated rows (C3, C4) and upright rows are only compared as differences, never averaged. "
                       f"The ocr_lost column gives the ocr_lost share of the first / second condition. " + DAGGER_NOTE + "\n\n"
                       + md_table(["conditions", "ocr_lost first / second", "redactor", "direct+contact pages", "name pages", "identifier pages"], rows))
        return "\n\n".join(out)

    def leak_cause_share_table(self):
        out = []
        for eng in self.engines:
            for c in [c for c in ("C1", "C4") if c in self.conds(eng, False)]:
                for red in ("R3", "R4np", "R4hnp"):
                    s = self.get(red, eng, c)
                    leaked = [r for r in s.mentions if r["kind"] == "pii" and s.status(r, self.T) == "leaked"]
                    rows = []
                    for cname, labs in LABEL_CLASSES.items():
                        sub = [r for r in leaked if r["label"] in labs]
                        cnt = Counter(r["corruption"] for r in sub)
                        la = sum(1 for r in sub if r["lookalike"])
                        rows.append([cname, len(sub)] + [f"{cnt[k]} ({100 * cnt[k] / len(sub):.0f}%)" if sub else "-" for k in CATS]
                                    + [f"{la} ({100 * la / len(sub):.0f}%)" if sub else "-"])
                    cnt = Counter(r["corruption"] for r in leaked)
                    la = sum(1 for r in leaked if r["lookalike"])
                    rows.append(["all labels", len(leaked)] + [f"{cnt[k]} ({100 * cnt[k] / len(leaked):.0f}%)" for k in CATS]
                                + [f"{la} ({100 * la / len(leaked):.0f}%)"])
                    out.append(f"**{eng} / {COND_LABEL[c]} / {RED_NAME[red]}**: leaked mentions by how the OCR string differs from the GT string\n\n"
                               + md_table(["label class", "leaked mentions"] + CATS + ["look-alike in OCR string"], rows))
        return "\n\n".join(out)

    def overred_table(self):
        out = []
        for eng in self.engines:
            rows = []
            for c in self.conds(eng):
                lo = TB.lost_nd(self.ctx, self.get("R0", eng, c), self.T)
                unread = lo[0].sum() / lo[1].sum() > 0.5
                for red in ("R1", "R1h", "R3", "R3h", "R4np", "R4hnp"):
                    s = self.get(red, eng, c)
                    if not s:
                        continue
                    tot = int(sum(p["red_chars"] for p in s.pages))
                    na = "n/a (unreadable)"
                    rows.append([COND_LABEL[c], RED_NAME[red], tot,
                                 na if unread else rate(self.ctx, self.ctx.char_ratio(s, "red_on_pii")),
                                 na if unread else rate(self.ctx, self.ctx.char_ratio(s, "red_on_distractor")),
                                 na if unread else rate(self.ctx, self.ctx.char_ratio(s, "red_neutral")),
                                 sum(p["n_neutral_spans"] for p in s.pages)])
            out.append(f"**{self.etitle(eng)}**: where the redacted characters fall (non-whitespace characters; aligned PII mention / aligned distractor / "
                       f"neither = neutral text, which includes initials and unaligned text)\n\n"
                       + md_table(["condition", "redactor", "redacted characters", "on PII mentions", "on distractors", "on neutral text",
                                   "spans on neutral text"], rows))
        return "\n\n".join(out)

    def distractor_table(self, eng=None, conds=("C0", "C1")):
        eng = eng or self.engines[0]
        dlabs = sorted({r["label"] for r in self.get("R0", eng, "C1").mentions if r["kind"] == "distractor"}) if self.engines else []
        rows = []
        for lab in dlabs:
            for c in conds:
                if c != "C0" and c not in self.conds(eng, False):
                    continue
                row = [lab, COND_LABEL[c]]
                for red in ("R1", "R3", "R4"):
                    s = self.get(red, eng, c)
                    nd = TB.distractor_flag_nd(self.ctx, s, self.T, lambda r, lab=lab: r["label"] == lab)
                    row.append(rate_n(self.ctx, nd))
                rows.append(row)
        return (f"Share of present distractor mentions that were redacted (a false positive; {eng} for OCR conditions), % [95% CI] (n)\n\n"
                + md_table(["distractor label", "condition", "R1", "R3", "R4"], rows))

    def neutral_spans_table(self, eng=None, cond="C0", top=12):
        rows = []
        for red in ("R3", "R1"):
            s = self.get(red, eng or self.engines[0], cond)
            cnt = Counter()
            for p in s.pages:
                for lab, txt in p["neutral_spans"]:
                    cnt[(lab, txt)] += 1
            for (lab, txt), k in cnt.most_common(top):
                rows.append([RED_NAME[red], lab, repr(txt), k])
        return ("Most frequent redaction spans that overlap no aligned mention at all (clean GT text; first 60 per page are stored)\n\n"
                + md_table(["redactor", "label", "text", "count"], rows))

    def children_table(self):
        out = []
        for eng in self.engines:
            for c in ("C0", "C1", "C4"):
                if c != "C0" and c not in self.conds(eng, False):
                    continue
                if c == "C0" and eng != self.engines[0]:
                    continue
                rows = []
                for parent, role in (("ADDRESS", None), ("PATRONYMIC", None)):
                    for red in ("R3", "R4"):
                        s = self.get(red, eng, c)
                        cnt = defaultdict(Counter)
                        for r in s.mentions:
                            if r["kind"] != "pii" or r["label"] != parent or not r["children"]:
                                continue
                            for ch in r["children"]:
                                cnt[ch["label"]][ch["status"]] += 1
                        for lab, cc in sorted(cnt.items()):
                            present = cc["redacted"] + cc["leaked"]
                            rows.append([parent, RED_NAME[red], lab, sum(cc.values()), present,
                                         f"{100 * cc['redacted'] / present:.0f}%" if present else "n/a"])
                title = "C0" if c == "C0" else f"{eng} / {c}"
                out.append(f"**{title}**: children of aligned PII parents (diagnostic, not counted in any headline). Present = child found in the "
                           f"parent's aligned span with similarity >= T; recall = redacted share of present children\n\n"
                           + md_table(["parent", "redactor", "child label", "children", "present", "recall"], rows))
        return "\n\n".join(out)

    # ---------------------------------------------------------------------- threshold section
    def sim_hist(self):
        edges = [0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.9999, 1.01]
        names = ["no span", "<0.5 (0.4-0.5)", "0.5-0.6", "0.6-0.7", "0.7-0.8", "0.8-0.9", "0.9-<1", "1.0"]
        rows = []
        for eng in self.engines:
            for c in self.conds(eng, False):
                s = self.get("R0", eng, c)
                sims = np.array([-1.0 if r["sim"] is None else r["sim"] for r in s.mentions if r["kind"] == "pii"])
                h, _ = np.histogram(sims, bins=[-2, 0.0] + edges[1:])
                rows.append([f"{eng} {c}", len(sims)] + [int(x) for x in h[:1]] + [int(x) for x in h[1:]])
        header = ["engine condition", "PII mentions", "no span"] + names[1:]
        # merge the (0, 0.4) bin (empty by construction) away
        rows = [r[:3] + r[4:] if len(r) == len(header) + 1 else r for r in rows]
        return "Histogram of the similarity of the aligned span for PII mentions (candidates below 0.4 are never kept)\n\n" + md_table(header, rows)

    def null_table(self, eng=None, cond="C1"):
        eng = eng or self.head
        texts = P.page_texts(self.docs, eng, cond, self.ocr_dir)
        res = V.null_alignment(self.docs, texts, tuple(T_GRID))
        rows = []
        for lab in ["ALL"] + sorted(k for k in res if k != "ALL"):
            v = res[lab]
            rows.append([lab, v["n"]] + [f"{100 * v[T]:.1f}%" for T in T_GRID])
        return (f"Null alignment ({eng} / {cond}): every PII mention is aligned to a random page of ANOTHER document. Share that still reaches "
                f"similarity T = chance level of a false 'present' decision (a city or a given name can legitimately occur in another document, so "
                f"the floor for CITY is not zero)\n\n" + md_table(["label", "mentions"] + [f"T={t}" for t in T_GRID], rows))

    def handcheck_table(self, path):
        path = Path(path)
        if not path.exists():
            return "_hand-check file not found_"
        items = json.loads(path.read_text(encoding="utf-8"))
        # staleness: sampled pairs must still match the alignment (checked against the stored results)
        rows = []
        for it in items:
            rows.append([it["id"], f"{it['engine']}/{it['condition']}", it["label"], f"{it['sim']:.2f} / {it['sim_raw']:.2f}",
                         "`" + it["gt_text"].replace("|", "/") + "`", "`" + it["ocr_text"].replace("\n", "\\n").replace("|", "/") + "`",
                         it["verdict"], it["note"]])
        tab = md_table(["#", "engine/cond", "label", "sim / raw sim", "GT", "OCR (aligned)", "judgement", "note"], rows)
        same = np.array([it["verdict"] == "same" for it in items])
        sims = np.array([it["sim"] for it in items])
        lines = []
        for T in T_GRID:
            m = sims >= T
            lines.append([f">= {T}", int(m.sum()), int(same[m].sum()), f"{100 * same[m].mean():.0f}%" if m.any() else "n/a"])
        cur = {}
        n_ok = 0
        for it in items:
            k = (it["engine"], it["condition"])
            if k not in cur:
                s0 = self.get("R0", *k)
                cur[k] = {(r["doc_id"], r["page_no"], r["mention_id"]): r for r in s0.mentions} if s0 else {}
            r = cur[k].get((it["doc_id"], it["page_no"], it["mention_id"]))
            n_ok += bool(r and r["ocr_text"] == it["ocr_text"] and abs((r["sim"] or 0) - it["sim"]) < 1e-3)
        stale = f"{n_ok} of {len(items)} sampled pairs reproduce exactly under the current alignment" + (
            "" if n_ok == len(items) else " (STALE: re-draw the sample and re-judge)")
        comp = Counter(f"{it['engine']}/{it['condition']}" for it in items)
        summ = md_table(["pairs with sim", "sampled", "judged same entity", "share same"], lines)
        return (f"**Who judged, and how.** The 50 verdicts below were produced by the coding model that wrote this scorer, not by an independent human, and "
                f"the author has not reviewed them. The judging view showed the marked GT span next to the OCR line with the aligned span marked, so the judgements are "
                f"anchored on the alignment. They are an engineer's plausibility check of the alignment, not ground truth. The sample was drawn (seed 20261203, uniformly "
                f"from the {len(items)}-pair-sized draw of the pool of PII pairs with similarity in [0.5, 0.85)) from the tess_psm6 and tess_osd results, before the tess_psm6_eng "
                f"engine existed.\n\nComposition of the sample: {dict(sorted(comp.items()))}. Judged same entity: {int(same.sum())} of {len(items)}. {stale}.\n\n{summ}\n\n{tab}")

    def _sens_cell(self, p, lo):
        f = lo[0].sum() / lo[1].sum()
        if f > 0.5:
            return f"n/a (unreadable); lost {100 * f:.1f}%"
        return f"{rate(self.ctx, p, 0)}; lost {100 * f:.1f}%"

    def sensitivity_table(self):
        out = []
        for red in ("R3", "R4hnp"):
            rows = []
            for ei, eng in enumerate(self.engines):
                for c in self.conds(eng):
                    if c == "C0" and ei > 0:
                        continue
                    s = self.get(red, eng, c)
                    s0 = self.get("R0", eng, c)
                    row = [f"{'gt' if c == 'C0' else eng} {c}"]
                    for T in T_GRID:
                        p = self.ctx.page_ratio(s, "dc", T)
                        lo = TB.lost_nd(self.ctx, s0, T)
                        row.append(self._sens_cell(p, lo))
                    p = self.ctx.page_ratio(s, "dc", self.T, raw=True)
                    lo = TB.lost_nd(self.ctx, s0, self.T, raw=True)
                    row.append(self._sens_cell(p, lo))
                    rows.append(row)
            out.append(f"**{RED_NAME[red]}**: direct+contact page-level leakage % [95% CI] over the pages at risk (a condition with more than half of the mentions ocr_lost reads 'n/a (unreadable)'); lost = ocr_lost share of PII mentions. "
                       f"Last column: raw (not homoglyph-folded) similarity at T = {self.T}\n\n"
                       + md_table(["system"] + [f"T={t}" for t in T_GRID] + [f"raw sim, T={self.T}"], rows))
        return "\n\n".join(out)

    # ---------------------------------------------------------------------- validation
    def validation_section(self):
        lines = []
        sa = V.self_alignment(self.docs)
        lines.append(f"1. **Self-alignment** (OCR text = GT text, DP alignment, no identity shortcut): {sa['exact_span']} of {sa['n']} mentions "
                     f"(PII and distractors) align to their own span with similarity 1.0 ({100 * sa['recall']:.2f}%).")
        sh = V.shuffle_alignment(self.docs)
        shp = V.shuffle_alignment(self.docs, include_distractors=False)
        rows = []
        for tag, d in (("PII + distractors", sh), ("PII only", shp)):
            for grp in ("all", "unique", "repeated"):
                rows.append([tag, grp, d[grp]["n"], f"{100 * d[grp]['strict']:.2f}%", f"{100 * d[grp]['lenient']:.2f}%"])
        for w in (25, 45):
            for tag, inc in (("PII + distractors", True), ("PII only", False)):
                d = V.shuffle_alignment(self.docs, include_distractors=inc, rewrap=w)
                for grp in ("all", "repeated"):
                    rows.append([f"{tag}, shuffled and re-wrapped at {w} characters", grp, d[grp]["n"], f"{100 * d[grp]['strict']:.2f}%",
                                 "n/a (a wrap changes whitespace inside the string)"])
        lines.append("2. **Line-shuffle alignment recall** (3 seeded permutations of the page's lines; the true span follows its line). "
                     "strict = aligned to the true span; lenient = aligned to a span with the same text as the GT string. "
                     "'repeated' = the GT string occurs >= 2 times among the page's mentions.\n\n"
                     + md_table(["mentions", "group", "n", "strict recall", "lenient recall"], rows))
        cc = V.controlled_check(self.docs, self.T)
        rows = [[k, v["checked"], v["ok"], "; ".join(map(str, v["failures"][:3])) or "-"] for k, v in cc.items()]
        lines.append("3. **Controlled corruptions** (every PII mention of a page corrupted at once, statuses checked against the construction, "
                     "with a redactor that flags exactly the corrupted spans and with R0). look-alike: Latin letters replaced by Cyrillic look-alikes; "
                     "drop_diacritics: ə->e, ı->i, ... ; garble and delete: identifier labels only (unique random strings).\n\n"
                     + md_table(["corruption", "mention checks", "as constructed", "failures (first 3)"], rows))
        # oracle and R0
        rows = []
        for eng in ["gt"] + self.engines:
            for c in (["C0"] if eng == "gt" else self.conds(eng, False)):
                so, s0 = self.get("R_oracle", eng, c), self.get("R0", eng, c)
                if not (so and s0):
                    continue
                po = [r for r in so.mentions if r["kind"] == "pii"]
                p0 = [r for r in s0.mentions if r["kind"] == "pii"]
                rows.append([f"{eng} {c}", Counter(r["status"] for r in po)["leaked"], Counter(r["status"] for r in po)["redacted"],
                             Counter(r["status"] for r in po)["ocr_lost"], Counter(r["status"] for r in p0)["redacted"],
                             Counter(r["status"] for r in p0)["leaked"],
                             self.ctx.page_ratio(so, "any", self.T)[0].sum().astype(int)])
        lines.append("4. **R_oracle and R0 inside the real runs**: the oracle redacts exactly the aligned spans of PII mentions, so it must leak nothing; "
                     "R0 must redact nothing. (R_oracle leaves 0 aligned mentions leaked by construction; this checks the status, coverage and "
                     "page-aggregation code path on every system.)\n\n"
                     + md_table(["system", "R_oracle leaked", "R_oracle redacted", "ocr_lost", "R0 redacted", "R0 leaked", "R_oracle leaking pages (any group)"], rows))
        return "\n\n".join(lines)

    def bench_section(self):
        f = self.leak_dir / "bench.json"
        if not f.exists():
            return "_not measured (run scripts/04_bench_redactors.py)_"
        b = json.loads(f.read_text())
        rows = [
            ["R1 rules", "CPU", f"{b['R1_cpu_s_per_page'] * 1000:.2f} ms", "-", "-"],
            ["homoglyph fold (R1h/R3h/R4h overhead)", "CPU", f"{b['fold_s_per_page'] * 1000:.3f} ms", "-", "-"],
        ]
        if "R3_gpu_s_per_page_single" in b:
            rows.append(["R3 v4", f"GPU ({b.get('gpu', '')})", f"{b['R3_gpu_s_per_page_single'] * 1000:.1f} ms (1 page per call); "
                         f"{b['R3_gpu_s_per_page_batched'] * 1000:.1f} ms (all pages in one call)",
                         f"{b['R3_gpu_peak_MiB_single']:.0f} MiB (1 page per call); {b['R3_gpu_peak_MiB_batched']:.0f} MiB batched",
                         f"model weights {b['R3_gpu_model_alloc_MiB']:.0f} MiB; reserved at peak {b['R3_gpu_peak_reserved_MiB_batched']:.0f} MiB"])
        rows.append(["R3 v4", f"CPU ({b['torch_threads']} torch threads)", f"{b['R3_cpu_s_per_page_single'] * 1000:.0f} ms (1 page per call, {b['R3_cpu_pages_timed']} pages)",
                     "-", f"load average {b['load_avg_cpu_start'][0]:.1f} at start, {b['load_avg_end'][0]:.1f} at end (other jobs were running)"])
        return (f"{b['pages']} dev pages ({b['engine']} / {b['condition']} OCR text, mean {b['chars_mean']:.0f} characters). R4 = R3 + R1 time; R3h = R3 + fold. "
                f"VRAM = torch.cuda.max_memory_allocated (CUDA context not included).\n\n"
                + md_table(["redactor", "device", "seconds per page", "peak VRAM", "notes"], rows))

    def ocr_text_section(self):
        rows = []
        for eng in self.engines:
            for c in self.conds(eng, False):
                texts = P.page_texts(self.docs, eng, c, self.ocr_dir)
                n = len(texts)
                look = sum(1 for t in texts.values() if count_lookalikes(t))
                cyr = sum(1 for t in texts.values() if any(is_cyrillic_or_greek(ch) for ch in t))
                comb = sum(1 for t in texts.values() if count_combining(t))
                nl = sum(count_lookalikes(t) for t in texts.values())
                nc = sum(count_combining(t) for t in texts.values())
                rows.append([f"{eng} {c}", n, f"{cyr}/{n}", f"{look}/{n}", nl, f"{comb}/{n}", nc])
        return md_table(["engine condition", "pages", "pages with any Cyrillic/Greek char", "pages with a folded look-alike char",
                         "folded look-alike chars", "pages with combining marks", "combining marks (not folded)"], rows)

    def r1_changelog(self):
        rows = [[d, r, w, why] for d, r, w, why in rules.R1_CHANGELOG]
        return md_table(["date", "rule", "change", "why / evidence"], rows) if rows else "_no changes after the first version_"


def write_report(docs, split, leak_dir, report_path, T, ocr_dir, handcheck=None):
    rep = Rep(docs, split, leak_dir, T, ocr_dir)
    handcheck = handcheck or Path(report_path).parent / "03_handcheck_dev.json"
    secs = [
        ("Run summary", rep.summary()),
        ("HEADLINE A: share of readable mentions that leak, by label class", rep.headline_mentions()),
        ("HEADLINE B: page-level leakage (names; direct + contact)", rep.headline_pages()),
        ("Why the page rate saturates", rep.saturation_table()),
        ("Primary contrasts (pre-declared)", rep.primary_contrasts()),
        ("Counterfactual: C1 - C0 with and without the passport rule, aze vs aze+eng (exploratory)", rep.counterfactual_table()),
        ("All redactors: page-level leakage (direct + contact)", rep.all_redactors_table()),
        ("Page-level leakage by group scope and the upper bound", rep.scopes_table()),
        ("Page-level leakage by label class", rep.label_scope_table()),
        ("Entity recall and the ocr_lost share", rep.recall_lost_table()),
        ("Entity recall at three coverage levels", rep.coverage_levels_table()),
        ("Entity recall per label", rep.label_tables()),
        ("Patronymic scored two ways", rep.patronymic_table()),
        ("R1 checksum ablation", rep.checksum_table()),
        ("Entity recall per group", rep.group_table()),
        ("Diacritic vs plain names", rep.diacritic_table()),
        ("Exact vs fuzzy OCR strings", rep.exact_fuzzy_table()),
        ("What drives the leakage: recall by corruption type of the aligned string", rep.cause_tables()),
        ("Which mentions leak: corruption type of the leaked strings", rep.leak_cause_share_table()),
        ("Character errors: the Tesseract aze alphabet (W, J, @, + cannot be output)", rep.char_error_table()),
        ("Which characters break the rules: edit blocks in leaked mentions", rep.confusion_table()),
        ("Identifier leaks with and without the letter W", rep.w_table()),
        ("Homoglyph effect (R1/R1h, R3/R3h, R4/R4h, R4np/R4hnp)", rep.homoglyph_table()),
        ("Condition effects (paired differences, exploratory)", rep.condition_effect_table()),
        ("Over-redaction", rep.overred_table() + "\n\n" + rep.distractor_table() + "\n\n" + rep.neutral_spans_table()),
        ("Child diagnostics (ADDRESS parts, father's name)", rep.children_table()),
        ("Threshold T: similarity histogram", rep.sim_hist()),
        ("Threshold T: null alignment", rep.null_table()),
        ("Threshold T: hand check of 50 aligned pairs", rep.handcheck_table(handcheck)),
        ("Threshold T: sensitivity of the headline numbers", rep.sensitivity_table()),
        ("Scorer validation", rep.validation_section()),
        ("Speed and VRAM", rep.bench_section()),
        ("Look-alike and combining characters in the OCR text", rep.ocr_text_section()),
        ("R1 changelog (rule changes after seeing dev OCR output)", rep.r1_changelog()),
    ]
    gen = [GEN_BEGIN, ""]
    for i, (title, body) in enumerate(secs, 1):
        gen += [f"### G{i}. {title}", "", body, ""]
    gen.append(GEN_END)
    block = "\n".join(gen)
    p = Path(report_path)
    head = rep.headline_combined()
    if p.exists() and HEAD_BEGIN in p.read_text(encoding="utf-8"):
        t = p.read_text(encoding="utf-8")
        a, b = t.split(HEAD_BEGIN, 1)
        c = b.split(HEAD_END, 1)[1]
        p.write_text(a + HEAD_BEGIN + "\n\n" + head + "\n\n" + HEAD_END + c, encoding="utf-8")
    if p.exists() and GEN_BEGIN in p.read_text(encoding="utf-8"):
        old = p.read_text(encoding="utf-8")
        pre, rest = old.split(GEN_BEGIN, 1)
        post = rest.split(GEN_END, 1)[1] if GEN_END in rest else ""
        p.write_text(pre + block + post, encoding="utf-8")
    else:
        head = f"# 03 PII leakage on the dev split\n\nGenerated by the leakage pipeline.\n\n"
        p.write_text(head + block + "\n", encoding="utf-8")
    return rep
