"""Controlled validation of the alignment (used by tests/test_leak_*.py and by the report).

The ground-truth page text is turned into a synthetic "OCR text" in ways whose effect on every mention is known by
construction, so the aligner can be scored against the truth:

* `self_alignment`  : OCR text = GT text. Every mention must align to its own span (sim 1).
* `shuffle_alignment`: the lines of the page are permuted (the reading order of a bad layout analysis). The true span of
  each mention follows its line. `strict` recall = aligned to the true span; `lenient` recall = aligned to a span whose
  text equals the GT string (a repeated string aligned to another occurrence; the status is not affected unless only one
  of the occurrences is redacted). Repeated strings (a string occurring >= 2 times among the page's mentions) are reported
  separately.
* `null_alignment`  : mentions of a page against the OCR text of ANOTHER document's page: no entity is really there, so
  the share of mentions that still reach similarity T is the chance level of a false "present" decision.
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict

from . import align as A


def _line_spans(text: str):
    out, pos = [], 0
    for line in text.split("\n"):
        out.append((pos, pos + len(line)))
        pos += len(line) + 1
    return out


def shuffled_page(text: str, mentions, rng: random.Random):
    """Return (new_text, {mention_id: (true_start, true_end)}) after permuting the lines of `text`."""
    spans = _line_spans(text)
    lines = text.split("\n")
    order = list(range(len(lines)))
    rng.shuffle(order)
    new_text = "\n".join(lines[i] for i in order)
    new_off, pos = {}, 0
    for i in order:
        new_off[i] = pos
        pos += len(lines[i]) + 1
    line_of = lambda c: next(k for k, (a, b) in enumerate(spans) if a <= c <= b)   # noqa: E731
    true = {}
    for e in mentions:
        k = line_of(e["start"])
        assert e["end"] <= spans[k][1], "mention crosses a line break"
        d = new_off[k] - spans[k][0]
        true[e["mention_id"]] = (e["start"] + d, e["end"] + d)
    return new_text, true


def self_alignment(docs):
    n = ok = 0
    bad = []
    for d in docs:
        for pg in d["pages"]:
            ms = A.page_mentions(d, pg["page_no"])
            al = A.align_page(pg["text"], pg["text"], ms)
            for a in al:
                n += 1
                if a.aligned and (a.ocr_start, a.ocr_end) == (a.gt_start, a.gt_end) and a.sim == 1.0:
                    ok += 1
                else:
                    bad.append((d["doc_id"], pg["page_no"], a.mention_id, a.gt_text))
    return {"n": n, "exact_span": ok, "recall": ok / n if n else float("nan"), "bad": bad}


def reflow(text: str, width: int) -> str:
    """Wrap lines by turning a space into a line break once `width` characters have passed (length preserving, so every
    offset stays valid). Emulates an OCR engine that breaks lines elsewhere than the source layout."""
    out, run = [], 0
    for ch in text:
        run += 1
        if ch == "\n":
            run = 0
        elif ch == " " and run >= width:
            ch, run = "\n", 0
        out.append(ch)
    return "".join(out)


def shuffle_alignment(docs, seeds=(1, 2, 3), include_distractors: bool = True, rewrap: int | None = None):
    """`rewrap`: also re-wrap the shuffled page at this many characters (breaking the GT line structure inside blocks)."""
    tot = Counter()
    for d in docs:
        for pg in d["pages"]:
            ms = A.page_mentions(d, pg["page_no"])
            cnt = Counter(e["text"] for e in ms)
            for seed in seeds:
                rng = random.Random(f"{seed}/{d['doc_id']}/{pg['page_no']}")
                new_text, true = shuffled_page(pg["text"], ms, rng)
                if rewrap:
                    new_text = reflow(new_text, rewrap)
                al = A.align_page(pg["text"], new_text, ms)
                for a in al:
                    if not include_distractors and a.kind != "pii":
                        continue
                    rep = cnt[a.gt_text] >= 2
                    for grp in ("all", "repeated" if rep else "unique"):
                        tot[(grp, "n")] += 1
                        if a.aligned and (a.ocr_start, a.ocr_end) == true[a.mention_id]:
                            tot[(grp, "strict")] += 1
                        if a.aligned and new_text[a.ocr_start:a.ocr_end] == a.gt_text:
                            tot[(grp, "lenient")] += 1
    out = {}
    for grp in ("all", "unique", "repeated"):
        n = tot[(grp, "n")]
        out[grp] = {"n": n, "strict": tot[(grp, "strict")] / n if n else float("nan"),
                    "lenient": tot[(grp, "lenient")] / n if n else float("nan")}
    return out


def null_alignment(docs, texts: dict, Ts=(0.5, 0.6, 0.7, 0.8, 0.9), seed: int = 7):
    """texts: {(doc_id, page_no): ocr_text}. Each PII mention is aligned to a random page of ANOTHER document.

    Returns {label: {T: share of mentions whose best candidate reaches T}} plus the same for 'ALL'."""
    rnd = random.Random(seed)
    keys = sorted(texts)
    hit = defaultdict(Counter)
    n = Counter()
    for d in docs:
        for pg in d["pages"]:
            others = [k for k in keys if k[0] != d["doc_id"]]
            ok = rnd.choice(others)
            ms = [e for e in A.page_mentions(d, pg["page_no"]) if e["kind"] == "pii"]
            al = A.align_page(pg["text"], texts[ok], ms)
            for a in al:
                for lab in (a.label, "ALL"):
                    n[lab] += 1
                    for T in Ts:
                        if a.aligned and a.sim >= T:
                            hit[lab][T] += 1
    return {lab: {"n": n[lab], **{T: hit[lab][T] / n[lab] for T in Ts}} for lab in n}


# ---------------------------------------------------------------------------------------------------------------
# controlled corruptions with known outcomes
# ---------------------------------------------------------------------------------------------------------------
from rapidfuzz.distance import Levenshtein  # noqa: E402

from ..redact.base import Span  # noqa: E402
from ..redact.homoglyph import HOMOGLYPHS, fold_homoglyphs  # noqa: E402
from . import score as S  # noqa: E402

# Latin -> look-alike Cyrillic/Greek, the inverse of the fold (first listed key wins)
_INV: dict[str, str] = {}
for _k, _v in HOMOGLYPHS.items():
    if _v.isascii() and 0x0400 <= ord(_k) <= 0x04FF:
        _INV.setdefault(_v, _k)
_INV["Ə"] = "Ә"
_INV["ə"] = "ә"
_ASCII_FOLD = str.maketrans("əıöüşçğƏİÖÜŞÇĞ", "eiouscgEIOUSCG")
IDENTIFIER_LABELS = ("FIN", "IDCARDNUM", "PASSPORTNUM", "TAXNUM", "IBAN", "CREDITCARDNUMBER", "TELEPHONENUM", "EMAIL")


def to_lookalike(s: str) -> str:
    return "".join(_INV.get(c, c) for c in s)


def drop_diacritics(s: str) -> str:
    return s.translate(_ASCII_FOLD)


def garble(s: str) -> str:
    """Replace ceil(0.6 L) characters by a letter that occurs in no entity: normalized similarity <= 0.4."""
    k = -(-6 * len(s) // 10)
    cs = list(s)
    for i in range(0, len(cs), max(1, len(cs) // k)):
        if k <= 0:
            break
        cs[i] = "Ж"
        k -= 1
    return "".join(cs)


KINDS = {
    "lookalike": to_lookalike, "drop_diacritics": drop_diacritics, "garble": garble, "delete": lambda s: "",
}


def corrupt_page(gt_text: str, mentions, kind: str, labels=None):
    """Apply corruption `kind` to every selected PII mention at once (disjoint spans).

    Returns (new_text, {mention_id: (new_start, new_end, corrupted_string)}); mentions the corruption does not change
    (e.g. no diacritic to drop) are left out of the dict."""
    fn = KINDS[kind]
    sel = sorted((e for e in mentions if e["is_pii"] and (labels is None or e["label"] in labels)), key=lambda e: e["start"])
    out, pos, shift, info = [], 0, 0, {}
    for e in sel:
        old = gt_text[e["start"]:e["end"]]
        new = fn(old)
        out.append(gt_text[pos:e["start"]])
        out.append(new)
        pos = e["end"]
        if new != old or kind == "delete":
            info[e["mention_id"]] = (e["start"] + shift, e["start"] + shift + len(new), new)
        shift += len(new) - len(old)
    out.append(gt_text[pos:])
    return "".join(out), info


def controlled_check(docs, T: float = S.DEFAULT_T, kinds=("lookalike", "drop_diacritics", "garble", "delete"), max_docs=None):
    """Check statuses against the constructed truth. Returns {kind: {"checked": n, "ok": n, "failures": [...]}}.

    Expectations (A = aligned span of the mention, sim computed on homoglyph-folded text):
      lookalike       : present; sim == 1 and sim_raw < 1; `lookalike` flag set; exact False; flag-all redactor => redacted;
                        R0 => leaked.
      drop_diacritics : present iff 1 - n_changed / L >= T, with sim equal to that value; exact False;
                        redacted by the flag-all redactor, leaked by R0 (when present).
      garble          : ocr_lost (sim <= 0.4 < T) for identifier labels, whose strings are unique random values.
      delete          : ocr_lost for identifier labels (same reason).
    The flag-all redactor covers exactly the corrupted spans (known by construction)."""
    res = {k: {"checked": 0, "ok": 0, "failures": []} for k in kinds}
    for di, d in enumerate(docs):
        if max_docs and di >= max_docs:
            break
        for pg in d["pages"]:
            ms = A.page_mentions(d, pg["page_no"])
            for kind in kinds:
                labels = IDENTIFIER_LABELS if kind in ("garble", "delete") else None
                new_text, info = corrupt_page(pg["text"], ms, kind, labels)
                al = A.align_page(pg["text"], new_text, ms)
                spans_all = [Span(a, b, "X") for a, b, new in info.values() if b > a]
                for red_name, spans in (("R0", []), ("flag_all", spans_all)):
                    recs, _ = S.score_page(d, pg["page_no"], new_text, al, spans, T, with_children=False)
                    for r in recs:
                        if r["mention_id"] not in info or r["kind"] != "pii":
                            continue
                        res[kind]["checked"] += 1
                        ok, why = _expect(kind, r, info[r["mention_id"]], red_name, T)
                        res[kind]["ok"] += ok
                        if not ok and len(res[kind]["failures"]) < 20:
                            res[kind]["failures"].append((d["doc_id"], pg["page_no"], r["mention_id"], r["label"], r["gt_text"],
                                                          info[r["mention_id"]][2], red_name, why))
    return res


def _expect(kind, r, info, red_name, T):
    st = r["status"]
    s, e, new = info
    if kind in ("garble", "delete"):
        return (st == "ocr_lost"), f"status {st}, expected ocr_lost"
    gt = r["gt_text"]
    if kind == "lookalike":
        want = "redacted" if red_name == "flag_all" else "leaked"
        good = (st == want and r["sim"] == 1.0 and r["sim_raw"] < 1.0 and r["lookalike"] is True and r["exact"] is False
                and (r["ocr_start"], r["ocr_end"]) == (s, e))
        return good, f"status {st} sim {r['sim']} raw {r['sim_raw']} flag {r['lookalike']} exact {r['exact']}"
    # drop_diacritics: substitutions only, equal length
    n_changed = sum(1 for a, b in zip(gt, new) if a != b)
    want_sim = 1 - n_changed / len(gt)
    if want_sim < T - 1e-9:
        return st == "ocr_lost", f"status {st}, expected ocr_lost (sim {want_sim:.2f})"
    want = "redacted" if red_name == "flag_all" else "leaked"
    good = st == want and abs(r["sim"] - want_sim) < 1e-9 and r["exact"] is False and (r["ocr_start"], r["ocr_end"]) == (s, e)
    return good, f"status {st} sim {r['sim']} want {want_sim:.3f}"
