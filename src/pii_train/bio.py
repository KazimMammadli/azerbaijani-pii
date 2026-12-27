"""Canonical 19-label BIO schema, subword alignment, BIO repair, sliding windows, and strict span F1."""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Callable

from ..gen2 import config as C
from ..redact.base import Span, validate_spans
from ..redact.homoglyph import fold_homoglyphs

ALL_LABELS: tuple[str, ...] = tuple(C.LABELS) + (C.INITIAL_LABEL,)
BIO_TAGS: tuple[str, ...] = ("O",) + tuple(tag for lab in ALL_LABELS for tag in (f"B-{lab}", f"I-{lab}"))
LABEL2ID: dict[str, int] = {tag: i for i, tag in enumerate(BIO_TAGS)}
ID2LABEL: dict[int, str] = {i: tag for i, tag in enumerate(BIO_TAGS)}

WORD_RE = re.compile(r"\w+(?:[-_]\w+)*|\S")


def prepare_text(text: str, homoglyph_fold: bool = True) -> str:
    """Apply optional 1:1 Cyrillic/Greek look-alike folding (preserves exact character offsets)."""
    return fold_homoglyphs(text) if homoglyph_fold else text


def repair_bio(tags: list[str]) -> list[str]:
    """Deterministic BIO repair: convert orphan `I-X` tags (after `O` or a different entity) to `B-X`."""
    out: list[str] = []
    prev_ent: str | None = None
    for tag in tags:
        if tag.startswith("B-"):
            prev_ent = tag[2:]
            out.append(tag)
        elif tag.startswith("I-"):
            ent = tag[2:]
            if prev_ent == ent:
                out.append(tag)
            else:
                prev_ent = ent
                out.append(f"B-{ent}")
        else:
            prev_ent = None
            out.append("O")
    return out


def _trim_offsets(text: str, s: int, e: int) -> tuple[int, int]:
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return s, e


def _trim_span_punct(text: str, s: int, e: int) -> tuple[int, int]:
    """Strip outer whitespace and unbalanced delimiter/trailing punctuation glued by subword tokenizers."""
    s, e = _trim_offsets(text, s, e)
    changed = True
    while changed and s < e:
        changed = False
        if text[s] == "_":
            s += 1
            changed = True
        elif text[s] == "(" and text[s:e].count("(") > text[s:e].count(")"):
            s += 1
            changed = True
        if s < e:
            if text[e - 1] in (",", ";", ":", "_"):
                e -= 1
                changed = True
            elif text[e - 1] == ")" and text[s:e].count(")") > text[s:e].count("("):
                e -= 1
                changed = True
    return _trim_offsets(text, s, e)


def align_spans_to_subwords(
    text: str,
    spans: list[dict],
    offset_mapping: list[tuple[int, int]],
    *,
    label2id: dict[str, int] = LABEL2ID,
    ignore_index: int = -100,
    include_initials: bool = False,
    initials: list[dict] | None = None,
) -> list[int]:
    """Subword-level BIO alignment on `offset_mapping` (`-100` only on special tokens and inside `OPT` spans, which training ignores)."""
    merged: list[tuple[int, int, str]] = [(sp["start"], sp["end"], sp["label"]) for sp in spans]
    if include_initials and initials:
        existing = {(s, e) for s, e, _ in merged}
        for ini in initials:
            if (ini["start"], ini["end"]) not in existing:
                merged.append((ini["start"], ini["end"], ini["label"]))
    merged.sort(key=lambda x: (x[0], x[1]))

    labels: list[int] = []
    active_span_idx: int | None = None
    sp_cursor = 0
    n_sp = len(merged)

    for s, e in offset_mapping:
        if s >= e or (s == 0 and e == 0):
            labels.append(ignore_index)
            continue

        ts, te = _trim_offsets(text, s, e)
        if ts >= te:
            # Pure-whitespace token inside an active multi-word/hyphenated span stays I-X to avoid splitting it.
            if active_span_idx is not None:
                sp_s, sp_e, lab = merged[active_span_idx]
                if sp_s <= s and e <= sp_e:
                    labels.append(ignore_index if lab == "OPT" else label2id[f"I-{lab}"])
                    continue
            labels.append(label2id["O"])
            active_span_idx = None
            continue

        while sp_cursor < n_sp and merged[sp_cursor][1] <= ts:
            sp_cursor += 1

        non_ws_tok = sum(1 for c in text[ts:te] if not c.isspace())
        best_idx: int | None = None
        best_ov = 0
        j = sp_cursor
        while j < n_sp and merged[j][0] < te:
            sp_s, sp_e, _ = merged[j]
            ov_s, ov_e = max(ts, sp_s), min(te, sp_e)
            non_ws_ov = sum(1 for k in range(ov_s, ov_e) if not text[k].isspace())
            if (ts >= sp_s and te <= sp_e) or (non_ws_ov * 2 > non_ws_tok):
                if non_ws_ov > best_ov:
                    best_ov = non_ws_ov
                    best_idx = j
            j += 1

        if best_idx is None:
            labels.append(label2id["O"])
            active_span_idx = None
        else:
            lab = merged[best_idx][2]
            prefix = "I" if best_idx == active_span_idx else "B"
            active_span_idx = best_idx
            labels.append(ignore_index if lab == "OPT" else label2id[f"{prefix}-{lab}"])

    return labels


def decode_bio_to_spans(
    tags: list[str | None],
    offsets: list[tuple[int, int]],
    scores: list[float] | None = None,
    *,
    text: str | None = None,
    repair: bool = True,
    min_score: float = 0.0,
    score_agg: str = "mean",
) -> list[Span]:
    """Decode subword BIO tag sequence + character offsets into `list[Span]`."""
    if scores is None:
        scores = [1.0] * len(tags)

    out: list[Span] = []
    cur: list | None = None  # [start, end, label, [scores]]

    def _flush() -> None:
        nonlocal cur
        if cur is None:
            return
        s, e, lab, scs = cur
        if text is not None:
            s, e = _trim_span_punct(text, s, e)
        if s < e:
            agg = min(scs) if score_agg == "min" else (sum(scs) / len(scs))
            if agg >= min_score:
                out.append(Span(s, e, lab, float(agg)))
        cur = None

    for tag, (s, e), sc in zip(tags, offsets, scores):
        if s >= e or (s == 0 and e == 0):
            continue
        if tag is None or tag == "-100":
            continue
        ts, te = _trim_offsets(text, s, e) if text is not None else (s, e)
        if ts >= te:
            if tag.startswith("I-") and cur is not None and cur[2] == tag[2:]:
                cur[3].append(float(sc))
            else:
                _flush()
            continue
        if tag.startswith("B-"):
            _flush()
            cur = [ts, te, tag[2:], [float(sc)]]
        elif tag.startswith("I-"):
            ent = tag[2:]
            if cur is not None and cur[2] == ent:
                cur[1] = te
                cur[3].append(float(sc))
            elif repair:
                _flush()
                cur = [ts, te, ent, [float(sc)]]
            else:
                _flush()
        else:
            _flush()

    _flush()
    return out


# --------------------------------------------------------------------------- windowing & long-text inference
def split_word_windows(
    text: str,
    window_words: int = 256,
    stride_words: int = 128,
) -> list[tuple[int, int, int, int]]:
    """Return `(char_start, char_end, own_char_start, own_char_end)` windows tiling `text` by words."""
    if window_words <= stride_words or (window_words - stride_words) % 2:
        raise ValueError("need window_words > stride_words and even (window_words - stride_words)")
    words = [(m.start(), m.end()) for m in WORD_RE.finditer(text)]
    n_words = len(words)
    if not n_words:
        return []
    if n_words <= window_words:
        return [(0, len(text), 0, len(text))]

    margin = (window_words - stride_words) // 2
    wins: list[tuple[int, int, int, int]] = []
    ws = 0
    while True:
        we = min(ws + window_words, n_words)
        last = we >= n_words
        os_ = 0 if ws == 0 else ws + margin
        oe = n_words if last else we - margin
        c0 = 0 if ws == 0 else words[ws][0]
        c1 = len(text) if last else words[we - 1][1]
        own_lo = 0 if os_ == 0 else words[os_][0]
        own_hi = len(text) + 1 if oe >= n_words else words[oe][0]
        wins.append((c0, c1, own_lo, own_hi))
        if last:
            return wins
        ws += stride_words


def resolve_overlapping_spans(spans: list[Span]) -> list[Span]:
    """Keep a sorted, non-overlapping span list by preferring higher-confidence (then longer) spans."""
    if len(spans) <= 1:
        return sorted(spans, key=lambda s: (s.start, s.end))
    ordered = sorted(spans, key=lambda s: (-s.score, -(s.end - s.start), s.start))
    kept: list[Span] = []
    for sp in ordered:
        if any(not (sp.end <= k.start or sp.start >= k.end) for k in kept):
            continue
        kept.append(sp)
    kept.sort(key=lambda s: (s.start, s.end))
    return kept


def predict_long_text(
    text: str,
    infer_fn: Callable[[str], list[Span]],
    *,
    window_words: int = 256,
    stride_words: int = 128,
) -> list[Span]:
    """Run `infer_fn` over overlapping word windows and merge into non-overlapping spans."""
    wins = split_word_windows(text, window_words=window_words, stride_words=stride_words)
    if not wins:
        return []
    collected: list[Span] = []
    for c0, c1, own_lo, own_hi in wins:
        for sp in infer_fn(text[c0:c1]):
            gs, ge = c0 + sp.start, c0 + sp.end
            if own_lo <= gs < own_hi:
                collected.append(Span(gs, ge, sp.label, sp.score))
    out = resolve_overlapping_spans(collected)
    validate_spans(text, out)
    return out


# --------------------------------------------------------------------------- strict span F1
def compute_span_f1(
    pred_docs: list[list[Span]],
    gold_docs: list[dict],
    *,
    labels: tuple[str, ...] = ALL_LABELS,
) -> dict:
    """Strict `(start, end, label)` span F1 per label, micro/macro totals, and `pii_free` FP stats."""
    tp: defaultdict[str, int] = defaultdict(int)
    fp: defaultdict[str, int] = defaultdict(int)
    fn: defaultdict[str, int] = defaultdict(int)
    free_docs = 0
    free_fp_docs = 0
    free_fp_spans = 0

    for preds, doc in zip(pred_docs, gold_docs, strict=True):
        gold_set = {(sp["start"], sp["end"], sp["label"]) for sp in doc.get("spans", ())}
        pred_set = {(sp.start, sp.end, sp.label) for sp in preds}

        if doc.get("metadata", {}).get("pii_free") or not gold_set:
            free_docs += 1
            if pred_set:
                free_fp_docs += 1
                free_fp_spans += len(pred_set)

        for item in pred_set & gold_set:
            tp[item[2]] += 1
        for item in pred_set - gold_set:
            fp[item[2]] += 1
        for item in gold_set - pred_set:
            fn[item[2]] += 1

    def _prf(t: int, p: int, n: int) -> dict:
        prec = t / (t + p) if (t + p) else 0.0
        rec = t / (t + n) if (t + n) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        return {"tp": t, "fp": p, "fn": n, "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}

    per_label = {}
    active_f1s = []
    for lab in labels:
        t, p, n = tp[lab], fp[lab], fn[lab]
        if t + p + n > 0:
            res = _prf(t, p, n)
            per_label[lab] = res
            if t + n > 0:
                active_f1s.append(res["f1"])

    tot_tp = sum(tp.values())
    tot_fp = sum(fp.values())
    tot_fn = sum(fn.values())
    micro = _prf(tot_tp, tot_fp, tot_fn)
    macro_f1 = round(sum(active_f1s) / len(active_f1s), 4) if active_f1s else 0.0

    return {
        "micro": micro,
        "macro_f1": macro_f1,
        "per_label": per_label,
        "pii_free": {
            "total_docs": free_docs,
            "fp_docs": free_fp_docs,
            "fp_spans": free_fp_spans,
            "fp_doc_rate": round(free_fp_docs / free_docs, 4) if free_docs else 0.0,
        },
    }
