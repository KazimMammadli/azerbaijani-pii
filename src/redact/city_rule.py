"""Gazetteer-based Azerbaijani + global CITY span detector."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from .base import Span
from .street_rule import BASE_RESTS, BASE_STEMS, COPULA_F, FOLD, L, _cases, _suffix_set, az_lower, match_type_word

GAZETTEER_PATH = Path(__file__).resolve().parent / "resources" / "az_gazetteer.json"
USAGE_PATH = GAZETTEER_PATH.with_name("city_usage.json")

APOS = "'’ʼ`"
TOK_RE = re.compile(rf"[{L}]+(?:[{APOS}][{L}]+)*")
AFTER_WORD_RE = re.compile(rf"^[ \t\u00a0]+([{L}]+\.?)")
LIST_BETWEEN_RE = re.compile(r"^(?:[ \t\u00a0]*,[ \t\u00a0]*(?:v[əe][ \t\u00a0]+)?|[ \t\u00a0]+v[əe][ \t\u00a0]+)$", re.I)

VF_CASES_F = frozenset(c.translate(FOLD) for v in "aəou" for c in _cases("b" + v, False))
CF_CASES_F = frozenset(c.translate(FOLD) for v in "aəou" for c in _cases("b" + v + "k", False))

_CTX_WORDS_F: frozenset[str] = frozenset(
    {"ş.", "şəh.", "qəs.", "k.", "şəhri", "şəhrində", "şəhrinin", "şəhrinə", "şəhrindən"}
    | {
        (stem + suf).translate(FOLD)
        for stem in ("şəhər", "qəsəbə", "kənd", "rayon")
        for suf in (("",) + tuple(_suffix_set(stem)))
    }
)
_CTX_WORDS_F = frozenset(w.translate(FOLD) for w in _CTX_WORDS_F)

_ORG_EXACT = frozenset({"dövlət", "şəhər", "fk", "mmc", "asc", "qsc"})
_ORG_FORMS = frozenset(
    _ORG_EXACT
    | {stem + suf for stem in ("universitet", "klub", "bank", "holdinq") for suf in (("",) + tuple(_suffix_set(stem)))}
)


def fold(low: str) -> str:
    return low.translate(FOLD)


@lru_cache(maxsize=1)
def _usage() -> tuple[frozenset[str], frozenset[str]]:
    data = json.loads(USAGE_PATH.read_text(encoding="utf-8")) if USAGE_PATH.exists() else {"ordinary": [], "small": []}
    return frozenset(data["ordinary"]), frozenset(data["small"])


def _match_small(raw: str) -> int | None:
    """Length of a well-known city name at the start of a token written in small letters ("baki", "gəncədə")."""
    if not raw.islower():
        return None
    for cut in range(min(8, len(raw) - 3)):
        stem, suffix = raw[:len(raw) - cut], raw[len(raw) - cut:]
        if fold(stem) in _usage()[1] and (not suffix or _valid_suffix(stem, suffix) or _valid_suffix(fold(stem), fold(suffix))):
            return len(stem)
    return None


class _Cand(NamedTuple):
    start: int
    end: int
    tok_end: int
    ambiguous: bool
    has_ctx: bool


@lru_cache(maxsize=1)
def _load_gazetteer() -> tuple[dict[str, tuple[bool, tuple[bool, ...]]], dict[str, int]]:
    data = json.loads(GAZETTEER_PATH.read_text(encoding="utf-8"))
    entries: dict[str, tuple[bool, tuple[bool, ...]]] = {}
    multi_first: dict[str, int] = {}
    for item in data["entries"]:
        name: str = item["name"]
        lw = az_lower(name)
        parts = [p for p in re.split(r"[ \-]+", name) if p]
        entries[lw] = (bool(item.get("ambiguous", False)), tuple(p[0].isupper() for p in parts))
        if len(parts) > 1:
            f0 = az_lower(parts[0])
            if len(parts) > multi_first.get(f0, 1):
                multi_first[f0] = len(parts)
    return entries, multi_first


def _valid_suffix(stem_low: str, suf_low: str) -> bool:
    cases = _cases(stem_low, False)
    if suf_low in cases:
        return True
    suf_f = suf_low.translate(FOLD)
    if suf_low == suf_f and stem_low == stem_low.translate(FOLD):
        valid_f = VF_CASES_F if stem_low[-1] in "aeiouəıöü" else CF_CASES_F
        if suf_f in valid_f or any(suf_f.endswith(cp) and suf_f[:-len(cp)] in valid_f for cp in COPULA_F):
            return True
    cases_f = {c.translate(FOLD) for c in cases}
    return any(suf_f.endswith(cp) and suf_f[:-len(cp)] in cases_f for cp in COPULA_F)


def _is_org_next(raw: str) -> bool:
    if not raw[0].isupper():
        return False
    base = re.split(rf"[{APOS}]", raw, 1)[0]
    lw = az_lower(base)
    return lw in _ORG_FORMS or (base.isupper() and base.lower() in _ORG_EXACT)


def _after_context(text: str, tok_end: int) -> tuple[bool, bool]:
    m = AFTER_WORD_RE.match(text[tok_end:])
    if not m:
        return False, False
    raw = m.group(1)
    wf = az_lower(raw).translate(FOLD)
    if wf in _CTX_WORDS_F or any(wf.endswith(cp) and wf[:-len(cp)] in _CTX_WORDS_F for cp in COPULA_F):
        return True, False
    return False, match_type_word(raw, stems=BASE_STEMS, rests=BASE_RESTS) is not None


def _match_at(
    text: str,
    toks: list[tuple[int, int, str]],
    i: int,
    entries: dict[str, tuple[bool, tuple[bool, ...]]],
    multi_first: dict[str, int],
) -> tuple[int, int, int, bool, bool] | None:
    s0, _, raw0 = toks[i]
    if not raw0[0].isupper() or (s0 > 0 and (text[s0 - 1].isalnum() or text[s0 - 1] == "@")):
        return None
    low_fns = (az_lower, str.lower) if raw0.isupper() else (az_lower,)
    max_k = 1
    for fn in low_fns:
        max_k = max(max_k, multi_first.get(fn(raw0), 1))
    max_k = min(max_k, len(toks) - i)

    for k in range(max_k, 0, -1):
        seps: list[str] = []
        valid_seps = True
        for j in range(i, i + k - 1):
            sep = text[toks[j][1]:toks[j + 1][0]]
            if sep not in (" ", "-"):
                valid_seps = False
                break
            seps.append(sep)
        if not valid_seps:
            continue
        last_s, last_e, last_raw = toks[i + k - 1]
        if last_e < len(text) and text[last_e].isalnum():
            continue
        all_caps = all(toks[j][2].isupper() for j in range(i, i + k))
        prefix = "".join(toks[i + j][2] + seps[j] for j in range(k - 1))
        fns = (az_lower, str.lower) if all_caps else (az_lower,)

        apos_idx = next((idx for idx, ch in enumerate(last_raw) if ch in APOS), -1)
        if apos_idx != -1:
            l_stem, l_suf = last_raw[:apos_idx], last_raw[apos_idx + 1:]
            if not l_stem or not l_suf or not (all_caps or l_suf.islower()):
                continue
            for fn in fns:
                key = fn(prefix + l_stem)
                info = entries.get(key)
                if info and _valid_suffix(key, fn(l_suf)):
                    amb, up_mask = info
                    if all_caps or all((not up_mask[j]) or toks[i + j][2][0].isupper() for j in range(k)):
                        return (k, last_s + len(l_stem), last_e, amb, True)
            continue

        min_stem = 1 if k > 1 else 3
        max_suf = min(8, len(last_raw) - min_stem)
        for suf_len in range(0, max_suf + 1):
            l_stem = last_raw if suf_len == 0 else last_raw[:-suf_len]
            l_suf = "" if suf_len == 0 else last_raw[-suf_len:]
            if suf_len > 0 and not (all_caps or l_suf.islower()):
                continue
            for fn in fns:
                key = fn(prefix + l_stem)
                info = entries.get(key)
                if not info:
                    continue
                if suf_len > 0 and not _valid_suffix(key, fn(l_suf)):
                    continue
                amb, up_mask = info
                if all_caps or all((not up_mask[j]) or toks[i + j][2][0].isupper() for j in range(k)):
                    return (k, last_s + len(l_stem), last_e, amb, suf_len > 0)
    return None


def find_cities(text: str) -> list[Span]:
    entries, multi_first = _load_gazetteer()
    toks = [(m.start(), m.end(), m.group(0)) for m in TOK_RE.finditer(text)]
    cands: list[_Cand] = []
    i, n = 0, len(toks)
    while i < n:
        hit = _match_at(text, toks, i, entries, multi_first)
        if hit is None and (length := _match_small(toks[i][2])) and (toks[i][0] == 0 or not (text[toks[i][0] - 1].isalnum() or text[toks[i][0] - 1] in "@._-/")) \
                and not re.match(r"[@_/]|\.\w", text[toks[i][1]:toks[i][1] + 2]):
            hit = (1, toks[i][0] + length, toks[i][1], False, length < len(toks[i][2]))
        if hit is None:
            i += 1
            continue
        k, span_end, tok_end, amb, has_suf = hit
        amb = amb or az_lower(text[toks[i][0]:span_end]) in _usage()[0]
        if not has_suf and i + k < n:
            gap = text[tok_end:toks[i + k][0]]
            if gap and not gap.strip(" \t\u00a0") and _is_org_next(toks[i + k][2]):
                i += k
                continue
        has_ctx, has_street = _after_context(text, tok_end)
        if not (not has_suf and has_street):
            cands.append(_Cand(toks[i][0], span_end, tok_end, amb, has_ctx))
        i += k

    out: list[Span] = []
    g = 0
    while g < len(cands):
        end_g = g + 1
        while end_g < len(cands) and LIST_BETWEEN_RE.match(text[cands[end_g - 1].tok_end:cands[end_g].start]):
            end_g += 1
        group = cands[g:end_g]
        if any((not c.ambiguous) or c.has_ctx for c in group):
            for c in group:
                out.append(Span(c.start, c.end, "CITY", 1.0))
        g = end_g
    return out
