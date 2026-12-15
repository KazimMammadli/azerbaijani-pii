"""Offset-preserving / offset-tracking OCR & text noise augmentation for gen2."""
from __future__ import annotations

import copy
import random
import re
from dataclasses import dataclass

from . import values as V
from .core import rng_for
from .render import verify_sample_offsets

_DIACRITIC_DROP = {
    "ə": "e", "Ə": "E",
    "ı": "i", "İ": "I",
    "ğ": "g", "Ğ": "G",
    "ş": "s", "Ş": "S",
    "ç": "c", "Ç": "C",
    "ö": "o", "Ö": "O",
    "ü": "u", "Ü": "U",
}

DEFAULT_CONFUSION_TABLE: dict[str, list[str]] = {
    "ə": ["e", "a", "ә"],
    "Ə": ["E", "A", "Ә"],
    "ı": ["i", "1", "l"],
    "İ": ["I", "1"],
    "ğ": ["g", "q"],
    "Ğ": ["G"],
    "ş": ["s"],
    "Ş": ["S"],
    "ç": ["c"],
    "Ç": ["C"],
    "ö": ["o"],
    "Ö": ["O"],
    "ü": ["u"],
    "Ü": ["U"],
    "0": ["O", "D"],
    "O": ["0", "О"],
    "1": ["l", "I"],
    "l": ["1", "I"],
    "I": ["l", "1", "І"],
    "5": ["S"],
    "8": ["B"],
    "m": ["rn"],
    "rn": ["m"],
    "cl": ["d"],
}

_LONG_WORD_RE = re.compile(r"[A-Za-zƏəIıİiÖöÜüĞğŞşÇç0-9]{6,}")


@dataclass(frozen=True)
class TextEdit:
    start: int
    end: int
    repl: str


def _all_tracked_ranges(sample: dict) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    for sp in sample.get("spans", ()):
        ranges.append((sp["start"], sp["end"]))
    for ini in sample.get("initials", ()):
        ranges.append((ini["start"], ini["end"]))
    meta = sample.get("metadata", {})
    for hn in meta.get("hard_negatives", ()):
        ranges.append((hn["start"], hn["end"]))
    for ctr in meta.get("containers", ()):
        ranges.append((ctr["start"], ctr["end"]))
    return ranges


def _edit_allowed(ed: TextEdit, tracked: list[tuple[int, int]]) -> bool:
    a, b = ed.start, ed.end
    for s, e in tracked:
        if a < s < b or a < e < b:
            return False
        if a <= s and e <= b and s < e and len(ed.repl) == 0:
            return False
    return True


def _transform_range(s: int, e: int, edits: list[TextEdit]) -> tuple[int, int]:
    s_shift = 0
    e_shift = 0
    for ed in edits:
        delta = len(ed.repl) - (ed.end - ed.start)
        if ed.end <= s:
            s_shift += delta
            e_shift += delta
        elif s <= ed.start and ed.end <= e and ed.start < e:
            e_shift += delta
    return s + s_shift, e + e_shift


def apply_edits(sample: dict, edits: list[TextEdit], *, noise_info: dict | None = None) -> dict:
    """Apply non-overlapping `TextEdit`s to a sample copy, updating and verifying every span offset."""
    tracked = _all_tracked_ranges(sample)
    clean_edits: list[TextEdit] = []
    prev_end = -1
    for ed in sorted(edits, key=lambda x: (x.start, x.end)):
        if ed.start < prev_end:
            continue
        if ed.start == prev_end and ed.start == ed.end:
            continue
        if not _edit_allowed(ed, tracked):
            continue
        clean_edits.append(ed)
        prev_end = ed.end

    text = sample["text"]
    parts: list[str] = []
    cur = 0
    for ed in clean_edits:
        parts.append(text[cur:ed.start])
        parts.append(ed.repl)
        cur = ed.end
    parts.append(text[cur:])
    new_text = "".join(parts)

    out = copy.deepcopy(sample)
    out["text"] = new_text

    def _update_list(items: list[dict]) -> None:
        for item in items:
            ns, ne = _transform_range(item["start"], item["end"], clean_edits)
            item["start"] = ns
            item["end"] = ne
            item["text"] = new_text[ns:ne]

    _update_list(out.get("spans", []))
    _update_list(out.get("initials", []))
    meta = out.setdefault("metadata", {})
    _update_list(meta.get("hard_negatives", []))
    _update_list(meta.get("containers", []))
    if noise_info is not None:
        prev = meta.get("noise")
        if isinstance(prev, dict) and "steps" in prev:
            prev["steps"].append(noise_info)
        else:
            meta["noise"] = noise_info
    meta["noise_edits"] = meta.get("noise_edits", 0) + len(clean_edits)

    verify_sample_offsets(
        out["text"],
        out["spans"],
        out.get("initials"),
        meta.get("hard_negatives"),
        meta.get("containers"),
    )
    return out


def apply_homoglyphs(sample: dict, rng: random.Random, p: float = 0.15) -> dict:
    """Substitute eligible Latin/ə characters with Cyrillic look-alikes (`HOMOGLYPH_TO_CYR`)."""
    edits: list[TextEdit] = []
    for i, ch in enumerate(sample["text"]):
        rep = V.HOMOGLYPH_TO_CYR.get(ch)
        if rep is not None and rng.random() < p:
            edits.append(TextEdit(i, i + 1, rep))
    return apply_edits(sample, edits, noise_info={"kind": "homoglyphs", "p": p})


def drop_diacritics(sample: dict, rng: random.Random, p: float = 0.20) -> dict:
    """Replace Azerbaijani diacritic letters with ASCII equivalents at probability `p`."""
    edits: list[TextEdit] = []
    for i, ch in enumerate(sample["text"]):
        rep = _DIACRITIC_DROP.get(ch)
        if rep is not None and rng.random() < p:
            edits.append(TextEdit(i, i + 1, rep))
    return apply_edits(sample, edits, noise_info={"kind": "diacritic_drop", "p": p})


def apply_confusion_noise(
    sample: dict,
    rng: random.Random,
    table: dict[str, list[str] | str] | None = None,
    p: float = 0.04,
) -> dict:
    """Apply character or multi-char OCR confusion-table substitutions with exact offset tracking."""
    tab = DEFAULT_CONFUSION_TABLE if table is None else table
    keys = sorted(tab, key=len, reverse=True)
    text = sample["text"]
    edits: list[TextEdit] = []
    i = 0
    n = len(text)
    while i < n:
        matched = False
        for k in keys:
            if text.startswith(k, i) and rng.random() < p:
                vals = tab[k]
                rep = vals if isinstance(vals, str) else rng.choice(vals)
                edits.append(TextEdit(i, i + len(k), rep))
                i += len(k)
                matched = True
                break
        if not matched:
            i += 1
    return apply_edits(sample, edits, noise_info={"kind": "confusion", "p": p})


def apply_hyphenation(sample: dict, rng: random.Random, p: float = 0.15) -> dict:
    """Insert line-end hyphenation (`-\\n`) inside eligible long words and identifiers."""
    text = sample["text"]
    edits: list[TextEdit] = []
    for m in _LONG_WORD_RE.finditer(text):
        s, e = m.span()
        if e - s < 6 or rng.random() >= p:
            continue
        split_pos = rng.randint(s + 2, e - 3)
        edits.append(TextEdit(split_pos, split_pos, "-\n"))
    return apply_edits(sample, edits, noise_info={"kind": "hyphenation", "p": p})


def apply_whitespace_artifacts(sample: dict, rng: random.Random, p: float = 0.10) -> dict:
    """Inject realistic OCR whitespace artifacts (extra spaces, dropped post-comma space)."""
    text = sample["text"]
    edits: list[TextEdit] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == " " and rng.random() < p:
            if i + 1 < n and text[i + 1] != "\n":
                if rng.random() < 0.7:
                    edits.append(TextEdit(i, i + 1, "  "))
                else:
                    edits.append(TextEdit(i, i + 1, "\n"))
            i += 1
            continue
        if ch in (",", ":") and i + 1 < n and text[i + 1] == " " and rng.random() < p * 0.5:
            edits.append(TextEdit(i + 1, i + 2, ""))
            i += 2
            continue
        i += 1
    return apply_edits(sample, edits, noise_info={"kind": "whitespace", "p": p})


_PROFILES = {
    "light": {"confusion": 0.02, "homoglyph": 0.04, "diacritic": 0.05, "hyphen": 0.04, "ws": 0.03},
    "medium": {"confusion": 0.04, "homoglyph": 0.10, "diacritic": 0.12, "hyphen": 0.10, "ws": 0.07},
    "ocr": {"confusion": 0.07, "homoglyph": 0.16, "diacritic": 0.18, "hyphen": 0.14, "ws": 0.12},
    "homoglyph": {"confusion": 0.01, "homoglyph": 0.35, "diacritic": 0.05, "hyphen": 0.00, "ws": 0.00},
}


def apply_noise(sample: dict, *, seed: int, profile: str = "medium") -> dict:
    """Apply a named deterministic noise profile (`light`, `medium`, `ocr`, `homoglyph`) to a sample."""
    if profile not in _PROFILES:
        raise ValueError(f"unknown noise profile {profile!r}")
    cfg = _PROFILES[profile]
    rng = rng_for(seed, "noise", profile)
    out = copy.deepcopy(sample)
    meta = out.setdefault("metadata", {})
    prev_noise = meta.get("noise")
    prev_steps = list(prev_noise.get("steps", [])) if isinstance(prev_noise, dict) else []
    meta["noise"] = {"profile": profile, "seed": seed, "steps": prev_steps}

    if cfg["diacritic"] > 0:
        out = drop_diacritics(out, rng, p=cfg["diacritic"])
    if cfg["confusion"] > 0:
        out = apply_confusion_noise(out, rng, p=cfg["confusion"])
    if cfg["homoglyph"] > 0:
        out = apply_homoglyphs(out, rng, p=cfg["homoglyph"])
    if cfg["hyphen"] > 0:
        out = apply_hyphenation(out, rng, p=cfg["hyphen"])
    if cfg["ws"] > 0:
        out = apply_whitespace_artifacts(out, rng, p=cfg["ws"])
    return out
