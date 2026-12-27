"""Entity list for reporting (strict span F1), separate from masking.

Masking keeps the union of every predicted span (extended to the word end), so this module cannot change what is
hidden. It turns overlapping, truncated or suffixed predictions into one entity per mention, in the
LocalDoc/pii_benchmark convention: case suffix outside, whole token for numbers and IDs.

Many names end like a case suffix (Leyla, Sevda, Nərmin), so a suffix is cut from a name or city only when the stem
is supported: a model span ends at the stem, the stem is a whole word elsewhere in the text, or the stem is a known
name (resources/name_lexicon.txt) or city (gazetteer) while the whole word is not, or a surname ending (-ov, -li,
-zadə ...) closes the stem.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from .base import Span

WORD = frozenset({"GIVENNAME", "SURNAME", "PATRONYMIC", "CITY", "STREET"})
APOS = "'’ʼ`"
_NATIVE = {"nın", "nin", "nun", "nün", "ın", "in", "un", "ün", "ı", "i", "u", "ü", "a", "ə", "ya", "yə", "na", "nə",
           "nı", "ni", "nu", "nü", "yı", "yi", "yu", "yü", "da", "də", "ta", "tə", "dan", "dən", "tan", "tən", "nda",
           "ndə", "ndan", "ndən", "la", "lə", "yla", "ylə", "dakı", "dəki", "ndakı", "ndəki", "dır", "dir", "dur",
           "dür"}
_FOLD = str.maketrans("əıöüşçğ", "eiouscg")
SUFFIXES = sorted(_NATIVE | {s.translate(_FOLD) for s in _NATIVE}, key=len, reverse=True)
MIN_STEM = 3
_HYPHEN_TAIL = re.compile(r"-[^\W\d_]{1,12}$")
_SURNAME_END = re.compile(r"(?:[oe]va?|zad[əea]|l[iıuü]|o[ğg]lu|q[ıi]z[ıi])$")

_GENITIVE = re.compile(r"[aəeiıoöuü]n[ıiuü]n$")


def _fold(w: str) -> str:
    return w.lower().replace("sh", "s").replace("ch", "c").replace("gh", "g").translate(_FOLD)


@lru_cache(maxsize=1)
def _known() -> tuple[frozenset, frozenset]:
    from .city_rule import _load_gazetteer
    path = Path(__file__).parent / "resources" / "name_lexicon.txt"  # not distributed; only the reported spans use it
    names = path.read_text(encoding="utf-8").split() if path.exists() else []
    return frozenset(map(_fold, names)), frozenset(_fold(k) for k in _load_gazetteer()[0])


def _cut_ok(text: str, a: int, b: int, suf: str, lab: str, ends: set[int]) -> bool:
    stem_end = b - len(suf)
    stem = text[a:stem_end]
    if suf == "a" and re.search(r"[oe]v$", stem.lower()):
        return False  # Əliyeva: feminine surname, not a dative
    if lab == "SURNAME" and suf not in ("a", "ə", "e") and _SURNAME_END.search(stem.lower()):
        return True
    if stem_end in ends or re.search(rf"(?<!\w){re.escape(stem)}(?!\w)", text):
        return True
    names, cities = _known()
    lex = cities if lab == "CITY" else names
    word, st = _fold(text[a:b]), _fold(stem)
    if lab != "CITY" and _GENITIVE.search(text[a:b].lower()) and suf[0] == "n" and len(suf) == 3 and not {word, st + "n"} & names:
        return True  # Rubeydanın: after a vowel only the genitive gives -nın
    if word in lex or word in names:
        return False
    return st in lex


def _word(text: str, a: int, b: int, lab: str, ends: set[int], names_inside: bool) -> tuple[int, int]:
    while a > 0 and text[a - 1].isalpha():
        a -= 1
    while b < len(text) and text[b].isalpha():
        b += 1
    if names_inside and lab in ("GIVENNAME", "SURNAME", "PATRONYMIC"):
        return a, b
    for i in range(a + MIN_STEM, b):
        if text[i] in APOS:
            return a, i
    m = _HYPHEN_TAIL.search(text[a:b])
    if m and m.group()[1:].lower() in SUFFIXES:  # rasimə-nin
        b = a + m.start()
    w0 = max(text.rfind(" ", a, b) + 1, a)  # suffix sits on the last word (streets: the type word)
    w = text[w0:b].lower()
    for suf in SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= MIN_STEM and (
                lab == "STREET" and len(suf) >= 2 or lab != "STREET" and _cut_ok(text, w0, b, suf, lab, ends)):
            return a, b - len(suf)
    return a, b


def _token(text: str, a: int, b: int, lab: str) -> tuple[int, int]:
    while a > 0 and (text[a - 1].isalnum() or (lab == "TELEPHONENUM" and text[a - 1] == "+")):
        a -= 1
    while b < len(text) and text[b].isalnum():
        b += 1
    if lab == "TELEPHONENUM" and a > 0 and text[a - 1] == "(" and ")" in text[a:b]:
        a -= 1
    m = _HYPHEN_TAIL.search(text[a:b])
    if m and m.start() > 0:
        b = a + m.start()
    while b > a and text[b - 1] in "-.,;:":
        b -= 1
    return a, b


def entity_spans(text: str, spans: list[Span], style: str = "localdoc") -> list[Span]:
    """One entity per cluster of overlapping predictions; the longest prediction gives the label.
    style "localdoc": every case suffix outside; "azguide" (OOG / addr_dev guide): names keep their case suffix."""
    assert style in ("localdoc", "azguide"), style
    out, cl = [], []
    for s in sorted((s for s in spans if s.end > s.start), key=lambda s: (s.start, -s.end)):
        if cl and s.start < max(c.end for c in cl):
            cl.append(s)
            continue
        if cl:
            out.append(_resolve(text, cl, style == "azguide"))
        cl = [s]
    if cl:
        out.append(_resolve(text, cl, style == "azguide"))
    return [s for s in out if s.end > s.start]


def _resolve(text: str, cl: list[Span], names_inside: bool) -> Span:
    top = max(cl, key=lambda s: (s.end - s.start, s.score))
    same = [s for s in cl if s.label == top.label]
    a, b = min(s.start for s in same), max(s.end for s in same)
    if top.label in WORD:
        a, b = _word(text, a, b, top.label, {s.end for s in cl}, names_inside)
    elif top.label != "GIVENNAME_INITIAL":
        a, b = _token(text, a, b, top.label)
    return Span(a, b, top.label, top.score)
