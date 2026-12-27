"""Building, block, entrance and flat numbers that continue an address.

The models find the number right after a street but miss what follows it ("bina 8, blok 1, mənzil 34", "10, 12, 14
nömrəli evlər", "d. 41, pod. 3, kv. 28"). From the end of every street, building number, city, postcode or microdistrict
the rule walks forward while the text is only separators, unit words and numbers.
"""
from __future__ import annotations

import re

from .base import Span

_UNIT = r"(?:ev|bina|m[əe]nzil|blok|giri[şs]|korpus|dom)"
_ABBR = r"(?:m[əe]n|korp|pod|kv|m|b|d)"
_CASE = r"(?:-?[^\W\d_]{1,4})?(?![^\W_])"
# number followed by a quantity, price, clock time or year is not part of the address
_NOT_ADDR = (r"(?!\s*(?:azn|man(?:at)?|₼|\$|€|%|[əe]d[əe]d|kq|qr|km|sm|m|m2|m²|kv\.?\s?m|metr\w*|litr\w*|n[əe]f[əe]r\w*|"
             r"g[üu]n\w*|h[əe]ft[əe]\w*|ay|il\w*|saat\w*|d[əe]qiq[əe]\w*|ya[şs]\w*|otaq\w*|m[əe]rt[əe]b[əe]\w*|"
             r"ail[əe]|min|milyon|faiz\w*)(?!\w)|\s*[:.]\d|,\d+\s*(?:km|m|kq|ha|%|min|milyon)(?!\w))")
_STEP = re.compile(
    rf"[\s,;]*(?:v[əe]\s+)?(?P<kw>{_UNIT}(?!\w)|{_ABBR}(?:\.|(?=\s*\d)))?[\s.:№]*"
    rf"(?P<num>\d{{1,4}}(?:[^\W\d_](?![^\W\d_]))?(?:/\d{{1,4}}(?:[^\W\d_](?![^\W\d_]))?)?)(?!\d)(?P<ordinal>-?\s?n?c[iıuü](?!\w))?{_CASE}{_NOT_ADDR}"
    rf"(?P<post>(?:\s*(?:n[öo]mr[əe]li|sayl[ıi]))?\s+{_UNIT}\w*)?", re.I)
_PLACE_TAIL = re.compile(r"(?:\s+(?:[şs][əe]h[əe]ri|q[əe]s[əe]b[əe]si|k[əe]ndi))?", re.I)
_MICRODISTRICT = re.compile(r"\d{1,2}\s*(?:-?\s*c[iıuü])?\s*(?:mkrn?|mikrorayon|m[əe]h[əe]ll[əe])(?!\w)\.?", re.I)


def find_building_numbers(text: str, spans: list[Span]) -> list[Span]:
    """BUILDINGNUM spans that continue an address already found in `spans`."""
    # (position, separator a number without a unit word needs): after a street a comma ("pr. 34, 27"; "prospektində 4
    # avtomobil" is not an address), after a building number any, after a place never
    todo = [(s.end, "[,;]" if s.label == "STREET" else r"[\s,;]") for s in spans if s.label in ("STREET", "BUILDINGNUM")]
    todo += [(_PLACE_TAIL.match(text, s.end).end(), None) for s in spans if s.label in ("CITY", "POSTCODE")]
    todo += [(m.end(), None) for m in _MICRODISTRICT.finditer(text)]
    out: dict[tuple[int, int], Span] = {}
    seen = set()
    while todo:
        pos, bare = todo.pop()
        m = _STEP.match(text, pos)
        if (pos, bare) in seen or not m:
            continue
        seen.add((pos, bare))
        gap = text[pos:m.start("num")]
        if not (m["kw"] or m["post"]) and (not bare or not re.search(bare, gap) or "\n" in gap or m["ordinal"]
                                           or re.fullmatch(r"\d{4}", m["num"])):
            continue
        out[m.span("num")] = Span(*m.span("num"), "BUILDINGNUM")
        todo.append((m.end(), r"[\s,;]"))
    return [out[k] for k in sorted(out)]
