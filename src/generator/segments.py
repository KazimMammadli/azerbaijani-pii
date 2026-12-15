"""Segment model and exact offset computation.

A page is a list of blocks. A block is {"kind": str, "segs": [segment, ...]}.
A segment is either plain text {"text", optional "cls", optional "fact"} or an
entity {"label", "text", "entity_id", ...} that may carry "children" (segments
whose concatenated text equals the entity text, used for nested annotations such
as ADDRESS > STREET and PATRONYMIC > GIVENNAME).

DEFINITION. block_text = concatenation of the texts of its top-level segments.
page_text = "\\n".join(block_text for each block of the page, in order).
All offsets are Python str indices (Unicode code points) into that page_text.
"""
from __future__ import annotations

from .names import has_diacritic
from .pii import LABELS

PAGE_TEXT_DEFINITION = (
    "page_text = '\\n'.join(block_text for block in page.blocks); block_text = concatenation of the "
    "segment texts of the block (entity children are part of their parent's text). Offsets are Python "
    "str (Unicode code point) indices into page_text, start inclusive, end exclusive."
)


def T(text: str, cls: str | None = None, fact: dict | None = None) -> dict:
    s = {"text": text}
    if cls:
        s["cls"] = cls
    if fact:
        s["fact"] = fact
    return s


def E(label: str, text: str, entity_id: str, *, pii: bool = True, role: str | None = None,
      person: str | None = None, surface: str = "base", stem: str | None = None,
      case: str | None = None, children: list | None = None, value: str | None = None,
      fmt: str | None = None, fact: dict | None = None, cls: str | None = None) -> dict:
    group = LABELS[label][0] if (pii and label in LABELS) else "none"
    s = {"label": label, "text": text, "entity_id": entity_id, "is_pii": bool(pii),
         "group": group, "kind": "pii" if pii else "distractor", "role": role,
         "person_id": person, "surface": surface}
    if stem is not None:
        s["stem"] = stem
    if case is not None:
        s["case"] = case
    if children is not None:
        s["children"] = children
    if value is not None:
        s["value"] = value
    if fmt is not None:
        s["fmt"] = fmt
    if fact:
        s["fact"] = fact
    if cls:
        s["cls"] = cls
    return s


def Fact(name: str, value) -> dict:
    return {"name": name, "value": value}


def seg_text(s: dict) -> str:
    return s["text"]


def block_text(b: dict) -> str:
    return "".join(s["text"] for s in b["segs"])


def block(kind: str, *segs) -> dict:
    out = []
    for s in segs:
        if isinstance(s, str):
            out.append(T(s))
        elif isinstance(s, list):
            out.extend(T(x) if isinstance(x, str) else x for x in s)
        else:
            out.append(s)
    return {"kind": kind, "segs": out}


class Flattener:
    """Flatten the blocks of one page, assigning doc-wide unique mention ids."""

    def __init__(self, counter_start: int = 0):
        self.n = counter_start

    def page(self, blocks: list[dict], page_no: int):
        text_parts, ents, facts, bspans = [], [], [], []
        pos = 0
        for bi, b in enumerate(blocks):
            if bi > 0:
                pos += 1  # the "\n" separator
            start = pos
            for s in b["segs"]:
                pos = self._walk(s, pos, None, ents, facts, page_no)
            text_parts.append("".join(s["text"] for s in b["segs"]))
            assert pos - start == len(text_parts[-1])
            bspans.append({"kind": b["kind"], "start": start, "end": pos})
        return "\n".join(text_parts), ents, facts, bspans

    def _walk(self, s: dict, base: int, parent: str | None, ents: list, facts: list, page_no: int) -> int:
        end = base + len(s["text"])
        mid = None
        if "label" in s:
            self.n += 1
            mid = f"m{self.n:04d}"
            rec = {k: s[k] for k in ("label", "entity_id", "is_pii", "group", "kind", "role", "person_id", "surface")}
            for k in ("stem", "case", "value", "fmt"):
                if k in s:
                    rec[k] = s[k]
            rec.update(mention_id=mid, text=s["text"], start=base, end=end, parent=parent, top_level=parent is None)
            # diacritic flag on NAME text only: the base form (no case suffix), the father's name for a
            # patronymic (never the word oğlu/qızı); initials carry no flag
            if s["label"] in ("GIVENNAME", "SURNAME"):
                rec["has_diacritic"] = has_diacritic(s.get("stem") or s["text"])
            elif s["label"] == "PATRONYMIC":
                rec["has_diacritic"] = has_diacritic(s["children"][0].get("stem") or s["children"][0]["text"])
            ents.append(rec)
        if "fact" in s:
            facts.append({"name": s["fact"]["name"], "value": s["fact"]["value"], "page_no": page_no,
                          "text": s["text"], "start": base, "end": end})
        if s.get("children") is not None:
            p = base
            for c in s["children"]:
                p = self._walk(c, p, mid, ents, facts, page_no)
            assert p == end, ("children text mismatch", s["text"])
            return end
        return end
