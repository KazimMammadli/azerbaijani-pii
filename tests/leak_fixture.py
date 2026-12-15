"""Tiny hand-built ground-truth documents for the scorer tests (no corpus, no OCR, no model)."""
from __future__ import annotations


def make_page(parts, page_no=1):
    """parts: list of str (plain text) or (text, label, opts) entity tuples. Returns the page dict.

    opts keys: kind ('pii' default | 'distractor'), group, surface, parent_index (index in `parts` of the parent entity),
    has_diacritic."""
    text, ents, pos = "", [], 0
    spans = {}
    for i, p in enumerate(parts):
        if isinstance(p, str):
            text += p
            continue
        t, label, opts = p
        start = len(text)
        text += t
        spans[i] = len(ents)
        kind = opts.get("kind", "pii")
        parent = opts.get("parent_index")
        ents.append({
            "mention_id": f"m{len(ents) + 1:04d}", "label": label, "text": t, "start": start, "end": start + len(t),
            "is_pii": kind == "pii", "kind": kind, "group": opts.get("group", "direct" if kind == "pii" else "none"),
            "surface": opts.get("surface", "base"), "role": opts.get("role"), "has_diacritic": opts.get("has_diacritic"),
            "parent": None if parent is None else f"m{spans[parent] + 1:04d}", "top_level": parent is None,
            "entity_id": f"E{len(ents)}", "person_id": None,
        })
    return {"page_no": page_no, "text": text, "entities": ents, "blocks": []}


def make_doc(parts, doc_id="t-001", page_no=1):
    return {"doc_id": doc_id, "split": "dev", "pages": [make_page(parts, page_no)]}


def mention_ids(doc):
    return [e["mention_id"] for e in doc["pages"][0]["entities"]]
