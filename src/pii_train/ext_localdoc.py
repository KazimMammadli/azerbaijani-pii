"""Loader, normalizer, suffix expander, and leakage filter for LocalDoc/pii_ner_azerbaijani_extended."""
from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path

from ..gen2 import config as C
from ..gen2.namebank import NameBank, az_lower, normalize

LABEL_MAP = {
    "ZIPCODE": "POSTCODE",
}
DROP_LABELS = frozenset({"TIME", "AGE"})
DROP_ROW_LABELS = frozenset({"DRIVERLICENSENUM"})
KEEP_LABELS = frozenset(C.LABELS)
EXPAND_LABELS = frozenset({"GIVENNAME", "SURNAME", "CITY", "STREET"})

_BIRTH_BEFORE_RE = re.compile(r"(doğum|təvəllüd|anadan|birth|dob)", re.U)
_BIRTH_AFTER_RE = re.compile(r"(təvəllüdlü|doğumlu|anadan\s+olmuş|doğulub)", re.U)
_TOKEN_RE = re.compile(r"[^\W\d_]+", re.U)
_AZ_LETTERS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZəğıöüçşƏĞIİÖÜÇŞ")


def _is_az_letter(ch: str) -> bool:
    return ch in _AZ_LETTERS


def _can_expand_sep(text: str, pos: int, max_end: int) -> bool:
    if pos + 1 >= max_end:
        return False
    sep = text[pos]
    nxt = text[pos + 1]
    if not _is_az_letter(nxt):
        return False
    if sep in ("'", "’"):
        return True
    # Only expand across '-' for lowercase inflectional suffixes (e.g. "aslanova-nın", never "Bakı-Sumqayıt").
    return sep == "-" and nxt.islower()


def _has_birth_context(text: str, s: int, e: int) -> bool:
    before_clause = re.split(r"[,;\n]", text[max(0, s - 40) : s])[-1]
    after_clause = re.split(r"[,;\n]", text[e : min(len(text), e + 25)])[0]
    return bool(_BIRTH_BEFORE_RE.search(az_lower(before_clause)) or _BIRTH_AFTER_RE.search(az_lower(after_clause)))


def expand_stem_span(text: str, spans: list[dict]) -> list[dict]:
    """Expand stem-only word spans (`GIVENNAME`, `SURNAME`, `CITY`, `STREET`) to full inflected words."""
    ordered = sorted(spans, key=lambda sp: (sp["start"], sp["end"]))
    out: list[dict] = []
    n = len(text)
    for i, sp in enumerate(ordered):
        s, e, lab = int(sp["start"]), int(sp["end"]), sp["label"]
        if not (0 <= s < e <= n):
            continue
        max_end = int(ordered[i + 1]["start"]) if i + 1 < len(ordered) else n
        if lab in EXPAND_LABELS and e < max_end:
            new_e = e
            if _is_az_letter(text[new_e]):
                while new_e < max_end and _is_az_letter(text[new_e]):
                    new_e += 1
                if new_e < max_end and _can_expand_sep(text, new_e, max_end):
                    new_e += 1
                    while new_e < max_end and _is_az_letter(text[new_e]):
                        new_e += 1
            elif _can_expand_sep(text, new_e, max_end):
                new_e += 1
                while new_e < max_end and _is_az_letter(text[new_e]):
                    new_e += 1
            e = new_e
        out.append({"start": s, "end": e, "label": lab, "text": text[s:e]})
    return out


def _parse_raw_spans(raw) -> list[dict] | None:
    if raw is None:
        return []
    if isinstance(raw, str):
        raw = json.loads(raw)
    if not isinstance(raw, list):
        return None
    out: list[dict] = []
    for item in raw:
        if isinstance(item, dict):
            s = item.get("start")
            e = item.get("end")
            lab = item.get("label") or item.get("entity_type") or item.get("type")
        elif isinstance(item, (list, tuple)) and len(item) >= 3:
            s, e, lab = item[0], item[1], item[2]
        else:
            return None
        if s is None or e is None or lab is None:
            return None
        out.append({"start": int(s), "end": int(e), "label": str(lab)})
    return out


def normalize_localdoc_row(
    row: dict,
    *,
    bank: NameBank,
    doc_id: str | None = None,
) -> tuple[dict | None, str | None]:
    """Normalize one `LocalDoc/pii_ner_azerbaijani_extended` row. Returns `(record, drop_reason)`."""
    text = row.get("text") or row.get("translated_text") or row.get("source_text") or row.get("full_text")
    if not isinstance(text, str) or not text.strip():
        return None, "empty_text"

    raw_spans = row.get("spans")
    if raw_spans is None:
        raw_spans = row.get("entities")
    if raw_spans is None:
        raw_spans = row.get("privacy_mask")
    parsed = _parse_raw_spans(raw_spans)
    if parsed is None:
        return None, "bad_spans"

    # Pool A + CC0 leakage filter across every word token in the text
    for tok in _TOKEN_RE.findall(text):
        if normalize(tok) in bank.forbidden or az_lower(tok) in bank.forbidden:
            return None, "forbidden_name"

    mapped: list[dict] = []
    for sp in parsed:
        lab = LABEL_MAP.get(sp["label"], sp["label"])
        if lab in DROP_ROW_LABELS:
            return None, "driver_license"
        if lab in DROP_LABELS:
            continue
        if lab not in KEEP_LABELS:
            return None, f"unsupported_label:{lab}"
        s, e = sp["start"], sp["end"]
        if not (0 <= s < e <= len(text)):
            return None, "invalid_span"
        if lab == "DATE" and not _has_birth_context(text, s, e):
            return None, "non_birth_date"
        mapped.append({"start": s, "end": e, "label": lab})

    # Verify non-overlapping before expansion
    mapped.sort(key=lambda x: (x["start"], x["end"]))
    for a, b in zip(mapped, mapped[1:]):
        if b["start"] < a["end"]:
            return None, "overlapping_span"

    expanded = expand_stem_span(text, mapped)
    for sp in expanded:
        sp["neg"] = None
        sp["mark"] = None

    source = str(row.get("source") or row.get("category") or "unknown")
    did = doc_id or f"ext_{source}_{row.get('uid') or row.get('id', '')}".rstrip("_")
    rec = {
        "doc_id": did,
        "family": f"ext_{source}",
        "split": "train",
        "text": text,
        "spans": expanded,
        "initials": [],
        "metadata": {
            "source": source,
            "external": "LocalDoc/pii_ner_azerbaijani_extended",
            "pii_free": len(expanded) == 0,
        },
    }
    return rec, None


def load_localdoc_extended(
    parquet_path: str | Path,
    *,
    bank: NameBank,
    max_rows: int = 15000,
    seed: int = 2026,
) -> tuple[list[dict], dict]:
    """Load, filter, suffix-expand, and source-balance rows from the LocalDoc extended parquet."""
    import pyarrow.parquet as pq

    table = pq.read_table(str(parquet_path))
    cols = table.column_names
    stats = {
        "total_rows": table.num_rows,
        "kept_before_sample": 0,
        "selected": 0,
        "dropped": Counter(),
        "by_source_kept": Counter(),
        "by_source_selected": Counter(),
    }

    by_source: dict[str, list[dict]] = {}
    pydict = table.to_pylist()
    for idx, row in enumerate(pydict):
        rec, reason = normalize_localdoc_row(row, bank=bank, doc_id=f"ext_{idx:06d}")
        if rec is None:
            stats["dropped"][reason or "unknown"] += 1
            continue
        src = rec["metadata"]["source"]
        by_source.setdefault(src, []).append(rec)
        stats["kept_before_sample"] += 1
        stats["by_source_kept"][src] += 1

    if max_rows <= 0 or stats["kept_before_sample"] <= max_rows:
        selected = [r for grp in by_source.values() for r in grp]
    else:
        rng = random.Random(seed)
        selected = []
        sources = sorted(by_source)
        # Allocate proportionally with a floor so smaller sources (e.g. llm_hard_neg, llm_mixed) stay well represented
        per_src = max(1, max_rows // len(sources))
        leftover_pool: list[dict] = []
        for src in sources:
            grp = list(by_source[src])
            rng.shuffle(grp)
            take = min(len(grp), per_src)
            selected.extend(grp[:take])
            leftover_pool.extend(grp[take:])
        if len(selected) < max_rows and leftover_pool:
            rng.shuffle(leftover_pool)
            selected.extend(leftover_pool[: max_rows - len(selected)])
        rng.shuffle(selected)

    for rec in selected:
        stats["by_source_selected"][rec["metadata"]["source"]] += 1
    stats["selected"] = len(selected)
    stats["columns"] = cols
    stats["dropped"] = dict(stats["dropped"])
    stats["by_source_kept"] = dict(stats["by_source_kept"])
    stats["by_source_selected"] = dict(stats["by_source_selected"])
    return selected, stats
