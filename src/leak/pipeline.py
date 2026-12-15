"""Run redactors over OCR (or ground-truth) text and write per-mention results.

Result files: data/leak/<redactor>__<engine>__<condition>.jsonl, one JSON object per line:
  {"type": "mention", ...}  one per top-level GT mention (PII and distractors; initials are not aligned),
  {"type": "page", ...}     one per page (over-redaction accounting),
  and a first {"type": "meta", ...} line with the settings.
C0 uses the engine name "gt": the OCR text is the ground-truth page text and every mention is aligned to its own span.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..common import frozen
from ..redact.oracle import OracleRedactor
from . import align as A
from . import score as S

ROOT = Path(__file__).resolve().parents[2]
OCR_DIR = ROOT / "data" / "ocr"
LEAK_DIR = ROOT / "data" / "leak"
GT_ENGINE = "gt"
GT_COND = "C0"


def load_docs(split: str = "dev", final: bool = False, allow_test: bool = False) -> list[dict]:
    """The only place where a split is loaded. `test` needs both flags and is never used by the dev tooling."""
    if split == "test" or final:
        if not (final and allow_test):
            raise SystemExit("refusing to load the test split: it needs --final together with --allow-test")
        return frozen.load_split("test")
    return frozen.load_split("dev")


def ocr_path(ocr_dir: Path, engine: str, cond: str, doc_id: str, page_no: int) -> Path:
    return Path(ocr_dir) / engine / cond / f"{doc_id}_p{page_no}.json"


def page_keys(docs):
    return [(d["doc_id"], pg["page_no"]) for d in docs for pg in d["pages"]]


def available_pages(docs, engine: str, cond: str, ocr_dir: Path = OCR_DIR) -> int:
    if engine == GT_ENGINE:
        return len(page_keys(docs))
    return sum(ocr_path(ocr_dir, engine, cond, d, p).exists() for d, p in page_keys(docs))


def page_texts(docs, engine: str, cond: str, ocr_dir: Path = OCR_DIR) -> dict:
    """{(doc_id, page_no): text}. C0/gt: ground-truth text. Raises FileNotFoundError for an incomplete cache."""
    out = {}
    for d in docs:
        for pg in d["pages"]:
            if engine == GT_ENGINE:
                out[(d["doc_id"], pg["page_no"])] = pg["text"]
            else:
                f = ocr_path(ocr_dir, engine, cond, d["doc_id"], pg["page_no"])
                out[(d["doc_id"], pg["page_no"])] = json.loads(f.read_text(encoding="utf-8"))["result"]["text"]
    return out


def align_all(docs, texts: dict, engine: str):
    """{(doc_id, page_no): [Aligned]} for every page."""
    res = {}
    for d in docs:
        for pg in d["pages"]:
            k = (d["doc_id"], pg["page_no"])
            ms = A.page_mentions(d, pg["page_no"])
            res[k] = A.identity_alignment(ms) if engine == GT_ENGINE else A.align_page(pg["text"], texts[k], ms)
    return res


def run_condition(docs, engine: str, cond: str, redactors: dict, T: float = S.DEFAULT_T, ocr_dir: Path = OCR_DIR,
                  alignments=None, texts=None):
    """Score every redactor on (engine, cond). Returns {redactor: (mention_records, page_records)} and the alignment."""
    texts = texts or page_texts(docs, engine, cond, ocr_dir)
    alignments = alignments or align_all(docs, texts, engine)
    keys = list(texts)
    doc_by_id = {d["doc_id"]: d for d in docs}
    out = {}
    for name, red in redactors.items():
        if red.needs_alignment:
            spans_all = []
            for k in keys:
                aligned_pii = [(a.ocr_start, a.ocr_end, a.label) for a in alignments[k]
                               if a.kind == "pii" and a.aligned and a.sim >= T]
                spans_all.append(OracleRedactor.spans_from_alignment(aligned_pii))
        else:
            spans_all = red.redact_many([texts[k] for k in keys])
        mrecs, precs = [], []
        for k, spans in zip(keys, spans_all):
            m, p = S.score_page(doc_by_id[k[0]], k[1], texts[k], alignments[k], spans, T)
            mrecs.extend(m)
            precs.append(p)
        out[name] = (mrecs, precs)
    return out, alignments


def code_hashes() -> dict:
    """sha256 of the files whose behaviour determines the results (stored in the meta line of every result file)."""
    import hashlib
    root = Path(__file__).resolve().parents[1]
    return {n: hashlib.sha256((root / n).read_bytes()).hexdigest() for n in
            ("redact/rules.py", "leak/align.py", "leak/score.py", "redact/homoglyph.py")}


def write_results(path: Path, mrecs, precs, meta: dict):
    meta = {**meta, "code_sha256": code_hashes()}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"type": "meta", **meta}, ensure_ascii=False) + "\n")
        for r in mrecs:
            f.write(json.dumps({"type": "mention", **r}, ensure_ascii=False) + "\n")
        for r in precs:
            f.write(json.dumps({"type": "page", **r}, ensure_ascii=False) + "\n")


def read_results(path: Path):
    meta, m, p = None, [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        t = r.pop("type")
        if t == "meta":
            meta = r
        elif t == "mention":
            m.append(r)
        else:
            p.append(r)
    return meta, m, p


def result_path(redactor: str, engine: str, cond: str, leak_dir: Path = LEAK_DIR) -> Path:
    return Path(leak_dir) / f"{redactor}__{engine}__{cond}.jsonl"
