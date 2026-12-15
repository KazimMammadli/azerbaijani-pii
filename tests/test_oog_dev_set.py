"""Integrity of the OOG-dev validation set (scripts/06_build_oog_dev.py, scripts/06_oog_dev_annotate.py).

Texts are git-ignored; data tests skip when the file is missing. No model is involved.
"""
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "oog_dev" / "texts.jsonl"
MANIFEST = ROOT / "reports" / "06_oog_dev_manifest.json"
OOG_MANIFEST = ROOT / "reports" / "05_oog_manifest.json"
PII = {"GIVENNAME", "SURNAME", "PATRONYMIC", "FIN", "IDCARDNUM", "PASSPORTNUM", "TAXNUM", "IBAN", "CREDITCARDNUMBER",
       "TELEPHONENUM", "EMAIL", "GIVENNAME_INITIAL"}
needs_data = pytest.mark.skipif(not DATA.exists(), reason="data/oog_dev/texts.jsonl is not present (git-ignored)")


def _items():
    return [json.loads(l) for l in DATA.read_text(encoding="utf-8").splitlines() if l.strip()]


@pytest.mark.needs_data
def test_manifest_has_no_text_and_no_oog_url():
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert all("text" not in t for t in m["texts"])
    oog = {t["source_url"].rstrip("/") for t in json.loads(OOG_MANIFEST.read_text(encoding="utf-8"))["texts"]}
    assert not oog & {t["source_url"].rstrip("/") for t in m["texts"]}
    assert len({t["sha256"] for t in m["texts"]}) == len(m["texts"])


@needs_data
def test_file_matches_manifest():
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == m["texts_jsonl_sha256"]
    assert [t["id"] for t in _items()] == [t["id"] for t in m["texts"]]


@needs_data
def test_spans_are_valid():
    for it in _items():
        text, prev_end = it["text"], 0
        for s in it["spans"]:
            assert 0 <= s["start"] < s["end"] <= len(text), it["id"]
            assert s["start"] >= prev_end, f"overlap in {it['id']}"
            prev_end = s["end"]
            surf = text[s["start"]:s["end"]]
            assert surf == surf.strip(), it["id"]
            assert s["label"] in PII or s["label"].startswith("DISTRACTOR_"), s["label"]
            if s.get("uncertain"):
                assert s.get("note"), it["id"]


@needs_data
def test_no_pii_in_pii_free_families():
    for it in _items():
        if it["family"] in ("pii_free", "hard_negative"):
            assert not [s for s in it["spans"] if s["label"] in PII], it["id"]
