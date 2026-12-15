"""Integrity of the out-of-generator (OOG) evaluation set (scripts/05_build_oog_check.py).

The texts (data/oog/texts.jsonl) are git-ignored, so every test that needs them is skipped when the file is missing.
No model is involved: these are offsets, hashes, label names and counts.
"""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "oog" / "texts.jsonl"
MANIFEST = ROOT / "reports" / "05_oog_manifest.json"
REPORT = ROOT / "reports" / "05_oog_set.md"
SCRIPT = ROOT / "scripts" / "05_build_oog_check.py"

needs_data = pytest.mark.skipif(not DATA.exists(), reason="data/oog/texts.jsonl is not present (git-ignored)")


@pytest.fixture(scope="module")
def chk():
    spec = importlib.util.spec_from_file_location("oog_check", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def items(chk):
    return chk.load_texts(DATA)


@pytest.fixture(scope="module")
def manifest():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


@needs_data
def test_offsets_overlaps_labels_valid(chk, items):
    assert chk.validate_texts(items) == []


@needs_data
def test_manifest_matches_data(chk, items, manifest):
    assert chk.check_manifest(items, manifest, chk.sha256_file(DATA)) == []


@needs_data
def test_counts(chk, items, manifest):
    assert len(items) == manifest["n_texts"] == len(manifest["texts"])
    assert 30 <= len(items) <= 40
    fam = {f: sum(1 for it in items if it["family"] == f) for f in chk.FAMILIES}
    assert 12 <= fam["news"] <= 14
    assert 10 <= fam["sample_doc"] <= 12
    assert 6 <= fam["pii_free"] <= 8
    assert 2 <= fam["hard_negative"] <= 4
    assert sum(fam.values()) == len(items)
    # at least five distinct news outlets
    news_domains = {r["site_domain"] for r in manifest["texts"] if r["family"] == "news"}
    assert len(news_domains) >= 5
    # the pii-free families really have no PII span
    for it in items:
        if it["family"] in ("pii_free", "hard_negative"):
            assert not any(chk.is_pii(s["label"]) for s in it["spans"])
    # names exist, and every sample/news text with a PII span has well-formed notes on uncertain spans
    assert sum(1 for it in items for s in it["spans"] if s["label"] in ("GIVENNAME", "SURNAME")) > 100


@needs_data
def test_surfaces_are_clean_and_inside_words(items):
    for it in items:
        t = it["text"]
        for s in it["spans"]:
            surf = t[s["start"]:s["end"]]
            assert surf and surf == surf.strip()
            if s["label"] == "GIVENNAME_INITIAL":
                assert len(surf) == 1 and surf.isalpha() and surf.isupper()
            # a span never starts in the middle of a word
            if s["start"] > 0 and surf[0].isalnum():
                assert not t[s["start"] - 1].isalnum(), (it["id"], s)


@needs_data
def test_manifest_has_no_text_content(items, manifest):
    raw = MANIFEST.read_text(encoding="utf-8")
    assert "text" not in manifest["texts"][0]
    for it in items:
        t = it["text"]
        # no 25-character window of any text may appear in a tracked file
        for k in range(0, max(1, len(t) - 25), 7):
            win = t[k:k + 25]
            assert win not in raw, it["id"]
            if REPORT.exists():
                assert win not in REPORT.read_text(encoding="utf-8"), it["id"]


@pytest.mark.needs_data
def test_manifest_shape(manifest):
    # runs without the data: the tracked manifest is internally consistent
    texts = manifest["texts"]
    assert manifest["n_texts"] == len(texts)
    assert len({r["id"] for r in texts}) == len(texts)
    for r in texts:
        assert r["source_url"].startswith("https://")
        assert r["site_domain"] and r["retrieval_date"]
        assert len(r["sha256"]) == 64
        assert r["n_pii_spans"] + r["n_distractor_spans"] == sum(r["span_counts"].values())
    assert len(manifest["texts_jsonl_sha256"]) == 64


def test_no_assistant_name_in_tracked_outputs():
    word = "cla" + "ude"
    for p in (MANIFEST, REPORT, SCRIPT, Path(__file__)):
        if p.exists():
            assert word not in p.read_text(encoding="utf-8").lower(), p.name


def test_checker_catches_bad_spans(chk):
    good = {"id": "x", "family": "news", "text": "Əli Məmmədov gəldi " * 20, "spans": [
        {"start": 0, "end": 3, "label": "GIVENNAME", "uncertain": False, "is_placeholder": False},
        {"start": 4, "end": 12, "label": "SURNAME", "uncertain": False, "is_placeholder": False}]}
    assert chk.validate_texts([good]) == []
    import copy
    bad = copy.deepcopy(good)
    bad["spans"][1]["start"] = 2                      # overlap
    assert any("overlap" in e for e in chk.validate_texts([bad]))
    bad = copy.deepcopy(good)
    bad["spans"][0]["label"] = "NAME"                 # invalid label
    assert any("invalid label" in e for e in chk.validate_texts([bad]))
    bad = copy.deepcopy(good)
    bad["spans"][1]["end"] = len(bad["text"]) + 1     # out of range
    assert any("out of range" in e for e in chk.validate_texts([bad]))
    bad = copy.deepcopy(good)
    bad["family"] = "pii_free"                        # PII spans in a PII-free text
    assert any("no PII spans" in e for e in chk.validate_texts([bad]))
    bad = copy.deepcopy(good)
    bad["spans"][0]["uncertain"] = True               # uncertain without note
    assert any("without a note" in e for e in chk.validate_texts([bad]))
