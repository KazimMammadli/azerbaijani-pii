"""Controlled validation of the scorer on the dev split (never touches the test split)."""
from pathlib import Path

import pytest

from src import redact
from src.common import frozen
from src.leak import pipeline as P
from src.leak import score as S
from src.leak import validation as V

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def dev():
    return frozen.load_split("dev")


@pytest.mark.needs_data
def test_dev_documents_are_dev_documents(dev):
    assert dev and all(d["split"] == "dev" for d in dev)


@pytest.mark.needs_data
def test_self_alignment_is_exact_for_every_mention(dev):
    r = V.self_alignment(dev)
    assert r["n"] > 2000
    assert r["recall"] == 1.0, r["bad"][:5]


@pytest.mark.needs_data
def test_alignment_recall_under_line_shuffling_and_repeated_entities(dev):
    """Measured on dev: PII mentions 100% strict, all mentions (distractors too) 100% strict; thresholds are set below."""
    res = V.shuffle_alignment(dev, seeds=(1, 2))
    assert res["all"]["strict"] >= 0.99
    assert res["repeated"]["n"] > 500 and res["repeated"]["strict"] >= 0.98
    assert res["all"]["lenient"] >= res["all"]["strict"] - 1e-12
    pii = V.shuffle_alignment(dev, seeds=(1,), include_distractors=False)
    assert pii["all"]["strict"] >= 0.99 and pii["repeated"]["strict"] >= 0.98


@pytest.mark.needs_data
def test_alignment_recall_when_the_shuffled_page_is_also_rewrapped(dev):
    pii = V.shuffle_alignment(dev[:20], seeds=(1,), include_distractors=False, rewrap=40)
    assert pii["all"]["strict"] >= 0.99


@pytest.mark.needs_data
def test_controlled_corruptions_give_exactly_the_constructed_statuses(dev):
    res = V.controlled_check(dev[:25])
    for kind, v in res.items():
        assert v["checked"] > 50, kind
        assert v["ok"] == v["checked"], (kind, v["failures"][:3])


def test_reflow_and_corruption_helpers_are_length_consistent():
    assert V.reflow("aa bb cc dd", 4) == "aa bb\ncc dd"
    assert V.reflow("aa bb cc dd ee", 3) == "aa\nbb\ncc\ndd\nee"
    assert V.drop_diacritics("Əşçüöğı") == "Escuogi"
    x = "AZE FİN 0 Kəmal"
    assert V.to_lookalike("AZE") == "\u0410Z\u0415"          # Cyrillic A and E, Z has no Cyrillic look-alike
    assert len(V.to_lookalike(x)) == len(x) and V.to_lookalike(x) != x
    from src.redact.homoglyph import fold_homoglyphs
    assert fold_homoglyphs(V.to_lookalike(x)) == x
    assert V.garble("ABCDEFGHIJ").count("Ж") == 6


@pytest.mark.needs_data
def test_null_alignment_false_presence_is_low_at_the_chosen_threshold(dev):
    ocr = P.OCR_DIR
    if not (ocr / "tess_psm6" / "C1").exists():
        pytest.skip("OCR cache not available")
    docs = dev[:30]
    texts = P.page_texts(frozen.load_split("dev"), "tess_psm6", "C1")
    res = V.null_alignment(docs, texts, Ts=(0.5, 0.7))
    assert res["ALL"][0.7] <= 0.06           # measured on all dev pages: 2.1% at T = 0.7 (10% at 0.6, 26% at 0.5)
    assert res["ALL"][0.5] > res["ALL"][0.7]
    assert res["FIN"][0.7] == 0.0


@pytest.mark.needs_data
def test_r0_and_oracle_on_clean_text(dev):
    docs = dev[:12]
    reds = redact.build(["R0", "R1", "R_oracle"])
    res, al = P.run_condition(docs, P.GT_ENGINE, P.GT_COND, reds, S.DEFAULT_T)
    for name, (m, p) in res.items():
        pii = [r for r in m if r["kind"] == "pii"]
        assert pii
        st = {r["status"] for r in pii}
        if name == "R0":
            assert st == {"leaked"}
        if name == "R_oracle":
            assert st == {"redacted"}
        if name == "R1":
            assert {"redacted", "leaked"} <= st
    # R1 finds every identifier of its own types on the clean GT text (sanity check of the rules, not a result)
    rules_labels = {"FIN", "IDCARDNUM", "PASSPORTNUM", "TAXNUM", "IBAN", "CREDITCARDNUMBER", "TELEPHONENUM", "EMAIL", "DATE", "PATRONYMIC"}
    m = res["R1"][0]
    miss = [r for r in m if r["kind"] == "pii" and r["label"] in rules_labels and r["status"] != "redacted"]
    assert not miss, miss[:3]


@pytest.mark.needs_data
def test_oracle_leaks_nothing_on_real_ocr_text(dev):
    if not (P.OCR_DIR / "tess_psm6" / "C1").exists():
        pytest.skip("OCR cache not available")
    docs = dev[:12]
    reds = redact.build(["R0", "R_oracle"])
    res, _ = P.run_condition(docs, "tess_psm6", "C1", reds, S.DEFAULT_T)
    for name, (m, p) in res.items():
        pii = [r for r in m if r["kind"] == "pii"]
        c = {s: sum(r["status"] == s for r in pii) for s in ("leaked", "redacted", "ocr_lost")}
        assert c["leaked"] == (0 if name == "R_oracle" else c["leaked"])
        assert c["redacted"] == (0 if name == "R0" else c["redacted"])
        assert sum(c.values()) == len(pii)
    lost0 = sum(r["status"] == "ocr_lost" for r in res["R0"][0])
    losto = sum(r["status"] == "ocr_lost" for r in res["R_oracle"][0])
    assert lost0 == losto


@pytest.mark.needs_data
def test_result_files_roundtrip(tmp_path, dev):
    reds = redact.build(["R0"])
    res, _ = P.run_condition(dev[:2], P.GT_ENGINE, P.GT_COND, reds, 0.7)
    m, p = res["R0"]
    f = P.result_path("R0", "gt", "C0", tmp_path)
    P.write_results(f, m, p, {"redactor": "R0", "engine": "gt", "condition": "C0"})
    meta, m2, p2 = P.read_results(f)
    assert meta["redactor"] == "R0" and m2 == m and p2 == p
    assert set(meta["code_sha256"]) == {"redact/rules.py", "leak/align.py", "leak/score.py", "redact/homoglyph.py"}
    assert all(len(h) == 64 for h in meta["code_sha256"].values())
