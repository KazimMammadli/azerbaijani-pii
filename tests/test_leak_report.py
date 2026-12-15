"""End-to-end smoke test of the run + report path on 6 dev documents with a fake OCR engine (needs the v4 weights: slow)."""
import json

import pytest

pytestmark = pytest.mark.slow

from src import redact  # noqa: E402
from src.common import frozen  # noqa: E402
from src.leak import pipeline as P  # noqa: E402
from src.leak import report as RP  # noqa: E402
from src.leak import score as S  # noqa: E402
from src.leak import validation as V  # noqa: E402


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    try:
        from src.redact.v4 import snapshot_path
        snapshot_path()
    except FileNotFoundError:
        pytest.skip("v4 is not in the HF cache")
    root = tmp_path_factory.mktemp("leak")
    docs = frozen.load_split("dev")[:6]
    ocr = root / "ocr"
    for d in docs:
        for pg in d["pages"]:
            f = P.ocr_path(ocr, "fake", "C1", d["doc_id"], pg["page_no"])
            f.parent.mkdir(parents=True, exist_ok=True)
            # fake OCR: the GT text with look-alike letters in every identifier-like token
            f.write_text(json.dumps({"result": {"text": V.to_lookalike(pg["text"])}}), encoding="utf-8")
    reds = redact.build([n for n in redact.ALL_NAMES if n not in redact.AZNER_NAMES])   # R2* are covered by tests/test_redact_azner.py
    leak = root / "leak"
    for eng, cond in ((P.GT_ENGINE, P.GT_COND), ("fake", "C1")):
        res, _ = P.run_condition(docs, eng, cond, reds, S.DEFAULT_T, ocr)
        for name, (m, p) in res.items():
            P.write_results(P.result_path(name, eng, cond, leak), m, p, {"redactor": name, "engine": eng, "condition": cond, "T": S.DEFAULT_T})
    return docs, root, ocr, leak


def test_report_is_generated_and_keeps_hand_written_text(setup):
    docs, root, ocr, leak = setup
    out = root / "report.md"
    out.write_text("# title\n\nhand-written discussion\n\n" + RP.GEN_BEGIN + "\nold\n" + RP.GEN_END + "\n\ntail note\n", encoding="utf-8")
    RP.write_report(docs, "dev", leak, out, S.DEFAULT_T, ocr)
    text = out.read_text(encoding="utf-8")
    assert text.startswith("# title\n\nhand-written discussion") and text.rstrip().endswith("tail note")
    assert text.count(RP.GEN_BEGIN) == 1 and text.count(RP.GEN_END) == 1 and "old\n" not in text
    for title in ("HEADLINE A", "HEADLINE B", "Primary contrasts", "Threshold T: null alignment", "Scorer validation", "R1 changelog"):
        assert title in text
    assert "| C1 upright |" in text and "| C0 clean GT text |" in text


def test_look_alike_only_ocr_gives_the_same_statuses_as_clean_text_after_folding(setup):
    """The fake OCR text is the GT text with Latin letters replaced by Cyrillic look-alikes. R3h/R4hnp fold them back, so the model sees
    exactly the clean text and every per-mention status must equal the C0 status of the same redactor. Known exception: v4 runs in bf16
    and a batch with different padding can change the spans of a few pages (measured on dev: 2 of 90 pages); here the batches contain
    the same 6 texts, so no mismatch is expected and none is tolerated."""
    docs, root, ocr, leak = setup

    def statuses(red, eng, cond):
        return {(r["doc_id"], r["page_no"], r["mention_id"]): r["status"] for r in P.read_results(P.result_path(red, eng, cond, leak))[1]
                if r["kind"] == "pii"}

    for red_h, red in (("R3h", "R3"), ("R4hnp", "R4np"), ("R1hnp", "R1np")):
        fake, clean = statuses(red_h, "fake", "C1"), statuses(red, "gt", "C0")
        assert fake.keys() == clean.keys()
        assert fake == clean, [(k, fake[k], clean[k]) for k in fake if fake[k] != clean[k]][:5]
    # and without folding the rules lose the look-alike identifiers
    unfolded = statuses("R1np", "fake", "C1")
    assert sum(v == "redacted" for v in unfolded.values()) < sum(v == "redacted" for v in statuses("R1np", "gt", "C0").values())


def test_every_generated_markdown_table_has_equal_cell_counts_in_header_and_rows(setup):
    docs, root, ocr, leak = setup
    out = root / "report2.md"
    RP.write_report(docs, "dev", leak, out, S.DEFAULT_T, ocr)
    lines = out.read_text(encoding="utf-8").splitlines()
    bad, i = [], 0
    while i < len(lines):
        if lines[i].startswith("|") and i + 1 < len(lines) and set(lines[i + 1].replace("|", "").strip()) <= {"-"} and lines[i + 1].startswith("|"):
            n = lines[i].count("|") - lines[i].count("\\|")
            j = i + 2
            while j < len(lines) and lines[j].startswith("|"):
                # cells containing a literal "|" are escaped by the report as "/"; count raw separators
                if lines[j].count("|") != lines[i].count("|"):
                    bad.append((i + 1, j + 1))
                j += 1
            i = j
        else:
            i += 1
    assert not bad, bad[:5]
