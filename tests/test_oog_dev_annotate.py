import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("oog_dev_annotate", Path(__file__).resolve().parents[1] / "scripts/06_oog_dev_annotate.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

TEXT = "Elvin Məmmədov dedi ki, Elvin sabah gələcək. Nizami küçəsi."


def test_occurrence_maps_to_the_right_offset():
    spans, errs = A.to_offsets(TEXT, [{"surface": "Elvin", "occurrence": 2, "label": "GIVENNAME"}])
    assert not errs
    assert TEXT[spans[0]["start"]:spans[0]["end"]] == "Elvin" and spans[0]["start"] == TEXT.index("Elvin", 1)


def test_errors_for_missing_overlap_and_bad_label():
    _, errs = A.to_offsets(TEXT, [{"surface": "Elvin", "occurrence": 3, "label": "GIVENNAME"}])
    assert "not found" in errs[0]
    _, errs = A.to_offsets(TEXT, [{"surface": "Elvin Məmmədov", "label": "SURNAME"}, {"surface": "Məmmədov", "label": "SURNAME"}])
    assert any("overlap" in e for e in errs)
    _, errs = A.to_offsets(TEXT, [{"surface": "Nizami", "label": "CITY"}])
    assert "bad label" in errs[0]


def test_distractor_labels_are_valid():
    spans, errs = A.to_offsets(TEXT, [{"surface": "Nizami küçəsi", "label": "DISTRACTOR_TOPONYM"}])
    assert not errs and spans[0]["label"] == "DISTRACTOR_TOPONYM"
