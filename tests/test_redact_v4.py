"""Tests that need the cached v4 weights (and use the GPU when there is one). Marked slow."""
import pytest

pytestmark = pytest.mark.slow

torch = pytest.importorskip("torch")

from src import redact  # noqa: E402
from src.redact.base import validate_spans  # noqa: E402
from src.redact.homoglyph import fold_homoglyphs  # noqa: E402
from src.redact.v4 import snapshot_path  # noqa: E402

SENT = "Bu müqavilə Bakı şəhərində imzalanıb və tərəflər razılığa gəliblər. "


@pytest.fixture(scope="module")
def reds():
    try:
        snapshot_path()
    except FileNotFoundError:
        pytest.skip("v4 is not in the HF cache")
    return redact.build(["R1", "R3", "R3h", "R4", "R4h"])


def test_known_entities_are_found_with_exact_offsets(reds):
    text = "Əlaqə telefonu: +994 50 123 45 67, ünvan: Nizami küçəsi 45, Bakı."
    sp = reds["R3"].redact(text)
    validate_spans(text, sp)
    got = {(text[s.start:s.end], s.label) for s in sp}
    assert ("+994 50 123 45 67", "TELEPHONENUM") in got
    assert any(t == "Bakı" and lab == "CITY" for t, lab in got)


def test_long_text_spans_several_windows_and_offsets_map_back(reds):
    r3 = reds["R3"]
    tail = " Əlaqə telefonu: +994 50 123 45 67."
    text = SENT * 160 + tail
    assert r3.window_count(text) >= 3, "the test text must need several 512-token windows"
    sp = r3.redact(text)
    validate_spans(text, sp)
    phone = [s for s in sp if s.label == "TELEPHONENUM"]
    assert phone, "entity in the last window was not found"
    s = phone[-1]
    assert text[s.start:s.end] == "+994 50 123 45 67"
    assert s.start > len(text) - 60
    # an entity in the first window is found at the same offsets as when the text is short
    first = [x for x in sp if x.start < 200 and x.label == "CITY"]
    assert first and text[first[0].start:first[0].end] == "Bakı"


def test_spans_equal_model_entities_character_for_character(reds):
    ner = reds["R3"].inner.ner if hasattr(reds["R3"], "inner") else None
    text = SENT * 3 + "Tel: 050 123 45 67."
    ents = ner.predict(text)
    sp = reds["R3"].redact(text)
    assert [(s.start, s.end, s.label) for s in sp] == [(e["start"], e["end"], e["label"]) for e in ents]
    for e in ents:
        assert text[e["start"]:e["end"]] == e["text"]


def test_homoglyph_variant_equals_base_on_folded_text_with_valid_offsets(reds):
    text = "Bakı şəhərində, tel +994 50 123 45 67, FİN: 0Ј1С300, şəxsiyyət vəsiqəsi АА5033864."
    folded = fold_homoglyphs(text)
    assert len(folded) == len(text) and folded != text
    a = reds["R3h"].redact(text)
    b = reds["R3"].redact(folded)
    assert [(s.start, s.end, s.label) for s in a] == [(s.start, s.end, s.label) for s in b]
    validate_spans(text, a)


def test_r4_is_the_union_of_r3_and_r1(reds):
    text = "FİN: B5EMQE4, tel +994 50 123 45 67, Bakı, 05.03.2002, Vəli oğlu."
    a = {(s.start, s.end, s.label) for s in reds["R3"].redact(text)} | {(s.start, s.end, s.label) for s in reds["R1"].redact(text)}
    b = {(s.start, s.end, s.label) for s in reds["R4"].redact(text)}
    assert a == b


def test_gpu_peak_memory_is_recorded_when_cuda_is_available(reds):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    torch.cuda.reset_peak_memory_stats()
    reds["R3"].inner.ner.predict(["Tel: 050 123 45 67 " * 50])
    assert torch.cuda.max_memory_allocated() > 0
