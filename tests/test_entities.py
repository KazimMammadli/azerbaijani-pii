from pathlib import Path

import pytest

from src.pii_train.api import mask_spans
from src.redact.base import Span
from src.redact.entities import entity_spans

LEXICON = Path(__file__).resolve().parents[1] / "src/redact/resources/name_lexicon.txt"


def ents(text, spans, style="localdoc"):
    return [(text[s.start:s.end], s.label) for s in entity_spans(text, spans, style)]


def test_union_masking_keeps_lower_score_coverage():
    # the low-score span reaches past the high-score one: its tail must not stay visible
    t = "AA 1234567 nömrəli"
    assert mask_spans(t, [Span(0, 2, "PASSPORTNUM", 0.9), Span(0, 10, "IDCARDNUM", 0.4)], style="redact") == \
        "*" * 10 + " nömrəli"


def test_cluster_snap_and_hyphen_tail():
    t = "Saat 18:34-də AA 9048892-ni verdi"
    sp = [Span(5, 9, "TIME", 0.9), Span(5, 13, "TIME", 0.5), Span(14, 16, "PASSPORTNUM", 0.8),
          Span(14, 27, "PASSPORTNUM", 0.6)]
    assert ents(t, sp) == [("18:34", "TIME"), ("AA 9048892", "PASSPORTNUM")]


def test_case_suffix_needs_support():
    t = "Leyla Kazımın qızıdır. Kazım evdə idi. Bakıda yaşayır"
    sp = [Span(0, 5, "GIVENNAME"), Span(6, 13, "GIVENNAME"), Span(23, 28, "GIVENNAME"), Span(39, 45, "CITY")]
    assert ents(t, sp) == [("Leyla", "GIVENNAME"), ("Kazım", "GIVENNAME"), ("Kazım", "GIVENNAME"), ("Bakı", "CITY")]
    assert ents(t, sp, "azguide")[1] == ("Kazımın", "GIVENNAME")


def test_street_type_word_suffix():
    t = "Nizami küçəsində yerləşir"
    assert ents(t, [Span(0, 16, "STREET")]) == [("Nizami küçəsi", "STREET")]


@pytest.mark.skipif(not LEXICON.exists(), reason="name list not distributed")
def test_genitive_after_vowel():
    for text, name in (("Qovzaqetanın evi", "Qovzaqeta"), ("Nərminin evi", "Nərmin"), ("Turanın evi", "Turan")):
        whole = [Span(0, text.index(" "), "GIVENNAME", 0.9)]
        assert [text[s.start:s.end] for s in entity_spans(text, whole)] == [name]
    text = "Axundzadanin evi"
    assert [text[s.start:s.end] for s in entity_spans(text, [Span(0, 12, "SURNAME", 0.9)])] == ["Axundzada"]
