from src.pii_train.api import mask_spans
from src.redact.base import Span, extend_to_word_end


def test_city_suffix_is_covered():
    t = "Mən Naxçıvandanam."
    [s] = extend_to_word_end(t, [Span(4, 12, "CITY")])
    assert t[s.start:s.end] == "Naxçıvandanam"


def test_apostrophe_suffix_and_other_labels_unchanged():
    t = "Bakı'da 055 123 45 67"
    out = extend_to_word_end(t, [Span(0, 4, "CITY"), Span(8, 11, "TELEPHONENUM")])
    assert t[out[0].start:out[0].end] == "Bakı'da"
    assert out[1] == Span(8, 11, "TELEPHONENUM")


def test_no_change_at_word_end_and_mask_default():
    t = "Salam Əli, necəsən"
    assert extend_to_word_end(t, [Span(6, 9, "GIVENNAME")]) == [Span(6, 9, "GIVENNAME")]
    assert mask_spans("Əliyə zəng et", [Span(0, 3, "GIVENNAME")]) == "[GIVENNAME] zəng et"
    assert mask_spans("Əliyə zəng et", [Span(0, 3, "GIVENNAME")], whole_words=False) == "[GIVENNAME]yə zəng et"
