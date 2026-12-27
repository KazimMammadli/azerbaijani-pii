"""Rules and decoding added for v8."""
import numpy as np
import pytest

from src.pii_train.bio import BIO_TAGS
from src.pii_train.redactor import PiiTokenRedactor
from src.redact.base import Redactor, Span
from src.redact.city_rule import find_cities
from src.redact.postproc import StructuralPostProcessor, whole_words
from src.redact.street_rule import find_streets


class Fixed(Redactor):
    name = "fixed"

    def __init__(self, spans):
        self.spans = spans

    def redact_many(self, texts):
        return [list(self.spans) for _ in texts]


@pytest.mark.parametrize("text, want", [
    ("salam baki da hava necedi", ["baki"]), ("sabah gəncədə görüşək", ["gəncə"]), ("qebeleden gelirem", ["qebele"]),
    ("Kassa yene islemir", []), ("Qaynaq cihazi", []), ("yaz baki@mail.az", []), ("Bakı küləyi", ["Bakı"])])
def test_city_names_by_usage(text, want):
    assert [text[s.start:s.end] for s in find_cities(text)] == want


def test_russian_order_street():
    text = "sumqayit ul sulh dom 23"
    assert [text[s.start:s.end] for s in find_streets(text)] == ["ul sulh"]


def test_partial_model_span_covers_the_whole_word_and_number():
    text = "Salahlı, pr. 83/21"
    got = whole_words(text, [Span(5, 7, "CITY"), Span(13, 15, "BUILDINGNUM")])
    assert [text[s.start:s.end] for s in got] == ["Salahlı", "83/21"]


@pytest.mark.parametrize("text, spans, masked", [
    ("Talon 4242 4205 5508 7741", [], False), ("Kart 4242 4205 5508 7741", [], True),
    ("Talon 4242 4205 5508 7741", [Span(6, 25, "CREDITCARDNUMBER")], True)])
def test_card_like_code_needs_a_card_word_or_the_model(text, spans, masked):
    got = StructuralPostProcessor(Fixed(spans), "t", gate_ids=True).redact(text)
    assert any(s.label == "CREDITCARDNUMBER" for s in got) == masked


@pytest.mark.parametrize("thresholds, found", [(None, False), ({"default": 0.5}, True), ({"default": 0.9}, False),
                                               ({"default": 0.9, "PASSPORTNUM": 0.7}, True)])
def test_probability_split_between_two_labels(thresholds, found):
    """Passport 0.42 and ID card 0.38: together PII 0.8, no single label reaches 0.5."""
    class Backend:
        labels = list(BIO_TAGS)

        def encode(self, text):
            return [1], [(0, len(text))]

        def probs(self, windows):
            p = np.zeros((1, len(BIO_TAGS)))
            p[0, [BIO_TAGS.index(t) for t in ("O", "B-PASSPORTNUM", "B-IDCARDNUM")]] = 0.2, 0.42, 0.38
            return [p]

    got = PiiTokenRedactor("none", backend=Backend(), pii_thresholds=thresholds).redact("ep3948102")
    assert [s.label for s in got] == (["PASSPORTNUM"] if found else [])
