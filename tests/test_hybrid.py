from src.pii_train.hybrid import CalibratedHybridRedactor
from src.redact.base import Redactor, Span


class _DummyRedactor(Redactor):
    def __init__(self, spans_by_text: dict[str, list[Span]]):
        self.spans_by_text = spans_by_text

    def redact(self, text: str) -> list[Span]:
        return list(self.spans_by_text.get(text, []))


def test_hybrid_filters_gliner_only_non_luhn_creditcard():
    text = "Sifaris nomresi 1234567890123456 ve ad Rəşad Əliyev."
    # 1234567890123456 fails Luhn check
    tok = _DummyRedactor({text: [Span(38, 43, "GIVENNAME", 0.99), Span(44, 50, "SURNAME", 0.99)]})
    gl = _DummyRedactor({text: [Span(16, 32, "CREDITCARDNUMBER", 0.91)]})

    hyb = CalibratedHybridRedactor(tok, gl, gliner_label_thresholds={"CREDITCARDNUMBER": 0.35})
    out = hyb.redact(text)
    labels = [s.label for s in out]
    assert "CREDITCARDNUMBER" not in labels
    assert labels == ["GIVENNAME", "SURNAME"]


def test_hybrid_keeps_gliner_only_bankaccount_and_low_conf_lowercase_guard():
    text = "Hesab AZ001122334455667788 ve adi soz alma."
    tok = _DummyRedactor({text: []})
    gl = _DummyRedactor({
        text: [
            Span(6, 26, "BANKACCOUNT", 0.95),
            Span(38, 42, "GIVENNAME", 0.45),  # lowercase common word -> blocked
        ]
    })
    hyb = CalibratedHybridRedactor(tok, gl, gliner_label_thresholds={"BANKACCOUNT": 0.35, "GIVENNAME": 0.35})
    out = hyb.redact(text)
    assert [(s.start, s.end, s.label) for s in out] == [(6, 26, "BANKACCOUNT")]
