from scripts.evaluate import count, metrics
from src.redact.base import Span

TEXT = "Rəşad zəng etdi, kod 5501"


def row(*spans):
    return {"text": TEXT, "spans": [dict(zip(("start", "end", "label"), s)) for s in spans]}


def test_leak_false_mask_and_optional():
    name = Span(0, 5, "GIVENNAME", 0.9)
    assert count(row((0, 5, "GIVENNAME")), [name])[:5] == [1, 0, 0, False, False]
    assert count(row((0, 5, "GIVENNAME")), [])[:3] == [1, 1, 1]
    code = Span(21, 25, "POSTCODE", 0.9)
    assert count(row(), [code])[3:5] == [True, True]
    assert count(row((21, 25, "OPT")), [code])[3:5] == [True, False]


def test_metrics():
    m = metrics([count(row((0, 5, "GIVENNAME")), [Span(0, 5, "GIVENNAME", 0.9)]), count(row((0, 5, "GIVENNAME")), [])])
    assert m["leak %"] == 50 and round(m["F1"], 3) == 0.667
