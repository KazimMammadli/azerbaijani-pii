import pytest

from src.redact.base import Span
from src.redact.building_rule import find_building_numbers


def nums(text, *anchors):
    spans = [Span(text.index(a), text.index(a) + len(a), lab) for a, lab in anchors]
    return [text[s.start:s.end] for s in find_building_numbers(text, spans)]


@pytest.mark.parametrize("text,street,want", [
    ("Bülbül prospekti, bina 47, korpus 1, m. 20.", "Bülbül prospekti", ["47", "1", "20"]),
    ("sulh kucesi bina 8 blok 1 menzil 34 ayliq 480 azn", "sulh kucesi", ["8", "1", "34"]),
    ("Nizami küçəsi, 60, 62 və 64 nömrəli evlər", "Nizami küçəsi", ["60", "62", "64"]),
    ("Araz küçəsi, 29 saylı bina, 1-ci korpus, 86 nömrəli mənzil", "Araz küçəsi", ["29", "1", "86"]),
    ("ul. Tabriz, d. 41, pod. 3, kv. 28", "ul. Tabriz", ["41", "3", "28"]),
    ("Sülh pr. 34, 27 ünvanında", "Sülh pr.", []),  # the models find 34; the walk starts after it
])
def test_address_continuation(text, street, want):
    assert nums(text, (street, "STREET")) == want


def test_walks_on_from_building_number_and_microdistrict():
    assert nums("Sülh pr. 34, 27 ünvanında", ("34", "BUILDINGNUM")) == ["27"]
    assert nums("4-cü mkr, b.27, mən.11") == ["27", "11"]
    assert nums("Masazır qəsəbəsi, ev 112", ("Masazır", "CITY")) == ["112"]


@pytest.mark.parametrize("text,anchor,label", [
    ("Ziya Bünyadov prospektində 4 avtomobil toqquşub", "Ziya Bünyadov prospekti", "STREET"),
    ("Bakı şəhəri 54 saylı orta məktəb", "Bakı", "CITY"), ("Nizami küçəsi, 650 AZN", "Nizami küçəsi", "STREET"),
    ("Neftçilər prospekti, 3,5 km uzunluq", "Neftçilər prospekti", "STREET"),
    ("Cavid prospekti, 528-ci məhəllə", "Cavid prospekti", "STREET"), ("Bakı, 45 yaşlı sürücü", "Bakı", "CITY"),
    ("Nizami küçəsi, 2024-cü ildə", "Nizami küçəsi", "STREET"),
])
def test_other_numbers_are_not_addresses(text, anchor, label):
    assert nums(text, (anchor, label)) == []
