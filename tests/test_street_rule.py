"""Unit tests for src/redact/street_rule.py and StructuralPostProcessor(use_streets=...)."""
from __future__ import annotations

from src.redact.base import R0, Redactor, Span
from src.redact.postproc import StructuralPostProcessor
from src.redact.street_rule import find_streets


def _hits(text: str) -> list[tuple[str, str]]:
    return [(s.label, text[s.start:s.end]) for s in find_streets(text)]


class _FixedRedactor(Redactor):
    def __init__(self, spans: list[Span]):
        self._spans = spans

    def redact(self, text: str) -> list[Span]:
        return list(self._spans)


def test_relabel_29_cases_through_find_streets():
    cases = [
        ("Lerik, Aşıq küçəsi 79", [("STREET", "Aşıq küçəsi"), ("BUILDINGNUM", "79")]),
        ("Rəşid Behbudov küçəsinə", [("STREET", "Rəşid Behbudov küçəsi")]),
        ("Elnurun HƏSƏNOĞLU küçəsinə", [("STREET", "HƏSƏNOĞLU küçəsi")]),
        ("28 May küçəsindədir", [("STREET", "28 May küçəsi")]),
        ("S.S. Axundov prospekti", [("STREET", "S.S. Axundov prospekti")]),
        ("bu küçə çox gözəldir", []),
        ("Rəşid Behbudov küçəsinə getdi", [("STREET", "Rəşid Behbudov küçəsi")]),
        ("Nobel prospekti şəhərin mərkəzindədir", [("STREET", "Nobel prospekti")]),
        ("2-ci Sülh küçəsi, ev 12A", [("STREET", "2-ci Sülh küçəsi"), ("BUILDINGNUM", "12A")]),
        ("9 Mart küçəsi, bina 5/2", [("STREET", "9 Mart küçəsi"), ("BUILDINGNUM", "5/2")]),
        ("20 Yanvar prospekti No 14", [("STREET", "20 Yanvar prospekti"), ("BUILDINGNUM", "14")]),
        ("H. Əliyev pr-tində, ev. 105", [("STREET", "H. Əliyev pr-ti"), ("BUILDINGNUM", "105")]),
        ("Nizami KUCESINDE yerləşir", [("STREET", "Nizami KUCESI")]),
        ("Dənizkənarı bulvari və 3-cü dongesi", [("STREET", "Dənizkənarı bulvari"), ("STREET", "3-cü dongesi")]),
        ("Mingəçevirdəki Nizami küçəsi", [("STREET", "Nizami küçəsi")]),
        ("Bakıda Füzuli küçəsi", [("STREET", "Füzuli küçəsi")]),
        ("Gəncədən Nəsimi prospekti", [("STREET", "Nəsimi prospekti")]),
        ("Səməd Vurğun küçəsi", [("STREET", "Səməd Vurğun küçəsi")]),
        ("M.Ə. Rəsulzadə prospekti", [("STREET", "M.Ə. Rəsulzadə prospekti")]),
        ("Nəsrəddin Tusi küçəsi", [("STREET", "Nəsrəddin Tusi küçəsi")]),
        ("Tofiq Quliyev küçəsi istiqamətində", [("STREET", "Tofiq Quliyev küçəsi")]),
        ("Bakı\nNizami küçəsi", [("STREET", "Nizami küçəsi")]),
        ("Neft sahəsi üzrə", []),
        ("Ağbulaq kəndi sakinləri", []),
        ("Biləcəri qəsəbəsi ərazisində", []),
        ("Yeni məhəlləsi yaxınlığında", []),
        ("Nizami küçəsində 5 nəfər toplaşıb", [("STREET", "Nizami küçəsi")]),
    ]
    for text, want in cases:
        assert _hits(text) == want, text


def test_plural_type_words():
    assert _hits("Nizami küçələrinin təmiri") == [("STREET", "Nizami küçələri")]
    assert _hits("Babək prospektlərində işlər") == [("STREET", "Babək prospektləri")]
    assert _hits("Dənizkənarı bulvarlarına gedirik") == [("STREET", "Dənizkənarı bulvarları")]
    assert _hits("3-cü döngələrində") == [("STREET", "3-cü döngələri")]
    assert _hits("Nizami dalanlarında su kəsildi") == [("STREET", "Nizami dalanları")]


def test_street_lists():
    sent = "Təbriz, Rəsul Rza, Nigar Rəfibəyli küçələrinin bir hissəsində"
    assert _hits(sent) == [
        ("STREET", "Təbriz"),
        ("STREET", "Rəsul Rza"),
        ("STREET", "Nigar Rəfibəyli küçələri"),
    ]
    assert _hits("X və Y prospektləri") == [("STREET", "X"), ("STREET", "Y prospektləri")]
    assert _hits("Bakı. H. Əliyev, S.S. Axundov və 28 May küçələrində") == [
        ("STREET", "H. Əliyev"),
        ("STREET", "S.S. Axundov"),
        ("STREET", "28 May küçələri"),
    ]
    assert _hits("Ünvan: Təbriz, Rəsul Rza küçələri") == [
        ("STREET", "Təbriz"),
        ("STREET", "Rəsul Rza küçələri"),
    ]
    assert _hits("Qeyd; (Təbriz, Rəsul Rza küçələri)") == [
        ("STREET", "Təbriz"),
        ("STREET", "Rəsul Rza küçələri"),
    ]
    assert _hits("Yasamal rayonu, Təbriz, Rəsul Rza küçələri") == [
        ("STREET", "Təbriz"),
        ("STREET", "Rəsul Rza küçələri"),
    ]
    assert _hits("Akademik M. A. Topçubaşov, Təbriz küçələri") == [
        ("STREET", "Akademik M. A. Topçubaşov"),
        ("STREET", "Təbriz küçələri"),
    ]
    names = [f"Ad{chr(65 + i)}" for i in range(17)]
    got = _hits(", ".join(names) + " küçələri")
    assert len(got) == 15
    assert got[0] == ("STREET", "AdC")
    assert got[-1] == ("STREET", "AdQ küçələri")


def test_re_enabled_type_words():
    assert _hits("Azadlıq meydanı qarşısında") == [("STREET", "Azadlıq meydanı")]
    assert _hits("Azadlıq meydanında tədbir") == [("STREET", "Azadlıq meydanı")]
    assert _hits("Bayıl şossesi 12") == [("STREET", "Bayıl şossesi"), ("BUILDINGNUM", "12")]
    assert _hits("Bayıl şossesində qəza") == [("STREET", "Bayıl şossesi")]
    assert _hits("DSK yolu üzərində") == [("STREET", "DSK yolu")]
    assert _hits("DSK yolunda təmir") == [("STREET", "DSK yolu")]
    assert _hits("Nizami dalanı 5") == [("STREET", "Nizami dalanı"), ("BUILDINGNUM", "5")]
    assert _hits("Nizami dalanında") == [("STREET", "Nizami dalanı")]
    assert _hits("Nizami dalan") == [("STREET", "Nizami dalan")]
    assert _hits("Şəhidlər xiyabanı") == [("STREET", "Şəhidlər xiyabanı")]
    assert _hits("Xaçmaz-Dəvəçi dairəsindən seçildi") == []  # electoral district, not a street
    assert _hits("Süd Yolunun nüvəsi") == []
    assert _hits("Həyat yolu") == []


def test_numbered_streets():
    assert _hits("49-cu küçə") == [("STREET", "49-cu küçə")]
    assert _hits("15-ci dalan") == [("STREET", "15-ci dalan")]
    assert _hits("15-ci dalanın girişində") == [("STREET", "15-ci dalan")]
    assert _hits("2013-cü küçə, ev 4") == [("STREET", "2013-cü küçə"), ("BUILDINGNUM", "4")]
    assert _hits("55-ci küçədə yaşayır") == [("STREET", "55-ci küçə")]


def test_must_not_fire():
    for sent in [
        "bu küçədə",
        "küçələrdə uşaqlar",
        "meydanda",
        "Yasamal rayonu",
        "Heydər Əliyev Mərkəzi",
        "Azərbaycan Respublikası",
        "yolu ilə",
        "Məhkəmə yolu ilə həll olundu",
        "Mərkəzi meydanda",
        "Bu yolu",
    ]:
        assert _hits(sent) == [], sent


def test_postproc_use_streets_flag():
    text = "Ünvan: Bayıl şossesi 12 və Rəşid Behbudov küçəsinə"
    pp_off = StructuralPostProcessor(R0(), use_streets=False)
    assert pp_off.redact(text) == []

    pp_on = StructuralPostProcessor(R0(), use_streets=True)
    got = [(s.label, text[s.start:s.end]) for s in pp_on.redact(text)]
    assert got == [
        ("STREET", "Bayıl şossesi"),
        ("BUILDINGNUM", "12"),
        ("STREET", "Rəşid Behbudov küçəsi"),
    ]

    # Existing spans are preserved and overlapping street spans are skipped
    s = text.index("Bayıl")
    existing = Span(s, s + len("Bayıl"), "CITY", 0.95)
    pp_ov = StructuralPostProcessor(_FixedRedactor([existing]), use_streets=True)
    got_ov = [(sp.label, text[sp.start:sp.end]) for sp in pp_ov.redact(text)]
    assert got_ov == [
        ("CITY", "Bayıl"),
        ("BUILDINGNUM", "12"),
        ("STREET", "Rəşid Behbudov küçəsi"),
    ]
