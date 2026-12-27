from __future__ import annotations

from src.redact.base import R0, Redactor, Span
from src.redact.city_rule import find_cities
from src.redact.postproc import StructuralPostProcessor


def _texts(text: str) -> list[str]:
    spans = find_cities(text)
    assert all(sp.label == "CITY" for sp in spans)
    return [text[sp.start:sp.end] for sp in spans]


def test_required_cases() -> None:
    assert _texts("Bakıda") == ["Bakı"]
    assert _texts("Lənkəran rayonunun Ürgə kəndi") == ["Lənkəran", "Ürgə"]
    assert _texts("Biləsuvarın Nərimankənd, Səmədabad kəndləri") == ["Biləsuvar", "Nərimankənd", "Səmədabad"]
    assert _texts("Moskvanın şimal hissəsi") == ["Moskva"]
    assert _texts("Sahil qəsəbəsində") == ["Sahil"]
    assert _texts("sahil boyu gəzdik") == []
    assert _texts("Yeni il") == []
    assert _texts("Bakı Dövlət Universiteti") == []
    assert _texts("Rostov-na-Donudakı") == ["Rostov-na-Donu"]


def test_suffixes_and_casing() -> None:
    assert _texts("Təbrizin mərkəzi") == ["Təbriz"]
    assert _texts("Bakı'da görüşdük") == ["Bakı"]
    assert _texts("BAKIDA hava yağışlıdır") == ["BAKI"]
    assert _texts("PARIS mərkəzi") == ["PARIS"]
    assert _texts("Sankt-Peterburqda tədbir keçirildi") == ["Sankt-Peterburq"]


def test_longest_match_multiword() -> None:
    assert _texts("Yeni Suraxanıda yaşayır") == ["Yeni Suraxanı"]
    assert _texts("Aşağı Zeynəddin kəndində") == ["Aşağı Zeynəddin"]


def test_ambiguous_context_and_lists() -> None:
    assert _texts("Sahil boyu gəzdik") == []
    assert _texts("Sahil qəs. sakinləri") == ["Sahil"]
    assert _texts("Qala, Sahil qəsəbələri") == ["Qala", "Sahil"]
    assert _texts("Bakı, Sahil və Gəncə") == ["Bakı", "Sahil", "Gəncə"]
    assert _texts("Sahil, Qala") == []
    assert _texts("Bakı, Sahil küçəsi") == ["Bakı"]


def test_org_exclusions() -> None:
    assert _texts("Qəbələ FK qalib gəldi") == []
    assert _texts("Bakı Şəhər İcra Hakimiyyəti") == []
    assert _texts("Bakı şəhəri, Nizami küçəsi") == ["Bakı"]
    assert _texts("Bakı Bankının filialı") == []
    assert _texts("Gəncə MMC ilə müqavilə") == []


def test_postproc_default_and_enabled() -> None:
    text = "Bakıda və Lənkəran rayonunun Ürgə kəndində"
    pp_default = StructuralPostProcessor(
        R0(), use_r1_nodate=False, use_ini=False, use_nasab=False, use_kin_hon=False,
        use_gen_author=False, use_doc_prop=False,
    )
    assert pp_default.use_cities is False
    assert pp_default.redact(text) == []

    class _Stub(Redactor):
        def redact(self, t: str) -> list[Span]:
            i = t.index("Bakı")
            return [Span(i, i + 4, "CITY", 0.9)]

    pp_cities = StructuralPostProcessor(
        _Stub(), use_r1_nodate=False, use_ini=False, use_nasab=False, use_kin_hon=False,
        use_gen_author=False, use_doc_prop=False, use_cities=True,
    )
    spans = pp_cities.redact(text)
    assert [text[s.start:s.end] for s in spans] == ["Bakı", "Lənkəran", "Ürgə"]
    assert spans[0].score == 0.9


def _pp_cities(text, scope):
    from src.redact.base import R0
    from src.redact.postproc import StructuralPostProcessor
    pp = StructuralPostProcessor(R0(), use_r1_nodate=False, use_ini=False, use_nasab=False, use_kin_hon=False,
                                 use_gen_author=False, use_doc_prop=False, use_streets=True, use_cities=True,
                                 city_scope=scope)
    return [text[s.start:s.end] for s in pp.redact(text) if s.label == "CITY"]


def test_city_scope_address_only():
    news = "Komanda sabah Gəncədə oyun keçirəcək."
    addr = "Ünvan: Gəncə şəhəri, Nizami küçəsi 5."
    assert _pp_cities(news, "all") == ["Gəncə"]
    assert _pp_cities(news, "address_only") == []
    assert _pp_cities(addr, "address_only") == ["Gəncə"]
    assert _pp_cities("Sumqayıt şəhəri, Sülh küçəsi 12", "address_only") == ["Sumqayıt"]
    assert _pp_cities("Bakıda yaşayır.", "address_only") == ["Bakı"]
