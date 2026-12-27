"""FIN / TAXNUM context gate of the rule layer (`gate_ids=True`). Author-written cases, not benchmark text."""
import pytest

from src.redact.base import Redactor, Span
from src.redact.postproc import StructuralPostProcessor, plausible_spans


class _Fixed(Redactor):
    name = "fixed"

    def __init__(self, spans=None):
        self.spans = spans or {}

    def redact(self, text):
        return list(self.spans.get(text, []))

    def redact_many(self, texts):
        return [self.redact(t) for t in texts]


def _labels(text, gate=True, base=None):
    pp = StructuralPostProcessor(_Fixed(base), gate_ids=gate)
    return [(s.label, text[s.start:s.end]) for s in pp.redact(text)]


KEEP = [
    ("FİN: 5ZK8L2P", ("FIN", "5ZK8L2P")),
    ("Fin kodum 7AB2C9D-dir, yoxlayın.", ("FIN", "7AB2C9D")),
    ("Şəxsiyyət vəsiqəsinin FİN-i 3XY4Z1W olaraq qeyd edilib.", ("FIN", "3XY4Z1W")),
    ("VÖEN 1402345678 olan şirkətə hesab-faktura göndərin.", ("TAXNUM", "1402345678")),
    ("Vergi ödəyicisinin eyniləşdirmə nömrəsi: 2001234567", ("TAXNUM", "2001234567")),
]
DROP = [
    "Sifariş nömrəm 7AB2C9D, hələ çatmayıb.",
    "Bron kodu K4M2Z8P, otaq 3-cü mərtəbədədir.",
    "Promo kod SALE25X işləmir.",
    "Model: XR7Q2L9 olan telefonu qaytarmaq istəyirəm.",
    "İzləmə nömrəsi 4012345678, kuryer sabah gələcək.",
    "Çek nömrəsi 1234567890 olan ödənişi tapa bilmirəm.",
    "Bilet nömrəsi 9876543210, uçuş təxirə salınıb.",
]


@pytest.mark.parametrize("text,want", KEEP)
def test_identifier_with_context_word_is_kept(text, want):
    assert want in _labels(text)


@pytest.mark.parametrize("text", DROP)
def test_code_without_context_word_is_not_masked(text):
    assert not [l for l in _labels(text) if l[0] in ("FIN", "TAXNUM")]


@pytest.mark.parametrize("text", DROP)
def test_default_without_gate_is_unchanged(text):
    # gate_ids=False reproduces the v5 rule layer, which masks these codes.
    assert [l for l in _labels(text, gate=False) if l[0] in ("FIN", "TAXNUM")]


def test_model_agreement_keeps_hit_without_context_word():
    text = "Məlumat: 5ZK8L2P"
    base = {text: [Span(9, 16, "FIN", 0.9)]}
    assert ("FIN", "5ZK8L2P") in _labels(text, base=base)


def _one(text, surface, label):
    a = text.index(surface)
    return _labels(text, base={text: [Span(a, a + len(surface), label, 0.9)]})


@pytest.mark.parametrize("text,surface", [
    ("Nömrəm AA1234567, yoxlayın.", "AA1234567"), ("AZE 12345678-i göndərirəm.", "AZE 12345678"),
    ("aa-1234567 yazılıb", "aa-1234567"), ("Budur: C 01234567", "C"), ("AB 123456 ilə sürürəm", "123456"),
    ("Nömrəm P-6192834, baxın", "P-6192834"),
    ("Vəsiqəmin nömrəsi 12345678dir", "12345678"), ("Nömrə AA12345-\n67 olaraq", "AA12345"),
])
def test_model_document_number_is_kept(text, surface):
    assert ("PASSPORTNUM", surface) in _one(text, surface, "PASSPORTNUM")


@pytest.mark.parametrize("text,surface", [
    ("Sifariş OR-100482 yoldadır.", "OR-100482"), ("ORD20391 ləğv edildi.", "ORD20391"),
    ("Kargo CN-88-4120-77 gömrükdədir.", "CN-88-4120-77"), ("Bağlama PX-9031-4417 çatıb.", "PX-9031"),
])
def test_model_order_code_is_dropped(text, surface):
    assert _one(text, surface, "PASSPORTNUM") == []


def test_match_result_is_not_a_time():
    assert _one("Final 10:2 bitdi", "10:2", "TIME") == [] and _one("Hesab 98:94 oldu", "98:94", "TIME") == []
    assert _one("Görüş 18:34-də", "18:3", "TIME") == [("TIME", "18:3")]


@pytest.mark.parametrize("text,number", [
    ("vesiqemin nomresi 74910283dir", "74910283"), ("Vəsiqənin seriyası AB, nömrəsi 519204, B", "519204"),
    ("Şəxsiyyət vəsiqəsi № AA-9041825 üzrə", "AA-9041825"),
])
def test_number_after_id_word_is_masked_without_the_model(text, number):
    assert _labels(text) == [("IDCARDNUM", number)]


def test_order_number_after_unrelated_word_is_not_masked():
    assert _labels("Sifarişin nömrəsi 74910283, kuryer gəlir") == []


def test_partial_model_span_does_not_block_the_number():
    text = "vesiqemin nomresi 74910283dir"
    assert ("IDCARDNUM", "74910283") in _one(text, "7491", "TAXNUM")


@pytest.mark.parametrize("text, value, label, kept", [
    ("Model XR-2040B satılır", "XR-2040B", "FIN", False),
    ("Bilet 5H15ST59 hazırdır", "5H15ST59", "FIN", False),
    ("FİN: 5H15ST59 yazmışam", "5H15ST59", "FIN", True),
    ("Mənimki 5h15st5 idi", "5h15st5", "FIN", True),
    ("Sorğu-identifikator6H91TU9", "6H91TU9", "FIN", True),
    ("5H15ST5-dir", "5H15ST5", "FIN", True),
    ("Nömrə 12345678901 oldu", "1234567890", "TAXNUM", False),
    ("Nömrə 1234567890 oldu", "1234567890", "TAXNUM", True),
    ("Nömrə 1234567890 oldu", "34567", "TAXNUM", True),
    ("Yaz: 1234567890 2 ədəd", "1234567890", "TAXNUM", True),
    ("Yaz: P-6192834", "P-6192834", "TAXNUM", True),
    ("Sorğu-Identifikator6H91TU9", "6H91TU9", "FIN", True),
    ("VÖEN 12345678901", "12345678901", "TAXNUM", True),
    ("İzləmə 4111 1111 1111 1112", "4111 1111 1111 1112", "CREDITCARDNUMBER", False),
    ("Bunu yaz 4111 1111 1111 1111", "4111 1111 1111 1111", "CREDITCARDNUMBER", True),
    ("Bunu yaz 4111 1111 1111 1111", "4111 1111", "CREDITCARDNUMBER", True),
    ("Kartım 4111 1111 1111 1112", "4111 1111 1111 1112", "CREDITCARDNUMBER", True),
])
def test_number_format(text, value, label, kept):
    a = text.index(value)
    assert bool(plausible_spans(text, [Span(a, a + len(value), label)])) == kept


@pytest.mark.parametrize("text,number", [
    ("Müqavilədəki AA-6839201 səhv düşüb", "AA-6839201"), ("aze12345678 yazılıb", "aze12345678"), ("Bax gör p8492013 çıxır", "p8492013"),
    ("Kabinetdə sənəd nömrəm 59102834-dür", "59102834"), ("Sənədin nömrəsi 59102834", "59102834"),
])
def test_official_format_is_masked_without_the_model(text, number):
    assert _labels(text) == [("IDCARDNUM", number)]


@pytest.mark.parametrize("text", ["Kod AA-68392011 hazırdır", "Model P849201 satılır", "Sifariş BB-6839201", "XAA-6839201 kodu", "AA-6839201-5 kodu"])
def test_other_code_shapes_are_not_masked(text):
    assert _labels(text) == []


def test_tax_number_after_rekvizit():
    assert _labels("faktura rekvizitində 3377108509 səhv yazılıb") == [("TAXNUM", "3377108509")]


@pytest.mark.parametrize("text", ["M.F. Axundov yazıb", "Axundov M. F. yazıb", "M. F. Axundov yazıb"])
def test_both_initials_beside_a_surname_are_masked(text):
    spans = [x for x in _one(text, "Axundov", "SURNAME") if x[0] == "GIVENNAME_INITIAL"]
    assert sorted(v for _, v in spans) == ["F", "M"]


@pytest.mark.parametrize("text,date", [
    ("İyunun 15-dən etibarən", "İyunun 15"), ("martin 17-de gelecem", "martin 17"), ("2023-cü ilin oktyabrında baş verib", "2023-cü ilin oktyabr"),
    ("2027-ci il yanvarın 22-si saat 11:00", "2027-ci il yanvarın 22"), ("15 yanvar 1952-ci ildə", "15 yanvar 1952"), ("mart 2021 üçün", "mart 2021"),
])
def test_regular_date_forms_are_masked_without_the_model(text, date):
    assert [x for x in _labels(text) if x[0] == "DATE"] == [("DATE", date)]


@pytest.mark.parametrize("text", ["may 45 dəfə demişəm", "martda gələcəm", "2019-cu ildə tikilib", "115 mart bileti", "20 mayor gəldi", "20 Yanvar metrosu"])
def test_no_date_without_a_day_or_year(text):
    assert [x for x in _labels(text) if x[0] == "DATE"] == []
