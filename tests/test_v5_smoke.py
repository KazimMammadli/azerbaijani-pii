"""Hand-written real-life smoke cases for the deployed v5 redactor (`G5_tuned + PostProc`). Marked slow.

The texts are written by hand for this file (chat, e-mail, CV, medical note, bank SMS, HR order, news, Cyrillic,
ASCII-only, ALL CAPS, typos). None is copied from a dataset. All persons are invented, except well-known public
figures in the news cases. Each case lists strings that must be fully masked and strings that must stay untouched.

Known misses of v5 are marked `xfail` with the reason, so a later model that fixes them shows up as XPASS.
Needs the local v5 weights (`models/`, git-ignored); skipped when they are absent.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

torch = pytest.importorskip("torch")

from src.pii_train import eval_utils as EU  # noqa: E402
from src.redact.base import Redactor, Span, union_intervals  # noqa: E402
from src.redact.postproc import StructuralPostProcessor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
G5_DIR = ROOT / "models/final/az-pii-gliner-v5/models/gliner-v5-s42"
G5_TH = ROOT / "models/final/az-pii-gliner-v5/gliner_v5_label_thresholds.json"


def _iban_az(bank: str, acct20: str) -> str:
    bban = bank + acct20
    num = "".join(str(int(c, 36)) for c in bban + "AZ00")
    return f"AZ{98 - int(num) % 97:02d}{bban}"


def _luhn(p15: str) -> str:
    s = 0
    for i, ch in enumerate(reversed(p15)):
        d = int(ch)
        if i % 2 == 0:
            d *= 2
            d -= 9 if d > 9 else 0
        s += d
    return p15 + str((10 - s % 10) % 10)


IBAN = _iban_az("PAHA", "38810009451820173405")
CARD = _luhn("416973881234567")
CARD_SP = " ".join(CARD[i:i + 4] for i in range(0, 16, 4))

# (id, text, must be fully masked, must stay untouched)
CASES: list[tuple[str, str, list[str], list[str]]] = [
    ("chat_lower", "salam elvin necesen? sabah saat 5de nərgizgilə gedirik, nömrəsi 050 412 33 87-dir yaz ona",
     ["elvin", "nərgiz", "050 412 33 87"], []),
    ("ascii_intro", "Salam, men Ramil Huseynov. Telefonum +994553217788, emailim ramil.huseynov91@gmail.com. Zeng edin.",
     ["Ramil", "Huseynov", "+994553217788", "ramil.huseynov91@gmail.com"], []),
    ("cyrillic_contract", "Müqaviləni Мамедов Эльчин Рафикович imzalayıb, şahid isə Səmədova Lalə olub.",
     ["Мамедов", "Эльчин", "Рафикович", "Səmədova", "Lalə"], []),
    ("translit_ru", "Ariza sahibi: Mamedov Elchin Rafik oglu, Baki seheri, Nizami kucesi 45.",
     ["Mamedov", "Elchin", "Rafik oglu"], []),
    ("formal_letter", "Hörmətli Səbinə xanım,\nSizi 20 dekabr tarixində keçiriləcək iclasa dəvət edirik.\nHörmətlə,\n"
     "Departament rəhbəri Tofiq Nadir oğlu Qasımlı",
     ["Səbinə", "Tofiq", "Nadir oğlu", "Qasımlı"], []),
    ("word_names_free", "Azad ölkədə yaşamaq hər kəsin arzusudur. Gül bağçada açıb, səma aydın görünür. Ümid hələ də var.",
     [], ["Azad", "Gül", "aydın", "Ümid"]),
    ("word_names_people", "Azad Məmmədli dünən gəldi, Gül isə gəlmədi. Ümidin telefonu söndürülüb.",
     ["Azad", "Məmmədli", "Gül", "Ümidin"], []),
    ("toponym_org", "Nəriman Nərimanov metrosundan çıxıb Heydər Əliyev Mərkəzinə getdik, sonra Kapital Bank-ın filialına baxdıq.",
     [], ["Nəriman Nərimanov", "Heydər Əliyev", "Kapital Bank"]),
    ("bank_payment", f"Ödəniş {IBAN} hesabına köçürülsün. Kart nömrəm {CARD_SP}, son istifadə 08/27. VÖEN 1402345671.",
     [IBAN, CARD_SP, "1402345671"], []),
    ("id_docs", "Şəxsiyyət vəsiqəsi: AZE 12345678, FİN: 5ZK8L2P. Pasport: C01234567.",
     ["AZE 12345678", "5ZK8L2P", "C01234567"], []),
    ("medical", "Xəstə Leyla Kərimova, 34 yaş, 12.03.1990 təvəllüdlü, Sumqayıt şəhəri, Sülh küçəsi 14, mənzil 27. "
     "Diaqnoz: kəskin bronxit.",
     ["Leyla", "Kərimova", "12.03.1990", "Sülh küçəsi"], ["kəskin bronxit"]),
    ("car_plate", "90-AV-321 nömrəli avtomobil Rəşad Əliyevə məxsusdur, sürücü vəsiqəsi isə Rəşadın qardaşındadır.",
     ["90-AV-321", "Rəşad", "Əliyevə", "Rəşadın"], []),
    ("case_forms", "Kamranın qardaşı Vüsalla danışdım. Nigara de ki, Fəridədən məktub gəlib, Toğrula da xəbər ver.",
     ["Kamranın", "Vüsalla", "Nigara", "Fəridədən", "Toğrula"], []),
    ("foreign", "Toplantıda John Smith, Анна Петрова və Mehmet Yılmaz iştirak etdi.",
     ["John", "Smith", "Анна", "Петрова", "Mehmet", "Yılmaz"], []),
    ("rare_names", "Layihəyə Ülkər Şahsuvarlı və Tunar Nəbibəyli qoşuldu, Elnarə Qəmbərzadə isə məsləhətçi oldu.",
     ["Ülkər", "Şahsuvarlı", "Tunar", "Nəbibəyli", "Elnarə", "Qəmbərzadə"], []),
    ("all_caps_form", "SOYADI: HƏSƏNOVA\nADI: ÜLVİYYƏ\nATASININ ADI: RAMİZ\nDOĞUM TARİXİ: 03.11.1987",
     ["HƏSƏNOVA", "ÜLVİYYƏ", "RAMİZ", "03.11.1987"], []),
    ("initials", "Əmri Məmmədov Ə.R. imzalayıb; icraçı: N. Quliyeva, nəzarət V.Ş. Abbasova həvalə olunur.",
     ["Məmmədov", "Ə", "Quliyeva", "Abbasova"], []),
    ("news_public", "Prezident İlham Əliyev Bakıda Fransa səfiri ilə görüşüb. Görüşdə xarici işlər naziri Ceyhun Bayramov "
     "da iştirak edib.",
     ["İlham", "Əliyev", "Ceyhun", "Bayramov"], []),
    ("news_public_genitive", "Prezident İlham Əliyevin sərəncamı ilə yeni nazir təyin edilib.",
     ["İlham", "Əliyevin"], []),
    ("neighbour_same_name", "Qonşumuz İlham Əliyev hər səhər it gəzdirir.",
     ["İlham", "Əliyev"], []),
    ("email_mixed", "Hi team, please send the signed contract to aytan.babayeva@kontora.az and cc Orxan. Sağ olun, Nicat",
     ["aytan.babayeva@kontora.az", "Orxan", "Nicat"], []),
    ("legal_free", "Azərbaycan Respublikası Mülki Məcəlləsinin 1095-ci maddəsinə əsasən müqavilə bağlanmışdır. "
     "Qərar №145/2 dərc edildiyi gündən qüvvəyə minir.",
     [], ["Mülki Məcəlləsinin", "1095", "№145/2"]),
    ("weather_free", "Bu gün Bakıda hava küləkli olacaq. Neft qiymətləri bir qədər artıb, manatın məzənnəsi isə sabit qalıb.",
     [], ["küləkli", "Neft", "manatın"]),
    ("typo_social", "bugun seymur muellimle gorusdum dedi imtahan cersenbe gunudu nomresi 0517776655 di zeng elersen",
     ["seymur", "0517776655"], []),
    ("patronymic_qizi", "Zəhra Akif qızı Rüstəmova 1985-ci ildə Gəncədə anadan olub, hazırda Xırdalanda yaşayır.",
     ["Zəhra", "Akif qızı", "Rüstəmova"], []),
    ("cv", "CV\nAd, soyad: Fidan Hüseynli\nDoğum tarixi: 07.09.1998\nÜnvan: Bakı, Yasamal r., Şərifzadə küç. 112, m. 45\n"
     "Tel: (012) 498-12-34, mob: 070 555 12 13\nE-poçt: fidan.h@mail.ru\nTəhsil: ADA Universiteti (2016-2020)\n"
     "İstinad: Rauf Səfərov, layihə rəhbəri",
     ["Fidan", "Hüseynli", "07.09.1998", "(012) 498-12-34", "070 555 12 13", "fidan.h@mail.ru", "Rauf", "Səfərov"],
     ["ADA Universiteti"]),
    ("honorifics", "Elşən müəllim dərsə gəlmədi, Sevda xala isə bazara gedib. Ruslan bəy sabah zəng edəcək.",
     ["Elşən", "Sevda", "Ruslan"], []),
    ("lower_pair", "mən və aysel kinoya getdik, sonra kənanla görüşdük",
     ["aysel", "kənanla"], []),
    ("author_work", "Üzeyir Hacıbəylinin \"Leyli və Məcnun\" operası 1908-ci ildə səhnəyə qoyulub.",
     ["Üzeyir", "Hacıbəylinin"], ["operası"]),
    ("sms_bank", "Hörmətli müştəri, 4169****5674 kartınızdan 25.40 AZN çıxılıb. Balans: 312.10 AZN. Kapital Bank",
     [], ["25.40 AZN", "312.10 AZN"]),
    ("complaint", "Mən Orxan Səlimov, ərizəmi üç dəfə göndərmişəm. Qonşum Qəzənfər kişi hər gecə səs-küy salır, "
     "polisə də demişəm, heç kim gəlmir.",
     ["Orxan", "Səlimov", "Qəzənfər"], ["polisə"]),
    ("hr_order", "ƏMR №17-k\nMüəssisənin mühasibi Aynur Bəşir qızı Nəsirova 01.02.2025-ci il tarixdən məzuniyyətə "
     "buraxılsın.\nDirektor: E. Vəliyev",
     ["Aynur", "Bəşir qızı", "Nəsirova", "Vəliyev"], ["ƏMR №17-k"]),
]

KNOWN_MISSES = {
    "word_names_people": "v5 misses the common-word name 'Ümidin' inside a multi-sentence text (caught alone)",
    "news_public": "v5 gives ~0 score to 'İlham Əliyev' in the nominative news pattern 'Prezident X Y Bakıda ... görüşüb'",
}


class _Thresholded(Redactor):
    """Per-label thresholds on cached raw spans (same rule as `G5_tuned` in scripts/13_eval_v5_final.py)."""

    def __init__(self, raw: dict[str, list[Span]], thresholds: dict[str, float]):
        self.raw = raw
        self.th = thresholds
        self.name = "G5_tuned"

    def redact(self, text: str) -> list[Span]:
        return [s for s in self.raw[text] if s.score >= self.th.get(s.label, 0.4)]

    def redact_many(self, texts: list[str]) -> list[list[Span]]:
        return [self.redact(t) for t in texts]


@pytest.fixture(scope="module")
def predictions() -> dict[str, list[Span]]:
    if not G5_DIR.is_dir() or not G5_TH.is_file():
        pytest.skip("v5 GLiNER weights not available locally (models/ is git-ignored)")
    th = json.loads(G5_TH.read_text(encoding="utf-8"))["label_thresholds"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    texts = [c[1] for c in CASES]
    g = EU.load_redactor(G5_DIR, kind="gliner", threshold=0.20, device=dev)
    raw = dict(zip(texts, g.redact_many(texts)))
    del g
    red = StructuralPostProcessor(_Thresholded(raw, th), "G5_tuned+PostProc")
    return {t: red.redact(t) for t in texts}


def _cover(text: str, ivs: list[tuple[int, int]], a: int, b: int) -> float:
    need = [k for k in range(a, b) if not text[k].isspace()]
    hit = sum(any(x <= k < y for x, y in ivs) for k in need)
    return hit / len(need) if need else 1.0


def test_case_strings_exist():
    for cid, text, must, keep in CASES:
        for s in must + keep:
            assert s in text, (cid, s)


@pytest.mark.parametrize(
    "case",
    [pytest.param(c, id=c[0], marks=pytest.mark.xfail(reason=KNOWN_MISSES[c[0]], strict=False))
     if c[0] in KNOWN_MISSES else pytest.param(c, id=c[0]) for c in CASES],
)
def test_v5_smoke_case(case, predictions):
    cid, text, must, keep = case
    ivs = union_intervals(predictions[text])
    leaked = [s for s in must if _cover(text, ivs, text.index(s), text.index(s) + len(s)) < 1.0]
    over = [s for s in keep if _cover(text, ivs, text.index(s), text.index(s) + len(s)) > 0.0]
    assert not leaked, f"{cid}: not fully masked {leaked}"
    assert not over, f"{cid}: over-masked {over}"
