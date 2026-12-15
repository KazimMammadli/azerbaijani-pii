"""Fictional organizations, places and fixed phrases for the synthetic documents.

Everything here is invented or generic. Organization and bank names are built
from invented syllables, never from real brands; the build step rejects any name
that contains a token of the held-out CC0 name list or of the brand blocklist
(see BRAND_BLOCKLIST, also used by tests).
"""
from __future__ import annotations

import ast
import random
import re
from pathlib import Path

from .names import normalize
from . import pii

# Real brands / institutions that must never appear (matched on normalized text,
# whole-word for single tokens, substring for multi-word entries).
BRAND_BLOCKLIST = [
    "kapital bank", "kapitalbank", "pasha bank", "pasa bank", "pashabank", "rabitəbank", "rabitebank", "accessbank",
    "access bank", "xalq bank", "unibank", "bank respublika", "yelo bank", "expressbank", "express bank", "abb",
    "azərbaycan beynəlxalq bankı", "bank of baku", "ziraat", "vtb", "turan bank", "muganbank", "atabank", "amrahbank",
    "naxçıvanbank", "premium bank", "silk way bank", "nbc bank", "bank avrasiya", "az-türk bank", "mərkəzi bank",
    "socar", "azercell", "bakcell", "nar mobile", "azərişıq", "azersu", "azal", "azərpoçt", "azerpost",
    "asan xidmət", "asan", "dost mərkəzi", "e-gov", "vergilər nazirliyi", "dövlət neft fondu", "bp", "coca-cola",
    "google", "microsoft", "facebook", "whatsapp", "kontakt home", "bravo", "tamstore", "baku electronics",
    "pasha holding", "azəribank", "azeribank", "gilan", "norm", "ipoteka", "yapı kredi", "yapi kredi",
]

_SYL = ["sər", "vaz", "tüm", "göy", "dil", "qəz", "yaş", "çay", "nur", "tək", "mərz", "lən", "val", "mar", "ron", "tav",
        "dor", "zir", "kon", "bal", "sar", "tor", "nex", "aur", "lig", "pol", "vex", "dan", "gar", "fel", "hor", "lum",
        "vir", "zan", "tek", "ord"]
_END = ["ra", "on", "ix", "um", "ar", "ex", "an", "ət", "ol", "ür"]
ORG_TAIL = ["Texno", "İnşaat", "Logistika", "Ticarət", "Servis", "Konsalt", "Qrup", "Sistemləri", "Aqro", "Print", "Media", "Enerji"]
LEGAL = ["MMC", "MMC", "MMC", "QSC"]

CITIES = ["Bakı", "Gəncə", "Sumqayıt", "Mingəçevir", "Şəki", "Lənkəran", "Naxçıvan", "Şirvan", "Quba", "Qəbələ", "Zaqatala",
          "Xaçmaz", "Şamaxı", "Yevlax", "Naftalan"]
CITY_WEIGHTS = [8, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
STREETS = ["Nizami küçəsi", "Füzuli küçəsi", "Vurğun küçəsi", "Cavid prospekti", "Xətai prospekti", "Azadlıq prospekti",
           "Bülbül prospekti", "Gənclik küçəsi", "Tbilisi prospekti", "Bakıxanov küçəsi", "İstiqlaliyyət küçəsi",
           "Şamaxı yolu", "Yasamal küçəsi", "Dərnəgül küçəsi", "Sahil küçəsi", "Bağlar küçəsi", "Çinar küçəsi",
           "Xan küçəsi", "Dağ küçəsi", "Günəşli küçəsi", "Səfa küçəsi", "Dəniz küçəsi", "Zirvə küçəsi", "Kürdəxanı yolu",
           "Mədən küçəsi", "Park küçəsi", "Mərkəz küçəsi", "Yeni Günəşli küçəsi"]
RAYONS = ["Aştəpə", "Sulqəz", "Dilqəz", "Yaşmar", "Tümlən", "Çaybulaq"]  # fictional districts

POSITIONS = [
    ("mühasib", "Mühasibatlıq"), ("baş mühasib", "Mühasibatlıq"), ("mühəndis-proqramçı", "İT"), ("sistem administratoru", "İT"),
    ("satış meneceri", "Satış"), ("marketinq mütəxəssisi", "Marketinq"), ("kassir", "Maliyyə"), ("HR meneceri", "Kadrlar"),
    ("layihə meneceri", "Layihələr"), ("texniki dəstək mütəxəssisi", "Texniki dəstək"), ("sürücü-ekspeditor", "Logistika"),
    ("hüquqşünas", "Hüquq"), ("anbardar", "Anbar"), ("dizayner", "Dizayn"), ("inzibatçı", "İnzibati"),
    ("operator", "Müştəri xidməti"), ("istehsalat ustası", "İstehsalat"), ("təchizat üzrə mütəxəssis", "Təchizat"),
    ("katib-referent", "İnzibati"), ("keyfiyyətə nəzarət mütəxəssisi", "Keyfiyyət"),
]
DIRECTOR_TITLES = ["direktor", "baş direktor", "icraçı direktor"]
SCHEDULES = ["bazar ertəsindən cümə gününə qədər", "bazar ertəsindən cümə gününə qədər, saat 09:00-dan 18:00-dək",
             "həftədə beş gün, növbəli qrafiklə"]

# state-body request scenarios (generic functional names, fictional districts)
APPLICATION_SCENARIOS = [
    {"key": "utility", "body": "Mənzil-İstismar İdarəsinin rəisinə",
     "request": "kommunal ödənişlərin yenidən hesablanması", "needs_child": False, "money": True,
     "text": "Mənim ünvanım üzrə hesablanmış kommunal borcun düzgün olmadığını nəzərə alaraq, ödənişlərin yenidən hesablanmasını xahiş edirəm."},
    {"key": "benefit", "body": "Əhalinin Sosial Müdafiəsi İdarəsinin rəisinə",
     "request": "uşaq müavinətinin təyin edilməsi", "needs_child": True, "money": False,
     "text": "Ailəmdə övladım üçün qanunvericiliklə nəzərdə tutulmuş müavinətin təyin edilməsini xahiş edirəm."},
    {"key": "registry", "body": "Dövlət Qeydiyyat Şöbəsinin müdirinə",
     "request": "daşınmaz əmlakın qeydiyyatından çıxarışın verilməsi", "needs_child": False, "money": False,
     "text": "Mənə məxsus daşınmaz əmlakın qeydiyyatı barədə çıxarışın verilməsini xahiş edirəm."},
    {"key": "tax", "body": "Vergi İdarəsinin rəisinə",
     "request": "vergi borcunun olmaması barədə arayışın verilməsi", "needs_child": False, "money": False,
     "text": "Vergi borcumun olmaması barədə arayışın tərəfimə verilməsini xahiş edirəm."},
    {"key": "school", "body": "Təhsil Şöbəsinin müdirinə",
     "request": "övladın məktəbə qəbulu", "needs_child": True, "money": False,
     "text": "Övladımın yaşayış ünvanımıza yaxın ümumtəhsil məktəbinə birinci sinfə qəbul edilməsini xahiş edirəm."},
]
ATTACHMENTS = ["şəxsiyyət vəsiqəsinin surəti", "ünvan arayışı", "ödəniş qəbzlərinin surətləri", "doğum haqqında şəhadətnamənin surəti",
               "ailə tərkibi barədə arayış", "əvvəlki müraciətin surəti", "iş yerindən arayış"]
CERT_PURPOSES = ["bank kreditinin rəsmiləşdirilməsi üçün", "viza müraciətinə əlavə etmək üçün", "uşağın bağçaya qəbulu üçün",
                 "tələb olunan yerə təqdim etmək üçün", "icarə müqaviləsinin bağlanması üçün", "təhsil müəssisəsinə təqdim etmək üçün"]
POA_SCOPE = [
    ("bank", "mənim adıma olan hesabdan pul vəsaitlərini çıxarmaq və hesab üzrə əməliyyatlar aparmaq"),
    ("car", "mənə məxsus avtomobili idarə etmək və texniki baxışdan keçirmək"),
    ("mail", "mənim adıma gələn sənədləri, məktubları və bağlamaları qəbul etmək"),
    ("utility", "kommunal xidmətlərin haqqını ödəmək və müvafiq arayışları almaq"),
    ("pension", "pensiya və ya müavinət məbləğini almaq"),
    ("school", "övladımın məktəbə qəbulu ilə bağlı sənədləri təqdim etmək"),
    ("loan", "kredit müqaviləsi üzrə aylıq ödənişləri həyata keçirmək"),
    ("rent", "mənə məxsus mənzilin icarəyə verilməsi ilə bağlı sənədləri imzalamaq"),
]
LOAN_PURPOSES = ["istehlak krediti", "avtomobil krediti", "təmir krediti", "təhsil krediti", "məişət texnikası krediti"]


def make_name_word(rng: random.Random, heldout: set[str]) -> str:
    for _ in range(200):
        w = "".join(rng.choice(_SYL) for _ in range(rng.choice([1, 2]))) + rng.choice(_END)
        w = w.capitalize()
        n = normalize(w)
        if n in heldout or n in {normalize(t) for t in BRAND_BLOCKLIST}:
            continue
        return w
    raise RuntimeError("could not build a name word")


def weighted_city(rng: random.Random) -> str:
    return rng.choices(CITIES, weights=CITY_WEIGHTS)[0]


def make_org(rng: random.Random, heldout: set[str], oid: str, kind: str = "company", streets=None) -> dict:
    streets = streets or STREETS
    w = make_name_word(rng, heldout)
    if kind == "bank":
        name = f"{w} Bank"
        slug = normalize(w) + "bank"
    else:
        name = f"{w} {rng.choice(ORG_TAIL)} {rng.choice(LEGAL)}"
        slug = normalize(w)
    code = rng.choice(pii.FICTIONAL_BANK_CODES)
    ph, phf = pii.gen_phone(rng, rng.choice(["landline_paren", "intl_landline", "intl_spaced"]))
    return {
        "oid": oid, "name": name, "slug": slug, "voen": pii.gen_voen(rng), "bank_code": code,
        "iban": pii.gen_iban(rng, code), "phone": ph, "phone_fmt": phf,
        "email": pii.gen_org_email(rng, slug), "city": weighted_city(rng), "street": rng.choice(streets),
        "bldg": str(rng.randint(1, 140)), "rayon": rng.choice(RAYONS),
    }

APP_EXTRA = [
    "Bu məsələ ilə əlaqədar əvvəllər şifahi müraciət etmişəm, lakin yazılı cavab almamışam.",
    "Müraciətimlə bağlı əlavə izahat tələb olunarsa, yuxarıda göstərdiyim əlaqə vasitələri ilə mənimlə əlaqə saxlaya bilərsiniz.",
    "Ərizədəki məlumatların düzgünlüyünə görə şəxsən məsuliyyət daşıyıram.",
    "Cavabın yazılı şəkildə yuxarıda göstərilən ünvana göndərilməsini xahiş edirəm.",
    "Bu müraciət qanunvericilikdə nəzərdə tutulmuş qaydada təqdim olunur.",
]
CERT_EXTRA = [
    "Arayışda göstərilən məlumatlar müəssisənin kadr və mühasibat sənədləri əsasında tərtib edilmişdir.",
    "İşçi göstərilən müddət ərzində intizam tənbehi almamışdır.",
    "Arayış yalnız təqdim olunduğu məqsəd üçün etibarlıdır və üçüncü şəxslərə verilə bilməz.",
]
POA_EXTRA = [
    "Etibarlı şəxs bu etibarnamə əsasında etdiyi hərəkətlər barədə mənə hesabat verməlidir.",
    "Etibarnamə ləğv edilmədiyi halda göstərilən müddət ərzində qüvvədə qalır.",
    "Mən bu etibarnamənin mətni ilə tanış oldum, onun məzmunu mənə izah edilmişdir.",
    "Etibarnamə üzrə yaranan xərclər mənim hesabıma ödənilir.",
]


_WORD = re.compile(r"[^\W\d_]+", re.U)


def static_vocabulary() -> set[str]:
    """Words of the document vocabulary: every string constant (docstrings excluded) of content.py and
    lexicon.py. Person names must not equal any of these words (or their inflected forms)."""
    words = set()
    for fn in ("content.py", "lexicon.py"):
        tree = ast.parse((Path(__file__).parent / fn).read_text(encoding="utf-8"))
        skip = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)}
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in skip:
                words.update(w for w in _WORD.findall(n.value) if len(w) > 2)
    return {normalize(w) for w in words}
