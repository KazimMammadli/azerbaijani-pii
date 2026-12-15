"""Build v3 leakage-free Azerbaijani PII training datasets with 5,000 OOG-style freeform prose & hard-negative texts.

Appends 5 freeform Azerbaijani prose families (customer_chat, email_thread, news_mention, medical_note,
freeform_complaint) + 1,500 capitalized pii_free hard negatives strictly using Pool B (train) atoms from NameBank
(0 overlap with frozen val/test/OOG/CC0).
"""
from __future__ import annotations
import os

import datetime
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.gen2 import values as V
from src.gen2.namebank import NameBank, az_lower, az_upper, normalize

_TOKEN_RE = re.compile(r"[^\W\d_]+", re.U)
_BENIGN_LOWER_AZ = frozenset({"etibar", "azad"})
_PII_SIGNAL_RE = re.compile(r"[@]|(?:\+994)|\b(?:AZ\d{2}|AZE\d{6,}|FIN|FİN|VÖEN|IBAN)\b", re.U)

_STREETS_SAFE = [
    "Azadlıq prospekti", "İstiqlaliyyət küçəsi", "Neftçilər prospekti",
    "Təbriz küçəsi", "Babək prospekti", "Gəncə prospekti",
    "Şərifzadə küçəsi", "Mətbuat prospekti", "İnşaatçılar prospekti",
    "Xətai prospekti", "Koroğlu Rəhimov küçəsi", "Fətəli xan Xoyski küçəsi",
]

_CITIES_FALLBACK = ["Bakı", "Gəncə", "Sumqayıt", "Mingəçevir", "Şəki", "Lənkəran", "Quba", "Şirvan", "Naxçıvan", "Qəbələ"]

_ORG_HARD_NEG_TEMPLATES = [
    "Azərbaycan Respublikasının Mərkəzi Bankı yeni maliyyə sabitliyi hesabatını dərc edib.",
    "Dövlət Gömrük Komitəsi elektron bəyannamə sisteminin yeni versiyasını istifadəyə verib.",
    "İqtisadiyyat Nazirliyi yanında Sahibkarlığın İnkişafı Fondu güzəştli kredit limitlərini artırıb.",
    "Bakı Beynəlxalq Dəniz Ticarət Limanı QSC illik yük dövriyyəsi üzrə göstəriciləri açıqlayıb.",
    "Azərbaycan Dövlət Neft Şirkəti yeni geoloji kəşfiyyat proqramını təsdiqləyib.",
    "Rəqəmsal İnkişaf və Nəqliyyat Nazirliyi kibertəhlükəsizlik strategiyasının icrasına başlayıb.",
    "Azərbaycan Milli Elmlər Akademiyası beynəlxalq konfransın materiallarını nəşr etdirib.",
    "Dövlət Vergi Xidməti elektron qaimə-faktura qaydalarına texniki dəyişikliklər edib.",
    "Mərkəzi Seçki Komissiyası iclasın gündəliyini rəsmi internet səhifəsində yerləşdirib.",
    "Azərbaycan Dəmir Yolları QSC yeni sərnişin qatarlarının hərəkət cədvəlini yeniləyib.",
    "Bərpa Olunan Enerji Mənbələri Dövlət Agentliyi külək elektrik stansiyası layihəsini müzakirə edib.",
    "Təhsil İnkişafı Fondu ali məktəblər arasında innovasiya müsabiqəsi elan edib.",
    "Kiçik və Orta Biznesin İnkişafı Agentliyi regional forumun yekun sənədini təqdim edib.",
    "Dövlət Statistika Komitəsi sənaye istehsalı indeksinin rüblük dinamikasını açıqlayıb.",
    "Azərbaycan Beynəlxalq Bankı korporativ müştərilər üçün rəqəmsal xidmətləri genişləndirib.",
    "Bakı Fond Birjası dövlət istiqrazlarının yerləşdirilməsi üzrə hərracın nəticələrini bildirib.",
    "Qida Təhlükəsizliyi Agentliyi idxal olunan məhsulların laboratoriya yoxlamasını gücləndirib.",
    "İcbari Tibbi Sığorta üzrə Dövlət Agentliyi xidmətlər zərfinə yeni prosedurlar əlavə edib.",
    "Ekologiya və Təbii Sərvətlər Nazirliyi su ehtiyatlarının monitorinqi üzrə hesabat hazırlayıb.",
    "Ali Məhkəmə Plenumunun qərarı ilə mülki prosessual təcrübəyə izahat verilib.",
]

_TOPICS = [
    "yeni rəqəmsal xidmət paketi", "elektron sənəd dövriyyəsi", "kredit xəttinin yenilənməsi",
    "müqavilə şərtlərinin razılaşdırılması", "server infrastrukturunun modernləşdirilməsi",
    "logistik marşrutların optimallaşdırılması", "illik audit yekunları", "müştəri xidmətləri standartı",
    "regional tərəfdaşlıq proqramı", "texniki dəstək reqlamenti", "kibertəhlükəsizlik təlimi",
    "enerji səmərəliliyi layihəsi", "bulud saxlama sistemi", "ictimai nəqliyyat islahatı",
]

_QUARTERS = ["birinci rüb", "ikinci rüb", "üçüncü rüb", "dördüncü rüb", "növbəti ay", "bu həftə", "cari il"]


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


class SpanBuilder:
    def __init__(self) -> None:
        self.parts: list[str] = []
        self.spans: list[dict] = []
        self.pos = 0

    def txt(self, s: str) -> "SpanBuilder":
        self.parts.append(s)
        self.pos += len(s)
        return self

    def ent(self, s: str, label: str) -> "SpanBuilder":
        start = self.pos
        self.parts.append(s)
        self.pos += len(s)
        self.spans.append({"start": start, "end": self.pos, "label": label, "text": s})
        return self

    def build(self) -> tuple[str, list[dict]]:
        text = "".join(self.parts)
        for sp in self.spans:
            assert text[sp["start"] : sp["end"]] == sp["text"], f"Offset mismatch: {sp}"
        return text, self.spans


def _pick_person(rng: random.Random, train_atoms, cities: list[str], streets: list[str]) -> dict:
    female = rng.random() < 0.45
    g = "f" if female else "m"
    given = rng.choice(train_atoms.given_by_gender(g)).name
    surname = rng.choice(train_atoms.surname_forms(female))[2]
    father = rng.choice(train_atoms.given_by_gender("m")).name
    patronymic = f"{father} {'qızı' if female else 'oğlu'}"
    city = rng.choice(cities)
    street = rng.choice(streets)
    house = f"ev {rng.randint(1, 120)}, mən. {rng.randint(1, 90)}"
    phone_parts = V.gen_mobile(rng)
    phone = V.format_phone(phone_parts, rng.choice(["intl_space", "intl_dash", "natl_space", "natl_compact"]))
    email = V.gen_email(rng, given, surname)
    fin = V.gen_fin(rng)
    iban = V.format_iban(V.gen_iban(rng), rng.choice(["group4", "compact", "group2"]))
    acct = V.gen_bank_account(rng)
    card = V.format_card(V.gen_card(rng), rng.choice(["group4", "dash4", "compact"]))
    dob = V.fmt_date(V.rand_birth(rng, datetime.date(2026, 6, 1)), rng.choice(["dot", "slash", "long"]))
    plate = V.format_plate(V.gen_plate(rng), rng)
    passport = V.format_passport(V.gen_passport(rng), rng)
    taxnum = V.gen_voen(rng, "indiv")
    idcard = V.format_idcard(V.gen_idcard(rng)[0], rng)
    return {
        "given": given, "surname": surname, "patronymic": patronymic,
        "city": city, "street": street, "house": house, "phone": phone,
        "email": email, "fin": fin, "iban": iban, "acct": acct, "card": card,
        "dob": dob, "plate": plate, "passport": passport, "taxnum": taxnum,
        "idcard": idcard,
    }


def _gen_customer_chat(rng: random.Random, p: dict) -> tuple[str, list[dict]]:
    b = SpanBuilder()
    variant = rng.randint(0, 3)
    if variant == 0:
        b.txt("Salam, mən ").ent(p["given"], "GIVENNAME").txt(" ").ent(p["surname"], "SURNAME")
        b.txt(". Kartımdan əməliyyat getmir, nömrəm ").ent(p["phone"], "TELEPHONENUM")
        b.txt(", kart ").ent(p["card"], "CREDITCARDNUMBER").txt(". Zəhmət olmasa yoxlayın.")
    elif variant == 1:
        b.txt("salam dostum, pulu bu hesaba atarsan: ").ent(p["iban"], "IBAN")
        b.txt(" (hesab ").ent(p["acct"], "BANKACCOUNT").txt("). Adım ")
        b.ent(p["given"], "GIVENNAME").txt(" ").ent(p["surname"], "SURNAME")
        b.txt(", zəng üçün ").ent(p["phone"], "TELEPHONENUM").txt(".")
    elif variant == 2:
        b.txt("Kuryer çatdırılması üçün ünvanı yazıram: ").ent(p["city"], "CITY").txt(", ")
        b.ent(p["street"], "STREET").txt(", ").txt(p["house"]).txt(". Alan: ")
        b.ent(p["given"], "GIVENNAME").txt(" ").ent(p["surname"], "SURNAME")
        b.txt(", tel ").ent(p["phone"], "TELEPHONENUM").txt(".")
    else:
        b.txt("Qeydiyyat üçün FİN kodum ").ent(p["fin"], "FIN").txt(", doğum tarixim ")
        b.ent(p["dob"], "DATE").txt(", mail ").ent(p["email"], "EMAIL")
        b.txt(". Ad soyad: ").ent(p["given"], "GIVENNAME").txt(" ").ent(p["surname"], "SURNAME").txt(".")
    return b.build()


def _gen_email_thread(rng: random.Random, p: dict) -> tuple[str, list[dict]]:
    b = SpanBuilder()
    variant = rng.randint(0, 2)
    if variant == 0:
        b.txt("Hörmətli ").ent(p["given"], "GIVENNAME").txt(" ").ent(p["surname"], "SURNAME")
        b.txt(",\nMüqavilənin yenilənməsi üçün FİN (").ent(p["fin"], "FIN")
        b.txt(") və VÖEN (").ent(p["taxnum"], "TAXNUM").txt(") məlumatlarınızı təsdiqləməyinizi xahiş edirik.\n")
        b.txt("Cavab üçün: ").ent(p["email"], "EMAIL").txt(" | ").ent(p["phone"], "TELEPHONENUM")
    elif variant == 1:
        b.txt("Salam komanda,\nXarici səfər sənədləri hazırdır. Pasport: ").ent(p["passport"], "PASSPORTNUM")
        b.txt(", şəxsiyyət vəsiqəsi: ").ent(p["idcard"], "IDCARDNUM")
        b.txt(".\nHörmətlə,\n").ent(p["given"], "GIVENNAME").txt(" ").ent(p["surname"], "SURNAME")
        b.txt("\n").ent(p["city"], "CITY").txt(" ofisi, ").ent(p["phone"], "TELEPHONENUM")
    else:
        b.txt("Mövzu: Ödəniş təsdiqi\nSalam, ").ent(p["given"], "GIVENNAME").txt(" ")
        b.ent(p["surname"], "SURNAME").txt(" (").ent(p["email"], "EMAIL").txt(") tərəfindən ")
        b.ent(p["iban"], "IBAN").txt(" hesabına köçürmə edilib. Əlavə sual olsa ")
        b.ent(p["phone"], "TELEPHONENUM").txt(" nömrəsi ilə əlaqə saxlayın.")
    return b.build()


def _gen_news_mention(rng: random.Random, p: dict) -> tuple[str, list[dict]]:
    b = SpanBuilder()
    variant = rng.randint(0, 2)
    if variant == 0:
        b.ent(p["city"], "CITY").txt(" şəhərində keçirilən görüşdə ")
        b.ent(p["given"], "GIVENNAME").txt(" ").ent(p["surname"], "SURNAME")
        b.txt(" çıxış edərək layihənin mərhələləri barədə məlumat verib. Qeyd edək ki, ")
        b.ent(p["surname"], "SURNAME").txt(" ").ent(p["given"], "GIVENNAME").txt(" ")
        b.ent(p["patronymic"], "PATRONYMIC").txt(" uzun illərdir bu sahədə fəaliyyət göstərir.")
    elif variant == 1:
        b.txt("Müsabiqənin qalibi ").ent(p["given"], "GIVENNAME").txt(" ").ent(p["surname"], "SURNAME")
        b.txt(" elan olunub. ").ent(p["dob"], "DATE").txt(" təvəllüdlü müəllif ")
        b.ent(p["city"], "CITY").txt(" sakinidir və işini ").ent(p["street"], "STREET").txt(" ünvanında təqdim edib.")
    else:
        b.txt("Mütəxəssis ").ent(p["given"], "GIVENNAME").txt(" ").ent(p["surname"], "SURNAME")
        b.txt(" bildirib ki, yeni proqram yerli bazarda rəqabəti artıracaq. ")
        b.txt("Müraciətlər ").ent(p["email"], "EMAIL").txt(" ünvanına qəbul edilir.")
    return b.build()


def _gen_medical_note(rng: random.Random, p: dict) -> tuple[str, list[dict]]:
    b = SpanBuilder()
    b.txt("Pasiyent: ").ent(p["surname"], "SURNAME").txt(" ").ent(p["given"], "GIVENNAME").txt(" ")
    b.ent(p["patronymic"], "PATRONYMIC").txt(". Doğum tarixi: ").ent(p["dob"], "DATE")
    b.txt(". FİN: ").ent(p["fin"], "FIN").txt(". Yaşayış ünvanı: ")
    b.ent(p["city"], "CITY").txt(", ").ent(p["street"], "STREET").txt(", ").txt(p["house"])
    b.txt(". Əlaqə nömrəsi: ").ent(p["phone"], "TELEPHONENUM")
    b.txt(". Müayinə nəticələri stabildir, təkrar qəbul iki həftə sonra təyin edilib.")
    return b.build()


def _gen_freeform_complaint(rng: random.Random, p: dict) -> tuple[str, list[dict]]:
    b = SpanBuilder()
    variant = rng.randint(0, 1)
    if variant == 0:
        b.txt("Mən, ").ent(p["given"], "GIVENNAME").txt(" ").ent(p["surname"], "SURNAME").txt(" ")
        b.ent(p["patronymic"], "PATRONYMIC").txt(", ").ent(p["plate"], "VEHICLEPLATE")
        b.txt(" dövlət qeydiyyat nişanlı avtomobilimlə bağlı cəriməyə etiraz edirəm. ")
        b.txt("Ünvanım: ").ent(p["city"], "CITY").txt(", ").ent(p["street"], "STREET")
        b.txt(". Tel: ").ent(p["phone"], "TELEPHONENUM").txt(", FİN: ").ent(p["fin"], "FIN").txt(".")
    else:
        b.txt("Şikayət ərizəsi: ").ent(p["given"], "GIVENNAME").txt(" ").ent(p["surname"], "SURNAME")
        b.txt(" tərəfindən ").ent(p["acct"], "BANKACCOUNT").txt(" hesabından edilən ödəniş gecikib. ")
        b.txt("Kart: ").ent(p["card"], "CREDITCARDNUMBER").txt(", VÖEN: ").ent(p["taxnum"], "TAXNUM")
        b.txt(", pasport: ").ent(p["passport"], "PASSPORTNUM").txt(". Cavabı ")
        b.ent(p["email"], "EMAIL").txt(" ünvanına göndərin.")
    return b.build()


def _is_forbidden_clean(text: str, bank: NameBank) -> bool:
    for tok in _TOKEN_RE.findall(text):
        nt = normalize(tok)
        if nt in _BENIGN_LOWER_AZ and tok.islower():
            continue
        if nt in bank.forbidden or az_lower(tok) in bank.forbidden:
            return False
    return True


def _apply_random_case(rng: random.Random, text: str, spans: list[dict]) -> tuple[str, list[dict], str]:
    r = rng.random()
    if r < 0.10:
        t2 = az_lower(text)
        mode = "lower"
    elif r < 0.16:
        t2 = az_upper(text)
        mode = "upper"
    else:
        return text, spans, "orig"
    if len(t2) != len(text):
        return text, spans, "orig"
    sp2 = [{**sp, "text": t2[sp["start"] : sp["end"]]} for sp in spans]
    return t2, sp2, mode


def main() -> None:
    rng = random.Random(20261211)
    bank = NameBank()
    train_atoms = bank.part("train")

    safe_cities = [c for c in _CITIES_FALLBACK if _is_forbidden_clean(c, bank)]
    safe_streets = [s for s in _STREETS_SAFE if _is_forbidden_clean(s, bank)]
    assert safe_cities and safe_streets, "No safe cities/streets!"

    new_rows: list[dict] = []
    generators = [
        ("oog_customer_chat", _gen_customer_chat, 700),
        ("oog_email_thread", _gen_email_thread, 700),
        ("oog_news_mention", _gen_news_mention, 700),
        ("oog_medical_note", _gen_medical_note, 700),
        ("oog_freeform_complaint", _gen_freeform_complaint, 700),
    ]

    for fam, fn, target in generators:
        made = 0
        tries = 0
        while made < target and tries < target * 10:
            tries += 1
            p = _pick_person(rng, train_atoms, safe_cities, safe_streets)
            text, spans = fn(rng, p)
            text, spans, cmode = _apply_random_case(rng, text, spans)
            if not _is_forbidden_clean(text, bank):
                continue
            new_rows.append({
                "doc_id": f"{fam}_{made:05d}",
                "family": fam,
                "split": "train",
                "text": text,
                "spans": spans,
                "initials": [],
                "metadata": {"source": "sprint4_oog_synth", "case": cmode},
            })
            made += 1
        print(f"Built {fam}: {made} rows", flush=True)

    # 1,500 capitalized pii_free hard negatives (combining org/policy prose + unused az_negatives_pool)
    neg_rows: list[dict] = []
    seen_neg: set[str] = set()
    # First load existing v2 texts so we don't duplicate
    v2_path = ROOT / "data" / "gen2_v2" / "train_v2.jsonl"
    v2_gliner_path = ROOT / "data" / "gen2_v2" / "train_gliner_v2.jsonl"
    v2_rows = _read_jsonl(v2_path)
    v2_gliner_rows = _read_jsonl(v2_gliner_path)
    for r in v2_rows:
        seen_neg.add(r["text"])

    # Synthetic capitalized Azerbaijani org/policy/business sentences (strictly pii_free)
    for i in range(600):
        s1 = rng.choice(_ORG_HARD_NEG_TEMPLATES)
        s2 = rng.choice(_ORG_HARD_NEG_TEMPLATES)
        topic = rng.choice(_TOPICS)
        qtr = rng.choice(_QUARTERS)
        txt = f"{s1} Eyni zamanda {qtr} ərzində {topic} üzrə işlər davam etdirilir."
        if i % 3 == 0 and s2 != s1:
            txt = f"{s1} {s2}"
        if txt not in seen_neg and not _PII_SIGNAL_RE.search(txt) and _is_forbidden_clean(txt, bank):
            seen_neg.add(txt)
            neg_rows.append({
                "doc_id": f"v3_cap_neg_{len(neg_rows):05d}",
                "family": "v3_cap_pii_free",
                "split": "train",
                "text": txt,
                "spans": [],
                "initials": [],
                "metadata": {"source": "sprint4_cap_neg", "pii_free": True},
            })

    # Pull extra clean sentences from az_negatives_pool if available
    neg_pool_env = os.environ.get("AZ_NEGATIVES_POOL")
    if not neg_pool_env:
        raise SystemExit("set AZ_NEGATIVES_POOL to the local az_negatives_pool.jsonl (not distributed)")
    neg_pool = Path(neg_pool_env)
    if neg_pool.is_file():
        pool_cands = []
        for idx, row in enumerate(_read_jsonl(neg_pool)):
            toks = row.get("tokens", ())
            if len(toks) < 8:
                continue
            txt = re.sub(r"\s+([,.;:!?%)\]])", r"\1", " ".join(toks)).strip()
            if len(txt) < 30 or txt in seen_neg:
                continue
            if _PII_SIGNAL_RE.search(txt) or re.search(r"\b\d{4}\b", txt):
                continue
            if _is_forbidden_clean(txt, bank):
                pool_cands.append((idx, txt))
        rng.shuffle(pool_cands)
        need = max(0, 1500 - len(neg_rows))
        for idx, txt in pool_cands[:need]:
            seen_neg.add(txt)
            neg_rows.append({
                "doc_id": f"v3_pool_neg_{idx:05d}",
                "family": "v3_pool_pii_free",
                "split": "train",
                "text": txt,
                "spans": [],
                "initials": [],
                "metadata": {"source": "sprint4_az_neg_pool", "pii_free": True},
            })

    print(f"Built v3 pii_free hard negatives: {len(neg_rows)} rows", flush=True)
    all_new = new_rows + neg_rows

    # Verify zero forbidden leakage on all new rows
    leaks = sum(1 for r in all_new if not _is_forbidden_clean(r["text"], bank))
    assert leaks == 0, f"Leakage detected in {leaks} rows!"

    train_v3 = list(v2_rows) + all_new
    train_gliner_v3 = list(v2_gliner_rows) + all_new
    rng.shuffle(train_v3)
    rng.shuffle(train_gliner_v3)

    out_dir = ROOT / "data" / "gen2_v3"
    _write_jsonl(out_dir / "train_v3.jsonl", train_v3)
    _write_jsonl(out_dir / "train_gliner_v3.jsonl", train_gliner_v3)

    stats = {
        "v2_rows": len(v2_rows),
        "new_oog_rows": len(new_rows),
        "new_neg_rows": len(neg_rows),
        "train_v3_total": len(train_v3),
        "train_gliner_v3_total": len(train_gliner_v3),
        "leakage_hits": leaks,
        "new_families": dict(Counter(r["family"] for r in all_new)),
        "new_labels": dict(Counter(sp["label"] for r in all_new for sp in r["spans"])),
    }
    (out_dir / "v3_build_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("V3 BUILD COMPLETE:", json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
