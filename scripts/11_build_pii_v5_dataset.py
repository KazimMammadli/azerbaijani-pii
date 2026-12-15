"""Build the v5 Azerbaijani PII training datasets (`data/gen2_v5/`).

Reads name resources from `data/names_v5/` (offline — no network calls), generates
32,500 new training rows across 9 v5 families with broad Azerbaijani and
international name coverage, heavy case inflection, case augmentation, titles,
initials, original-script parentheticals, structured contact identifiers, and
hard negatives (eponyms, titles, common words), and merges them with all
unchanged rows from `data/gen2_v3/train_v3.jsonl`.

Outputs:
  - `data/gen2_v5/train_v5.jsonl`
  - `data/gen2_v5/train_gliner_v5.jsonl` (identical rows and order)
  - `data/gen2_v5/v5_build_stats.json`

Usage:
  source ~/miniforge3/etc/profile.d/conda.sh && conda activate aiml
  systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 python scripts/11_build_pii_v5_dataset.py
"""
from __future__ import annotations

import csv
import datetime
import hashlib
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.gen2 import values as V
from src.gen2.namebank import az_lower, az_upper
from src.generator.names import inflect as _base_inflect
from src.generator.names import inflect_oglu as _base_inflect_oglu

SEED = 20261214
NAMES_DIR = ROOT / "data" / "names_v5"
V3_TRAIN = ROOT / "data" / "gen2_v3" / "train_v3.jsonl"
OUT_DIR = ROOT / "data" / "gen2_v5"

VOWELS = frozenset("aıoueəiöü")
BACK_VOWELS = frozenset("aıou")
COMMON_WORDS = [
    "azad", "aydın", "ümid", "bahar", "gül", "nur",
    "şəfa", "ulduz", "dəniz", "qələbə", "səbr", "vüsal",
]
COMMON_WORD_GIVEN = [
    ("Aydın", "m"), ("Ümid", "m"), ("Azad", "m"), ("Vüsal", "m"), ("Dəniz", "u"),
    ("Bahar", "f"), ("Gül", "f"), ("Nur", "f"), ("Şəfa", "f"), ("Ulduz", "f"),
]
HONORIFICS = frozenset({
    "mirzə", "molla", "seyid", "şeyx", "hacı", "kərbəlayi", "məşədi",
    "sultan", "xan", "şah", "bəy", "xanım", "paşa", "ağa", "cənab",
})
POSITIONS = frozenset({
    "prezident", "prezidenti", "nazir", "naziri", "səfir", "səfiri",
    "deputat", "deputatı", "kral", "kraliça", "baş", "general",
    "professor", "akademik", "doktor", "lider", "lideri", "kansler",
    "kansleri", "mer", "meri",
})
PARTICLES = frozenset({"fon", "von", "van", "de", "di", "dos"})

FAMILY_TARGETS = {
    "v5_news_public": 6000,
    "v5_news_people": 5000,
    "v5_bio": 4000,
    "v5_historical": 3000,
    "v5_foreign": 3000,
    "v5_hardneg_eponym": 4000,
    "v5_mixed_person_eponym": 3000,
    "v5_commonword": 1500,
    "v5_pii_free": 3000,
}

EAST_ASIAN_ORIGINS = frozenset({"cn", "kr"})

# Origin-consistent metadata for invented persons and news/bio prose
ORIGIN_COUNTRIES = {
    "az": ["Azərbaycan", "Azərbaycan Respublikası"],
    "ru": ["Rusiya", "Ukrayna", "Belarus"],
    "tr": ["Türkiyə", "Türkiyə Respublikası"],
    "ir": ["İran", "İran İslam Respublikası"],
    "ar": ["Misir", "Səudiyyə Ərəbistanı", "İordaniya", "BƏƏ", "Qətər", "Mərakeş"],
    "ge": ["Gürcüstan"],
    "en": ["Böyük Britaniya", "Kanada", "Avstraliya", "İrlandiya"],
    "us": ["ABŞ", "Birləşmiş Ştatlar"],
    "de": ["Almaniya", "Avstriya", "İsveçrə"],
    "fr": ["Fransa", "Belçika"],
    "it": ["İtaliya"],
    "es": ["İspaniya", "Argentina", "Meksika", "Çili"],
    "cn": ["Çin", "Çin Xalq Respublikası"],
    "kr": ["Cənubi Koreya", "Koreya Respublikası"],
    "jp": ["Yaponiya"],
    "in": ["Hindistan"],
    "other": ["Polşa", "Macarıstan", "Çexiya", "Norveç", "İsveç", "Niderland", "Yunanıstan", "Qazaxıstan", "Özbəkistan"],
}

ORIGIN_CITIES = {
    "az": ["Bakı", "Gəncə", "Sumqayıt", "Şəki", "Lənkəran", "Naxçıvan", "Quba", "Şuşa", "Mingəçevir", "Şamaxı", "Qəbələ", "Qazax"],
    "ru": ["Moskva", "Sankt-Peterburq", "Kazan", "Novosibirsk", "Kiyev", "Minsk"],
    "tr": ["Ankara", "İstanbul", "İzmir", "Bursa", "Antalya", "Trabzon"],
    "ir": ["Tehran", "Təbriz", "İsfahan", "Şiraz", "Məşhəd"],
    "ar": ["Qahirə", "Ər-Riyad", "Amman", "Doha", "Rabat", "Beyrut"],
    "ge": ["Tbilisi", "Batumi", "Kutaisi", "Rustavi"],
    "en": ["London", "Mançester", "Edinburq", "Toronto", "Sidney", "Dublin"],
    "us": ["Vaşinqton", "Nyu-York", "Çikaqo", "Boston", "Los-Anceles", "San-Fransisko"],
    "de": ["Berlin", "Münhen", "Frankfurt", "Hamburq", "Vyana", "Sürix"],
    "fr": ["Paris", "Lion", "Marsel", "Brüssel", "Strasburq"],
    "it": ["Roma", "Milan", "Florensiya", "Neapol", "Turin"],
    "es": ["Madrid", "Barselona", "Buenos-Ayres", "Mexiko", "Sevilya"],
    "cn": ["Pekin", "Şanxay", "Quançjou", "Şencen"],
    "kr": ["Seul", "Busan", "İnçon", "Tequ"],
    "jp": ["Tokio", "Osaka", "Kioto", "Yokohama"],
    "in": ["Yeni Dehli", "Mumbay", "Benqaluru", "Kəlkətə"],
    "other": ["Varşava", "Budapeşt", "Praqa", "Oslo", "Stokholm", "Amsterdam", "Afina", "Astana", "Daşkənd"],
}

ORIGIN_SCRIPT_TAG = {
    "ru": "rus.", "en": "ing.", "us": "ing.", "de": "alm.", "fr": "fr.",
    "it": "it.", "es": "isp.", "tr": "türk.", "other": "orij.",
}

RU_PATRONYMIC_M = [
    "Aleksandroviç", "Sergeyeviç", "Vladimiroviç", "Nikolayeviç", "İvanoviç",
    "Mixayloviç", "Andreyevic", "Alekseyeviç", "Dmitriyeviç", "Pavloviç",
    "Viktoroviç", "Yuryeviç", "Petrovic", "Leonardoviç", "Anatolyeviç",
]
RU_PATRONYMIC_F = [
    "Aleksandrovna", "Sergeyevna", "Vladimirovna", "Nikolayevna", "İvanovna",
    "Mixaylovna", "Andreyevna", "Alekseyevna", "Dmitriyevna", "Pavlovna",
    "Viktorovna", "Yuryevna", "Petrovna", "Leonardovna", "Anatolyevna",
]

AR_NASAB_FATHERS = [
    "Abbas", "Əli", "Ömər", "Məhəmməd", "Həsən", "Hüseyn", "Zeyd", "Səid",
    "Xalid", "Malik", "Yusif", "İbrahim", "Salman", "Mənsur", "Cəfər", "Nasir",
]

EU_PARTICLES_BY_ORIGIN = {
    "de": ["fon", "fon der"],
    "fr": ["de"],
    "it": ["di"],
    "es": ["de", "dos"],
    "other": ["van", "de"],
}


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def last_vowel_az(word: str) -> str:
    for ch in reversed(az_lower(word)):
        if ch in VOWELS:
            return ch
    return "a"


def inflect_az(word: str, case: str) -> str:
    """Inflect an Azerbaijani-spelled title-case name word (supports nom/dat/gen/acc/loc/abl/com)."""
    if case == "nom" or not word:
        return word
    if case == "com":
        lv = last_vowel_az(word)
        vf = az_lower(word[-1]) in VOWELS
        back = lv in BACK_VOWELS
        return word + ("y" if vf else "") + ("la" if back else "lə")
    # Guard against Python .lower() bug on İ in _base_inflect by handling last-vowel harmony cleanly
    lv = last_vowel_az(word)
    vf = az_lower(word[-1]) in VOWELS
    back = lv in BACK_VOWELS
    if case == "dat":
        return word + ("y" if vf else "") + ("a" if back else "ə")
    narrow = {"a": "ı", "ı": "ı", "e": "i", "ə": "i", "i": "i", "o": "u", "u": "u", "ö": "ü", "ü": "ü"}[lv]
    if case == "gen":
        return word + ("n" if vf else "") + narrow + "n"
    if case == "acc":
        return word + ("n" if vf else "") + narrow
    if case == "loc":
        return word + "d" + ("a" if back else "ə")
    if case == "abl":
        return word + "d" + ("an" if back else "ən")
    return _base_inflect(word, case)


def inflect_patronymic_az(pat: str, case: str) -> str:
    """Inflect an Azerbaijani `X oğlu` / `X qızı` patronymic."""
    if case == "nom" or not pat:
        return pat
    toks = pat.split()
    if len(toks) == 2 and toks[1] in ("oğlu", "qızı"):
        if case == "com":
            return f"{toks[0]} {toks[1]}yla"
        return f"{toks[0]} {_base_inflect_oglu(toks[1], case)}"
    return inflect_az(pat, case)


def female_surname_az(base: str) -> str:
    """Derive female surname from male base form per spec rules."""
    low = az_lower(base)
    if low.endswith(("ov", "ev")):
        return base + "a"
    if low.endswith("skiy"):
        return base[:-2] + "aya"
    if low.endswith("ski"):
        return base[:-1] + "aya"
    return base


def has_cjk(s: str) -> bool:
    for ch in s:
        cp = ord(ch)
        if (0x4E00 <= cp <= 0x9FFF) or (0x3040 <= cp <= 0x30FF) or (0xAC00 <= cp <= 0xD7AF):
            return True
    return False


# ---------------------------------------------------------------------------
# SpanBuilder with spans, initials, and hard_negatives
# ---------------------------------------------------------------------------

class SpanBuilder:
    def __init__(self) -> None:
        self.parts: list[str] = []
        self.spans: list[dict] = []
        self.initials: list[dict] = []
        self.hard_negatives: list[dict] = []
        self.pos = 0

    def txt(self, s: str) -> "SpanBuilder":
        s = nfc(s)
        self.parts.append(s)
        self.pos += len(s)
        return self

    def ent(self, s: str, label: str) -> "SpanBuilder":
        s = nfc(s).strip()
        if not s:
            return self
        start = self.pos
        self.parts.append(s)
        self.pos += len(s)
        self.spans.append({
            "start": start, "end": self.pos, "label": label, "text": s,
            "neg": None, "mark": None,
        })
        return self

    def ini(self, ch: str) -> "SpanBuilder":
        ch = nfc(ch)
        assert len(ch) == 1 and ch.isalpha(), f"Bad initial: {ch!r}"
        start = self.pos
        self.parts.append(ch)
        self.pos += 1
        self.initials.append({
            "start": start, "end": self.pos, "label": "GIVENNAME_INITIAL", "text": ch,
        })
        return self

    def hn(self, s: str, neg: str) -> "SpanBuilder":
        s = nfc(s).strip()
        if not s:
            return self
        start = self.pos
        self.parts.append(s)
        self.pos += len(s)
        self.hard_negatives.append({
            "start": start, "end": self.pos, "neg": neg, "text": s,
        })
        return self

    def build(self) -> tuple[str, list[dict], list[dict], list[dict]]:
        text = "".join(self.parts)
        return text, self.spans, self.initials, self.hard_negatives


def apply_random_case(
    rng: random.Random,
    text: str,
    spans: list[dict],
    initials: list[dict],
    hard_negatives: list[dict],
) -> tuple[str, list[dict], list[dict], list[dict], str]:
    """Apply 8% upper, 6% lower, 86% orig case augmentation using Azerbaijani-aware mapping."""
    r = rng.random()
    if r < 0.08:
        t2 = nfc(az_upper(text))
        mode = "upper"
    elif r < 0.14:
        t2 = nfc(az_lower(text))
        mode = "lower"
    else:
        return text, spans, initials, hard_negatives, "orig"
    if len(t2) != len(text):
        return text, spans, initials, hard_negatives, "orig"
    sp2 = [{**sp, "text": t2[sp["start"]:sp["end"]]} for sp in spans]
    ini2 = [{**i, "text": t2[i["start"]:i["end"]]} for i in initials]
    hn2 = [{**h, "text": t2[h["start"]:h["end"]]} for h in hard_negatives]
    return t2, sp2, ini2, hn2, mode


# ---------------------------------------------------------------------------
# NameBankV5: loads data/names_v5/*.csv
# ---------------------------------------------------------------------------

class NameBankV5:
    def __init__(self, names_dir: Path) -> None:
        self.az_given_m: list[str] = []
        self.az_given_f: list[str] = []
        self.az_given_all: list[str] = []
        self.az_surnames: list[str] = []

        self.fg_by_origin: dict[str, dict[str, list[str]]] = defaultdict(lambda: {"m": [], "f": [], "u": []})
        self.fs_by_origin: dict[str, list[str]] = defaultdict(list)
        self.fg_all: list[tuple[str, str, str, str]] = []  # (name, gender, origin, native)
        self.fs_all: list[tuple[str, str, str]] = []       # (name, origin, native)

        self.pub_az: list[dict] = []
        self.pub_foreign: list[dict] = []
        self.pub_az_hist: list[dict] = []
        self.pub_foreign_hist: list[dict] = []
        self.pub_az_contemp: list[dict] = []
        self.pub_foreign_contemp: list[dict] = []
        self.pub_all: list[dict] = []

        self.eponyms: list[dict] = []
        self.eponyms_by_type: dict[str, list[dict]] = defaultdict(list)
        self.eponyms_with_person: list[tuple[dict, dict]] = []  # (eponym_row, matching public_figure)

        self._load(names_dir)

    def _load(self, d: Path) -> None:
        with (d / "az_given.csv").open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                nm = nfc(r["name"])
                g = r["gender"]
                self.az_given_all.append(nm)
                if g == "m":
                    self.az_given_m.append(nm)
                elif g == "f":
                    self.az_given_f.append(nm)
                else:
                    self.az_given_m.append(nm)
                    self.az_given_f.append(nm)

        with (d / "az_surnames.csv").open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                self.az_surnames.append(nfc(r["name"]))

        with (d / "foreign_given.csv").open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                nm, g, o, nat = nfc(r["name"]), r["gender"] or "u", r["origin"] or "other", nfc(r["native"])
                self.fg_all.append((nm, g, o, nat))
                self.fg_by_origin[o][g if g in ("m", "f") else "u"].append(nm)

        with (d / "foreign_surnames.csv").open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                nm, o, nat = nfc(r["name"]), r["origin"] or "other", nfc(r["native"])
                self.fs_all.append((nm, o, nat))
                self.fs_by_origin[o].append(nm)

        pub_by_lower_key: dict[str, dict] = {}
        with (d / "public_figures.csv").open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                row = {k: nfc(v) for k, v in r.items()}
                self.pub_all.append(row)
                is_az = row["origin"] == "az"
                by = int(row["birth_year"]) if row["birth_year"].lstrip("-").isdigit() else 1950
                is_hist = bool(row["death_year"]) and (int(row["death_year"]) < 1970 if row["death_year"].lstrip("-").isdigit() else False) or by < 1910
                if is_az:
                    self.pub_az.append(row)
                    (self.pub_az_hist if is_hist else self.pub_az_contemp).append(row)
                else:
                    self.pub_foreign.append(row)
                    (self.pub_foreign_hist if is_hist else self.pub_foreign_contemp).append(row)
                # Index for matching eponyms
                for key in (row["full_name"], row["surname"], row["given"]):
                    if key:
                        pub_by_lower_key.setdefault(az_lower(key), row)

        with (d / "eponyms.csv").open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                row = {k: nfc(v) for k, v in r.items()}
                self.eponyms.append(row)
                self.eponyms_by_type[row["type"]].append(row)
                pp_low = az_lower(row["person_part"])
                pf = pub_by_lower_key.get(pp_low)
                if pf is None and " " in pp_low:
                    pf = pub_by_lower_key.get(pp_low.split()[-1])
                if pf is not None:
                    self.eponyms_with_person.append((row, pf))

        # Origins that have both given and surname pools
        self.valid_foreign_origins = [
            o for o in sorted(self.fg_by_origin)
            if self.fs_by_origin.get(o) and (self.fg_by_origin[o]["m"] or self.fg_by_origin[o]["f"] or self.fg_by_origin[o]["u"])
        ]

    def sample_az_person(self, rng: random.Random, use_common_word_given: bool = False) -> dict:
        if use_common_word_given:
            g, gd = rng.choice(COMMON_WORD_GIVEN)
            female = (gd == "f") or (gd == "u" and rng.random() < 0.5)
        else:
            female = rng.random() < 0.45
            pool = self.az_given_f if female else self.az_given_m
            g = rng.choice(pool)
        sur_base = rng.choice(self.az_surnames)
        sur = female_surname_az(sur_base) if female else sur_base
        father = rng.choice(self.az_given_m)
        pat = f"{father} {'qızı' if female else 'oğlu'}"
        return {
            "given": g, "surname": sur, "patronymic": pat,
            "gender": "f" if female else "m", "origin": "az",
            "native": "", "role": "", "birth_year": "", "death_year": "",
            "is_public": False, "particle": "", "east_asian": False,
        }

    def sample_foreign_person(self, rng: random.Random, origin: str | None = None) -> dict:
        o = origin if (origin and origin in self.valid_foreign_origins) else rng.choice(self.valid_foreign_origins)
        female = rng.random() < 0.40
        gpool = self.fg_by_origin[o]["f" if female else "m"] or self.fg_by_origin[o]["u"] or self.fg_by_origin[o]["m"]
        g = rng.choice(gpool)
        sur_base = rng.choice(self.fs_by_origin[o])
        sur = female_surname_az(sur_base) if (female and o in ("ru", "other")) else sur_base
        pat = ""
        if o == "ru" and rng.random() < 0.45:
            pat = rng.choice(RU_PATRONYMIC_F if female else RU_PATRONYMIC_M)
        elif o == "ar" and rng.random() < 0.30 and not az_lower(sur).startswith("ibn"):
            pat = f"{rng.choice(['ibn', 'bin'])} {rng.choice(AR_NASAB_FATHERS)}"
        particle = ""
        if o in EU_PARTICLES_BY_ORIGIN and rng.random() < 0.12 and " " not in sur:
            particle = rng.choice(EU_PARTICLES_BY_ORIGIN[o])
        return {
            "given": g, "surname": sur, "patronymic": pat,
            "gender": "f" if female else "m", "origin": o,
            "native": "", "role": "", "birth_year": "", "death_year": "",
            "is_public": False, "particle": particle,
            "east_asian": o in EAST_ASIAN_ORIGINS,
        }

    def sample_public_figure(self, rng: random.Random, origin_kind: str = "any", historical: bool | None = None) -> dict:
        if origin_kind == "az":
            pool = self.pub_az_hist if historical is True else (self.pub_az_contemp if historical is False else self.pub_az)
        elif origin_kind == "foreign":
            pool = self.pub_foreign_hist if historical is True else (self.pub_foreign_contemp if historical is False else self.pub_foreign)
        else:
            if historical is True:
                pool = self.pub_az_hist + self.pub_foreign_hist
            elif historical is False:
                pool = self.pub_az_contemp + self.pub_foreign_contemp
            else:
                pool = self.pub_all
        if not pool:
            pool = self.pub_all
        row = rng.choice(pool)
        # Detect particle if present in full_name
        particle = ""
        fn_low = az_lower(row["full_name"])
        for p in ("fon der", "fon", "van", "de", "di", "dos"):
            if f" {p} " in fn_low:
                particle = p
                break
        return {
            "given": row["given"],
            "surname": row["surname"],
            "patronymic": row["patronymic"],
            "gender": row["gender"] or "m",
            "origin": row["origin"] or "other",
            "native": row["native"],
            "role": row["role"],
            "birth_year": row["birth_year"],
            "death_year": row["death_year"],
            "is_public": True,
            "particle": particle,
            "east_asian": row["origin"] in EAST_ASIAN_ORIGINS,
        }


# ---------------------------------------------------------------------------
# Person emission helpers
# ---------------------------------------------------------------------------

def emit_person(
    b: SpanBuilder,
    p: dict,
    case: str = "nom",
    style: str = "full",
    rng: random.Random | None = None,
) -> None:
    """Emit a person mention into SpanBuilder with exact labelling rules."""
    g, s, pat = p["given"], p["surname"], p["patronymic"]
    particle = p.get("particle", "")
    ea = p.get("east_asian", False)

    if style == "surname_only" and s:
        if particle:
            b.txt(particle + " ")
        b.ent(inflect_az(s, case), "SURNAME")
        return

    if style == "given_only" and g:
        b.ent(inflect_az(g, case), "GIVENNAME")
        return

    if style == "initial_surname" and g and s:
        ch = g[0]
        if ch.isalpha():
            b.ini(ch).txt(".")
            if rng and rng.random() < 0.45:
                b.txt(" ")
            if pat and rng and rng.random() < 0.30 and pat[0].isalpha():
                # Patronymic initial is NOT recorded in initials (spec rule 6)
                b.txt(pat[0] + ".")
                if rng.random() < 0.4:
                    b.txt(" ")
            if particle:
                b.txt(particle + " ")
            b.ent(inflect_az(s, case), "SURNAME")
            return

    if style == "ref_line" and g and s:
        # e.g. "Abayev V. İ." -> SURNAME + space + GIVENNAME_INITIAL + "." [+ space + pat_init + "."]
        b.ent(s, "SURNAME").txt(" ")
        if g[0].isalpha():
            b.ini(g[0]).txt(".")
        if pat and pat[0].isalpha():
            b.txt(" " + pat[0] + ".")
        return

    if style == "full_patronymic" and g and s and pat:
        if p["origin"] == "ru":
            b.ent(g, "GIVENNAME").txt(" ").ent(pat, "PATRONYMIC").txt(" ")
            b.ent(inflect_az(s, case), "SURNAME")
        else:
            b.ent(g, "GIVENNAME").txt(" ").ent(s, "SURNAME").txt(" ")
            b.ent(inflect_patronymic_az(pat, case), "PATRONYMIC")
        return

    if style == "ar_nasab" and g and pat:
        b.ent(g, "GIVENNAME").txt(" ").ent(inflect_az(pat, case), "PATRONYMIC")
        return

    # Default: full name
    if g and s:
        if ea:
            b.ent(s, "SURNAME").txt(" ").ent(inflect_az(g, case), "GIVENNAME")
        else:
            b.ent(g, "GIVENNAME").txt(" ")
            if particle:
                b.txt(particle + " ")
            b.ent(inflect_az(s, case), "SURNAME")
    elif g:
        b.ent(inflect_az(g, case), "GIVENNAME")
    elif s:
        b.ent(inflect_az(s, case), "SURNAME")


def emit_native_paren(b: SpanBuilder, p: dict) -> None:
    """Emit original-script parenthetical `(rus. Пётр Андреевич Вяземский)` with labels (never inflected)."""
    nat = p.get("native", "").strip()
    if not nat or has_cjk(nat) or " " not in nat:
        return
    tag = ORIGIN_SCRIPT_TAG.get(p["origin"], "orij.")
    toks = nat.split()
    if len(toks) < 2 or len(toks) > 4:
        return
    # Skip if tokens contain weird punctuation
    if any(not re.fullmatch(r"[\w'-]+", t, re.U) for t in toks):
        return
    b.txt(f" ({tag} ")
    if len(toks) == 2:
        b.ent(toks[0], "GIVENNAME").txt(" ").ent(toks[1], "SURNAME")
    elif len(toks) == 3 and p["origin"] == "ru":
        b.ent(toks[0], "GIVENNAME").txt(" ").ent(toks[1], "PATRONYMIC").txt(" ").ent(toks[2], "SURNAME")
    else:
        # Handle particles in native form (e.g., von, van, de, der)
        b.ent(toks[0], "GIVENNAME")
        mid = toks[1:-1]
        for m in mid:
            if m.lower() in ("von", "van", "de", "di", "der", "da", "dos", "la", "le"):
                b.txt(" " + m)
            else:
                b.txt(" ").ent(m, "GIVENNAME")
        b.txt(" ").ent(toks[-1], "SURNAME")
    b.txt(")")


def emit_contact_footer(b: SpanBuilder, rng: random.Random, p: dict) -> None:
    """Append press-office phone and/or author e-mail (labelled per POLICY['owner'])."""
    kind = rng.choice(["phone", "email", "both"])
    phone = V.format_phone(
        V.gen_mobile(rng) if rng.random() < 0.7 else V.gen_landline(rng),
        rng.choice(["intl_space", "intl_dash", "natl_space", "natl_dash"]),
        land=False,
    ) if rng.random() < 0.7 else V.format_phone(V.gen_landline(rng), rng.choice(["paren", "natl_space", "intl_space"]), land=True)
    slug = rng.choice(["press", "media", "info", "redaksiya", "elaqe", "xeber", "ofis", "katiblik"])
    if p["given"] and p["surname"] and rng.random() < 0.55:
        email = V.gen_email(rng, p["given"].split()[0], p["surname"].split()[-1])
    else:
        email = V.gen_org_email(rng, slug)

    prefixes_both = [
        "\nMətbuat xidməti ilə əlaqə: ", "\nƏlaqə məlumatları: ", "\nRedaksiya ilə əlaqə: ",
        " Əlavə sorğular üçün: ", " Müraciət üçün əlaqə: ",
    ]
    if kind == "phone":
        lbl = rng.choice(["Tel.: ", "Əlaqə nömrəsi: ", "Mətbuat xidmətinin telefonu: ", "Qaynar xətt: "])
        b.txt(rng.choice([" ", "\n"]) + lbl).ent(phone, "TELEPHONENUM").txt(".")
    elif kind == "email":
        lbl = rng.choice(["E-poçt: ", "Müəlliflə əlaqə: ", "Elektron ünvan: ", "Sorğular üçün poçt: "])
        b.txt(rng.choice([" ", "\n"]) + lbl).ent(email, "EMAIL").txt(".")
    else:
        b.txt(rng.choice(prefixes_both)).ent(phone, "TELEPHONENUM").txt(", ").ent(email, "EMAIL").txt(".")


# ---------------------------------------------------------------------------
# Shared clause pools for rich compositional variety (>= 300 skeletons/family)
# ---------------------------------------------------------------------------

OPENING_TIMES = [
    "Bu gün", "Dünən", "Həftənin əvvəlində", "Son iclasda", "Ötən gün",
    "Rəsmi məlumata görə,", "Yayılan açıqlamaya əsasən,", "Mətbuat konfransında",
    "Zirvə toplantısı çərçivəsində", "İkitərəfli görüş zamanı", "Rəsmi səfər çərçivəsində",
    "Beynəlxalq forumda", "Parlamentin plenar iclasında", "Nazirlər Kabinetinin toplantısında",
    "Diplomatik mənbələrin məlumatına görə,", "Regional konfransın açılışında",
    "Xüsusi brifinqdə", "İllik hesabat tədbirində", "Dövlət televiziyasına müsahibədə",
    "Rəsmi bəyanatda",
]

REPORTING_VERBS = [
    "bildirib ki,", "qeyd edib ki,", "vurğulayıb ki,", "açıqlayıb ki,",
    "bəyan edib ki,", "söyləyib ki,", "diqqətə çatdırıb ki,", "xüsusi olaraq qeyd edib ki,",
    "jurnalistlərə açıqlamasında deyib ki,", "çıxışı zamanı bildirib ki,",
    "rəsmi açıqlamasında vurğulayıb ki,", "sözlərinə əlavə edib ki,",
]

POLICY_CLAUSES = [
    "iki ölkə arasında ticarət dövriyyəsinin artırılması əsas prioritetdir.",
    "enerji təhlükəsizliyi üzrə yeni sazişlər növbəti rübdə imzalanacaq.",
    "nəqliyyat dəhlizlərinin genişləndirilməsi regional sabitliyə töhfə verir.",
    "rəqəmsal infrastrukturun modernləşdirilməsi üzrə birgə işçi qrupu yaradılıb.",
    "təhsil və elm sahəsində mübadilə proqramları genişləndiriləcək.",
    "yaşıl enerji layihələrinə beynəlxalq sərmayələrin cəlb edilməsi sürətlənib.",
    "kənd təsərrüfatı məhsullarının ixracı üçün yeni logistika mərkəzləri qurulur.",
    "regional əməkdaşlıq formatlarının effektivliyi daha da yüksəldilməlidir.",
    "sərhəd-keçid məntəqələrində elektron gömrük prosedurları sadələşdiriləcək.",
    "mədəni əlaqələrin möhkəmləndirilməsi qarşılıqlı anlaşmanı gücləndirir.",
    "turizm axınının bərpası üçün birbaşa aviareyslərin sayı artırılır.",
    "iqlim dəyişikliyi ilə mübarizə üzrə maliyyə mexanizmləri yenilənməlidir.",
    "kiçik və orta sahibkarlığa güzəştli kredit dəstəyi davam etdiriləcək.",
    "su ehtiyatlarının səmərəli idarə olunması strateji əhəmiyyət daşıyır.",
    "sənaye parklarında yüksək texnologiyalı istehsal sahələri açılır.",
    "dövlət xidmətlərinin tam elektronlaşdırılması üzrə mərhələli plan icra olunur.",
    "beynəlxalq hüququn norma və prinsiplərinə hörmət daimi şərtdir.",
    "maliyyə bazarlarında şəffaflığın artırılması investisiya mühitini yaxşılaşdırır.",
]

PUBLIC_CLOSINGS = [
    "Görüşün sonunda tərəflər birgə bəyannamə imzalayıblar.",
    "Danışıqların növbəti mərhələsi gələn ay davam etdiriləcək.",
    "Tədbirdə diplomatik korpusun nümayəndələri və ekspertlər iştirak ediblər.",
    "Müzakirələr konstruktiv və işgüzar şəraitdə keçib.",
    "Səfər proqramı çərçivəsində bir sıra sənədlərin imzalanması nəzərdə tutulur.",
    "İclasın yekunlarına dair rəsmi protokol qəbul edilib.",
    "Tərəflər gələcək əməkdaşlıq istiqamətləri barədə fikir mübadiləsi aparıblar.",
    "Məsələ ilə bağlı yaradılmış komissiya yaxın həftələrdə hesabat təqdim edəcək.",
    "Bəyanat mətbuat xidməti tərəfindən rəsmi internet səhifəsində dərc olunub.",
    "Qəbul edilən qərarların icrasına nəzarət mexanizmi müəyyənləşdirilib.",
    "Regional mediada bu görüş geniş rezonans doğurub.",
    "Ekspertlər razılaşmanı strateji tərəfdaşlıq baxımından mühüm addım sayırlar.",
]

TITLES_HEAD_NOM = [
    "Prezident", "baş nazir", "xarici işlər naziri", "iqtisadiyyat naziri",
    "müdafiə naziri", "təhsil naziri", "səfir", "deputat", "millət vəkili",
    "mer", "icra başçısı", "lider", "kansler", "nazir",
]
TITLES_HEAD_POSS = [
    "Prezidenti", "baş naziri", "xarici işlər naziri", "səfiri",
    "lideri", "kansleri", "meri", "naziri", "deputatı",
]

NEWS_PEOPLE_PROFESSIONS = [
    "müəllim", "həkim", "alim", "jurnalist", "rejissor", "bəstəkar",
    "rəssam", "yazıçı", "şair", "idmançı", "məşqçi", "şahmatçı",
    "güləşçi", "cüdoçu", "futbolçu", "memar", "mühəndis", "proqramçı",
    "iqtisadçı", "hüquqşünas", "dirijor", "skripkaçı", "fotoqraf", "tərcüməçi",
    "sahibkar", "tədqiqatçı", "bioloq", "fizik", "kimyaçı", "tarixçi",
]

PEOPLE_EVENTS = [
    "beynəlxalq müsabiqədə qızıl medal qazanıb",
    "yeni tədqiqat layihəsini elmi ictimaiyyətə təqdim edib",
    "fərdi sərgisinin açılışında çıxış edib",
    "filarmoniya səhnəsində solo konsert proqramı ilə çıxış edib",
    "yerli universitetdə ustad dərsi keçib",
    "yeni kitabının təqdimat mərasimində oxucularla görüşüb",
    "regional innovasiya forumunda əsas məruzəçi olub",
    "yüksək nəticə göstərərək final mərhələsinə vəsiqə qazanıb",
    "tibb konfransında yeni müalicə üsulu barədə məruzə edib",
    "müasir memarlıq layihəsinə görə xüsusi mükafata layiq görülüb",
    "gənc istedadlar üçün təlim proqramına rəhbərlik edəcək",
    "bədii filmin premyerasında tamaşaçıların suallarını cavablandırıb",
    "respublika olimpiadasının münsiflər heyətinə sədrlik edib",
    "texnologiya startapının yeni mərhələsini elan edib",
    "beynəlxalq elmi jurnalda məqaləsi dərc olunub",
    "yeni təyinatla qurumun rəhbərliyinə gətirilib",
]

PEOPLE_QUOTES = [
    "Bu uğur bütün komandanın birgə əməyinin nəticəsidir.",
    "Gənclərin bu sahəyə marağının artması bizi çox sevindirir.",
    "Növbəti mövsümdə daha yüksək nəticələr hədəfləyirik.",
    "Layihə üzərində iki ildən artıqdır ki, fasiləsiz çalışırıq.",
    "Beynəlxalq təcrübənin yerli mühitə tətbiqi mühüm səmərə verir.",
    "İzləyicilərin və oxucuların dəstəyi bizə böyük ruh verir.",
    "Yeni texnologiyalar yaradıcılıq imkanlarını xeyli genişləndirir.",
    "Təhsil və davamlı öyrənmə hər bir peşənin əsasıdır.",
    "Qarşıdakı aylarda bölgələrdə də silsilə tədbirlər keçirəcəyik.",
    "Bu nəticə uzunmüddətli hazırlıq prosesinin bəhrəsidir.",
]

BIO_FIELDS = [
    "ədəbiyyat", "tarix", "fizika", "riyaziyyat", "kimya", "musiqi",
    "təsviri sənət", "memarlıq", "fəlsəfə", "hüquq", "tibb", "iqtisadiyyat",
    "dilçilik", "şərqşünaslıq", "kino sənəti", "teatr", "astronomiya", "biologiya",
]

BIO_ACHIEVEMENTS = [
    "bir sıra fundamental monoqrafiyaların və dərs vəsaitlərinin müəllifidir.",
    "yaradıcılığında klassik ənənələrlə müasir üslubu birləşdirib.",
    "ölkənin elmi və mədəni həyatında mühüm rol oynayıb.",
    "əsərləri bir neçə xarici dilə tərcümə olunub və nəşr edilib.",
    "müxtəlif illərdə aparıcı ali məktəblərdə pedaqoji fəaliyyətlə məşğul olub.",
    "beynəlxalq simpozium və konqreslərdə məruzələrlə çıxış edib.",
    "bir çox gənc mütəxəssisin yetişməsində bilavasitə iştirak edib.",
    "milli məktəbin formalaşmasına əhəmiyyətli töhfələr verib.",
    "çoxsaylı elmi məqalələri nüfuzlu dövri nəşrlərdə işıq üzü görüb.",
    "yaradıcılıq fəaliyyətinə görə yüksək fəxri adlara layiq görülüb.",
]

REF_BOOK_TITLES = [
    "Azərbaycan ədəbiyyatı tarixi", "Şərq fəlsəfəsi oçerkləri", "Dilçilik məsələləri",
    "Osetin dilinin qrammatikası", "Qafqaz tarixindən səhifələr", "Müasir iqtisadi nəzəriyyə",
    "Klassik musiqi formaları", "Tarixi coğrafiya araşdırmaları", "Riyazi analiz kursu",
    "Türk dillərinin müqayisəli fonetikası", "Orta əsrlər diplomatiyası", "Şəhərsalma əsasları",
    "Fiziki kimya məsələləri", "Avropa ədəbiyyatı antologiyası", "Mənbəşünaslıq problemləri",
]

REF_PUBLISHERS = [
    "Bakı: Elm", "Bakı: Şərq-Qərb", "Bakı: Azərnəşr", "Bakı: Təhsil",
    "Moskva: Nauka", "Ankara: TTK", "İstanbul: Dergah", "London: OUP",
    "Paris: Gallimard", "Berlin: Springer",
]

HIST_ORDINALS = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XII", "XIV", "XVI"]
HIST_RULER_TITLES_PRE = ["Şah", "Sultan", "Xan", "Kral", "İmperator", "Çar", "Əmir", "Knyaz"]
HIST_RULER_TITLES_POST = ["xan", "şah", "bəy", "paşa", "ağa"]
HIST_HONORIFICS_PRE = ["Mirzə", "Molla", "Seyid", "Şeyx", "Hacı", "Kərbəlayi", "Məşədi"]
HIST_CENTURIES = ["XII", "XIII", "XIV", "XV", "XVI", "XVII", "XVIII", "XIX"]
HIST_EVENTS = [
    "dövründə mərkəzi hakimiyyət möhkəmləndirilib və yeni inzibati islahatlar aparılıb.",
    "tərəfindən mühüm ticarət yollarının təhlükəsizliyi təmin olunub.",
    "hakimiyyəti illərində elm və mədəniyyət xadimlərinə geniş himayə göstərilib.",
    "qonşu dövlətlərlə diplomatik yazışmalar aparıb və sülh müqaviləsi bağlayıb.",
    "dövrünün salnamələrində müdrik siyasəti və hərbi bacarığı ilə yadda qalıb.",
    "sarayında şairlər, alimlər və memarlar toplaşaraq böyük əsərlər yaradıblar.",
    "vergi sistemini tənzimləyərək şəhər sənətkarlığının inkişafına təkan verib.",
    "tarixi mənbələrdə dövrün görkəmli şəxsiyyətlərindən biri kimi xatırlanır.",
    "hərbi yürüşlərdən sonra strateji qalaların bərpasına əmr verib.",
    "mədəni irsin qorunması və kitabxanaların zənginləşdirilməsi üçün fərman imzalayıb.",
]

MYTH_RELIGIOUS_FIGURES = [
    "Zərdüşt", "Prometey", "Axilles", "Odissey", "Herakl", "İbrahim", "Musa", "Süleyman",
    "Davud", "Yusif", "Nuh", "Adəm", "Məryəm", "İsa", "Ləman", "Dədə Qorqud",
    "Koroğlu", "Qazan", "Bamsı Beyrək", "Tural", "Fərhad", "Məcnun", "Leyli", "Şirin",
    "Xosrov", "Rüstəm", "Söhrab", "Siyavuş", "Gəlincik", "Tomris",
]

EPONYM_CONTEXTS_TOPONYM = [
    "{ep} ərazisində yol örtüyünün yenilənməsi işləri yekunlaşmaq üzrədir.",
    "Səhər saatlarında {ep} istiqamətində nəqliyyatın hərəkətində qısamüddətli sıxlıq müşahidə olunub.",
    "{ep} boyunca yeni piyada zolaqları və işıqlandırma dirəkləri quraşdırılıb.",
    "Şəhər icra strukturu {ep} yaxınlığında yeni yaşıllıq zolağının salınacağını açıqlayıb.",
    "İctimai nəqliyyatın yeni marşrut xətti {ep} üzərindən keçərək mərkəzə birləşir.",
    "{ep} ətrafında kommunal xətlərin təmiri ilə bağlı hərəkət sxemi müvəqqəti dəyişdirilib.",
    "Həftəsonu {ep} ərazisində kitab yarmarkası və açıq hava sərgisi təşkil ediləcək.",
    "Yeni velosiped yolu layihəsinin birinci mərhələsi {ep} hissəsini əhatə edir.",
    "{ep} istiqamətində yeraltı piyada keçidində əsaslı təmir başa çatıb.",
    "Mağaza və ofis binalarının yerləşdiyi {ep} şəhərin ən işlək nöqtələrindən biridir.",
    "Hava şəraiti ilə əlaqədar {ep} ərazisində yağış sularının axıdılması sistemi yoxlanılıb.",
    "Turistlər üçün hazırlanan yeni bələdçi xəritəsində {ep} əsas məkanlar sırasındadır.",
]

EPONYM_CONTEXTS_ORG = [
    "{ep} binasında beynəlxalq elmi konfransın açılış mərasimi keçirilib.",
    "{ep} yeni tədris ili üçün qəbul qaydalarını və proqram cədvəlini dərc edib.",
    "{ep} tərəfindən təşkil olunan sərgi ayın sonuna qədər ziyarətçilər üçün açıq olacaq.",
    "{ep} fondunda saxlanılan nadir nəşrlərin rəqəmsallaşdırılması davam etdirilir.",
    "Bu həftə {ep} səhnəsində klassik musiqi axşamı təqdim olunacaq.",
    "{ep} rəhbərliyi texniki bazanın yenilənməsi üzrə tender elan edib.",
    "{ep} beynəlxalq tərəfdaş qurumlarla əməkdaşlıq memorandumu imzalayıb.",
    "{ep} əməkdaşları regional monitorinq proqramının yekunlarını müzakirə ediblər.",
    "Hər il minlərlə ziyarətçi {ep} ekspozisiyası ilə tanış olur.",
    "{ep} tərəfindən elan edilən qrant müsabiqəsinə müraciətlərin qəbulu başlayıb.",
    "{ep} mütəxəssisləri yeni laboratoriya avadanlıqlarını sınaqdan keçiriblər.",
    "{ep} kollektivi illik hesabat iclasında gələcək planları təsdiqləyib.",
]

EPONYM_CONTEXTS_WORK = [
    "Teatr mövsümünün açılışında {ep} yeni quruluşda tamaşaçılara təqdim edilib.",
    "Ədəbiyyatşünaslar {ep} üzərində aparılan yeni mətnşünaslıq araşdırmalarını müzakirə ediblər.",
    "Məktəb proqramında {ep} əsas klassik nümunələrdən biri kimi tədris olunur.",
    "Mədəniyyət kanalında {ep} haqqında sənədli veriliş yayımlanıb.",
    "Yeni nəşriyyat seriyasında {ep} illüstrasiyalı formatda çapdan çıxıb.",
    "Konsert proqramında {ep} motivləri əsasında hazırlanan süita ifa olunub.",
    "Beynəlxalq festivalda {ep} xüsusi maraqla qarşılanıb.",
    "Tənqidçilər {ep} bədii dilinin zənginliyini və kompozisiya bütövlüyünü qeyd ediblər.",
    "Kitabxananın oxu zalında {ep} ətrafında ədəbi müzakirə gecəsi keçirilib.",
    "Gənc rejissorlar {ep} əsasında müasir səhnə yozumu hazırlayıblar.",
]

EPONYM_CONTEXTS_AWARD = [
    "Bu il {ep} üzrə namizədlərin siyahısı komissiya tərəfindən açıqlanıb.",
    "Təntənəli mərasimdə {ep} laureatlarına diplom və xatirə nişanları təqdim olunub.",
    "{ep} elm, mədəniyyət və ictimai fəaliyyət sahəsində yüksək nailiyyətlərə görə verilir.",
    "Komitə {ep} üçün sənəd qəbulunun növbəti ayın on beşinə qədər uzadıldığını bildirib.",
    "{ep} qaliblərinin adları payız sessiyasında elan ediləcək.",
    "Gənc tədqiqatçılar arasında {ep} uğrunda müsabiqə böyük rəqabət şəraitində keçib.",
    "{ep} təsis olunandan bəri onlarla görkəmli mütəxəssisə təqdim edilib.",
    "Münsiflər heyəti {ep} üzrə qiymətləndirmə meyarlarını yeniləyib.",
    "İllik hesabatda {ep} laureatlarının həyata keçirdiyi layihələrə yer verilib.",
    "Region ölkələrinin nümayəndələri {ep} mərasimində fəxri qonaq qismində iştirak ediblər.",
]

COMMONWORD_SENTENCES: dict[str, list[str]] = {
    "azad": [
        "Yeni bazar qaydaları {w} rəqabət mühitinin formalaşmasına şərait yaradır.",
        "İqtisadi zonada sahibkarlar üçün {w} ticarət rejimi tətbiq olunur.",
        "Hər bir vətəndaşın {w} fikir bildirmək və məlumat almaq hüququ var.",
        "Həftəsonu {w} vaxtını kitab oxumaqla və parkda gəzməklə keçirmək faydalıdır.",
        "Liman ərazisində {w} iqtisadi zona qurulması yük dövriyyəsini artıracaq.",
        "Tələbələr layihə mövzusunu {w} seçim əsasında müəyyənləşdirə bilərlər.",
    ],
    "aydın": [
        "Səhər saatlarında hava {w} və küləksiz olacaq, yağıntı gözlənilmir.",
        "Hesabatda göstərilən rəqəmlər vəziyyəti tam {w} şəkildə əks etdirir.",
        "Müzakirə zamanı tərəflər öz mövqelərini {w} və konkret ifadə ediblər.",
        "Bu nümunədən {w} görünür ki, sistemin yenilənməsi vacibdir.",
        "Təlimatın hər bir bəndi istifadəçilər üçün {w} dildə yazılıb.",
        "Gecə səması {w} olduğuna görə ulduzları müşahidə etmək mümkün idi.",
    ],
    "ümid": [
        "Ekspertlər növbəti rübdə inflyasiyanın enəcəyinə böyük {w} bəsləyirlər.",
        "Yeni müalicə metodları xəstələr üçün ciddi {w} mənbəyinə çevrilib.",
        "Danışıqların uğurla nəticələnəcəyinə dair {w} hələ də qalmaqdadır.",
        "Layihənin uğurlu startı gələcək mərhələlərə {w} verir.",
        "İqlim sammitində qəbul edilən öhdəliklər ekoloqlarda {w} yaradıb.",
        "Komanda mövsümün ikinci yarısına böyük {w} ilə hazırlaşır.",
    ],
    "bahar": [
        "Erkən {w} aylarında bölgələrdə kənd təsərrüfatı işləri sürətlənir.",
        "Bu il {w} fəsli ötən illə müqayisədə daha yağıntılı keçib.",
        "Dağlıq rayonlarda {w} gələn kimi yaylaq yolları açılır.",
        "Təbiət {w} nəfəsi ilə oyanır və parklarda ağaclar çiçəkləyir.",
        "Şəhər bağlarında {w} mövsümü üçün yeni güllər əkilib.",
        "Meteoroloqlar {w} dövründə temperaturun normaya yaxın olacağını proqnozlaşdırırlar.",
    ],
    "gül": [
        "Botanika bağında nadir {w} növlərinin kolleksiyası genişləndirilib.",
        "Bayram ərəfəsində şəhərin mərkəzi meydanları təzə {w} kompozisiyaları ilə bəzədilib.",
        "İstixanalarda yetişdirilən {w} məhsulları daxili bazara çıxarılır.",
        "Bağbanlar yaz aylarında {w} ləklərinin suvarılmasına xüsusi diqqət yetirirlər.",
        "Sərgidə yerli seleksiyaçıların yetişdirdiyi yeni {w} sortları nümayiş olunub.",
        "Balkonlarda və həyətlərdə {w} əkmək şəhər mühitini daha gözəl edir.",
    ],
    "nur": [
        "Səhər günəşinin ilk şüaları otağa isti {w} saçırdı.",
        "Tarixi abidənin vitraj pəncərələrindən içəri yumşaq {w} düşür.",
        "Bədii ədəbiyyatda bilik və maarif tez-tez {w} rəmzi ilə təsvir olunur.",
        "Axşam şəhər işıqları sahil boyunca suya {w} kimi əks olunurdu.",
        "Dağ zirvələrindən süzülən {w} vadini tamamilə işıqlandırmışdı.",
        "Rəssam tabloda işıq və {w} keçidlərini böyük ustalıqla işləyib.",
    ],
    "şəfa": [
        "Mineral sular və termal bulaqlar əsrlərdir {w} mənbəyi kimi tanınır.",
        "Həkimlər xəstəxanada müalicə alanlara tezliklə {w} tapmağı arzulayıblar.",
        "Dağ havası və təbii bitkilər bir çox xəstəliklərə {w} verir.",
        "Sanatoriyada reabilitasiya proqramı pasiyentlərin {w} prosesini sürətləndirir.",
        "Xalq təbabətində bu bitkinin yarpaqları {w} vasitəsi kimi istifadə olunur.",
        "Düzgün qidalanma və istirahət orqanizmin {w} gücünü artırır.",
    ],
    "ulduz": [
        "Rəsədxananın yeni teleskopu uzaq qalaktikada parlaq {w} qeydə alıb.",
        "Gecə səmasında ən parlaq {w} şimal üfüqündə aydın görünürdü.",
        "Astronomiya dərslərində {w} sistemlərinin quruluşu ətraflı öyrənilir.",
        "Otel xidmət səviyyəsinə görə beş {w} kateqoriyasına uyğunlaşdırılıb.",
        "Kosmik missiya çərçivəsində yeni {w} xəritəsi tərtib olunub.",
        "Səhra gecələrində səmadakı hər bir {w} adi gözlə seçilir.",
    ],
    "dəniz": [
        "Sahil boyunca {w} suyunun temperaturu yay aylarında iyirmi beş dərəcəyə çatır.",
        "Limanda {w} nəqliyyatı ilə daşınan yüklərin həcmi on faiz artıb.",
        "Ekoloqlar {w} ekosisteminin qorunması üzrə birgə monitorinq aparırlar.",
        "Küləkli havada {w} dalğalarının hündürlüyü iki metri keçə bilər.",
        "Kurort zonasında {w} havası sağlamlıq üçün çox faydalı hesab olunur.",
        "Gəmiçilik şirkəti {w} marşrutları üzrə yeni bərələr istifadəyə verib.",
    ],
    "qələbə": [
        "Komanda gərgin keçən final oyununda inamlı {w} qazanaraq kuboku əldə edib.",
        "Turnir cədvəlində ardıcıl üç {w} klubu birinci pilləyə yüksəldib.",
        "Azarkeşlər stadionda böyük {w} sevincini birgə qeyd ediblər.",
        "Yarışın son dəqiqələrində vurulan qol komandaya {w} gətirib.",
        "İdmançılar beynəlxalq arenada yeni {w} seriyası üçün məşqləri davam etdirirlər.",
        "Tarixi {w} şərəfinə şəhərdə bayram tədbirləri və konsert proqramı keçirilib.",
    ],
    "səbr": [
        "Uzunmüddətli elmi tədqiqatlar böyük {w} və dəqiqlik tələb edir.",
        "Mürəkkəb danışıqlar prosesində tərəflərin {w} göstərməsi mühüm əhəmiyyət daşıyır.",
        "Sənətkarlar xalça toxuma işinin {w} və zəhmət tələb etdiyini vurğulayırlar.",
        "Hər bir yeni vərdişin formalaşması üçün zaman və {w} lazımdır.",
        "Sürücülərdən təmir işləri zamanı {w} göstərmələri xahiş olunur.",
        "Təcrübəli ustalar gənclərə işdə tələsməməyi və {w} ilə çalışmağı tövsiyə edirlər.",
    ],
    "vüsal": [
        "Klassik poeziyada ayrılıq və {w} motivləri geniş yer tutur.",
        "Xalq mahnılarında uzun həsrətdən sonra gələn {w} anı tərənnüm olunur.",
        "Ədəbi təhlildə şairin {w} arzusunu ifadə edən misralar xüsusi vurğulanır.",
        "Dastanın son hissəsi qəhrəmanların {w} səhnəsi ilə tamamlanır.",
        "Muğam sənətində hicran və {w} duyğuları incə çalarlarla çatdırılır.",
        "Tamaşanın finalında uzun illərin həsrəti {w} ilə əvəz olunur.",
    ],
}

COMMONWORD_SECOND_SENTENCES = [
    "Mütəxəssislər bu tendensiyanın qarşıdakı aylarda da davam edəcəyini bildirirlər.",
    "Mövzu ilə bağlı geniş hesabat növbəti həftə ictimaiyyətə təqdim olunacaq.",
    "Yerli qurumlar bu istiqamətdə əlavə tədbirlərin görülməsini planlaşdırır.",
    "Statistik göstəricilər son illərdə müsbət dinamikanın formalaşdığını təsdiqləyir.",
    "Tədbirdə iştirak edən ekspertlər praktiki tövsiyələrini bölüşüblər.",
    "Bu yanaşma həm regional, həm də beynəlxalq səviyyədə maraq doğurub.",
    "Araşdırmanın nəticələri ixtisaslaşmış elmi jurnalda dərc edilib.",
    "İctimai rəydə bu məsələ ətrafında fəal müzakirələr aparılır.",
    "Səlahiyyətli orqanlar prosesin gedişini daimi nəzarətdə saxlayır.",
    "Gündəlik həyatda bu amilin əhəmiyyəti getdikcə daha aydın hiss olunur.",
]

PII_FREE_DOMAINS = {
    "weather": [
        "Sabah ölkə ərazisində hava şəraitinin dəyişkən buludlu, əsasən yağmursuz keçəcəyi gözlənilir.",
        "Paytaxtda şimal-qərb küləyinin sürəti saniyədə 8–12 metr təşkil edəcək.",
        "Dağlıq və dağətəyi rayonlarda gecə saatlarında duman və çiskin müşahidə oluna bilər.",
        "Havanın temperaturu gündüz 18–22 dərəcə isti, gecə isə 9–13 dərəcə isti olacaq.",
        "Atmosfer təzyiqi normadan yüksək olaraq 765 millimetr civə sütunu təşkil edəcək.",
        "Nisbi rütubət gecə 70–80 faiz, gündüz 45–55 faiz civarında proqnozlaşdırılır.",
        "Həftənin ortasından etibarən cənub küləyi əsəcək və temperatur 3 dərəcə yüksələcək.",
        "Qərb bölgələrində qısamüddətli leysan xarakterli yağış yağacağı ehtimal olunur.",
    ],
    "economy": [
        "İlin ilk yarısında qeyri-neft sektorunda istehsal həcmi 6,4 faiz artıb.",
        "Mərkəzi Bank uçot dərəcəsini sabit saxlamaq barədə qərar qəbul edib.",
        "İxrac əməliyyatlarında kənd təsərrüfatı və kimya sənayesi məhsulları üstünlük təşkil edir.",
        "Dövlət büdcəsinin gəlirləri proqnoz göstəricilərini 4,2 faiz üstələyib.",
        "Ölkədə fəaliyyət göstərən sənaye zonalarında yeni istehsal müəssisələri işə salınıb.",
        "Bank sektorunun ümumi aktivləri ötən ilin müvafiq dövrü ilə müqayisədə 11 faiz böyüyüb.",
        "Pərakəndə ticarət dövriyyəsində nağdsız ödənişlərin payı sürətlə artır.",
        "Enerji səmərəliliyi layihələrinə ayrılan kapital qoyuluşları genişləndirilib.",
    ],
    "geography": [
        "Böyük Qafqaz dağ silsiləsi ölkənin şimal sərhədi boyunca uzanır.",
        "Xəzər dənizi yer kürəsinin ən böyük qapalı su hövzəsi hesab olunur.",
        "Kür və Araz çayları respublikanın əsas su arteriyalarını təşkil edir.",
        "Subtropik iqlim qurşağı cənub bölgələrində sitrus bağçılığının inkişafına imkan verir.",
        "Milli parklarda nadir flora və fauna növləri xüsusi mühafizə altındadır.",
        "Göl hövzələrinin ekoloji balansı mütəmadi hidroloji müşahidələrlə izlənilir.",
        "Düzənlik ərazilərdə suvarma kanallarının yenidən qurulması məhsuldarlığı artırır.",
        "Meşə zolaqlarının bərpası torpaq eroziyasının qarşısını almağa kömək edir.",
    ],
    "science": [
        "Günəş enerjisinin elektrik enerjisinə çevrilməsi üzrə yeni fotoelementlər sınaqdan keçirilib.",
        "Tədqiqat mərkəzlərində süni intellekt modellərinin enerji sərfiyyatının azaldılması öyrənilir.",
        "Geoloji kəşfiyyat işləri nəticəsində yeni mineral yataqları xəritələşdirilib.",
        "Molekulyar biologiya laboratoriyasında bitkilərin quraqlığa davamlılıq mexanizmləri araşdırılır.",
        "Kvant rabitə şəbəkələrinin təhlükəsizlik protokolları üzrə təcrübələr uğurla başa çatıb.",
        "Arxeoloji qazıntılar zamanı antik dövrə aid keramika nümunələri aşkar edilib.",
        "Peyk təsvirlərinin analizi kənd təsərrüfatı sahələrinin monitorinqini dəqiqləşdirir.",
        "Yeni kompozit materiallar aviasiya və maşınqayırma sənayesində tətbiq olunur.",
    ],
    "sport_table": [
        "Çempionatın on beşinci turundan sonra turnir cədvəlində liderlik uğrunda mübarizə kəskinləşib.",
        "Birinci pillədə qərarlaşan klub 34 xal toplayaraq ən yaxın izləyicisini üç xal qabaqlayır.",
        "Turun mərkəzi qarşılaşması 2:1 hesabı ilə meydan sahiblərinin üstünlüyü ilə başa çatıb.",
        "Mövsüm ərzində ən az qol buraxan müdafiə xətti qonaq komandaya məxsusdur.",
        "Növbəti turun oyunları şənbə və bazar günləri dörd fərqli stadionda keçiriləcək.",
        "Kubok yarışının dörddəbir final mərhələsinin püşkatması gələn həftə təşkil olunacaq.",
        "Gənclər liqasında iştirak edən komandaların sayı bu mövsüm on ikiyə çatdırılıb.",
        "Basketbol birinciliyində pley-off mərhələsinin təqvimi federasiya tərəfindən təsdiqlənib.",
    ],
}


# ---------------------------------------------------------------------------
# Family generators (each builds rich, varied, policy-exact rows)
# ---------------------------------------------------------------------------

def pick_case(rng: random.Random, inflect_prob: float = 0.45) -> str:
    if rng.random() >= inflect_prob:
        return "nom"
    return rng.choices(["gen", "dat", "acc", "loc", "abl", "com"], weights=[28, 22, 16, 10, 12, 12])[0]


def gen_v5_news_public(rng: random.Random, bank: NameBankV5) -> tuple[str, list[dict], list[dict], list[dict]]:
    b = SpanBuilder()
    is_foreign = rng.random() < 0.30
    is_pub = rng.random() < 0.42
    p1 = bank.sample_public_figure(rng, "foreign" if is_foreign else "az", historical=False) if is_pub else (
        bank.sample_foreign_person(rng) if is_foreign else bank.sample_az_person(rng)
    )
    is_foreign2 = rng.random() < 0.35
    is_pub2 = rng.random() < 0.35
    p2 = bank.sample_public_figure(rng, "foreign" if is_foreign2 else "az", historical=False) if is_pub2 else (
        bank.sample_foreign_person(rng) if is_foreign2 else bank.sample_az_person(rng)
    )

    c1 = rng.choice(ORIGIN_COUNTRIES.get(p1["origin"], ["Azərbaycan"]))
    c2 = rng.choice(ORIGIN_COUNTRIES.get(p2["origin"], ["Almaniya"]))
    city = rng.choice(ORIGIN_CITIES.get(p1["origin"], ["Bakı"]))
    t1_nom = rng.choice(TITLES_HEAD_NOM)
    t1_poss = rng.choice(TITLES_HEAD_POSS)
    t2_poss = rng.choice(TITLES_HEAD_POSS)

    # Optional ALL CAPS headline (az_upper!)
    if rng.random() < 0.18:
        hl_prefix = rng.choice(["RƏSMİ GÖRÜŞ", "ZİRVƏ TOPLANTISI", "İKİTƏRƏFLİ DANIŞIQLAR", "XÜSUSİ BƏYANAT", "DİPLOMATİK SƏFƏR"])
        b.txt(f"{hl_prefix}: {az_upper(city)} — ")

    struct = rng.randrange(12)
    op = rng.choice(OPENING_TIMES)
    verb = rng.choice(REPORTING_VERBS)
    pol1 = rng.choice(POLICY_CLAUSES)
    pol2 = rng.choice(POLICY_CLAUSES)
    close = rng.choice(PUBLIC_CLOSINGS)
    s1_style = "surname_only" if p1["surname"] else "given_only"
    s2_style = "surname_only" if p2["surname"] else "given_only"

    if struct == 0:
        b.txt(op + " ").hn(t1_nom, "title").txt(" ")
        emit_person(b, p1, "nom")
        b.txt(f" {verb} {pol1} ")
        b.txt(f"{c2} ").hn(t2_poss, "title").txt(" ")
        emit_person(b, p2, "com")
        b.txt(" keçirilən görüşdə ")
        emit_person(b, p1, "gen", style=s1_style)
        b.txt(" təklifləri müzakirə olunub.")
    elif struct == 1:
        b.txt(f"{c1} ").hn(t1_poss, "title").txt(" ")
        emit_person(b, p1, "gen")
        b.txt(f" sözlərinə görə, {pol1} ")
        b.txt("Görüşdə ").hn(rng.choice(TITLES_HEAD_NOM), "title").txt(" ")
        emit_person(b, p2, "dat")
        b.txt(f" xüsusi məktub təqdim edilib. {close}")
    elif struct == 2:
        b.txt(f"{op} {c1} ").hn(t1_poss, "title").txt(" ")
        emit_person(b, p1, "com")
        b.txt(f" görüşdə {pol1} ")
        b.txt(f"{c2} ").hn(t2_poss, "title").txt(" ")
        emit_person(b, p2, "dat")
        b.txt(f" ünvanlanan sənəddə ")
        emit_person(b, p1, "abl", style=s1_style)
        b.txt(f" daxil olan təkliflər yer alıb. {close}")
    elif struct == 3:
        b.txt(f"{city} şəhərində ").hn(t1_nom, "title").txt(" ")
        emit_person(b, p1, "nom")
        b.txt(f" {c2} ").hn(t2_poss, "title").txt(" ")
        emit_person(b, p2, "acc")
        b.txt(" qəbul edib. ")
        emit_person(b, p1, "gen", style=s1_style)
        b.txt(f" bəyanatında bildirilib ki, {pol2} {close}")
    elif struct == 4:
        b.txt(f"{c1} ").hn(t1_poss, "title").txt(" ")
        emit_person(b, p1, "abl")
        b.txt(" daxil olan rəsmi müraciət parlament komitəsində müzakirəyə çıxarılıb. ")
        b.txt("Məsələyə münasibət bildirən ").hn(rng.choice(TITLES_HEAD_NOM), "title").txt(" ")
        emit_person(b, p2, "gen")
        b.txt(f" aparatı açıqlayıb ki, {pol1}")
    elif struct == 5:
        b.txt(f"\"{pol1.capitalize()}\" — bu fikirləri {op.lower()} {c1} ").hn(t1_poss, "title").txt(" ")
        emit_person(b, p1, "gen")
        b.txt(" mətbuat xidməti yayıb. Onunla birlikdə tədbirə qatılan ")
        emit_person(b, p2, "com")
        b.txt(f" aparılan müzakirələrdə {pol2}")
    elif struct == 6:
        b.txt("Rəsmi sərəncama əsasən, ")
        emit_person(b, p1, "dat", style="full_patronymic" if p1["patronymic"] else "full")
        b.txt(f" {city} üzrə yeni komissiyaya rəhbərlik həvalə edilib. ")
        b.txt("Təqdimat mərasimində ").hn(t2_poss, "title").txt(" ")
        emit_person(b, p2, "gen")
        b.txt(f" tapşırıqları diqqətə çatdırılıb. {close}")
    elif struct == 7:
        b.txt(f"{op} ")
        emit_person(b, p1, "gen")
        b.txt(f" rəhbərlik etdiyi nümayəndə heyəti {city} şəhərinə səfər edib. ")
        b.txt("Səfər çərçivəsində ").hn(rng.choice(TITLES_HEAD_NOM), "title").txt(" ")
        emit_person(b, p2, "com")
        b.txt(" danışıqlar aparılıb və ")
        emit_person(b, p2, "dat", style=s2_style)
        b.txt(f" xatirə hədiyyəsi təqdim olunub. {close}")
    elif struct == 8:
        b.txt(f"Müsahibə — {c1} ").hn(t1_poss, "title").txt(" ")
        emit_person(b, p1, "com")
        b.txt(f" söhbət:\nSual: Yeni razılaşmalar hansı sahələri əhatə edir?\nCavab: {pol1.capitalize()} ")
        b.txt("Bu prosesdə ")
        emit_person(b, p2, "gen")
        b.txt(" dəstəyi xüsusi rol oynayır.")
    elif struct == 9:
        p3 = bank.sample_az_person(rng) if rng.random() < 0.65 else bank.sample_foreign_person(rng)
        b.txt(f"{city} sammitində ")
        emit_person(b, p1, "gen")
        b.txt(", ")
        emit_person(b, p2, "gen")
        b.txt(" və ")
        emit_person(b, p3, "gen")
        b.txt(" təmsilçiləri birgə bəyanat yayıblar. ")
        emit_person(b, p1, "dat", style=s1_style)
        b.txt(f" ünvanlanan suallarda qeyd olunub ki, {pol1} {close}")
    elif struct == 10:
        b.txt(f"{op} keçirilən iclasda ")
        emit_person(b, p1, "dat")
        b.txt(" yeni səlahiyyətlərin verilməsi məsələsi səsə qoyulub. ")
        b.txt(f"{c2} ").hn(t2_poss, "title").txt(" ")
        emit_person(b, p2, "abl")
        b.txt(f" gələn təbrik məktubunda vurğulanıb ki, {pol2} {close}")
    else:
        b.txt(f"{city}, {op.lower()} — {c1} ").hn(t1_poss, "title").txt(" ")
        emit_person(b, p1, "com")
        b.txt(f" {c2} ").hn(t2_poss, "title").txt(" ")
        emit_person(b, p2, "gen")
        b.txt(" telefon danışığı baş tutub. Söhbətdə ")
        emit_person(b, p1, "dat", style=s1_style)
        b.txt(f" dair əsas gündəm müzakirə edilib və qeyd olunub ki, {pol1} {close}")

    if rng.random() < 0.12:
        emit_contact_footer(b, rng, p1)
    return b.build()


def gen_v5_news_people(rng: random.Random, bank: NameBankV5) -> tuple[str, list[dict], list[dict], list[dict]]:
    b = SpanBuilder()
    use_cw = rng.random() < 0.12
    is_foreign = (not use_cw) and (rng.random() < 0.15)
    is_pub = (not use_cw) and (rng.random() < 0.12)
    p1 = bank.sample_public_figure(rng, "foreign" if is_foreign else "az", historical=False) if is_pub else (
        bank.sample_foreign_person(rng) if is_foreign else bank.sample_az_person(rng, use_common_word_given=use_cw)
    )
    p2 = bank.sample_az_person(rng) if rng.random() < 0.85 else bank.sample_foreign_person(rng)

    prof1 = p1["role"] or rng.choice(NEWS_PEOPLE_PROFESSIONS)
    prof2 = rng.choice(NEWS_PEOPLE_PROFESSIONS)
    city = rng.choice(ORIGIN_CITIES.get(p1["origin"], ["Bakı"]))
    ev1 = rng.choice(PEOPLE_EVENTS)
    ev2 = rng.choice(PEOPLE_EVENTS)
    quote = rng.choice(PEOPLE_QUOTES)
    op = rng.choice(OPENING_TIMES)
    s1_style = "surname_only" if p1["surname"] else "given_only"
    s2_style = "surname_only" if p2["surname"] else "given_only"

    struct = rng.randrange(12)
    if struct == 0:
        b.txt(f"{op} {city} şəhərində tanınmış {prof1} ")
        emit_person(b, p1, "nom")
        b.txt(f" {ev1}. Tədbirdə ")
        emit_person(b, p1, "gen", style=s1_style)
        b.txt(" həmkarı ")
        emit_person(b, p2, "com")
        b.txt(" birlikdə yeni layihəni təqdim edib.")
    elif struct == 1:
        b.txt("Müəllif: ")
        emit_person(b, p2, "nom")
        b.txt(f"\n{city} şəhərində keçirilən yarışda ")
        emit_person(b, p1, "dat")
        b.txt(" xüsusi mükafat verilib. Müsahibəsində ")
        emit_person(b, p1, "abl", style=s1_style)
        b.txt(f" sitat gətirilərək bildirilib: \"{quote}\"")
    elif struct == 2:
        b.txt(f"{op} {prof1} ")
        emit_person(b, p1, pick_case(rng, 0.75), style="initial_surname", rng=rng)
        b.txt(" tərəfindən hazırlanan yeni proqram təqdim olunub. ")
        b.txt("Mərasimdə ")
        emit_person(b, p2, pick_case(rng, 0.70), style="initial_surname", rng=rng)
        b.txt(" də öz fikirlərini bölüşüb.")
    elif struct == 3:
        p3 = bank.sample_az_person(rng)
        b.txt(f"{city} turnirinin qalibləri:\n1-ci yer: ")
        emit_person(b, p1, "nom")
        b.txt("\n2-ci yer: ")
        emit_person(b, p2, "nom")
        b.txt("\n3-cü yer: ")
        emit_person(b, p3, "nom")
        b.txt("\nFinalda ")
        emit_person(b, p1, "dat", style=s1_style)
        b.txt(" qızıl medal, ")
        emit_person(b, p2, "dat", style=s2_style)
        b.txt(" isə gümüş medal təqdim olunub.")
    elif struct == 4:
        b.txt(f"{city} festivalında {prof1} ")
        emit_person(b, p1, "com")
        b.txt(" yanaşı ")
        emit_person(b, p2, "gen")
        b.txt(f" tələbələri də çıxış ediblər. Jurnalistlər ")
        emit_person(b, p1, "abl", style=s1_style)
        b.txt(" gələcək yaradıcılıq planları barədə müsahibə alıblar.")
    elif struct == 5:
        b.txt(f"Qısa müsahibə — {prof1} ")
        emit_person(b, p1, "com")
        b.txt(f":\n— Son uğurunuzu necə qiymətləndirirsiniz?\n— {quote}\n— Növbəti layihədə kimlərlə çalışacaqsınız?\n— Hazırda {prof2} ")
        emit_person(b, p2, "com")
        b.txt(" yeni proqram üzərində işləyirik.")
    elif struct == 6:
        b.txt("Mükafatlandırma mərasimində ")
        emit_person(b, p1, "dat")
        b.txt(" fəxri diplom təqdim olunub. Xatırladaq ki, ")
        emit_person(b, p1, "gen", style=s1_style)
        b.txt(f" əsərləri {city} sərgisində nümayiş etdirilib. Tədbirdə ")
        emit_person(b, p2, "acc")
        b.txt(" da xüsusi təşəkkürnamə ilə təltif ediblər.")
    elif struct == 7:
        hon = "xanım" if p1["gender"] == "f" else "bəy"
        b.txt("Konfransda çıxış edən ")
        emit_person(b, p1, "nom", style="given_only")
        b.txt(" ").hn(hon, "title")
        b.txt(f" {ev1}. Məruzənin hazırlanmasında ")
        emit_person(b, p2, "gen")
        b.txt(" tədqiqatlarından və ")
        emit_person(b, p1, "gen", style=s1_style)
        b.txt(" arxiv materiallarından istifadə olunub.")
    elif struct == 8:
        b.txt(f"{az_upper(city)} XƏBƏRLƏRİ: ")
        emit_person(b, p1, "acc")
        b.txt(" ilin laureatı seçiblər. ")
        b.txt(f"\"{quote}\" — deyə ")
        emit_person(b, p1, "nom", style=s1_style)
        b.txt(" vurğulayıb.\nHazırladı: ")
        emit_person(b, p2, "nom", style="initial_surname", rng=rng)
    elif struct == 9:
        b.txt("Münsiflər heyəti ")
        emit_person(b, p1, "acc")
        b.txt(" ilin ən fəal mütəxəssisi seçib. ")
        emit_person(b, p1, "dat", style="full_patronymic" if p1["patronymic"] else "full")
        b.txt(f" {city} şəhərində xatirə medalı təqdim olunub.")
    elif struct == 10:
        p3 = bank.sample_az_person(rng)
        b.txt(f"Müzakirə panelində {prof1} ")
        emit_person(b, p1, "gen")
        b.txt(f", {prof2} ")
        emit_person(b, p2, "gen")
        b.txt(" və ")
        emit_person(b, p3, "gen")
        b.txt(" məruzələri dinlənilib. İclasda ")
        emit_person(b, p2, "dat", style=s2_style)
        b.txt(" yeni tədqiqat qrantı ayrılıb.")
    else:
        b.txt(f"{city} şəhərində fəaliyyət göstərən {prof1} ")
        emit_person(b, p1, "gen")
        b.txt(" yeni layihəsi böyük maraqla qarşılanıb. ")
        emit_person(b, p1, "com", style=s1_style)
        b.txt(f" görüşən oxuculara o bildirib: \"{quote}\"")

    if rng.random() < 0.12:
        emit_contact_footer(b, rng, p1)
    return b.build()


def gen_v5_bio(rng: random.Random, bank: NameBankV5) -> tuple[str, list[dict], list[dict], list[dict]]:
    b = SpanBuilder()
    is_foreign = rng.random() < 0.35
    is_pub = rng.random() < 0.38
    p = bank.sample_public_figure(rng, "foreign" if is_foreign else "az") if is_pub else (
        bank.sample_foreign_person(rng) if is_foreign else bank.sample_az_person(rng)
    )

    # Determine birth/death years
    if p["birth_year"] and p["birth_year"].lstrip("-").isdigit():
        by = int(p["birth_year"])
    else:
        by = rng.randint(1840, 1995)
    if p["death_year"] and p["death_year"].lstrip("-").isdigit():
        dy: int | None = int(p["death_year"])
    elif not p["is_public"] and by < 1935:
        dy = by + rng.randint(45, 82)
    else:
        dy = None
    is_contemp = (dy is None) and (by >= 1945)

    city = rng.choice(ORIGIN_CITIES.get(p["origin"], ["Bakı"]))
    country = rng.choice(ORIGIN_COUNTRIES.get(p["origin"], ["Azərbaycan"]))
    role = p["role"] or rng.choice(NEWS_PEOPLE_PROFESSIONS)
    field = rng.choice(BIO_FIELDS)
    ach = rng.choice(BIO_ACHIEVEMENTS)

    struct = rng.randrange(10)
    # 1. Reference-list line (~15% of bio rows -> boosts initials!)
    if struct == 0 and p["given"] and p["surname"]:
        book = rng.choice(REF_BOOK_TITLES)
        pub = rng.choice(REF_PUBLISHERS)
        yr = rng.randint(1955, 2024)
        pages = rng.randint(120, 560)
        b.txt("Ədəbiyyat siyahısı: ")
        emit_person(b, p, "nom", style="ref_line", rng=rng)
        b.txt(f" {book}. {pub}, {yr}. {pages} s.")
        if rng.random() < 0.5:
            p2 = bank.sample_az_person(rng) if rng.random() < 0.6 else bank.sample_foreign_person(rng)
            b.txt("\n")
            emit_person(b, p2, "nom", style="ref_line", rng=rng)
            b.txt(f" {rng.choice(REF_BOOK_TITLES)}. {rng.choice(REF_PUBLISHERS)}, {rng.randint(1960, 2025)}.")
        return b.build()

    # 2. Full birth date (DATE span!) in ~35% of bio rows (only when by >= 1700)
    use_full_bdate = (struct in (1, 2, 3)) and (1700 <= by <= 2005)
    bdate_str = ""
    if use_full_bdate:
        m = rng.randint(1, 12)
        d = rng.randint(1, 28)
        dt = datetime.date(by, m, d)
        bdate_str = V.fmt_date(dt, rng.choice(["text", "long", "dot"]))

    if struct == 1:
        # Classic encyclopedia lead with full birth date + optional native paren
        emit_person(b, p, "nom")
        if p["native"] and rng.random() < 0.6:
            emit_native_paren(b, p)
        if use_full_bdate:
            b.txt(" (")
            b.ent(bdate_str, "DATE")
            b.txt(f", {city}")
            if dy:
                b.txt(f" – {dy}")
            b.txt(f") — {country} {role}idir. ")
        else:
            b.txt(f" ({by}, {city}" + (f" – {dy}" if dy else "") + f") — {country} {role}idir. ")
        emit_person(b, p, "nom", style="surname_only" if p["surname"] else "full")
        b.txt(f" {field} sahəsində {ach}")
    elif struct == 2:
        # "X ... tarixində Y şəhərində anadan olub."
        emit_person(b, p, "nom", style="full_patronymic" if (p["patronymic"] and rng.random() < 0.4) else "full")
        if p["native"] and rng.random() < 0.5:
            emit_native_paren(b, p)
        if use_full_bdate:
            b.txt(" ").ent(bdate_str, "DATE").txt(f" tarixində {city} şəhərində anadan olub. ")
        else:
            b.txt(f" {by}-ci ildə {city} şəhərində anadan olub. ")
        b.txt(f"O, {field} üzrə tanınmış {role} kimi {ach}")
        if dy:
            b.txt(f" {dy}-ci ildə vəfat edib.")
    elif struct == 3:
        # Inflected bio paragraph with birth date
        b.txt("Tərcümeyi-hal: ")
        emit_person(b, p, "gen")
        if use_full_bdate:
            b.txt(" doğum tarixi ").ent(bdate_str, "DATE").txt(f", doğulduğu yer {city} şəhəridir. ")
        else:
            b.txt(f" həyatı və yaradıcılığı {field} sahəsi ilə sıx bağlıdır. ")
        b.txt("Tədqiqatçılar ")
        emit_person(b, p, "acc")
        b.txt(f" dövrünün aparıcı {role}i kimi qiymətləndirirlər. {ach.capitalize()}")
    elif struct == 4:
        # Encyclopedia with bare birth/death years (O) + inflected second sentence
        emit_person(b, p, "nom")
        if p["native"]:
            emit_native_paren(b, p)
        yr_part = f"{by}–{dy}" if dy else f"d. {by}"
        b.txt(f" ({yr_part}, {city}) — görkəmli {role}. ")
        emit_person(b, p, "gen", style="surname_only" if p["surname"] else "full")
        b.txt(f" {field} üzrə araşdırmaları bu gün də aktuallığını saxlayır.")
    elif struct == 5:
        # Initial + surname academic bio
        emit_person(b, p, "nom", style="initial_surname", rng=rng)
        b.txt(f" ({by}" + (f"–{dy}" if dy else "") + f") — {country} elminin nümayəndəsi, {role}. ")
        b.txt("Onun ")
        b.txt(f"{field} sahəsindəki xidmətləri geniş tanınır. ")
        emit_person(b, p, "dat")
        b.txt(" həsr olunmuş elmi konfrans keçirilib.")
    elif struct == 6:
        # Two-person mentor/student bio
        p2 = bank.sample_az_person(rng) if p["origin"] == "az" else bank.sample_foreign_person(rng, p["origin"])
        emit_person(b, p, "nom")
        b.txt(f" ({by}, {city}) {field} sahəsində təhsilini ")
        emit_person(b, p2, "gen")
        b.txt(f" rəhbərliyi altında tamamlayıb. Sonrakı illərdə ")
        emit_person(b, p, "nom", style="surname_only" if p["surname"] else "full")
        b.txt(f" {ach}")
    elif struct == 7:
        # Comitative + ablative in bio
        emit_person(b, p, "nom")
        b.txt(f" — {country} {role}i. ")
        b.txt("Elmi fəaliyyətində ")
        emit_person(b, p, "abl", style="surname_only" if p["surname"] else "full")
        b.txt(f" bəhrələnən tədqiqatçılar {field} üzrə yeni istiqamətlər açıblar. {ach.capitalize()}")
    elif struct == 8:
        # Structured encyclopedia infobox-like lines
        b.txt("Adı: ")
        emit_person(b, p, "nom")
        b.txt(f"\nDoğulduğu yer: {city}, {country}")
        if is_contemp and 1945 <= by <= 2002:
            dt = datetime.date(by, rng.randint(1, 12), rng.randint(1, 28))
            b.txt("\nDoğum tarixi: ").ent(V.fmt_date(dt, rng.choice(["dot", "text"])), "DATE")
        else:
            b.txt(f"\nDoğum ili: {by}")
        if dy:
            b.txt(f"\nVəfat ili: {dy}")
        b.txt(f"\nFəaliyyət sahəsi: {role}, {field}.")
    else:
        # Prose bio with native paren + death date (O)
        emit_person(b, p, "nom")
        if p["native"]:
            emit_native_paren(b, p)
        b.txt(f" {by}-ci ildə {city} şəhərində dünyaya gəlib. ")
        b.txt(f"Peşəkar fəaliyyətini {field} istiqamətində quraraq {ach}")
        if dy:
            b.txt(f" {rng.randint(1, 28)} {rng.choice(['yanvar', 'mart', 'may', 'oktyabr', 'dekabr'])} {dy}-ci ildə dünyasını dəyişib.")

    # Structured contact info ONLY for contemporary living bio rows (~10%)
    if is_contemp and rng.random() < 0.10:
        emit_contact_footer(b, rng, p)
    return b.build()


def gen_v5_historical(rng: random.Random, bank: NameBankV5) -> tuple[str, list[dict], list[dict], list[dict]]:
    b = SpanBuilder()
    is_foreign = rng.random() < 0.35
    is_pub = rng.random() < 0.45
    p = bank.sample_public_figure(rng, "foreign" if is_foreign else "az", historical=True) if is_pub else (
        bank.sample_foreign_person(rng) if is_foreign else bank.sample_az_person(rng)
    )
    cent = rng.choice(HIST_CENTURIES)
    ev = rng.choice(HIST_EVENTS)
    ev2 = rng.choice(HIST_EVENTS)
    city = rng.choice(ORIGIN_CITIES.get(p["origin"], ["Şamaxı"]))
    hist_lead = rng.choice([
        "Tarixi mənbələrdə", "Qədim salnamələrdə", "Arxiv materiallarında",
        "Orta əsr əlyazmalarında", "Klassik ədəbiyyatda", "Tarixçilərin araşdırmalarında",
        "Dövrün xronikalarında", "Şərq mənbələrində", "Müasir monoqrafiyalarda",
    ])
    hist_tail = rng.choice([
        "Bu irs sonrakı nəsillər üçün əsas istinad mənbəyinə çevrilib.",
        "Həmin dövrün hadisələri bir neçə tarixi risalədə təsvir edilib.",
        "Müxtəlif arxivlərdə bu fəaliyyətə aid nadir fərmanlar saxlanılır.",
        "Tarixşünaslıqda bu mərhələ dönüş nöqtəsi kimi qiymətləndirilir.",
        "Onun adı dövrün əsas mədəni və siyasi mərkəzləri ilə bağlıdır.",
        "Araşdırmaçılar bu şəxsiyyətin rolunu yüksək dəyərləndirirlər.",
        "Mənbələrdə onun diplomatiya və elm sahəsindəki təşəbbüsləri qeyd olunur.",
        "Bu ənənə sonrakı yüzilliklərdə də davam etdirilib.",
    ])
    s_style = "surname_only" if p["surname"] else "given_only"

    struct = rng.randrange(9)
    if struct == 0:
        ord_num = rng.choice(HIST_ORDINALS)
        title_pre = rng.choice(HIST_RULER_TITLES_PRE)
        if rng.random() < 0.5:
            b.txt(f"{hist_lead} ").hn(title_pre, "title").txt(f" {ord_num} ")
        else:
            b.txt(f"{hist_lead} {ord_num} ")
        emit_person(b, p, pick_case(rng, 0.75), style="given_only" if p["given"] else "full")
        b.txt(f" {cent} əsrdə {ev} {hist_tail}")
    elif struct == 1:
        hon = rng.choice(HIST_HONORIFICS_PRE)
        b.txt(f"{cent} əsrin görkəmli ziyalısı ").hn(hon, "title").txt(" ")
        emit_person(b, p, pick_case(rng, 0.75))
        b.txt(f" {city} mühitində fəaliyyət göstərərək {ev} {hist_tail}")
    elif struct == 2:
        hon = rng.choice(HIST_RULER_TITLES_POST)
        b.txt(f"{hist_lead} ")
        emit_person(b, p, "nom", style="given_only" if p["given"] else "full")
        b.txt(" ").hn(hon, "title")
        b.txt(" haqqında geniş məlumat verilir. ")
        emit_person(b, p, "gen", style="given_only" if p["given"] else "full")
        b.txt(f" {ev} {hist_tail}")
    elif struct == 3:
        if rng.random() < 0.55:
            g = rng.choice(["Abdullah", "Məhəmməd", "Əhməd", "Ömər", "Əli", "Həsən", "Yusif", "Xalid", "Səid", "Tariq", "İbrahim", "Cəfər"])
            fath = rng.choice(AR_NASAB_FATHERS)
            nasab = f"ibn {fath}"
            b.txt(f"{hist_lead} ")
            b.ent(g, "GIVENNAME").txt(" ").ent(inflect_az(nasab, pick_case(rng, 0.70)), "PATRONYMIC")
            b.txt(f" tərəfindən {city} şəhərində yazılmış əsərlər qeyd olunur. {ev.capitalize()} {hist_tail}")
        else:
            kunya = rng.choice(["İbn Sina", "İbn Xəldun", "İbn Rüşd"])
            b.txt(f"{hist_lead} böyük mütəfəkkir ")
            b.ent(inflect_az(kunya, pick_case(rng, 0.75)), "SURNAME")
            b.txt(f" fəlsəfə və elm sahəsində əvəzsiz irs qoyub. {ev.capitalize()} {hist_tail}")
    elif struct == 4:
        single = rng.choice(["Nizami", "Füzuli", "Nəsimi", "Babək", "Aristotel", "Platon", "Sokrat", "Homer", "Konfutsi", "Bülbül"])
        b.txt(f"{hist_lead} ")
        b.ent(inflect_az(single, pick_case(rng, 0.80)), "GIVENNAME")
        b.txt(f" yaradıcılığı və tarixi rolu {cent} əsr kontekstində təhlil edilir. ")
        b.ent(inflect_az(single, pick_case(rng, 0.65)), "GIVENNAME")
        b.txt(f" bağlı araşdırmalarda qeyd olunur ki, {ev} {hist_tail}")
    elif struct == 5:
        mf = rng.choice(MYTH_RELIGIOUS_FIGURES)
        myth_role = rng.choice(["ədalət rəmzi", "cəsarət nümunəsi", "hikmət simvolu", "qəhrəmanlıq obrazı", "müdrik şəxsiyyət"])
        b.txt(f"{hist_lead} ")
        b.ent(inflect_az(mf, pick_case(rng, 0.80)), "GIVENNAME")
        b.txt(f" surəti {myth_role} kimi təqdim olunur. Tədqiqatçılar ")
        b.ent(inflect_az(mf, "gen"), "GIVENNAME")
        b.txt(f" obrazını {city} folklor ənənəsi ilə müqayisə edirlər. {hist_tail}")
    elif struct == 6:
        p2 = bank.sample_public_figure(rng, "any", historical=True)
        b.txt(f"{cent} əsrdə ")
        emit_person(b, p, "com")
        b.txt(" ")
        emit_person(b, p2, "gen")
        b.txt(" yazışmaları arxivlərdə qorunub saxlanılır. ")
        emit_person(b, p, "gen", style=s_style)
        b.txt(f" {ev} {hist_tail}")
    elif struct == 7:
        hon = rng.choice(["Mirzə", "Şeyx", "Hacı", "Seyid"])
        b.txt(f"{hist_lead} ").hn(hon, "title").txt(" ")
        emit_person(b, p, "dat")
        b.txt(f" aid fərman və məktublar aşkar edilib. {ev2.capitalize()} {hist_tail}")
    else:
        b.txt(f"{city} salnaməsində qeyd olunur ki, ")
        emit_person(b, p, "gen")
        b.txt(f" dövründə {ev} Sonrakı nəsillər ")
        emit_person(b, p, "acc", style=s_style)
        b.txt(f" böyük ehtiramla yad ediblər. {hist_tail}")

    return b.build()


def gen_v5_foreign(rng: random.Random, bank: NameBankV5) -> tuple[str, list[dict], list[dict], list[dict]]:
    b = SpanBuilder()
    is_pub = rng.random() < 0.28
    p1 = bank.sample_public_figure(rng, "foreign") if is_pub else bank.sample_foreign_person(rng)
    p2 = bank.sample_public_figure(rng, "foreign") if rng.random() < 0.22 else bank.sample_foreign_person(rng)

    c1 = rng.choice(ORIGIN_COUNTRIES.get(p1["origin"], ["Avropa"]))
    c2 = rng.choice(ORIGIN_COUNTRIES.get(p2["origin"], ["ABŞ"]))
    city = rng.choice(ORIGIN_CITIES.get(p1["origin"], ["Berlin"]))
    verb = rng.choice(REPORTING_VERBS)
    pol = rng.choice(POLICY_CLAUSES)
    close = rng.choice(PUBLIC_CLOSINGS)

    struct = rng.randrange(9)
    if struct == 0:
        # Transliterated foreign name with heavy case suffixes + title
        t = rng.choice(TITLES_HEAD_POSS)
        b.txt(f"{c1} ").hn(t, "title").txt(" ")
        emit_person(b, p1, "com")
        b.txt(f" keçirilən görüşdə {c2} nümayəndəsi ")
        emit_person(b, p2, "nom")
        b.txt(f" {verb} {pol} {close}")
    elif struct == 1:
        # East Asian order spotlight (cn/kr)
        ea_orig = rng.choice(["cn", "kr"])
        pea = bank.sample_foreign_person(rng, origin=ea_orig)
        c_ea = rng.choice(ORIGIN_COUNTRIES[ea_orig])
        b.txt(f"{c_ea} nümayəndə heyətinə başçılıq edən ")
        emit_person(b, pea, "nom")
        b.txt(f" {city} forumunda çıxış edib. ")
        emit_person(b, pea, pick_case(rng, 0.70))
        b.txt(f" bağlı açıqlamada qeyd olunub ki, {pol}")
    elif struct == 2:
        # European particle spotlight (fon, fon der, van, de, di, dos)
        eu_orig = rng.choice(list(EU_PARTICLES_BY_ORIGIN))
        peu = bank.sample_foreign_person(rng, origin=eu_orig)
        if not peu["particle"]:
            peu["particle"] = rng.choice(EU_PARTICLES_BY_ORIGIN[eu_orig])
        c_eu = rng.choice(ORIGIN_COUNTRIES[eu_orig])
        b.txt(f"{c_eu} mətbuatı ")
        emit_person(b, peu, "gen")
        b.txt(f" yeni təşəbbüsünü geniş işıqlandırıb. ")
        emit_person(b, peu, "nom")
        b.txt(f" {verb} {pol} {close}")
    elif struct == 3:
        # Russian patronymic spotlight
        pru = bank.sample_foreign_person(rng, origin="ru")
        if not pru["patronymic"]:
            pru["patronymic"] = rng.choice(RU_PATRONYMIC_F if pru["gender"] == "f" else RU_PATRONYMIC_M)
        b.txt("Moskva konfransında ")
        emit_person(b, pru, "nom", style="full_patronymic")
        b.txt(f" əsas məruzə ilə çıxış edib. Müzakirələrdə ")
        emit_person(b, pru, "dat", style="surname_only")
        b.txt(f" bir sıra suallar ünvanlanıb. {close}")
    elif struct == 4:
        # Arabic hyphenated article surname spotlight (əl-, ər-, əs-, ən-)
        ar_surs = ["əl-Xarəzmi", "ər-Razi", "əs-Sisi", "ən-Nasir", "əs-Sədr", "əl-Mənsur", "əl-Fərabi", "əl-Biruni", "əl-Kindi", "əl-Qəzali"]
        par = bank.sample_foreign_person(rng, origin="ar")
        par["surname"] = rng.choice(ar_surs)
        b.txt(f"Regional forumda ")
        emit_person(b, par, "nom")
        b.txt(f" və ")
        emit_person(b, p2, "nom")
        b.txt(f" birgə bəyanatla çıxış ediblər. ")
        emit_person(b, par, "gen", style="surname_only")
        b.txt(f" fikrincə, {pol}")
    elif struct == 5:
        # Original-script parenthetical in foreign news
        b.txt(f"{c1} üzrə ekspert ")
        emit_person(b, p1, "nom")
        if p1["native"]:
            emit_native_paren(b, p1)
        b.txt(f" {city} şəhərində keçirilən seminarda {pol} ")
        b.txt("Onun həmkarı ")
        emit_person(b, p2, "abl")
        b.txt(" alınan şərhlər də hesabata daxil edilib.")
    elif struct == 6:
        # Inflected dative + accusative
        b.txt(f"{city} şəhərində ")
        emit_person(b, p1, "dat")
        b.txt(" yeni beynəlxalq mükafat təqdim edilib. Mərasimdə ")
        emit_person(b, p2, "acc")
        b.txt(f" təmsil edən nümayəndələr də iştirak ediblər. {close}")
    elif struct == 7:
        # Genitive + locative + surname_only
        b.txt(f"{c1} parlamentində ")
        emit_person(b, p1, "gen")
        b.txt(f" təqdim etdiyi qanun layihəsi müzakirə olunub. ")
        emit_person(b, p1, "nom", style="surname_only" if p1["surname"] else "full")
        b.txt(f" {verb} {pol}")
    else:
        # Bilateral press release
        b.txt(f"{rng.choice(OPENING_TIMES)} ")
        emit_person(b, p1, "nom")
        b.txt(" və ")
        emit_person(b, p2, "nom")
        b.txt(f" {city} şəhərində birgə saziş imzalayıblar. ")
        emit_person(b, p2, "com", style="surname_only" if p2["surname"] else "full")
        b.txt(f" aparılan danışıqlar uğurla başa çatıb. {close}")

    return b.build()


def _emit_eponym_sentence(b: SpanBuilder, rng: random.Random, ep_row: dict) -> None:
    ep = ep_row["eponym"]
    et = ep_row["type"]
    pool = {
        "person_toponym": EPONYM_CONTEXTS_TOPONYM,
        "person_org": EPONYM_CONTEXTS_ORG,
        "person_work": EPONYM_CONTEXTS_WORK,
        "person_award": EPONYM_CONTEXTS_AWARD,
    }[et]
    tmpl = rng.choice(pool)
    pre, post = tmpl.split("{ep}")
    if pre:
        b.txt(pre)
    b.hn(ep, et)
    if post:
        b.txt(post)


def gen_v5_hardneg_eponym(rng: random.Random, bank: NameBankV5) -> tuple[str, list[dict], list[dict], list[dict]]:
    b = SpanBuilder()
    n_eps = rng.choices([1, 2, 3], weights=[25, 55, 20])[0]
    chosen = rng.sample(bank.eponyms, k=n_eps)

    # Optional non-person lead-in
    if rng.random() < 0.35:
        b.txt(rng.choice([
            "Şəhər xəbərləri: ", "Mədəniyyət bülleteni: ", "Rəsmi elan: ",
            "İnfrastruktur icmalı: ", "Həftəlik xülasə: ", "Bölgə xəbərləri: ",
            "Mətbuat xülasəsi: ", "İctimai nəqliyyat məlumatı: ",
        ]))

    for idx, ep_row in enumerate(chosen):
        if idx > 0:
            b.txt(rng.choice([" ", " Eyni zamanda ", " Bundan əlavə, ", " Digər tərəfdən, ", " Həmçinin "]))
        _emit_eponym_sentence(b, rng, ep_row)

    if rng.random() < 0.45:
        b.txt(" " + rng.choice(COMMONWORD_SECOND_SENTENCES))

    return b.build()


def gen_v5_mixed_person_eponym(rng: random.Random, bank: NameBankV5) -> tuple[str, list[dict], list[dict], list[dict]]:
    b = SpanBuilder()
    use_matched = bool(bank.eponyms_with_person) and rng.random() < 0.70
    if use_matched:
        ep_row, pf_raw = rng.choice(bank.eponyms_with_person)
        p = {
            "given": pf_raw["given"], "surname": pf_raw["surname"],
            "patronymic": pf_raw["patronymic"], "gender": pf_raw["gender"] or "m",
            "origin": pf_raw["origin"] or "az", "native": pf_raw["native"],
            "role": pf_raw["role"], "birth_year": pf_raw["birth_year"],
            "death_year": pf_raw["death_year"], "is_public": True,
            "particle": "", "east_asian": pf_raw["origin"] in EAST_ASIAN_ORIGINS,
        }
    else:
        ep_row = rng.choice(bank.eponyms)
        is_foreign = rng.random() < 0.15
        p = bank.sample_foreign_person(rng) if is_foreign else bank.sample_az_person(rng)

    ep = ep_row["eponym"]
    et = ep_row["type"]
    role = p["role"] or rng.choice(NEWS_PEOPLE_PROFESSIONS)
    op = rng.choice(OPENING_TIMES)
    close = rng.choice(COMMONWORD_SECOND_SENTENCES)
    ev_phrase = rng.choice([
        "yaradıcılıq irsini və xidmətlərini xatırlayıblar",
        "əsərlərindən nümunələr səsləndiriblər",
        "həyat yoluna dair sənədli filmi izləyiblər",
        "arxiv materialları əsasında məruzələr təqdim ediblər",
        "mədəniyyət tarixindəki rolunu müzakirə ediblər",
        "xatirəsinə həsr olunan proqramı təqdim ediblər",
    ])
    s_style = "surname_only" if p["surname"] else "given_only"

    struct = rng.randrange(8)
    if struct == 0:
        b.txt(f"{op} qeyd olunub ki, bu məkan görkəmli {role} ")
        emit_person(b, p, "gen")
        b.txt(" şərəfinə adlandırılıb. ")
        _emit_eponym_sentence(b, rng, ep_row)
    elif struct == 1:
        _emit_eponym_sentence(b, rng, ep_row)
        b.txt(f" Qeyd edək ki, tədbirdə {role} ")
        emit_person(b, p, "dat")
        b.txt(f" həsr olunmuş bölmə də açılıb. {close}")
    elif struct == 2:
        b.txt(f"{op} mərasim ")
        b.hn(ep, et)
        b.txt(" ərazisində təşkil olunub. İştirakçılar ")
        emit_person(b, p, "gen")
        b.txt(f" {ev_phrase}. {close}")
    elif struct == 3:
        b.txt(f"{op} tanınmış {role} ")
        emit_person(b, p, "dat")
        b.txt(" həsr olunan sərgi ")
        b.hn(ep, et)
        b.txt(f" binasında açılıb. Ziyarətçilər ")
        emit_person(b, p, "gen", style=s_style)
        b.txt(f" əlyazmaları ilə tanış olublar. {close}")
    elif struct == 4:
        b.txt(f"{op} ")
        emit_person(b, p, "com")
        b.txt(" bağlı konfrans ")
        b.hn(ep, et)
        b.txt(f" çərçivəsində baş tutub. {close}")
    elif struct == 5:
        b.txt(f"{op} xatirə gecəsində ")
        emit_person(b, p, "acc")
        b.txt(" yad edən çıxışçılar ")
        b.hn(ep, et)
        b.txt(f" fəaliyyətinin əhəmiyyətini vurğulayıblar. {close}")
    elif struct == 6:
        b.txt(f"{op} mənbələrdə qeyd olunur ki, ")
        b.hn(ep, et)
        b.txt(f" məhz {role} ")
        emit_person(b, p, "gen")
        b.txt(f" adını daşıyır. {close}")
    else:
        _emit_eponym_sentence(b, rng, ep_row)
        b.txt(f" Layihə çərçivəsində ")
        emit_person(b, p, "abl")
        b.txt(f" bəhs edən yeni nəşr təqdim edilib. {close}")

    return b.build()


def gen_v5_commonword(rng: random.Random, bank: NameBankV5) -> tuple[str, list[dict], list[dict], list[dict]]:
    b = SpanBuilder()
    n_words = rng.choices([1, 2], weights=[55, 45])[0]
    chosen = rng.sample(COMMON_WORDS, k=n_words)

    if rng.random() < 0.35:
        b.txt(rng.choice([
            "Günün icmalı: ", "Qısa qeyd: ", "Mətbuatdan: ", "Müşahidə: ",
            "Analitik xülasə: ", "Bölgə xəbərləri: ", "Mədəniyyət guşəsi: ",
        ]))

    for idx, cw in enumerate(chosen):
        if idx > 0:
            b.txt(rng.choice([" ", " Eyni zamanda ", " Bundan başqa, ", " Digər məlumatda bildirilir ki, "]))
        tmpl = rng.choice(COMMONWORD_SENTENCES[cw])
        pre, post = tmpl.split("{w}")
        if pre:
            b.txt(pre)
        b.hn(cw, "commonword")
        if post:
            b.txt(post)

    if rng.random() < 0.60:
        b.txt(" " + rng.choice(COMMONWORD_SECOND_SENTENCES))

    return b.build()


def gen_v5_pii_free(rng: random.Random, bank: NameBankV5) -> tuple[str, list[dict], list[dict], list[dict]]:
    b = SpanBuilder()
    domains = list(PII_FREE_DOMAINS.keys())
    dom1 = rng.choice(domains)
    s_pool = PII_FREE_DOMAINS[dom1]
    k = rng.choices([2, 3, 4], weights=[35, 45, 20])[0]
    sents = rng.sample(s_pool, k=min(k, len(s_pool)))

    # Optionally mix a sentence from a second domain or add a header/transition
    if rng.random() < 0.40:
        header = rng.choice([
            "Rəsmi bülleten — ", "Həftəlik icmal: ", "Statistik məlumat: ",
            "İqtisadi xülasə: ", "Elmi xəbərlər: ", "Coğrafiya qeydi: ",
            "İdman icmalı: ", "Hava proqnozu: ", "Regional hesabat: ",
            "Aylıq monitorinq: ", "Texniki xülasə: ", "Mətbuat bülleteni: ",
        ])
        b.txt(header)
    b.txt(sents[0])
    connectors = [" ", " Bundan əlavə, ", " Eyni zamanda ", " Qeyd olunur ki, ", " Paralel olaraq "]
    for s in sents[1:]:
        conn = rng.choice(connectors)
        if conn != " ":
            s_adj = az_lower(s[0]) + s[1:]
            b.txt(conn + s_adj)
        else:
            b.txt(" " + s)
    if rng.random() < 0.45:
        b.txt(" " + rng.choice(COMMONWORD_SECOND_SENTENCES))
    return b.build()


FAMILY_GENERATORS = {
    "v5_news_public": gen_v5_news_public,
    "v5_news_people": gen_v5_news_people,
    "v5_bio": gen_v5_bio,
    "v5_historical": gen_v5_historical,
    "v5_foreign": gen_v5_foreign,
    "v5_hardneg_eponym": gen_v5_hardneg_eponym,
    "v5_mixed_person_eponym": gen_v5_mixed_person_eponym,
    "v5_commonword": gen_v5_commonword,
    "v5_pii_free": gen_v5_pii_free,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_row_sanity(row: dict) -> bool:
    """Quick self-check to guarantee exact offsets and no forbidden title/particle inside spans."""
    t = row["text"]
    lower_row = row["metadata"]["case"] == "lower"
    intervals: list[tuple[int, int]] = []
    for sp in row["spans"]:
        s, e, tx, lab = sp["start"], sp["end"], sp["text"], sp["label"]
        if not (0 <= s < e <= len(t) and t[s:e] == tx and tx == tx.strip()):
            return False
        toks = tx.split()
        lows = [az_lower(x) for x in toks]
        if lab in ("GIVENNAME", "SURNAME", "PATRONYMIC"):
            if len(toks) >= 2 and (lows[0] in (HONORIFICS | POSITIONS) or lows[-1] in HONORIFICS):
                return False
            if len(toks) == 1 and lows[0] in POSITIONS:
                return False
            if lab == "SURNAME" and ((len(toks) >= 2 and lows[0] in PARTICLES) or lows[0].startswith(("al-", "el-"))):
                return False
            if not lower_row and tx == az_lower(tx) and az_lower(tx) in COMMON_WORDS:
                return False
        intervals.append((s, e))
    for ini in row["initials"]:
        s, e, tx = ini["start"], ini["end"], ini["text"]
        if not (0 <= s < e <= len(t) and e - s == 1 and t[s:e] == tx and tx.isalpha()):
            return False
        intervals.append((s, e))
    for hn in row["metadata"]["hard_negatives"]:
        s, e, tx = hn["start"], hn["end"], hn["text"]
        if not (0 <= s < e <= len(t) and t[s:e] == tx and tx == tx.strip()):
            return False
        intervals.append((s, e))
    intervals.sort()
    for (_, e1), (s2, _) in zip(intervals, intervals[1:]):
        if s2 < e1:
            return False
    return True


def main() -> None:
    rng = random.Random(SEED)
    bank = NameBankV5(NAMES_DIR)
    print(
        f"Loaded names_v5: az_given={len(bank.az_given_all)}, az_surnames={len(bank.az_surnames)}, "
        f"fg={len(bank.fg_all)}, fs={len(bank.fs_all)}, pub={len(bank.pub_all)}, eponyms={len(bank.eponyms)}",
        flush=True,
    )

    new_rows: list[dict] = []
    for fam, target in FAMILY_TARGETS.items():
        gen_fn = FAMILY_GENERATORS[fam]
        made = 0
        tries = 0
        while made < target and tries < target * 5:
            tries += 1
            text, spans, initials, hns = gen_fn(rng, bank)
            text, spans, initials, hns, cmode = apply_random_case(rng, text, spans, initials, hns)
            spans.sort(key=lambda x: x["start"])
            initials.sort(key=lambda x: x["start"])
            hns.sort(key=lambda x: x["start"])
            row = {
                "doc_id": f"v5-{fam}-{made:06d}",
                "family": fam,
                "split": "train",
                "text": text,
                "spans": spans,
                "initials": initials,
                "metadata": {
                    "pii_free": len(spans) == 0,
                    "source": "v5",
                    "case": cmode,
                    "hard_negatives": hns,
                },
            }
            if not validate_row_sanity(row):
                continue
            new_rows.append(row)
            made += 1
        assert made == target, f"Failed to reach target for {fam}: {made} < {target}"
        print(f"  built {fam}: {made} rows", flush=True)

    # Read all v3 rows verbatim as raw JSON lines (guaranteed byte-for-byte unchanged)
    v3_lines = [l for l in V3_TRAIN.read_text(encoding="utf-8").splitlines() if l.strip()]
    new_lines = [json.dumps(r, ensure_ascii=False) for r in new_rows]

    all_lines = v3_lines + new_lines
    rng.shuffle(all_lines)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_v5 = OUT_DIR / "train_v5.jsonl"
    out_gliner = OUT_DIR / "train_gliner_v5.jsonl"

    payload = "\n".join(all_lines) + "\n"
    out_v5.write_text(payload, encoding="utf-8")
    out_gliner.write_text(payload, encoding="utf-8")

    sha_v5 = sha256_file(out_v5)
    sha_gliner = sha256_file(out_gliner)

    # Compute stats
    fam_counts_new = Counter(r["family"] for r in new_rows)
    label_counts_new = Counter(sp["label"] for r in new_rows for sp in r["spans"])
    fam_counts_all = Counter(fam_counts_new)
    label_counts_all = Counter(label_counts_new)
    for l in v3_lines:
        r = json.loads(l)
        fam_counts_all[r.get("family", "unknown")] += 1
        for sp in r.get("spans", []):
            label_counts_all[sp["label"]] += 1

    uniq_given = {az_lower(sp["text"]) for r in new_rows for sp in r["spans"] if sp["label"] == "GIVENNAME"}
    uniq_surname = {az_lower(sp["text"]) for r in new_rows for sp in r["spans"] if sp["label"] == "SURNAME"}

    stats = {
        "seed": SEED,
        "v3_rows": len(v3_lines),
        "new_rows": len(new_rows),
        "total_rows": len(all_lines),
        "new_rows_by_family": dict(sorted(fam_counts_new.items())),
        "all_rows_by_family": dict(sorted(fam_counts_all.items())),
        "new_label_counts": dict(sorted(label_counts_new.items())),
        "all_label_counts": dict(sorted(label_counts_all.items())),
        "unique_given_surface_new": len(uniq_given),
        "unique_surname_surface_new": len(uniq_surname),
        "sha256": {
            "train_v5.jsonl": sha_v5,
            "train_gliner_v5.jsonl": sha_gliner,
        },
    }
    (OUT_DIR / "v5_build_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nWrote {len(all_lines)} rows to {out_v5} and {out_gliner}")
    print(f"sha256 train_v5.jsonl:        {sha_v5}")
    print(f"sha256 train_gliner_v5.jsonl: {sha_gliner}")


if __name__ == "__main__":
    main()
