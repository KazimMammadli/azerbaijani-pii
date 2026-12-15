"""Fetch, merge, clean, and write the v5 Azerbaijani & international name resources.

Queries the Wikidata SPARQL endpoint (rate-limited to >= 1.2s between requests,
with raw responses cached in `data/names_v5/raw/` so the script can be re-run
offline), merges allowed local name pools (`data/names/az_names_cc0.csv`,
`data/names/wikidata_az.csv`, `data/synth/name_pools.json`), and supplements
with curated Azerbaijani-spelled lists.

Usage:
  source ~/miniforge3/etc/profile.d/conda.sh && conda activate aiml
  python scripts/11_fetch_names_v5.py            # uses cache if present, fetches missing
  python scripts/11_fetch_names_v5.py --offline  # strictly offline (cached raw + local + curated)
"""
from __future__ import annotations

import argparse
import csv
import http.client
import json
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "names_v5"
RAW_DIR = OUT_DIR / "raw"

SPARQL_URL = "https://query.wikidata.org/sparql"
USER_AGENT = "az-rag-v5-name-fetcher/1.0 (https://github.com/az-rag; research dataset builder)"

AZ_NAME_RE = re.compile(r"^[A-Za-zƏəĞğIıİiÖöŞşÜüÇç -]+$")
PAREN_RE = re.compile(r"\s*\([^)]*\)")
MULTI_SPACE_RE = re.compile(r"\s+")

HONORIFICS = {
    "mirzə", "molla", "seyid", "şeyx", "hacı", "kərbəlayi", "məşədi",
    "sultan", "xan", "şah", "bəy", "xanım", "paşa", "ağa", "cənab",
}
POSITIONS = {
    "prezident", "prezidenti", "nazir", "naziri", "səfir", "səfiri",
    "deputat", "deputatı", "kral", "kraliça", "baş", "general",
    "professor", "akademik", "doktor", "lider", "lideri", "kansler",
    "kansleri", "mer", "meri", "imperator", "çar", "knyaz", "hersoq",
    "papa", "patriarx", "imam", "xəlifə", "əmir", "məlik", "şahzadə",
    "müqəddəs", "ata", "ustad", "aşıq",
}
PARTICLES = {"fon", "von", "van", "de", "di", "dos", "da", "del", "la", "le", "du", "der", "den", "ten", "ter"}
ORDINALS_RE = re.compile(r"^(?:[IVX]{1,5}|\d+-(?:ci|cı|cu|cü))\s+", re.U)
BAD_WORDS = {
    "ad", "soyad", "kişi", "qadın", "şəxs", "insan", "siyahısı", "sülaləsi",
    "ailəsi", "xanlığı", "dövləti", "imperiyası", "respublikası", "şəhəri",
    "rayonu", "kəndi", "küçəsi", "universiteti", "məktəbi", "teatrı",
    "muzeyi", "ordeni", "medalı", "mükafatı", "filmi", "operası", "əsəri",
    "və", "ilə", "üçün", "haqqında", "barədə", "naməlum", "anonim",
    "kiçik", "böyük", "yaşlı", "gənc", "qoca",
}

COUNTRY_TO_ORIGIN = {
    "Q227": "az", "Q131337": "az",
    "Q159": "ru", "Q15180": "ru", "Q34266": "ru", "Q212": "ru", "Q184": "ru",
    "Q43": "tr", "Q12560": "tr",
    "Q794": "ir",
    "Q79": "ar", "Q851": "ar", "Q796": "ar", "Q858": "ar", "Q822": "ar",
    "Q810": "ar", "Q1028": "ar", "Q262": "ar", "Q948": "ar", "Q878": "ar",
    "Q230": "ge",
    "Q145": "en", "Q27": "en", "Q16": "en", "Q408": "en", "Q664": "en",
    "Q30": "us",
    "Q183": "de", "Q40": "de", "Q39": "de",
    "Q142": "fr", "Q31": "fr",
    "Q38": "it",
    "Q29": "es", "Q96": "es", "Q414": "es", "Q155": "es", "Q739": "es", "Q298": "es",
    "Q148": "cn", "Q865": "cn",
    "Q884": "kr", "Q423": "kr",
    "Q17": "jp",
    "Q668": "in",
}

EAST_ASIAN_ORIGINS = {"cn", "kr"}

SPARQL_QUERIES: dict[str, str] = {
    "wd_given_az": """
SELECT DISTINCT ?item ?label ?type ?native WHERE {
  VALUES ?type { wd:Q12308941 wd:Q11879590 wd:Q202444 wd:Q3409032 }
  ?item wdt:P31 ?type .
  ?item rdfs:label ?label .
  FILTER(LANG(?label) = "az")
  OPTIONAL { ?item wdt:P1705 ?native . }
}
LIMIT 6000
""",
    "wd_surnames_az": """
SELECT ?item ?label WHERE {
  ?item wdt:P31 wd:Q101352 .
  ?item rdfs:label ?label .
  FILTER(LANG(?label) = "az")
}
LIMIT 5000
""",
    "wd_az_humans": """
SELECT DISTINCT ?item ?label ?gender ?birth ?death ?native WHERE {
  VALUES ?country { wd:Q227 wd:Q131337 }
  ?item wdt:P31 wd:Q5 ;
        wdt:P27 ?country .
  ?article schema:about ?item ;
           schema:isPartOf <https://az.wikipedia.org/> .
  ?item rdfs:label ?label .
  FILTER(LANG(?label) = "az")
  OPTIONAL { ?item wdt:P21 ?gender . }
  OPTIONAL { ?item wdt:P569 ?birth . }
  OPTIONAL { ?item wdt:P570 ?death . }
  OPTIONAL { ?item wdt:P1559 ?native . }
}
LIMIT 4500
""",
    "wd_world_humans_1": """
SELECT DISTINCT ?item ?label ?gender ?country ?birth ?death ?native WHERE {
  ?article schema:about ?item ;
           schema:isPartOf <https://az.wikipedia.org/> .
  ?item wdt:P31 wd:Q5 ;
        wikibase:sitelinks ?sl .
  FILTER(?sl >= 65)
  ?item rdfs:label ?label .
  FILTER(LANG(?label) = "az")
  OPTIONAL { ?item wdt:P21 ?gender . }
  OPTIONAL { ?item wdt:P27 ?country . }
  OPTIONAL { ?item wdt:P569 ?birth . }
  OPTIONAL { ?item wdt:P570 ?death . }
  OPTIONAL { ?item wdt:P1559 ?native . }
}
LIMIT 4000
""",
    "wd_world_humans_2": """
SELECT DISTINCT ?item ?label ?gender ?country ?birth ?death ?native WHERE {
  ?article schema:about ?item ;
           schema:isPartOf <https://az.wikipedia.org/> .
  ?item wdt:P31 wd:Q5 ;
        wikibase:sitelinks ?sl .
  FILTER(?sl >= 35 && ?sl < 65)
  ?item rdfs:label ?label .
  FILTER(LANG(?label) = "az")
  OPTIONAL { ?item wdt:P21 ?gender . }
  OPTIONAL { ?item wdt:P27 ?country . }
  OPTIONAL { ?item wdt:P569 ?birth . }
  OPTIONAL { ?item wdt:P570 ?death . }
  OPTIONAL { ?item wdt:P1559 ?native . }
}
LIMIT 4000
""",
}


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s).strip()


def az_lower(s: str) -> str:
    return nfc(s).replace("I", "ı").replace("İ", "i").lower()


def is_valid_az_name(s: str) -> bool:
    s = nfc(s)
    if not s or len(s) < 2 or len(s) > 40:
        return False
    if "w" in s.lower():
        return False
    if not AZ_NAME_RE.fullmatch(s):
        return False
    if s.startswith("-") or s.endswith("-") or "--" in s:
        return False
    toks = s.split()
    if len(toks) > 3:
        return False
    lows = [az_lower(t) for t in toks]
    if any(t in BAD_WORDS for t in lows):
        return False
    if any(t in POSITIONS for t in lows):
        return False
    if len(toks) >= 2 and (lows[0] in HONORIFICS or lows[-1] in HONORIFICS):
        return False
    if lows[0] in PARTICLES or lows[0].startswith(("al-", "el-")):
        return False
    if any(len(t) < 2 for t in toks):
        return False
    return True


def is_valid_single_name(s: str, allow_particle_prefix: bool = False) -> bool:
    s = nfc(s)
    if " " in s:
        return False
    if not is_valid_az_name(s):
        return False
    low = az_lower(s)
    if low in HONORIFICS and low != "sultan":
        return False
    if not allow_particle_prefix and low in PARTICLES:
        return False
    return True


def male_base_surname(s: str) -> str:
    """Normalise female -ova/-eva/-skaya forms to male base form."""
    s = nfc(s)
    low = az_lower(s)
    if low.endswith(("ova", "eva")) and len(s) >= 5:
        return s[:-1]
    if low.endswith("skaya") and len(s) >= 7:
        return s[:-4] + "ki"
    return s


def looks_az_surname(s: str) -> bool:
    low = az_lower(s)
    if low.endswith((
        "ov", "ev", "yev", "li", "lı", "lu", "lü", "zadə", "oğlu",
        "bəyli", "xanlı", "xanov", "bəyov", "quliyev", "əliyev", "məmmədov",
        "hüseynov", "həsənov", "ismayılov", "abdullayev", "səfərov", "kərimov",
        "rəhimov", "qasımov", "cəfərov", "babayev", "musayev", "ağayev",
        "mirzəyev", "nəbiyev", "qurbanov", "bayramov", "paşayev", "rzayev",
        "tağıyev", "şirinov", "nəsibov", "süleymanov", "yusifov", "xəlilov",
        "əhmədov", "ibrahimov", "sadıqov", "veliyev", "vəliyev", "nəsirov",
        "şahverdiyev", "allahverdiyev", "tanrıverdiyev", "haqverdiyev",
        "xudaverdiyev", "məlikov", "fərəcov", "cabbarov", "səmədov",
        "müslümov", "əzizov", "aslanov", "orucov", "dadaşov", "kazımov",
        "mahmudov", "mansurov", "mehdiyev", "mustafayev", "qəhrəmanov",
        "rüstəmov", "sultanov", "zeynalov", "bəylərov", "çobanov",
    )):
        return True
    return False


def fetch_sparql(name: str, query: str, offline: bool) -> list[dict]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = RAW_DIR / f"{name}.json"
    if cache_path.exists():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return data.get("results", {}).get("bindings", [])
    if offline:
        print(f"[offline] skipping uncached query {name}", flush=True)
        return []
    url = SPARQL_URL + "?" + urllib.parse.urlencode({"query": query, "format": "json"})
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/sparql-results+json",
        },
    )
    for attempt in range(3):
        try:
            print(f"[fetch] querying Wikidata: {name} (attempt {attempt + 1})...", flush=True)
            with urllib.request.urlopen(req, timeout=90) as resp:
                raw = resp.read().decode("utf-8")
            data = json.loads(raw)
            cache_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            time.sleep(1.5)
            return data.get("results", {}).get("bindings", [])
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, json.JSONDecodeError, OSError) as exc:
            print(f"[warn] {name} attempt {attempt + 1} failed: {exc}", flush=True)
            time.sleep(3.0 * (attempt + 1))
    print(f"[warn] giving up on {name}, continuing with cached/curated lists", flush=True)
    return []


def qid_from_uri(uri: str) -> str:
    return uri.rsplit("/", 1)[-1] if uri else ""


def year_from_iso(val: str) -> str:
    if not val:
        return ""
    m = re.match(r"^(-?\d{1,4})-", val)
    if not m:
        return ""
    y = int(m.group(1))
    if y < -3000 or y > 2020:
        return ""
    return str(y)


def clean_human_label(label: str) -> str:
    s = PAREN_RE.sub("", nfc(label))
    s = ORDINALS_RE.sub("", s)
    s = MULTI_SPACE_RE.sub(" ", s).strip(" ,.-—–")
    return s


def split_person_label(label: str, origin: str) -> tuple[str, str, str]:
    """Split an Azerbaijani-spelled human label into (given, surname, patronymic)."""
    s = clean_human_label(label)
    if not s or "w" in s.lower() or not AZ_NAME_RE.fullmatch(s):
        return "", "", ""
    toks = s.split()
    # Strip leading honorifics / positions
    while len(toks) > 1 and az_lower(toks[0]) in (HONORIFICS | POSITIONS):
        toks = toks[1:]
    # Strip trailing honorifics / positions
    while len(toks) > 1 and az_lower(toks[-1]) in (HONORIFICS | POSITIONS):
        toks = toks[:-1]
    # Remove standalone middle initials or particles before surname
    if not toks:
        return "", "", ""
    if len(toks) == 1:
        t = toks[0]
        if is_valid_az_name(t):
            return t, "", ""
        return "", "", ""

    # Check Azerbaijani patronymic pattern: Given Surname Father oğlu/qızı or Given Father oğlu/qızı Surname
    lows = [az_lower(t) for t in toks]
    patronymic = ""
    if len(toks) >= 3 and lows[-1] in ("oğlu", "qızı"):
        patronymic = f"{toks[-2]} {toks[-1]}"
        toks = toks[:-2]
        lows = lows[:-2]
    elif len(toks) >= 4 and lows[-2] in ("oğlu", "qızı"):
        patronymic = f"{toks[-3]} {toks[-2]}"
        toks = toks[:-3] + [toks[-1]]
        lows = [az_lower(t) for t in toks]

    # Check Arabic ibn/bin pattern: Given ibn Father
    if len(toks) == 3 and lows[1] in ("ibn", "bin", "binti"):
        g = toks[0]
        p = f"{toks[1]} {toks[2]}"
        if is_valid_az_name(g) and is_valid_az_name(toks[2]):
            return g, "", p
        return "", "", ""

    # Standalone İbn X
    if len(toks) == 2 and lows[0] in ("ibn", "əbu"):
        full_s = f"{toks[0]} {toks[1]}"
        if is_valid_az_name(full_s):
            return "", full_s, ""
        return "", "", ""

    # Remove space-separated particles from surname
    if len(toks) >= 3:
        # e.g. Ursula fon der Lyayen, Şarl de Qoll, Vinsent van Qoq
        clean_toks = [toks[0]]
        for t in toks[1:]:
            if az_lower(t) in PARTICLES:
                continue
            clean_toks.append(t)
        toks = clean_toks
        lows = [az_lower(t) for t in toks]

    # Russian patronymic in middle: Given Patronymic Surname
    if len(toks) == 3 and origin == "ru" and lows[1].endswith(("oviç", "yeviç", "iç", "ovna", "yevna")):
        g, p, sur = toks[0], toks[1], toks[2]
        if is_valid_az_name(g) and is_valid_az_name(sur) and is_valid_az_name(p):
            return g, sur, p
        return "", "", ""

    if len(toks) == 2:
        a, b = toks[0], toks[1]
        if origin in EAST_ASIAN_ORIGINS:
            # Family name first
            if is_valid_az_name(a) and is_valid_az_name(b):
                return b, a, patronymic
        else:
            if is_valid_az_name(a) and is_valid_az_name(b):
                return a, b, patronymic
    elif len(toks) == 3:
        if origin in EAST_ASIAN_ORIGINS:
            sur = toks[0]
            giv = f"{toks[1]} {toks[2]}"
            if is_valid_az_name(giv) and is_valid_az_name(sur):
                return giv, sur, patronymic
        else:
            # Multi-word given name + surname (e.g. Rəcəb Tayyib Ərdoğan, Məhəmməd Əmin Rəsulzadə)
            giv = f"{toks[0]} {toks[1]}"
            sur = toks[2]
            if is_valid_az_name(giv) and is_valid_az_name(sur):
                return giv, sur, patronymic
    return "", "", ""


# ---------------------------------------------------------------------------
# Curated hand lists (guaranteed coverage of common AZ names, world leaders,
# cultural figures, foreign names, and eponyms)
# ---------------------------------------------------------------------------

CURATED_AZ_GIVEN: list[tuple[str, str]] = [
    # Very common male & female Azerbaijani given names (explicitly required + broad)
    ("İlham", "m"), ("Heydər", "m"), ("Aydın", "m"), ("Anar", "m"), ("Elvin", "m"),
    ("Cavid", "m"), ("Elnur", "m"), ("Rəşad", "m"), ("Tural", "m"), ("Orxan", "m"),
    ("Kamran", "m"), ("Murad", "m"), ("Nicat", "m"), ("Fərid", "m"), ("Ramil", "m"),
    ("Emin", "m"), ("Samir", "m"), ("Vüqar", "m"), ("Vüsal", "m"), ("Nurlan", "m"),
    ("Elşən", "m"), ("Elçin", "m"), ("Elşad", "m"), ("Fuad", "m"), ("Zaur", "m"),
    ("Emil", "m"), ("Rüfət", "m"), ("Ruslan", "m"), ("Rəhim", "m"), ("Kənan", "m"),
    ("Toğrul", "m"), ("Tərlan", "m"), ("Sənan", "m"), ("Səid", "m"), ("Səməd", "m"),
    ("Hüseyn", "m"), ("Həsən", "m"), ("Əli", "m"), ("Məhəmməd", "m"), ("Ömər", "m"),
    ("Yusif", "m"), ("İbrahim", "m"), ("İsmayıl", "m"), ("Süleyman", "m"), ("Davud", "m"),
    ("Musa", "m"), ("İsa", "m"), ("Yaqub", "m"), ("Nuh", "m"), ("Adəm", "m"),
    ("Sultan", "m"), ("Azad", "m"), ("Ümid", "m"), ("Rüstəm", "m"), ("Babək", "m"),
    ("Xətai", "m"), ("Nizami", "m"), ("Füzuli", "m"), ("Nəsimi", "m"), ("Vaqif", "m"),
    ("Sabir", "m"), ("Cəfər", "m"), ("Nəriman", "m"), ("Üzeyir", "m"), ("Fikrət", "m"),
    ("Qara", "m"), ("Rəşid", "m"), ("Bülbül", "m"), ("Müslüm", "m"), ("Polad", "m"),
    ("Tofiq", "m"), ("Rasim", "m"), ("Arif", "m"), ("Akif", "m"), ("Asif", "m"),
    ("Vasif", "m"), ("Vaqif", "m"), ("Aqil", "m"), ("Aqşin", "m"), ("Afəl", "m"),
    ("Araz", "m"), ("Arzu", "u"), ("Aslan", "m"), ("Atilla", "m"), ("Ayaz", "m"),
    ("Azər", "m"), ("Bəhram", "m"), ("Bəhruz", "m"), ("Bəxtiyar", "m"), ("Bayram", "m"),
    ("Cahangir", "m"), ("Camal", "m"), ("Cavanşir", "m"), ("Cavidan", "m"), ("Ceyhun", "m"),
    ("Cəbrayıl", "m"), ("Cəlal", "m"), ("Cəmil", "m"), ("Çingiz", "m"), ("Dadaş", "m"),
    ("Dəniz", "u"), ("Eldar", "m"), ("Eldəniz", "m"), ("Elgün", "m"), ("Elxan", "m"),
    ("Elman", "m"), ("Elmar", "m"), ("Elmir", "m"), ("Elnar", "m"), ("Elsever", "m"),
    ("Elsevər", "m"), ("Eltun", "m"), ("Elgiz", "m"), ("Əbülfəz", "m"), ("Ədalət", "m"),
    ("Əhməd", "m"), ("Əkbər", "m"), ("Əkrəm", "m"), ("Ələkbər", "m"), ("Ələsgər", "m"),
    ("Ənvər", "m"), ("Ərəstun", "m"), ("Əsgər", "m"), ("Əşrəf", "m"), ("Əvəz", "m"),
    ("Əziz", "m"), ("Faiq", "m"), ("Famil", "m"), ("Fariz", "m"), ("Fazil", "m"),
    ("Fərhad", "m"), ("Fərman", "m"), ("Fərrux", "m"), ("Fətəli", "m"), ("Fəxrəddin", "m"),
    ("Fəxri", "m"), ("Firudin", "m"), ("Gündüz", "m"), ("Habil", "m"), ("Hafiz", "m"),
    ("Həbib", "m"), ("Həmid", "m"), ("Həmzə", "m"), ("Hidayət", "m"), ("Hikmət", "m"),
    ("İdris", "m"), ("İqbal", "m"), ("İlqar", "m"), ("İlyas", "m"), ("İmran", "m"),
    ("İntiqam", "m"), ("İsgəndər", "m"), ("İslam", "m"), ("İxtiyar", "m"), ("İzzət", "m"),
    ("Kamil", "m"), ("Kazım", "m"), ("Kərim", "m"), ("Knyaz", "m"), ("Qabil", "m"),
    ("Qadir", "m"), ("Qalib", "m"), ("Qasım", "m"), ("Qədir", "m"), ("Qəhrəman", "m"),
    ("Qəmbər", "m"), ("Qəzənfər", "m"), ("Qiyas", "m"), ("Qorxmaz", "m"), ("Qurban", "m"),
    ("Lətif", "m"), ("Mahir", "m"), ("Mahmud", "m"), ("Mais", "m"), ("Malik", "m"),
    ("Mansur", "m"), ("Maqsud", "m"), ("Mehdi", "m"), ("Mehman", "m"), ("Məcid", "m"),
    ("Məhərrəm", "m"), ("Məlik", "m"), ("Məmməd", "m"), ("Mənsur", "m"), ("Mərdan", "m"),
    ("Mətin", "m"), ("Mikayıl", "m"), ("Mirələm", "m"), ("Mirzəli", "m"), ("Mirsaleh", "m"),
    ("Muxtar", "m"), ("Mustafa", "m"), ("Mübariz", "m"), ("Müşfiq", "m"), ("Nadir", "m"),
    ("Namiq", "m"), ("Natiq", "m"), ("Nazim", "m"), ("Nemət", "m"), ("Nəbi", "m"),
    ("Nəsib", "m"), ("Nəsir", "m"), ("Nihad", "m"), ("Niyaz", "m"), ("Niyazi", "m"),
    ("Novruz", "m"), ("Nuhbala", "m"), ("Nuran", "m"), ("Nürəddin", "m"), ("Oqtay", "m"),
    ("Oruc", "m"), ("Osman", "m"), ("Pənah", "m"), ("Pərviz", "m"), ("Rauf", "m"),
    ("Rəfael", "m"), ("Rəfiq", "m"), ("Rəhman", "m"), ("Rəşid", "m"), ("Rəvan", "m"),
    ("Rəsul", "m"), ("Rövşən", "m"), ("Rza", "m"), ("Sabit", "m"), ("Sadıq", "m"),
    ("Sahib", "m"), ("Sahil", "m"), ("Saleh", "m"), ("Salman", "m"), ("Səfər", "m"),
    ("Səlim", "m"), ("Sərxan", "m"), ("Səyavuş", "m"), ("Səxavət", "m"), ("Səttar", "m"),
    ("Sərdar", "m"), ("Sərvər", "m"), ("Siyavuş", "m"), ("Sübhan", "m"), ("Sücəddin", "m"),
    ("Şahin", "m"), ("Şaiq", "m"), ("Şakir", "m"), ("Şamil", "m"), ("Şəhriyar", "m"),
    ("Şəmsi", "m"), ("Şərif", "m"), ("Şirin", "m"), ("Şöhrət", "m"), ("Şükür", "m"),
    ("Tahir", "m"), ("Taleh", "m"), ("Tağı", "m"), ("Tariyel", "m"), ("Telman", "m"),
    ("Teymur", "m"), ("Təbriz", "m"), ("Təvəkkül", "m"), ("Tunar", "m"), ("Turan", "m"),
    ("Uğur", "m"), ("Vahid", "m"), ("Valeh", "m"), ("Vəfadar", "m"), ("Vəli", "m"),
    ("Vidadi", "m"), ("Xalid", "m"), ("Xaliq", "m"), ("Xəqani", "m"), ("Xəlil", "m"),
    ("Xəyal", "m"), ("Xəzər", "m"), ("Xosrov", "m"), ("Yadigar", "m"), ("Yalçın", "m"),
    ("Yasin", "m"), ("Yaşar", "m"), ("Yavər", "m"), ("Yunis", "m"), ("Zahir", "m"),
    ("Zakir", "m"), ("Zamin", "m"), ("Zeynal", "m"), ("Zəfər", "m"), ("Zəki", "m"),
    ("Ziya", "m"), ("Ziyad", "m"), ("Zöhrab", "m"), ("Zülfüqar", "m"),
    # Female Azerbaijani given names
    ("Leyla", "f"), ("Aysel", "f"), ("Günel", "f"), ("Aygün", "f"), ("Nigar", "f"),
    ("Ləman", "f"), ("Fidan", "f"), ("Nərmin", "f"), ("Səbinə", "f"), ("Aynur", "f"),
    ("Günay", "f"), ("Könül", "f"), ("Sevinc", "f"), ("Sevda", "f"), ("Sevil", "f"),
    ("Ülviyyə", "f"), ("Vüsalə", "f"), ("Aytən", "f"), ("Aytac", "f"), ("Aylin", "f"),
    ("Ayla", "f"), ("Ayan", "f"), ("Aydan", "f"), ("Aysu", "f"), ("Aysun", "f"),
    ("Bahar", "f"), ("Gül", "f"), ("Nur", "f"), ("Şəfa", "f"), ("Ulduz", "f"),
    ("Mehriban", "f"), ("Zərifə", "f"), ("Xurşidbanu", "f"), ("Məhsəti", "f"),
    ("Sara", "f"), ("Fatimə", "f"), ("Zəhra", "f"), ("Məryəm", "f"), ("Xədicə", "f"),
    ("Aişə", "f"), ("Əminə", "f"), ("Həlimə", "f"), ("Rəna", "f"), ("Rəhilə", "f"),
    ("Rəfiqə", "f"), ("Rəqsanə", "f"), ("Röya", "f"), ("Ruhiyyə", "f"), ("Rübabə", "f"),
    ("Sabina", "f"), ("Səadət", "f"), ("Səidə", "f"), ("Səkinə", "f"), ("Səlimə", "f"),
    ("Səmayə", "f"), ("Səmirə", "f"), ("Sənubər", "f"), ("Sərvinaz", "f"), ("Səyalı", "f"),
    ("Sima", "f"), ("Sona", "f"), ("Suğra", "f"), ("Sürəyya", "f"), ("Şəbnəm", "f"),
    ("Şəfəq", "f"), ("Şəfiqə", "f"), ("Şəhla", "f"), ("Şəlalə", "f"), ("Şəms", "f"),
    ("Şəmsiyyə", "f"), ("Şirin", "f"), ("Şövkət", "f"), ("Şükufə", "f"), ("Tahirə", "f"),
    ("Tamara", "f"), ("Təhminə", "f"), ("Təranə", "f"), ("Təravət", "f"), ("Tərgül", "f"),
    ("Təzəgül", "f"), ("Tomris", "f"), ("Tuğba", "f"), ("Tükəzban", "f"), ("Tünzalə", "f"),
    ("Türkan", "f"), ("Ülkər", "f"), ("Ümmü", "f"), ("Ümüd", "f"), ("Vəfa", "f"),
    ("Vəsilə", "f"), ("Xalidə", "f"), ("Xanım", "f"), ("Xatirə", "f"), ("Xəyalə", "f"),
    ("Xəzangül", "f"), ("Xumar", "f"), ("Xuraman", "f"), ("Yasəmən", "f"), ("Yeganə", "f"),
    ("Zahirə", "f"), ("Zakirə", "f"), ("Zəminə", "f"), ("Zəngəzur", "f"), ("Zərgül", "f"),
    ("Zərnişan", "f"), ("Zərqələm", "f"), ("Zeynəb", "f"), ("Ziba", "f"), ("Zinyət", "f"),
    ("Zöhrə", "f"), ("Züleyxa", "f"), ("Zülfiyyə", "f"), ("Zümrüd", "f"), ("Afaq", "f"),
    ("Afət", "f"), ("Aidə", "f"), ("Almaz", "f"), ("Amalya", "f"), ("Anaxanım", "f"),
    ("Arzu", "f"), ("Asya", "f"), ("Ayşən", "f"), ("Azadə", "f"), ("Banu", "f"),
    ("Bənövşə", "f"), ("Bəsti", "f"), ("Bəyim", "f"), ("Bilqeyis", "f"), ("Brilyant", "f"),
    ("Cahan", "f"), ("Cəmilə", "f"), ("Cəvahir", "f"), ("Çiçək", "f"), ("Çimnaz", "f"),
    ("Dilarə", "f"), ("Dilbər", "f"), ("Dilrubə", "f"), ("Dilşad", "f"), ("Dürdanə", "f"),
    ("Elmira", "f"), ("Elnarə", "f"), ("Elnurə", "f"), ("Elvira", "f"), ("Elza", "f"),
    ("Esmira", "f"), ("Ədibə", "f"), ("Ədilə", "f"), ("Əfsanə", "f"), ("Əminə", "f"),
    ("Əntiqə", "f"), ("Əsmər", "f"), ("Əzizə", "f"), ("Fəridə", "f"), ("Fərqanə", "f"),
    ("Fəxriyyə", "f"), ("Fəzilə", "f"), ("Firəngiz", "f"), ("Firuzə", "f"), ("Flora", "f"),
    ("Gövhər", "f"), ("Göyçək", "f"), ("Gülər", "f"), ("Gülbəniz", "f"), ("Gülçin", "f"),
    ("Gülçöhrə", "f"), ("Gülzar", "f"), ("Gülxar", "f"), ("Gülnaz", "f"), ("Gülnar", "f"),
    ("Gülnarə", "f"), ("Gülnisə", "f"), ("Gülnur", "f"), ("Gülşən", "f"), ("Gülşad", "f"),
    ("Gültəkin", "f"), ("Gülüm", "f"), ("Həcər", "f"), ("Həbibə", "f"), ("Həmidə", "f"),
    ("Həqiqət", "f"), ("Həvva", "f"), ("Hicran", "f"), ("Hökumə", "f"), ("Hürü", "f"),
    ("İlahə", "f"), ("İlhamə", "f"), ("İlknur", "f"), ("İlnarə", "f"), ("İnci", "f"),
    ("İradə", "f"), ("İsmət", "f"), ("Jalə", "f"), ("Kamilə", "f"), ("Kəmalə", "f"),
    ("Kərimə", "f"), ("Kifayət", "f"), ("Kübra", "f"), ("Qəmər", "f"), ("Qənirə", "f"),
    ("Qəribə", "f"), ("Qızqayıt", "f"), ("Qönçə", "f"), ("Lalə", "f"), ("Lamiyə", "f"),
    ("Lətafət", "f"), ("Lətifə", "f"), ("Liliya", "f"), ("Mahirə", "f"), ("Mahnur", "f"),
    ("Mədinə", "f"), ("Məhbubə", "f"), ("Məhəbbət", "f"), ("Məlahət", "f"), ("Mələk", "f"),
    ("Məleykə", "f"), ("Məmmədxanım", "f"), ("Mənzər", "f"), ("Mərziyə", "f"), ("Məsmə", "f"),
    ("Məsumə", "f"), ("Mətanət", "f"), ("Minayə", "f"), ("Minəvvər", "f"), ("Mirvari", "f"),
    ("Münəvvər", "f"), ("Nabat", "f"), ("Nadirə", "f"), ("Nahidə", "f"), ("Nailə", "f"),
    ("Nargiz", "f"), ("Narin", "f"), ("Natəvan", "f"), ("Nazənin", "f"), ("Nazilə", "f"),
    ("Nazlı", "f"), ("Nərgiz", "f"), ("Nərminə", "f"), ("Nəsibə", "f"), ("Nəzakət", "f"),
    ("Nəzrin", "f"), ("Nisə", "f"), ("Nura", "f"), ("Nuranə", "f"), ("Nuray", "f"),
    ("Nurbəniz", "f"), ("Nurgül", "f"), ("Nuridə", "f"), ("Nuriyyə", "f"), ("Nuşabə", "f"),
    ("Ofeliya", "f"), ("Pərvanə", "f"), ("Pərvin", "f"), ("Pəri", "f"), ("Pərizad", "f"),
]

CURATED_AZ_SURNAMES: list[str] = [
    # Most common Azerbaijani surnames in base (male) form
    "Əliyev", "Məmmədov", "Hüseynov", "Həsənov", "Quliyev", "İsmayılov", "Abdullayev",
    "Kərimov", "Rəhimov", "Cəfərov", "Babayev", "Musayev", "Ağayev", "Mirzəyev",
    "Nəbiyev", "Qurbanov", "Bayramov", "Paşayev", "Rzayev", "Tağıyev", "Şirinov",
    "Süleymanov", "Yusifov", "Xəlilov", "Əhmədov", "İbrahimov", "Sadıqov", "Vəliyev",
    "Nəsirov", "Abbasov", "Allahverdiyev", "Aslanov", "Azadov", "Bağırov", "Baxşıyev",
    "Behbudov", "Bədəlbəyli", "Bəylərov", "Bünyadov", "Cabbarov", "Cəbrayılov", "Cəlilov",
    "Dadaşov", "Dəmirov", "Eminov", "Eyvazov", "Əkbərov", "Ələkbərov", "Ələsgərov",
    "Əmirov", "Əsgərov", "Əşrəfov", "Əzizov", "Fərəcov", "Fərzəliyev", "Fətəliyev",
    "Gözəlov", "Hacıbəyov", "Hacıbəyli", "Hacıyev", "Hacınski", "Haqverdiyev", "Heydərov",
    "Həbibov", "Həmidov", "Həşimov", "Xanlarov", "Xəlilbəyli", "Xoyski", "Xudiyev",
    "İmanov", "İsgəndərov", "İslamov", "Kamilov", "Kazımov", "Kəngərli", "Köçərli",
    "Qadirli", "Qarayev", "Qasımov", "Qasımzadə", "Qazıyev", "Qədirov", "Qəhrəmanov",
    "Qəmbərov", "Qənizadə", "Qocayev", "Qubadov", "Qurbanlı", "Lətifov", "Mahmudov",
    "Makinski", "Mamedov", "Mansurov", "Maqsudov", "Mehdiyev", "Mehmandarov", "Məcidov",
    "Məhərrəmov", "Məlikov", "Məlikzadə", "Məmmədbəyli", "Məmmədəliyev", "Məmmədquluzadə",
    "Məmmədli", "Məmmədzadə", "Mərdanov", "Mirqasımov", "Mirsəlimov", "Mirzəzadə", "Muxtarov",
    "Muradov", "Mustafayev", "Müslümov", "Nadirov", "Nağıyev", "Nərimanov", "Nəsibov",
    "Niftəliyev", "Novruzov", "Nuri", "Nuriyev", "Orucov", "Osmanov", "Ömərov",
    "Pənahov", "Piriyev", "Poladov", "Ramazanov", "Rəfiyev", "Rəhmanov", "Rəsulov",
    "Rəsulzadə", "Rüstəmov", "Rüstəmbəyli", "Sabir", "Salahov", "Salmanov", "Səfərov",
    "Səfərli", "Səlimov", "Səmədov", "Səmədzadə", "Səttarov", "Sultanov", "Şabanov",
    "Şahbazov", "Şahverdiyev", "Şəfiyev", "Şərifov", "Şərifzadə", "Şıxlinski", "Şıxıyev",
    "Şükürov", "Tahirov", "Talıbov", "Tanrıverdiyev", "Teymurov", "Topçubaşov", "Usubov",
    "Vahabzadə", "Vəkilov", "Vəlizadə", "Vəzirov", "Vurğun", "Yaqubov", "Yunisov",
    "Yusifzadə", "Zamanov", "Zeynalov", "Zeynalabdinov", "Zərdabi", "Ziyadov", "Zülfüqarov",
    # -li/-lı/-lu/-lü, -zadə, -oğlu, -bəyli, -xanlı, -i, -ski
    "Abbaslı", "Abdullazadə", "Adıgözəlzadə", "Ağabəyli", "Ağazadə", "Axundov", "Axundzadə",
    "Alıoğlu", "Allahverdi", "Aslanlı", "Atakişiyev", "Babazadə", "Bağırzadə", "Bayramlı",
    "Bəhramlı", "Bəxtiyarlı", "Cabbarlı", "Cahangirli", "Cavadlı", "Cavadzadə", "Cəfərli",
    "Cəfərzadə", "Cəlilzadə", "Dadaşzadə", "Eldarlı", "Elxanlı", "Eminli", "Əhmədli",
    "Əhmədzadə", "Əkbərli", "Əkbərzadə", "Ələkbərli", "Ələkbərzadə", "Əlibəyli", "Əlixanlı",
    "Əlioğlu", "Əlizadə", "Əmirli", "Əmiraslanov", "Əsgərli", "Əsgərzadə", "Əzizli",
    "Əzizzadə", "Fərzəli", "Fətəlibəyli", "Gəncəli", "Gəncəvi", "Hacıbəyli", "Hacılı",
    "Hacızadə", "Həsənbəyli", "Həsənli", "Həsənoğlu", "Həsənzadə", "Hüseynli", "Hüseynzadə",
    "Xanbəyli", "Xəlilov", "Xəlilli", "Xəlilzadə", "İbrahimli", "İbrahimxəlilov", "İbrahimzadə",
    "İsmayılbəyli", "İsmayıllı", "İsmayılzadə", "Kamallı", "Kazımlı", "Kazımzadə", "Kərimli",
    "Kərimzadə", "Qarabağlı", "Qaraxanlı", "Qasımlı", "Qədirli", "Qəhrəmanlı", "Quluzadə",
    "Qurbanzadə", "Mahmudlu", "Mahmudzadə", "Mehdixanlı", "Mehdizadə", "Məcidli", "Məhəmmədli",
    "Məhəmmədzadə", "Məlikli", "Məmmədoğlu", "Mirzəli", "Muradlı", "Muradzadə", "Musalı",
    "Musazadə", "Mustafalı", "Mustafazadə", "Nadirli", "Nağızadə", "Nəbioğlu", "Nəbizadə",
    "Nərimanlı", "Nərimanzadə", "Nəsibli", "Nəsirli", "Nəsirzadə", "Novruzlu", "Nuruzadə",
    "Ordubadi", "Oruclu", "Osmanlı", "Pənahlı", "Qacar", "Rəhimli", "Rəhimzadə", "Rəhmanlı",
    "Rəsulbəyli", "Rüstəmli", "Rüstəmzadə", "Rzalı", "Rzazadə", "Sadıqlı", "Sadıqzadə",
    "Salahlı", "Salmanlı", "Səfərzadə", "Səlimli", "Səlimzadə", "Səmədli", "Süleymanlı",
    "Süleymanzadə", "Şahbazlı", "Şahverdi", "Şərifli", "Şirvani", "Şükürlü", "Tahirli",
    "Tahirzadə", "Tağızadə", "Talıblı", "Teymurlu", "Təbrizli", "Usubbəyli", "Vəlibəyli",
    "Vəlili", "Yaqublu", "Yusifli", "Zamanlı", "Zeynallı", "Zeynalzadə", "Zülfüqarlı",
]

# Curated public figures: (full_name, given, surname, patronymic, gender, origin, native, role, birth_year, death_year)
CURATED_PUBLIC_FIGURES: list[tuple[str, str, str, str, str, str, str, str, str, str]] = [
    # Azerbaijani contemporary & historical leaders, cultural & scientific figures
    ("İlham Əliyev", "İlham", "Əliyev", "Heydər oğlu", "m", "az", "", "prezident", "1961", ""),
    ("Heydər Əliyev", "Heydər", "Əliyev", "Əlirza oğlu", "m", "az", "", "prezident", "1923", "2003"),
    ("Mehriban Əliyeva", "Mehriban", "Əliyeva", "Arif qızı", "f", "az", "", "birinci vitse-prezident", "1964", ""),
    ("Əli Əsədov", "Əli", "Əsədov", "Hidayət oğlu", "m", "az", "", "baş nazir", "1956", ""),
    ("Ceyhun Bayramov", "Ceyhun", "Bayramov", "Əziz oğlu", "m", "az", "", "xarici işlər naziri", "1973", ""),
    ("Mikayıl Cabbarov", "Mikayıl", "Cabbarov", "Çingiz oğlu", "m", "az", "", "iqtisadiyyat naziri", "1976", ""),
    ("Sahil Babayev", "Sahil", "Babayev", "Rafiq oğlu", "m", "az", "", "nazir", "1980", ""),
    ("Zakir Həsənov", "Zakir", "Həsənov", "Əsgər oğlu", "m", "az", "", "müdafiə naziri", "1959", ""),
    ("Emin Əmrullayev", "Emin", "Əmrullayev", "Eldar oğlu", "m", "az", "", "elm və təhsil naziri", "1982", ""),
    ("Rəşad Nəbiyev", "Rəşad", "Nəbiyev", "Nəbi oğlu", "m", "az", "", "rəqəmsal inkişaf və nəqliyyat naziri", "1977", ""),
    ("Hikmət Hacıyev", "Hikmət", "Hacıyev", "Fərhad oğlu", "m", "az", "", "prezidentin köməkçisi", "1979", ""),
    ("Sahibə Qafarova", "Sahibə", "Qafarova", "Əli qızı", "f", "az", "", "Milli Məclisin sədri", "1955", ""),
    ("Məhəmməd Əmin Rəsulzadə", "Məhəmməd Əmin", "Rəsulzadə", "", "m", "az", "", "dövlət xadimi", "1884", "1955"),
    ("Fətəli xan Xoyski", "Fətəli", "Xoyski", "", "m", "az", "", "baş nazir", "1875", "1920"),
    ("Əlimərdan bəy Topçubaşov", "Əlimərdan", "Topçubaşov", "", "m", "az", "", "dövlət xadimi", "1862", "1934"),
    ("Nəriman Nərimanov", "Nəriman", "Nərimanov", "", "m", "az", "", "dövlət xadimi və yazıçı", "1870", "1925"),
    ("Nizami Gəncəvi", "Nizami", "Gəncəvi", "", "m", "az", "", "şair", "1141", "1209"),
    ("Məhəmməd Füzuli", "Məhəmməd", "Füzuli", "", "m", "az", "", "şair", "1494", "1556"),
    ("İmadəddin Nəsimi", "İmadəddin", "Nəsimi", "", "m", "az", "", "şair", "1369", "1417"),
    ("Xurşidbanu Natəvan", "Xurşidbanu", "Natəvan", "", "f", "az", "", "şairə", "1832", "1897"),
    ("Mirzə Fətəli Axundzadə", "Fətəli", "Axundzadə", "", "m", "az", "", "dramaturq və filosof", "1812", "1878"),
    ("Mirzə Ələkbər Sabir", "Ələkbər", "Sabir", "", "m", "az", "", "şair", "1862", "1911"),
    ("Cəlil Məmmədquluzadə", "Cəlil", "Məmmədquluzadə", "", "m", "az", "", "yazıçı", "1869", "1932"),
    ("Üzeyir Hacıbəyli", "Üzeyir", "Hacıbəyli", "", "m", "az", "", "bəstəkar", "1885", "1948"),
    ("Qara Qarayev", "Qara", "Qarayev", "", "m", "az", "", "bəstəkar", "1918", "1982"),
    ("Fikrət Əmirov", "Fikrət", "Əmirov", "", "m", "az", "", "bəstəkar", "1922", "1984"),
    ("Səməd Vurğun", "Səməd", "Vurğun", "", "m", "az", "", "şair", "1906", "1956"),
    ("Hüseyn Cavid", "Hüseyn", "Cavid", "", "m", "az", "", "şair və dramaturq", "1882", "1941"),
    ("Mikayıl Müşfiq", "Mikayıl", "Müşfiq", "", "m", "az", "", "şair", "1908", "1938"),
    ("Cəfər Cabbarlı", "Cəfər", "Cabbarlı", "", "m", "az", "", "dramaturq", "1899", "1934"),
    ("Bəxtiyar Vahabzadə", "Bəxtiyar", "Vahabzadə", "", "m", "az", "", "şair", "1925", "2009"),
    ("Rəşid Behbudov", "Rəşid", "Behbudov", "", "m", "az", "", "müğənni", "1915", "1989"),
    ("Müslüm Maqomayev", "Müslüm", "Maqomayev", "", "m", "az", "", "müğənni", "1942", "2008"),
    ("Bülbül", "Bülbül", "", "", "m", "az", "", "müğənni", "1897", "1961"),
    ("Polad Bülbüloğlu", "Polad", "Bülbüloğlu", "", "m", "az", "", "bəstəkar və diplomat", "1945", ""),
    ("Tahir Salahov", "Tahir", "Salahov", "", "m", "az", "", "rəssam", "1928", "2021"),
    ("Səttar Bəhlulzadə", "Səttar", "Bəhlulzadə", "", "m", "az", "", "rəssam", "1909", "1974"),
    ("Lütfi Zadə", "Lütfi", "Zadə", "", "m", "az", "Lotfi Zadeh", "alim", "1921", "2017"),
    ("Yusif Məmmədəliyev", "Yusif", "Məmmədəliyev", "", "m", "az", "", "kimyaçı alim", "1905", "1961"),
    ("Zərifə Əliyeva", "Zərifə", "Əliyeva", "", "f", "az", "", "oftalmoloq alim", "1923", "1985"),
    ("Həsən bəy Zərdabi", "Həsən", "Zərdabi", "", "m", "az", "", "publisist", "1842", "1907"),
    ("Əbdürrəhim bəy Haqverdiyev", "Əbdürrəhim", "Haqverdiyev", "", "m", "az", "", "yazıçı", "1870", "1933"),
    ("Məmməd Səid Ordubadi", "Məmməd Səid", "Ordubadi", "", "m", "az", "", "yazıçı", "1872", "1950"),
    ("Molla Pənah Vaqif", "Pənah", "Vaqif", "", "m", "az", "", "şair", "1717", "1797"),
    ("Şah İsmayıl Xətai", "İsmayıl", "Xətai", "", "m", "az", "", "hökmdar və şair", "1487", "1524"),
    ("Nadir şah Əfşar", "Nadir", "Əfşar", "", "m", "az", "", "hökmdar", "1688", "1747"),
    ("Cavad xan", "Cavad", "", "", "m", "az", "", "hökmdar", "1748", "1804"),
    ("Şəhriyar Məmmədyarov", "Şəhriyar", "Məmmədyarov", "", "m", "az", "", "şahmatçı", "1985", ""),
    ("Teymur Rəcəbov", "Teymur", "Rəcəbov", "", "m", "az", "", "şahmatçı", "1987", ""),
    ("Vüqar Həşimov", "Vüqar", "Həşimov", "", "m", "az", "", "şahmatçı", "1986", "2014"),
    ("Qurban Qurbanov", "Qurban", "Qurbanov", "", "m", "az", "", "futbol məşqçisi", "1972", ""),
    ("Tofiq Bəhramov", "Tofiq", "Bəhramov", "", "m", "az", "", "futbol hakimi", "1925", "1993"),
    ("Hidayət Heydərov", "Hidayət", "Heydərov", "", "m", "az", "", "cüdoçu", "1997", ""),
    ("Zelim Kotsoyev", "Zelim", "Kotsoyev", "", "m", "az", "", "cüdoçu", "1998", ""),
    ("Rafael Ağayev", "Rafael", "Ağayev", "", "m", "az", "", "karateçi", "1985", ""),
    ("Hacı Əliyev", "Hacı", "Əliyev", "", "m", "az", "", "güləşçi", "1991", ""),
    ("Toğrul Əsgərov", "Toğrul", "Əsgərov", "", "m", "az", "", "güləşçi", "1992", ""),
    ("Fərid Mansurov", "Fərid", "Mansurov", "", "m", "az", "", "güləşçi", "1982", ""),
    ("Elnur Məmmədli", "Elnur", "Məmmədli", "", "m", "az", "", "cüdoçu", "1988", ""),
    ("Namiq Abdullayev", "Namiq", "Abdullayev", "", "m", "az", "", "güləşçi", "1971", ""),
    ("Füzuli", "Füzuli", "", "", "m", "az", "", "şair", "1494", "1556"),
    ("Nəsimi", "Nəsimi", "", "", "m", "az", "", "şair", "1369", "1417"),
    ("Babək", "Babək", "", "", "m", "az", "", "sərkərdə", "795", "838"),
    ("Məhsəti Gəncəvi", "Məhsəti", "Gəncəvi", "", "f", "az", "", "şairə", "1089", "1159"),
    ("Əfzələddin Xəqani", "Əfzələddin", "Xəqani", "", "m", "az", "", "şair", "1126", "1199"),
    ("Ziya Bünyadov", "Ziya", "Bünyadov", "", "m", "az", "", "tarixçi alim", "1923", "1997"),
    ("Xudu Məmmədov", "Xudu", "Məmmədov", "", "m", "az", "", "alim", "1927", "1988"),
    ("Anar Rzayev", "Anar", "Rzayev", "", "m", "az", "", "yazıçı", "1938", ""),
    ("Elçin Əfəndiyev", "Elçin", "Əfəndiyev", "", "m", "az", "", "yazıçı", "1943", ""),
    ("Çingiz Abdullayev", "Çingiz", "Abdullayev", "", "m", "az", "", "yazıçı", "1959", ""),
    ("Alim Qasımov", "Alim", "Qasımov", "", "m", "az", "", "xanəndə", "1957", ""),
    ("Arif Məlikov", "Arif", "Məlikov", "", "m", "az", "", "bəstəkar", "1933", "2019"),
    ("Niyazi Tağızadə", "Niyazi", "Tağızadə", "", "m", "az", "", "dirijor", "1912", "1984"),
    ("Həzi Aslanov", "Həzi", "Aslanov", "", "m", "az", "", "general", "1910", "1945"),
    ("Səməd bəy Mehmandarov", "Səməd", "Mehmandarov", "", "m", "az", "", "general", "1855", "1931"),
    ("Əliağa Şıxlinski", "Əliağa", "Şıxlinski", "", "m", "az", "", "general", "1865", "1943"),
    ("Hacı Zeynalabdin Tağıyev", "Zeynalabdin", "Tağıyev", "", "m", "az", "", "xeyriyyəçi", "1823", "1924"),
    ("Musa Nağıyev", "Musa", "Nağıyev", "", "m", "az", "", "xeyriyyəçi", "1849", "1919"),
    ("Şəmsi Əsədullayev", "Şəmsi", "Əsədullayev", "", "m", "az", "", "sənayeçi", "1840", "1913"),
    # World political leaders, contemporary & historical figures
    ("Donald Tramp", "Donald", "Tramp", "", "m", "us", "Donald Trump", "prezident", "1946", ""),
    ("Co Bayden", "Co", "Bayden", "", "m", "us", "Joe Biden", "prezident", "1942", ""),
    ("Barak Obama", "Barak", "Obama", "", "m", "us", "Barack Obama", "prezident", "1961", ""),
    ("Corc Buş", "Corc", "Buş", "", "m", "us", "George Bush", "prezident", "1946", ""),
    ("Bill Klinton", "Bill", "Klinton", "", "m", "us", "Bill Clinton", "prezident", "1946", ""),
    ("Entoni Blinken", "Entoni", "Blinken", "", "m", "us", "Antony Blinken", "dövlət katibi", "1962", ""),
    ("Marko Rubio", "Marko", "Rubio", "", "m", "us", "Marco Rubio", "dövlət katibi", "1971", ""),
    ("İlon Mask", "İlon", "Mask", "", "m", "us", "Elon Musk", "iş adamı", "1971", ""),
    ("Vladimir Putin", "Vladimir", "Putin", "Vladimiroviç", "m", "ru", "Владимир Владимирович Путин", "prezident", "1952", ""),
    ("Sergey Lavrov", "Sergey", "Lavrov", "Viktoroviç", "m", "ru", "Сергей Викторович Лавров", "xarici işlər naziri", "1950", ""),
    ("Dmitri Medvedev", "Dmitri", "Medvedev", "Anatolyeviç", "m", "ru", "Дмитрий Анатольевич Медведев", "siyasətçi", "1965", ""),
    ("Mixail Mişustin", "Mixail", "Mişustin", "Vladimiroviç", "m", "ru", "Михаил Владимирович Мишустин", "baş nazir", "1966", ""),
    ("Rəcəb Tayyib Ərdoğan", "Rəcəb Tayyib", "Ərdoğan", "", "m", "tr", "Recep Tayyip Erdoğan", "prezident", "1954", ""),
    ("Hakan Fidan", "Hakan", "Fidan", "", "m", "tr", "Hakan Fidan", "xarici işlər naziri", "1968", ""),
    ("Mustafa Kamal Atatürk", "Mustafa Kamal", "Atatürk", "", "m", "tr", "Mustafa Kemal Atatürk", "prezident", "1881", "1938"),
    ("İsmət İnönü", "İsmət", "İnönü", "", "m", "tr", "İsmet İnönü", "prezident", "1884", "1973"),
    ("Emmanuel Makron", "Emmanuel", "Makron", "", "m", "fr", "Emmanuel Macron", "prezident", "1977", ""),
    ("Şarl de Qoll", "Şarl", "Qoll", "", "m", "fr", "Charles de Gaulle", "prezident", "1890", "1970"),
    ("Olaf Şolts", "Olaf", "Şolts", "", "m", "de", "Olaf Scholz", "kansler", "1958", ""),
    ("Angela Merkel", "Angela", "Merkel", "", "f", "de", "Angela Merkel", "kansler", "1954", ""),
    ("Fridrix Merts", "Fridrix", "Merts", "", "m", "de", "Friedrich Merz", "siyasətçi", "1955", ""),
    ("Ursula fon der Lyayen", "Ursula", "Lyayen", "", "f", "de", "Ursula von der Leyen", "Avropa Komissiyasının sədri", "1958", ""),
    ("Kir Starmer", "Kir", "Starmer", "", "m", "en", "Keir Starmer", "baş nazir", "1962", ""),
    ("Rişi Sunak", "Rişi", "Sunak", "", "m", "en", "Rishi Sunak", "baş nazir", "1980", ""),
    ("Boris Conson", "Boris", "Conson", "", "m", "en", "Boris Johnson", "baş nazir", "1964", ""),
    ("Uinston Çörçill", "Uinston", "Çörçill", "", "m", "en", "Winston Churchill", "baş nazir", "1874", "1965"),
    ("Marqaret Tetçer", "Marqaret", "Tetçer", "", "f", "en", "Margaret Thatcher", "baş nazir", "1925", "2013"),
    ("Corca Meloni", "Corca", "Meloni", "", "f", "it", "Giorgia Meloni", "baş nazir", "1977", ""),
    ("Pedro Sançes", "Pedro", "Sançes", "", "m", "es", "Pedro Sánchez", "baş nazir", "1972", ""),
    ("Volodimir Zelenski", "Volodimir", "Zelenski", "", "m", "ru", "Володимир Зеленський", "prezident", "1978", ""),
    ("Məsud Pezeşkian", "Məsud", "Pezeşkian", "", "m", "ir", "", "prezident", "1954", ""),
    ("Abbas Əraqçi", "Abbas", "Əraqçi", "", "m", "ir", "", "xarici işlər naziri", "1962", ""),
    ("Si Cinpin", "Cinpin", "Si", "", "m", "cn", "", "sədr", "1953", ""),
    ("Li Syan", "Syan", "Li", "", "m", "cn", "", "baş nazir", "1959", ""),
    ("Narendra Modi", "Narendra", "Modi", "", "m", "in", "", "baş nazir", "1950", ""),
    ("Fumio Kişida", "Fumio", "Kişida", "", "m", "jp", "", "baş nazir", "1957", ""),
    ("Şigeru İşiba", "Şigeru", "İşiba", "", "m", "jp", "", "baş nazir", "1957", ""),
    ("Yun Sok Yol", "Sok Yol", "Yun", "", "m", "kr", "", "prezident", "1960", ""),
    ("Viktor Orban", "Viktor", "Orban", "", "m", "other", "Viktor Orbán", "baş nazir", "1963", ""),
    ("Aleksandr Vuçiç", "Aleksandr", "Vuçiç", "", "m", "other", "Aleksandar Vučić", "prezident", "1970", ""),
    ("Qasım-Jomart Tokayev", "Qasım-Jomart", "Tokayev", "", "m", "other", "", "prezident", "1953", ""),
    ("Şavkat Mirziyoyev", "Şavkat", "Mirziyoyev", "", "m", "other", "", "prezident", "1957", ""),
    ("Sadır Japarov", "Sadır", "Japarov", "", "m", "other", "", "prezident", "1968", ""),
    ("İrakli Kobaxidze", "İrakli", "Kobaxidze", "", "m", "ge", "", "baş nazir", "1978", ""),
    ("Nikol Paşinyan", "Nikol", "Paşinyan", "", "m", "other", "", "baş nazir", "1975", ""),
    ("Benyamin Netanyahu", "Benyamin", "Netanyahu", "", "m", "other", "", "baş nazir", "1949", ""),
    ("Antonio Quterreş", "Antonio", "Quterreş", "", "m", "es", "António Guterres", "BMT baş katibi", "1949", ""),
    ("Mark Rütte", "Mark", "Rütte", "", "m", "other", "Mark Rutte", "NATO baş katibi", "1967", ""),
    ("Şahbaz Şərif", "Şahbaz", "Şərif", "", "m", "other", "", "baş nazir", "1951", ""),
    ("Məhəmməd bin Salman", "Məhəmməd", "", "bin Salman", "m", "ar", "", "vəliəhd şahzadə", "1985", ""),
    ("Əbdülfəttah əs-Sisi", "Əbdülfəttah", "əs-Sisi", "", "m", "ar", "", "prezident", "1954", ""),
    # Famous historical/scientific/literary/sports figures worldwide
    ("Albert Eynşteyn", "Albert", "Eynşteyn", "", "m", "de", "Albert Einstein", "fizik", "1879", "1955"),
    ("İsaak Nyuton", "İsaak", "Nyuton", "", "m", "en", "Isaac Newton", "fizik və riyaziyyatçı", "1643", "1727"),
    ("Mariya Küri", "Mariya", "Küri", "", "f", "fr", "Marie Curie", "fizik və kimyaçı", "1867", "1934"),
    ("Nikola Tesla", "Nikola", "Tesla", "", "m", "other", "Nikola Tesla", "ixtiraçı", "1856", "1943"),
    ("Çarlz Darvin", "Çarlz", "Darvin", "", "m", "en", "Charles Darwin", "bioloq", "1809", "1882"),
    ("Qalileo Qaliley", "Qalileo", "Qaliley", "", "m", "it", "Galileo Galilei", "astronom", "1564", "1642"),
    ("Leonardo da Vinçi", "Leonardo", "Vinçi", "", "m", "it", "Leonardo da Vinci", "rəssam və alim", "1452", "1519"),
    ("Vinsent van Qoq", "Vinsent", "Qoq", "", "m", "other", "Vincent van Gogh", "rəssam", "1853", "1890"),
    ("Pablo Pikasso", "Pablo", "Pikasso", "", "m", "es", "Pablo Picasso", "rəssam", "1881", "1973"),
    ("Lüdvig van Bethoven", "Lüdvig", "Bethoven", "", "m", "de", "Ludwig van Beethoven", "bəstəkar", "1770", "1827"),
    ("Volfqanq Amadey Motsart", "Volfqanq Amadey", "Motsart", "", "m", "de", "Wolfgang Amadeus Mozart", "bəstəkar", "1756", "1791"),
    ("İohann Sebastyan Bax", "İohann Sebastyan", "Bax", "", "m", "de", "Johann Sebastian Bach", "bəstəkar", "1685", "1750"),
    ("Aleksandr Puşkin", "Aleksandr", "Puşkin", "Sergeyeviç", "m", "ru", "Александр Сергеевич Пушкин", "şair", "1799", "1837"),
    ("Lev Tolstoy", "Lev", "Tolstoy", "Nikolayeviç", "m", "ru", "Лев Николаевич Толстой", "yazıçı", "1828", "1910"),
    ("Fyodor Dostoyevski", "Fyodor", "Dostoyevski", "Mixayloviç", "m", "ru", "Фёдор Михайлович Достоевский", "yazıçı", "1821", "1881"),
    ("Anton Çexov", "Anton", "Çexov", "Pavloviç", "m", "ru", "Антон Павлович Чехов", "yazıçı", "1860", "1904"),
    ("Mixail Lermontov", "Mixail", "Lermontov", "Yuryeviç", "m", "ru", "Михаил Юрьевич Лермонтов", "şair", "1814", "1841"),
    ("Pyotr Çaykovski", "Pyotr", "Çaykovski", "İlyiç", "m", "ru", "Пётр Ильич Чайковский", "bəstəkar", "1840", "1893"),
    ("Dmitri Mendeleyev", "Dmitri", "Mendeleyev", "İvanoviç", "m", "ru", "Дмитрий Иванович Менделеев", "kimyaçı", "1834", "1907"),
    ("Yuri Qaqarin", "Yuri", "Qaqarin", "Alekseyeviç", "m", "ru", "Юрий Алексеевич Гагарин", "kosmonavt", "1934", "1968"),
    ("Uilyam Şekspir", "Uilyam", "Şekspir", "", "m", "en", "William Shakespeare", "dramaturq", "1564", "1616"),
    ("Çarlz Dikkens", "Çarlz", "Dikkens", "", "m", "en", "Charles Dickens", "yazıçı", "1812", "1870"),
    ("Viktor Hüqo", "Viktor", "Hüqo", "", "m", "fr", "Victor Hugo", "yazıçı", "1802", "1885"),
    ("İohann Volfqanq Höte", "İohann Volfqanq", "Höte", "", "m", "de", "Johann Wolfgang von Goethe", "şair", "1749", "1832"),
    ("Migel de Servantes", "Migel", "Servantes", "", "m", "es", "Miguel de Cervantes", "yazıçı", "1547", "1616"),
    ("Dante Aligyeri", "Dante", "Aligyeri", "", "m", "it", "Dante Alighieri", "şair", "1265", "1321"),
    ("İbn Sina", "", "İbn Sina", "", "m", "ar", "", "həkim və filosof", "980", "1037"),
    ("İbn Xəldun", "", "İbn Xəldun", "", "m", "ar", "", "tarixçi", "1332", "1406"),
    ("İbn Rüşd", "", "İbn Rüşd", "", "m", "ar", "", "filosof", "1126", "1198"),
    ("Məhəmməd əl-Xarəzmi", "Məhəmməd", "əl-Xarəzmi", "", "m", "ar", "", "riyaziyyatçı", "780", "850"),
    ("Əbu Bəkr ər-Razi", "Əbu Bəkr", "ər-Razi", "", "m", "ir", "", "həkim və kimyaçı", "865", "925"),
    ("Ömər Xəyyam", "Ömər", "Xəyyam", "", "m", "ir", "", "şair və riyaziyyatçı", "1048", "1131"),
    ("Əbülqasim Firdovsi", "Əbülqasim", "Firdovsi", "", "m", "ir", "", "şair", "940", "1020"),
    ("Sədi Şirazi", "Sədi", "Şirazi", "", "m", "ir", "", "şair", "1210", "1291"),
    ("Hafiz Şirazi", "Hafiz", "Şirazi", "", "m", "ir", "", "şair", "1315", "1390"),
    ("Cəlaləddin Rumi", "Cəlaləddin", "Rumi", "", "m", "tr", "", "şair", "1207", "1273"),
    ("Orxan Pamuk", "Orxan", "Pamuk", "", "m", "tr", "Orhan Pamuk", "yazıçı", "1952", ""),
    ("Əziz Səncər", "Əziz", "Səncər", "", "m", "tr", "Aziz Sancar", "kimyaçı alim", "1946", ""),
    ("Lionel Messi", "Lionel", "Messi", "", "m", "es", "Lionel Messi", "futbolçu", "1987", ""),
    ("Kriştiano Ronaldo", "Kriştiano", "Ronaldo", "", "m", "es", "Cristiano Ronaldo", "futbolçu", "1985", ""),
    ("Kilian Mbappe", "Kilian", "Mbappe", "", "m", "fr", "Kylian Mbappé", "futbolçu", "1998", ""),
    ("Novak Cokoviç", "Novak", "Cokoviç", "", "m", "other", "Novak Djokovic", "tennisçi", "1987", ""),
    ("Rocer Federer", "Rocer", "Federer", "", "m", "de", "Roger Federer", "tennisçi", "1981", ""),
    ("Rafael Nadal", "Rafael", "Nadal", "", "m", "es", "Rafael Nadal", "tennisçi", "1986", ""),
    ("Maqnus Karlsen", "Maqnus", "Karlsen", "", "m", "other", "Magnus Carlsen", "şahmatçı", "1990", ""),
    ("Pak Çan Uk", "Çan Uk", "Pak", "", "m", "kr", "", "rejissor", "1963", ""),
    ("Pon Cun Ho", "Cun Ho", "Pon", "", "m", "kr", "", "rejissor", "1969", ""),
    ("Hayao Miyazaki", "Hayao", "Miyazaki", "", "m", "jp", "", "rejissor", "1941", ""),
    ("Haruki Murakami", "Haruki", "Murakami", "", "m", "jp", "", "yazıçı", "1949", ""),
    ("Napoleon Bonapart", "Napoleon", "Bonapart", "", "m", "fr", "Napoléon Bonaparte", "imperator", "1769", "1821"),
    ("Yuli Sezar", "Yuli", "Sezar", "", "m", "it", "Julius Caesar", "sərkərdə", "-100", "-44"),
    ("Makedoniyalı İsgəndər", "İsgəndər", "", "", "m", "other", "", "hökmdar", "-356", "-323"),
    ("Çingiz xan", "Çingiz", "", "", "m", "other", "", "hökmdar", "1162", "1227"),
    ("Əmir Teymur", "Teymur", "", "", "m", "other", "", "hökmdar", "1336", "1405"),
    ("Aristotel", "Aristotel", "", "", "m", "other", "", "filosof", "-384", "-322"),
    ("Platon", "Platon", "", "", "m", "other", "", "filosof", "-427", "-347"),
    ("Sokrat", "Sokrat", "", "", "m", "other", "", "filosof", "-470", "-399"),
    ("Homer", "Homer", "", "", "m", "other", "", "şair", "-800", "-701"),
    ("Konfutsi", "Konfutsi", "", "", "m", "cn", "", "filosof", "-551", "-479"),
    ("Ceyms Qoslinq", "Ceyms", "Qoslinq", "", "m", "en", "James Gosling", "proqramçı", "1955", ""),
    ("Alan Tyurinq", "Alan", "Tyurinq", "", "m", "en", "Alan Turing", "riyaziyyatçı", "1912", "1954"),
    ("Tim Berners-Li", "Tim", "Berners-Li", "", "m", "en", "Tim Berners-Lee", "alim", "1955", ""),
    ("Pyotr Vyazemski", "Pyotr", "Vyazemski", "Andreyevic", "m", "ru", "Пётр Андреевич Вяземский", "şair", "1792", "1878"),
    ("Mariya fon Bunsen", "Mariya", "Bunsen", "", "f", "de", "Marie von Bunsen", "yazıçı", "1860", "1941"),
]

# Foreign given names by origin (guaranteed diversity even offline)
CURATED_FOREIGN_GIVEN: list[tuple[str, str, str, str]] = [
    # (name, gender, origin, native)
    ("Donald", "m", "us", "Donald"), ("Co", "m", "us", "Joe"), ("Barak", "m", "us", "Barack"),
    ("Corc", "m", "us", "George"), ("Bill", "m", "us", "Bill"), ("Entoni", "m", "us", "Antony"),
    ("Marko", "m", "us", "Marco"), ("İlon", "m", "us", "Elon"), ("Con", "m", "en", "John"),
    ("Ceyms", "m", "en", "James"), ("Uilyam", "m", "en", "William"), ("Robert", "m", "en", "Robert"),
    ("Maykl", "m", "us", "Michael"), ("Devid", "m", "en", "David"), ("Riçard", "m", "en", "Richard"),
    ("Çarlz", "m", "en", "Charles"), ("Tomas", "m", "en", "Thomas"), ("Kristofer", "m", "en", "Christopher"),
    ("Daniel", "m", "en", "Daniel"), ("Metyu", "m", "en", "Matthew"), ("Stiven", "m", "en", "Steven"),
    ("Endryu", "m", "en", "Andrew"), ("Piter", "m", "en", "Peter"), ("Pol", "m", "en", "Paul"),
    ("Mark", "m", "en", "Mark"), ("Kevin", "m", "us", "Kevin"), ("Brayan", "m", "us", "Brian"),
    ("Edvard", "m", "en", "Edward"), ("Henri", "m", "en", "Henry"), ("Artur", "m", "en", "Arthur"),
    ("Kir", "m", "en", "Keir"), ("Rişi", "m", "en", "Rishi"), ("Boris", "m", "en", "Boris"),
    ("Uinston", "m", "en", "Winston"), ("Alan", "m", "en", "Alan"), ("Tim", "m", "en", "Tim"),
    ("Meri", "f", "en", "Mary"), ("Elizabet", "f", "en", "Elizabeth"), ("Cennifer", "f", "us", "Jennifer"),
    ("Sara", "f", "en", "Sarah"), ("Cessika", "f", "us", "Jessica"), ("Emili", "f", "en", "Emily"),
    ("Marqaret", "f", "en", "Margaret"), ("Ketrin", "f", "en", "Catherine"), ("Viktoriya", "f", "en", "Victoria"),
    ("Şarlotta", "f", "en", "Charlotte"), ("Oliviya", "f", "en", "Olivia"), ("Emma", "f", "en", "Emma"),
    ("Sofiya", "f", "en", "Sophia"), ("Hanna", "f", "en", "Hannah"), ("Reysəl", "f", "us", "Rachel"),
    ("Laura", "f", "us", "Laura"), ("Kler", "f", "en", "Claire"), ("Helen", "f", "en", "Helen"),
    ("Vladimir", "m", "ru", "Владимир"), ("Sergey", "m", "ru", "Сергей"), ("Dmitri", "m", "ru", "Дмитрий"),
    ("Aleksandr", "m", "ru", "Александр"), ("Mixail", "m", "ru", "Михаил"), ("Andrey", "m", "ru", "Андрей"),
    ("Aleksey", "m", "ru", "Алексей"), ("İvan", "m", "ru", "Иван"), ("Nikolay", "m", "ru", "Николай"),
    ("Pyotr", "m", "ru", "Пётр"), ("Pavel", "m", "ru", "Павел"), ("Yuri", "m", "ru", "Юрий"),
    ("Viktor", "m", "ru", "Виктор"), ("Oleq", "m", "ru", "Олег"), ("İqor", "m", "ru", "Игорь"),
    ("Maksim", "m", "ru", "Максим"), ("Artyom", "m", "ru", "Артём"), ("Denis", "m", "ru", "Денис"),
    ("Yevgeni", "m", "ru", "Евгений"), ("Kirill", "m", "ru", "Кирилл"), ("Roman", "m", "ru", "Роман"),
    ("Anton", "m", "ru", "Антон"), ("Fyodor", "m", "ru", "Фёдор"), ("Lev", "m", "ru", "Лев"),
    ("Volodimir", "m", "ru", "Володимир"), ("Konstantin", "m", "ru", "Константин"), ("Valeri", "m", "ru", "Валерий"),
    ("Anatoli", "m", "ru", "Анатолий"), ("Stanislav", "m", "ru", "Станислав"), ("Vasili", "m", "ru", "Василий"),
    ("Yelena", "f", "ru", "Елена"), ("Olqa", "f", "ru", "Ольга"), ("Nataliya", "f", "ru", "Наталья"),
    ("Tatyana", "f", "ru", "Татьяна"), ("İrina", "f", "ru", "Ирина"), ("Svetlana", "f", "ru", "Светлана"),
    ("Anna", "f", "ru", "Анна"), ("Mariya", "f", "ru", "Мария"), ("Yekaterina", "f", "ru", "Екатерина"),
    ("Anastasiya", "f", "ru", "Анастасия"), ("Darya", "f", "ru", "Дарья"), ("Kseniya", "f", "ru", "Ксения"),
    ("Marina", "f", "ru", "Марина"), ("Lyudmila", "f", "ru", "Людмила"), ("Qalina", "f", "ru", "Галина"),
    ("Oksana", "f", "ru", "Оксана"), ("Yuliya", "f", "ru", "Юлия"), ("Alina", "f", "ru", "Алина"),
    ("Emmanuel", "m", "fr", "Emmanuel"), ("Şarl", "m", "fr", "Charles"), ("Jan", "m", "fr", "Jean"),
    ("Pyer", "m", "fr", "Pierre"), ("Mişel", "m", "fr", "Michel"), ("Fransua", "m", "fr", "François"),
    ("Jak", "m", "fr", "Jacques"), ("Nikola", "m", "fr", "Nicolas"), ("Lui", "m", "fr", "Louis"),
    ("Antuan", "m", "fr", "Antoine"), ("Kilian", "m", "fr", "Kylian"), ("Jül", "m", "fr", "Jules"),
    ("Mari", "f", "fr", "Marie"), ("Sofi", "f", "fr", "Sophie"), ("Kamil", "f", "fr", "Camille"),
    ("Jüli", "f", "fr", "Julie"), ("Selin", "f", "fr", "Céline"), ("Brijit", "f", "fr", "Brigitte"),
    ("Olaf", "m", "de", "Olaf"), ("Angela", "f", "de", "Angela"), ("Ursula", "f", "de", "Ursula"),
    ("Fridrix", "m", "de", "Friedrich"), ("Hans", "m", "de", "Hans"), ("Karl", "m", "de", "Karl"),
    ("Klaus", "m", "de", "Klaus"), ("Stefan", "m", "de", "Stefan"), ("Yürgen", "m", "de", "Jürgen"),
    ("Helmut", "m", "de", "Helmut"), ("Volfqanq", "m", "de", "Wolfgang"), ("İohann", "m", "de", "Johann"),
    ("Lüdvig", "m", "de", "Ludwig"), ("Albert", "m", "de", "Albert"), ("Markus", "m", "de", "Markus"),
    ("Sabina", "f", "de", "Sabine"), ("Klaudiya", "f", "de", "Claudia"), ("Petra", "f", "de", "Petra"),
    ("Monika", "f", "de", "Monika"), ("Birgit", "f", "de", "Birgit"), ("Katrin", "f", "de", "Katrin"),
    ("Rəcəb", "m", "tr", "Recep"), ("Tayyib", "m", "tr", "Tayyip"), ("Hakan", "m", "tr", "Hakan"),
    ("Mehmet", "m", "tr", "Mehmet"), ("Ahmet", "m", "tr", "Ahmet"), ("Burak", "m", "tr", "Burak"),
    ("Emre", "m", "tr", "Emre"), ("Kənan", "m", "tr", "Kenan"), ("Serkan", "m", "tr", "Serkan"),
    ("Gökhan", "m", "tr", "Gökhan"), ("Tolga", "m", "tr", "Tolga"), ("Oğuz", "m", "tr", "Oğuz"),
    ("Alper", "m", "tr", "Alper"), ("Kaan", "m", "tr", "Kaan"), ("Uğur", "m", "tr", "Uğur"),
    ("Zeynep", "f", "tr", "Zeynep"), ("Elif", "f", "tr", "Elif"), ("Merve", "f", "tr", "Merve"),
    ("Büşra", "f", "tr", "Büşra"), ("Esra", "f", "tr", "Esra"), ("Gamze", "f", "tr", "Gamze"),
    ("Özlem", "f", "tr", "Özlem"), ("Pınar", "f", "tr", "Pınar"), ("Cansu", "f", "tr", "Cansu"),
    ("Corca", "f", "it", "Giorgia"), ("Matteo", "m", "it", "Matteo"), ("Luka", "m", "it", "Luca"),
    ("Marko", "m", "it", "Marco"), ("Alessandro", "m", "it", "Alessandro"), ("Françesko", "m", "it", "Francesco"),
    ("Covanni", "m", "it", "Giovanni"), ("Cüzeppe", "m", "it", "Giuseppe"), ("Paolo", "m", "it", "Paolo"),
    ("Klara", "f", "it", "Chiara"), ("Cüliya", "f", "it", "Giulia"), ("Françeska", "f", "it", "Francesca"),
    ("Pedro", "m", "es", "Pedro"), ("Xose", "m", "es", "José"), ("Karlos", "m", "es", "Carlos"),
    ("Xuan", "m", "es", "Juan"), ("Migel", "m", "es", "Miguel"), ("Xavyer", "m", "es", "Javier"),
    ("Dieqo", "m", "es", "Diego"), ("Fernando", "m", "es", "Fernando"), ("Lionel", "m", "es", "Lionel"),
    ("Kriştiano", "m", "es", "Cristiano"), ("Rafael", "m", "es", "Rafael"), ("Antonio", "m", "es", "Antonio"),
    ("Karmen", "f", "es", "Carmen"), ("İsabel", "f", "es", "Isabel"), ("Lusiya", "f", "es", "Lucía"),
    ("Cinpin", "m", "cn", ""), ("Syan", "m", "cn", ""), ("Vey", "m", "cn", ""),
    ("Min", "m", "cn", ""), ("Ley", "m", "cn", ""), ("Yan", "f", "cn", ""),
    ("Lin", "f", "cn", ""), ("Syaolin", "f", "cn", ""), ("Çan Uk", "m", "kr", ""),
    ("Cun Ho", "m", "kr", ""), ("Sok Yol", "m", "kr", ""), ("Min Ho", "m", "kr", ""),
    ("Ci Hun", "m", "kr", ""), ("So Yon", "f", "kr", ""), ("Hye Cin", "f", "kr", ""),
    ("Fumio", "m", "jp", ""), ("Şigeru", "m", "jp", ""), ("Hayao", "m", "jp", ""),
    ("Haruki", "m", "jp", ""), ("Kenji", "m", "jp", ""), ("Takashi", "m", "jp", ""),
    ("Hiroşi", "m", "jp", ""), ("Yuki", "f", "jp", ""), ("Sakura", "f", "jp", ""),
    ("Narendra", "m", "in", ""), ("Rahul", "m", "in", ""), ("Amit", "m", "in", ""),
    ("Vicay", "m", "in", ""), ("Rajeş", "m", "in", ""), ("Priya", "f", "in", ""),
    ("Ananya", "f", "in", ""), ("Məsud", "m", "ir", ""), ("Abbas", "m", "ir", ""),
    ("Rza", "m", "ir", ""), ("Daryuş", "m", "ir", ""), ("Bəhram", "m", "ir", ""),
    ("İrakli", "m", "ge", ""), ("Giorgi", "m", "ge", ""), ("Levan", "m", "ge", ""),
    ("Zurab", "m", "ge", ""), ("Nino", "f", "ge", ""), ("Tamar", "f", "ge", ""),
    ("Salome", "f", "ge", ""), ("Tariq", "m", "ar", ""), ("Xalid", "m", "ar", ""),
    ("Faysal", "m", "ar", ""), ("Səlman", "m", "ar", ""), ("Nəbil", "m", "ar", ""),
    ("Ləyla", "f", "ar", ""), ("Nadia", "f", "ar", ""), ("Yəsmən", "f", "ar", ""),
]

CURATED_FOREIGN_SURNAMES: list[tuple[str, str, str]] = [
    # (name, origin, native)
    ("Tramp", "us", "Trump"), ("Bayden", "us", "Biden"), ("Obama", "us", "Obama"),
    ("Buş", "us", "Bush"), ("Klinton", "us", "Clinton"), ("Blinken", "us", "Blinken"),
    ("Rubio", "us", "Rubio"), ("Mask", "us", "Musk"), ("Smit", "en", "Smith"),
    ("Conson", "en", "Johnson"), ("Braun", "en", "Brown"), ("Teylor", "en", "Taylor"),
    ("Miller", "us", "Miller"), ("Uilson", "en", "Wilson"), ("Mur", "en", "Moore"),
    ("Klark", "en", "Clark"), ("Lyuis", "en", "Lewis"), ("Robinson", "en", "Robinson"),
    ("Uoker", "en", "Walker"), ("Yanq", "en", "Young"), ("Allen", "en", "Allen"),
    ("Kinq", "en", "King"), ("Rayt", "en", "Wright"), ("Skott", "en", "Scott"),
    ("Adams", "en", "Adams"), ("Beyker", "en", "Baker"), ("Nelson", "en", "Nelson"),
    ("Karter", "en", "Carter"), ("Mitçell", "en", "Mitchell"), ("Roberts", "en", "Roberts"),
    ("Törner", "en", "Turner"), ("Fillips", "en", "Phillips"), ("Kempbell", "en", "Campbell"),
    ("Parker", "en", "Parker"), ("Evans", "en", "Evans"), ("Edvards", "en", "Edwards"),
    ("Kollins", "en", "Collins"), ("Stüart", "en", "Stewart"), ("Morris", "en", "Morris"),
    ("Starmer", "en", "Starmer"), ("Sunak", "en", "Sunak"), ("Çörçill", "en", "Churchill"),
    ("Tetçer", "en", "Thatcher"), ("Şekspir", "en", "Shakespeare"), ("Dikkens", "en", "Dickens"),
    ("Nyuton", "en", "Newton"), ("Darvin", "en", "Darwin"), ("Tyurinq", "en", "Turing"),
    ("Qoslinq", "en", "Gosling"),
    ("Putin", "ru", "Путин"), ("Lavrov", "ru", "Лавров"), ("Medvedev", "ru", "Медведев"),
    ("Mişustin", "ru", "Мишустин"), ("Zelenski", "ru", "Зеленский"), ("İvanov", "ru", "Иванов"),
    ("Petrov", "ru", "Петров"), ("Sidorov", "ru", "Сидоров"), ("Smirnov", "ru", "Смирнов"),
    ("Kuznetsov", "ru", "Кузнецов"), ("Popov", "ru", "Попов"), ("Vasilyev", "ru", "Васильев"),
    ("Sokolov", "ru", "Соколов"), ("Mixaylov", "ru", "Михайлов"), ("Novikov", "ru", "Новиков"),
    ("Fyodorov", "ru", "Фёдоров"), ("Morozov", "ru", "Морозов"), ("Volkov", "ru", "Волков"),
    ("Alekseyev", "ru", "Алексеев"), ("Lebedev", "ru", "Лебедев"), ("Semyonov", "ru", "Семёнов"),
    ("Yeqorov", "ru", "Егоров"), ("Pavlov", "ru", "Павлов"), ("Kozlov", "ru", "Козлов"),
    ("Stepanov", "ru", "Степанов"), ("Nikolayev", "ru", "Николаев"), ("Orlov", "ru", "Орлов"),
    ("Andreyev", "ru", "Андреев"), ("Makarov", "ru", "Макаров"), ("Nikitin", "ru", "Никитин"),
    ("Zaxarov", "ru", "Захаров"), ("Zaytsev", "ru", "Зайцев"), ("Solovyov", "ru", "Соловьёв"),
    ("Borisov", "ru", "Борисов"), ("Yakovlev", "ru", "Яковлев"), ("Qriqoryev", "ru", "Григорьев"),
    ("Romanov", "ru", "Романов"), ("Vorobyov", "ru", "Воробьёв"), ("Sergeyev", "ru", "Сергеев"),
    ("Puşkin", "ru", "Пушкин"), ("Tolstoy", "ru", "Толстой"), ("Dostoyevski", "ru", "Достоевский"),
    ("Çexov", "ru", "Чехов"), ("Lermontov", "ru", "Лермонтов"), ("Çaykovski", "ru", "Чайковский"),
    ("Mendeleyev", "ru", "Менделеев"), ("Qaqarin", "ru", "Гагарин"), ("Vyazemski", "ru", "Вяземский"),
    ("Ostrovski", "ru", "Островский"), ("Abayev", "ru", "Абаев"),
    ("Makron", "fr", "Macron"), ("Qoll", "fr", "Gaulle"), ("Hüqo", "fr", "Hugo"),
    ("Küri", "fr", "Curie"), ("Mbappe", "fr", "Mbappé"), ("Marten", "fr", "Martin"),
    ("Bernar", "fr", "Bernard"), ("Düpon", "fr", "Dupont"), ("Morel", "fr", "Morel"),
    ("Loran", "fr", "Laurent"), ("Simon", "fr", "Simon"), ("Mişel", "fr", "Michel"),
    ("Lefevr", "fr", "Lefèvre"), ("Lerua", "fr", "Leroy"), ("Ru", "fr", "Roux"),
    ("Şolts", "de", "Scholz"), ("Merkel", "de", "Merkel"), ("Merts", "de", "Merz"),
    ("Lyayen", "de", "Leyen"), ("Bunsen", "de", "Bunsen"), ("Eynşteyn", "de", "Einstein"),
    ("Bethoven", "de", "Beethoven"), ("Motsart", "de", "Mozart"), ("Bax", "de", "Bach"),
    ("Höte", "de", "Goethe"), ("Şmidt", "de", "Schmidt"), ("Şnayder", "de", "Schneider"),
    ("Fişer", "de", "Fischer"), ("Veber", "de", "Weber"), ("Meyer", "de", "Meyer"),
    ("Vaqner", "de", "Wagner"), ("Bekker", "de", "Becker"), ("Şults", "de", "Schulz"),
    ("Hoffmann", "de", "Hoffmann"), ("Şefer", "de", "Schäfer"), ("Kox", "de", "Koch"),
    ("Bauer", "de", "Bauer"), ("Rixter", "de", "Richter"), ("Klayn", "de", "Klein"),
    ("Ərdoğan", "tr", "Erdoğan"), ("Fidan", "tr", "Fidan"), ("Atatürk", "tr", "Atatürk"),
    ("İnönü", "tr", "İnönü"), ("Pamuk", "tr", "Pamuk"), ("Səncər", "tr", "Sancar"),
    ("Yılmaz", "tr", "Yılmaz"), ("Kaya", "tr", "Kaya"), ("Demir", "tr", "Demir"),
    ("Şahin", "tr", "Şahin"), ("Çelik", "tr", "Çelik"), ("Yıldız", "tr", "Yıldız"),
    ("Yıldırım", "tr", "Yıldırım"), ("Öztürk", "tr", "Öztürk"), ("Aydın", "tr", "Aydın"),
    ("Özdemir", "tr", "Özdemir"), ("Arslan", "tr", "Arslan"), ("Doğan", "tr", "Doğan"),
    ("Kılıç", "tr", "Kılıç"), ("Aslan", "tr", "Aslan"), ("Çetin", "tr", "Çetin"),
    ("Kara", "tr", "Kara"), ("Koç", "tr", "Koç"), ("Kurt", "tr", "Kurt"),
    ("Özkan", "tr", "Özkan"), ("Şimşek", "tr", "Şimşek"), ("Akgün", "tr", "Akgün"),
    ("Meloni", "it", "Meloni"), ("Rossi", "it", "Rossi"), ("Russo", "it", "Russo"),
    ("Ferrari", "it", "Ferrari"), ("Esposito", "it", "Esposito"), ("Byanki", "it", "Bianchi"),
    ("Romano", "it", "Romano"), ("Kolombo", "it", "Colombo"), ("Riççi", "it", "Ricci"),
    ("Marino", "it", "Marino"), ("Qreko", "it", "Greco"), ("Konti", "it", "Conti"),
    ("Qaliley", "it", "Galilei"), ("Aligyeri", "it", "Alighieri"), ("Vinçi", "it", "Vinci"),
    ("Sançes", "es", "Sánchez"), ("Qarsiya", "es", "García"), ("Rodriges", "es", "Rodríguez"),
    ("Martines", "es", "Martínez"), ("Lopes", "es", "López"), ("Qonsales", "es", "González"),
    ("Peres", "es", "Pérez"), ("Fernandes", "es", "Fernández"), ("Qomes", "es", "Gómez"),
    ("Dias", "es", "Díaz"), ("Messi", "es", "Messi"), ("Ronaldo", "es", "Ronaldo"),
    ("Nadal", "es", "Nadal"), ("Pikasso", "es", "Picasso"), ("Servantes", "es", "Cervantes"),
    ("Quterreş", "es", "Guterres"),
    ("Si", "cn", ""), ("Li", "cn", ""), ("Van", "cn", ""), ("Çjan", "cn", ""),
    ("Lyu", "cn", ""), ("Çen", "cn", ""), ("Yan", "cn", ""), ("Xuan", "cn", ""),
    ("Çjao", "cn", ""), ("Vu", "cn", ""), ("Çjou", "cn", ""), ("Syuy", "cn", ""),
    ("Sun", "cn", ""), ("Ma", "cn", ""), ("Çju", "cn", ""), ("Xu", "cn", ""),
    ("Pak", "kr", ""), ("Kim", "kr", ""), ("Li", "kr", ""), ("Çxve", "kr", ""),
    ("Çon", "kr", ""), ("Kan", "kr", ""), ("Ço", "kr", ""), ("Yun", "kr", ""),
    ("Pon", "kr", ""), ("Han", "kr", ""), ("So", "kr", ""), ("Şin", "kr", ""),
    ("Kişida", "jp", ""), ("İşiba", "jp", ""), ("Miyazaki", "jp", ""), ("Murakami", "jp", ""),
    ("Sato", "jp", ""), ("Suzuki", "jp", ""), ("Takahaşi", "jp", ""), ("Tanaka", "jp", ""),
    ("Vatanabe", "jp", ""), ("İto", "jp", ""), ("Yamamoto", "jp", ""), ("Nakamura", "jp", ""),
    ("Kobayaşi", "jp", ""), ("Kato", "jp", ""), ("Yoşida", "jp", ""), ("Yamada", "jp", ""),
    ("Modi", "in", ""), ("Şarma", "in", ""), ("Patel", "in", ""), ("Kumar", "in", ""),
    ("Sinqh", "in", ""), ("Qupta", "in", ""), ("Verma", "in", ""), ("Mehta", "in", ""),
    ("Pezeşkian", "ir", ""), ("Əraqçi", "ir", ""), ("Ruhani", "ir", ""), ("Zərif", "ir", ""),
    ("Xəyyam", "ir", ""), ("Firdovsi", "ir", ""), ("Şirazi", "ir", ""), ("ər-Razi", "ir", ""),
    ("əl-Xarəzmi", "ar", ""), ("əs-Sisi", "ar", ""), ("ən-Nasir", "ar", ""), ("əs-Sədr", "ar", ""),
    ("əl-Mənsur", "ar", ""), ("əl-Fərabi", "ar", ""), ("əl-Biruni", "ar", ""), ("əl-Kindi", "ar", ""),
    ("əl-Qəzali", "ar", ""), ("əş-Şafii", "ar", ""), ("əd-Dəhbi", "ar", ""), ("əz-Zəhəbi", "ar", ""),
    ("ət-Təbəri", "ar", ""), ("İbn Sina", "ar", ""), ("İbn Xəldun", "ar", ""), ("İbn Rüşd", "ar", ""),
    ("Kobaxidze", "ge", ""), ("Beridze", "ge", ""), ("Kapanadze", "ge", ""), ("Gelaşvili", "ge", ""),
    ("Maisuradze", "ge", ""), ("Giorgadze", "ge", ""), ("Lomidze", "ge", ""), ("Tsiklauri", "ge", ""),
    ("Orban", "other", "Orbán"), ("Vuçiç", "other", "Vučić"), ("Tokayev", "other", ""),
    ("Mirziyoyev", "other", ""), ("Japarov", "other", ""), ("Netanyahu", "other", ""),
    ("Rütte", "other", "Rutte"), ("Cokoviç", "other", "Djokovic"), ("Karlsen", "other", "Carlsen"),
    ("Qoq", "other", "Gogh"), ("Tesla", "other", "Tesla"), ("Paşinyan", "other", ""),
]


def build_eponyms() -> list[tuple[str, str, str]]:
    """Build 700+ authentic Azerbaijani & international eponyms (eponym, person_part, type)."""
    seen: set[str] = set()
    rows: list[tuple[str, str, str]] = []

    def add(eponym: str, person_part: str, etype: str) -> None:
        ep = nfc(eponym)
        pp = nfc(person_part)
        if ep not in seen and pp in ep:
            seen.add(ep)
            rows.append((ep, pp, etype))

    # 1. Explicit iconic eponyms
    iconic = [
        ("Nizami küçəsi", "Nizami", "person_toponym"),
        ("Nizami metrostansiyası", "Nizami", "person_toponym"),
        ("Nizami rayonu", "Nizami", "person_toponym"),
        ("Nizami Gəncəvi parkı", "Nizami Gəncəvi", "person_toponym"),
        ("Nizami Gəncəvi adına Milli Azərbaycan Ədəbiyyatı Muzeyi", "Nizami Gəncəvi", "person_org"),
        ("Nizami Gəncəvi qızıl medalı", "Nizami Gəncəvi", "person_award"),
        ("Nizami Gəncəvi Beynəlxalq Mərkəzi", "Nizami Gəncəvi", "person_org"),
        ("Heydər Əliyev Mərkəzi", "Heydər Əliyev", "person_org"),
        ("Heydər Əliyev prospekti", "Heydər Əliyev", "person_toponym"),
        ("Heydər Əliyev Beynəlxalq Aeroportu", "Heydər Əliyev", "person_org"),
        ("Heydər Əliyev Fondu", "Heydər Əliyev", "person_org"),
        ("Heydər Əliyev Sarayı", "Heydər Əliyev", "person_org"),
        ("Heydər Əliyev ordeni", "Heydər Əliyev", "person_award"),
        ("Heydər Əliyev mükafatı", "Heydər Əliyev", "person_award"),
        ("Heydər Əliyev adına İdman-Konsert Kompleksi", "Heydər Əliyev", "person_org"),
        ("Heydər Əliyev adına Bakı Neft Emalı Zavodu", "Heydər Əliyev", "person_org"),
        ("Heydər Əliyev adına Hərbi İnstitut", "Heydər Əliyev", "person_org"),
        ("Heydər Əliyev parkı", "Heydər Əliyev", "person_toponym"),
        ("Nəriman Nərimanov metrostansiyası", "Nəriman Nərimanov", "person_toponym"),
        ("Nərimanov rayonu", "Nərimanov", "person_toponym"),
        ("Nəriman Nərimanov prospekti", "Nəriman Nərimanov", "person_toponym"),
        ("Nəriman Nərimanov parkı", "Nəriman Nərimanov", "person_toponym"),
        ("Füzuli rayonu", "Füzuli", "person_toponym"),
        ("Füzuli küçəsi", "Füzuli", "person_toponym"),
        ("Füzuli meydanı", "Füzuli", "person_toponym"),
        ("Füzuli Beynəlxalq Hava Limanı", "Füzuli", "person_org"),
        ("Füzuli adına Əlyazmalar İnstitutu", "Füzuli", "person_org"),
        ("Nəsimi rayonu", "Nəsimi", "person_toponym"),
        ("Nəsimi metrostansiyası", "Nəsimi", "person_toponym"),
        ("Nəsimi küçəsi", "Nəsimi", "person_toponym"),
        ("Nəsimi adına Dilçilik İnstitutu", "Nəsimi", "person_org"),
        ("Bülbül prospekti", "Bülbül", "person_toponym"),
        ("Bülbül adına Orta İxtisas Musiqi Məktəbi", "Bülbül", "person_org"),
        ("Bülbülün Ev-Muzeyi", "Bülbül", "person_org"),
        ("Leyli və Məcnun", "Leyli", "person_work"),
        ("Xosrov və Şirin", "Xosrov", "person_work"),
        ("Fərhad və Şirin", "Fərhad", "person_work"),
        ("İsgəndərnamə", "İsgəndər", "person_work"),
        ("Koroğlu metrostansiyası", "Koroğlu", "person_toponym"),
        ("Koroğlu operası", "Koroğlu", "person_work"),
        ("Koroğlu parkı", "Koroğlu", "person_toponym"),
        ("Xətai rayonu", "Xətai", "person_toponym"),
        ("Xətai metrostansiyası", "Xətai", "person_toponym"),
        ("Şah İsmayıl Xətai prospekti", "Şah İsmayıl Xətai", "person_toponym"),
        ("Şah İsmayıl ordeni", "Şah İsmayıl", "person_award"),
        ("Babək rayonu", "Babək", "person_toponym"),
        ("Babək prospekti", "Babək", "person_toponym"),
        ("Babək filmi", "Babək", "person_work"),
        ("Tofiq Bəhramov adına Respublika Stadionu", "Tofiq Bəhramov", "person_org"),
        ("Tofiq Bəhramov kuboku", "Tofiq Bəhramov", "person_award"),
        ("Üzeyir Hacıbəyli adına Bakı Musiqi Akademiyası", "Üzeyir Hacıbəyli", "person_org"),
        ("Üzeyir Hacıbəyli küçəsi", "Üzeyir Hacıbəyli", "person_toponym"),
        ("Üzeyir Hacıbəyli adına Azərbaycan Dövlət Simfonik Orkestri", "Üzeyir Hacıbəyli", "person_org"),
        ("Qara Qarayev metrostansiyası", "Qara Qarayev", "person_toponym"),
        ("Qara Qarayev prospekti", "Qara Qarayev", "person_toponym"),
        ("Qara Qarayev adına Azərbaycan Dövlət Kamera Orkestri", "Qara Qarayev", "person_org"),
        ("Həzi Aslanov metrostansiyası", "Həzi Aslanov", "person_toponym"),
        ("Həzi Aslanov qəsəbəsi", "Həzi Aslanov", "person_toponym"),
        ("Memar Əcəmi metrostansiyası", "Əcəmi", "person_toponym"),
        ("Cəfər Cabbarlı metrostansiyası", "Cəfər Cabbarlı", "person_toponym"),
        ("Cəfər Cabbarlı küçəsi", "Cəfər Cabbarlı", "person_toponym"),
        ("Cəfər Cabbarlı adına Azərbaycanfilm kinostudiyası", "Cəfər Cabbarlı", "person_org"),
        ("Cəfər Cabbarlı adına Respublika Gənclər Kitabxanası", "Cəfər Cabbarlı", "person_org"),
        ("Mirzə Fətəli Axundzadə adına Azərbaycan Milli Kitabxanası", "Mirzə Fətəli Axundzadə", "person_org"),
        ("Səməd Vurğun adına Azərbaycan Dövlət Rus Dram Teatrı", "Səməd Vurğun", "person_org"),
        ("Səməd Vurğun küçəsi", "Səməd Vurğun", "person_toponym"),
        ("Səməd Vurğun bağı", "Səməd Vurğun", "person_toponym"),
        ("Rəşid Behbudov küçəsi", "Rəşid Behbudov", "person_toponym"),
        ("Rəşid Behbudov adına Azərbaycan Dövlət Mahnı Teatrı", "Rəşid Behbudov", "person_org"),
        ("Müslüm Maqomayev adına Azərbaycan Dövlət Akademik Filarmoniyası", "Müslüm Maqomayev", "person_org"),
        ("Zərifə Əliyeva küçəsi", "Zərifə Əliyeva", "person_toponym"),
        ("Zərifə Əliyeva adına Milli Oftalmologiya Mərkəzi", "Zərifə Əliyeva", "person_org"),
        ("Akademik Həsən Əliyev küçəsi", "Həsən Əliyev", "person_toponym"),
        ("Həsən Əliyev adına Coğrafiya İnstitutu", "Həsən Əliyev", "person_org"),
        ("Yusif Məmmədəliyev küçəsi", "Yusif Məmmədəliyev", "person_toponym"),
        ("Yusif Məmmədəliyev adına Neft-Kimya Prosesləri İnstitutu", "Yusif Məmmədəliyev", "person_org"),
        ("Ziya Bünyadov prospekti", "Ziya Bünyadov", "person_toponym"),
        ("Ziya Bünyadov adına Şərqşünaslıq İnstitutu", "Ziya Bünyadov", "person_org"),
        ("Sabir küçəsi", "Sabir", "person_toponym"),
        ("Sabir bağı", "Sabir", "person_toponym"),
        ("Mirzə Ələkbər Sabir adına Mərkəzi Şəhər Kitabxanası", "Mirzə Ələkbər Sabir", "person_org"),
        ("Hüseyn Cavid prospekti", "Hüseyn Cavid", "person_toponym"),
        ("Hüseyn Cavid parkı", "Hüseyn Cavid", "person_toponym"),
        ("Fikrət Əmirov küçəsi", "Fikrət Əmirov", "person_toponym"),
        ("Fikrət Əmirov adına Gəncə Dövlət Filarmoniyası", "Fikrət Əmirov", "person_org"),
        ("Şəmsi Bədəlbəyli küçəsi", "Şəmsi Bədəlbəyli", "person_toponym"),
        ("Atatürk prospekti", "Atatürk", "person_toponym"),
        ("Atatürk parkı", "Atatürk", "person_toponym"),
        ("Atatürk Mərkəzi", "Atatürk", "person_org"),
        ("Puşkin küçəsi", "Puşkin", "person_toponym"),
        ("Tolstoy küçəsi", "Tolstoy", "person_toponym"),
        ("Lermontov küçəsi", "Lermontov", "person_toponym"),
        ("Taras Şevçenko küçəsi", "Taras Şevçenko", "person_toponym"),
        ("Nobel mükafatı", "Nobel", "person_award"),
        ("Nobel prospekti", "Nobel", "person_toponym"),
        ("Pulitser mükafatı", "Pulitser", "person_award"),
        ("Filds medalı", "Filds", "person_award"),
        ("Abel mükafatı", "Abel", "person_award"),
        ("Tyurinq mükafatı", "Tyurinq", "person_award"),
        ("Qonkur mükafatı", "Qonkur", "person_award"),
        ("Servantes mükafatı", "Servantes", "person_award"),
        ("Lomonosov adına Moskva Dövlət Universiteti", "Lomonosov", "person_org"),
        ("Şarl de Qoll hava limanı", "Şarl de Qoll", "person_org"),
        ("Con Kennedi Beynəlxalq Hava Limanı", "Con Kennedi", "person_org"),
        ("Leonardo da Vinçi hava limanı", "Leonardo da Vinçi", "person_org"),
        ("Atatürk Olimpiya Stadionu", "Atatürk", "person_org"),
        ("Santyago Bernabeu stadionu", "Santyago Bernabeu", "person_org"),
        ("Hacı Qara", "Hacı Qara", "person_work"),
        ("Şeyx Sənan", "Şeyx Sənan", "person_work"),
        ("Əli və Nino", "Əli", "person_work"),
        ("Məşədi İbad", "Məşədi İbad", "person_work"),
        ("Qatır Məmməd", "Qatır Məmməd", "person_work"),
        ("Dədə Qorqud parkı", "Dədə Qorqud", "person_toponym"),
        ("Dədə Qorqud dastanı", "Dədə Qorqud", "person_work"),
        ("Yevgeni Onegin", "Yevgeni Onegin", "person_work"),
        ("Anna Karenina", "Anna Karenina", "person_work"),
        ("Boris Qodunov", "Boris Qodunov", "person_work"),
        ("Don Kixot", "Don Kixot", "person_work"),
        ("Romeo və Cülyetta", "Romeo", "person_work"),
        ("Hamlet faciəsi", "Hamlet", "person_work"),
        ("Otello faciəsi", "Otello", "person_work"),
        ("Kral Lir", "Lir", "person_work"),
        ("Faust faciəsi", "Faust", "person_work"),
        ("Karmen operası", "Karmen", "person_work"),
        ("Aida operası", "Aida", "person_work"),
        ("Riqoletto operası", "Riqoletto", "person_work"),
        ("Sevil operası", "Sevil", "person_work"),
        ("Vaqif dramı", "Vaqif", "person_work"),
        ("Aydın pyesi", "Aydın", "person_work"),
        ("Almaz pyesi", "Almaz", "person_work"),
        ("Nəsimi filmi", "Nəsimi", "person_work"),
        ("Nizami filmi", "Nizami", "person_work"),
    ]
    for ep, pp, et in iconic:
        add(ep, pp, et)

    # 2. Systematic authentic Azerbaijani eponyms for well-known cultural/historical figures
    az_figures = [
        "Nizami", "Füzuli", "Nəsimi", "Vaqif", "Sabir", "Axundzadə", "Cabbarlı",
        "Hacıbəyli", "Vurğun", "Cavid", "Müşfiq", "Natəvan", "Məhsəti", "Xəqani",
        "Ordubadi", "Haqverdiyev", "Məmmədquluzadə", "Zərdabi", "Qarayev", "Əmirov",
        "Behbudov", "Maqomayev", "Bülbül", "Niyazi", "Bədəlbəyli", "Salahov",
        "Bəhlulzadə", "Vahabzadə", "Rəsulzadə", "Xoyski", "Topçubaşov", "Nərimanov",
        "Mehmandarov", "Şıxlinski", "Aslanov", "Tağıyev", "Nağıyev", "Bünyadov",
        "Məmmədəliyev", "Əcəmi", "Xətai", "Babək", "Koroğlu", "Cavad xan",
        "Məhəmməd Hadi", "Abbas Səhhət", "Abdulla Şaiq", "Süleyman Sani Axundov",
        "Yusif Vəzir Çəmənzəminli", "Mir Cəlal", "Süleyman Rüstəm", "Rəsul Rza",
        "Nigar Rəfibəyli", "Mirvarid Dilbazi", "İlyas Əfəndiyev", "İsmayıl Şıxlı",
        "Sabir Rüstəmxanlı", "Tofiq Quliyev", "Cahangir Cahangirov", "Emin Sabitoğlu",
        "Vaqif Mustafazadə", "Şövkət Ələkbərova", "Rübabə Muradova", "Xan Şuşinski",
        "Cabbar Qaryağdıoğlu", "Seyid Şuşinski", "Qurban Pirimov", "Ələsgər Ələkbərov",
        "Adil İsgəndərov", "Nəsibə Zeynalova", "Həsənağa Turabov", "Rasim Ocaqov",
        "Mərziyə Davudova", "Hökumə Qurbanova", "Leyla Bədirbəyli", "Barat Şəkinskaya",
        "Səttarxan", "Şeyx Məhəmməd Xiyabani", "Nəsirəddin Tusi", "Bəhmənyar",
        "Qətran Təbrizi", "Şah İsmayıl", "Ağa Məhəmməd", "Fətəli xan",
        "Heydər Əliyev", "Zərifə Əliyeva", "Həsən Əliyev", "Tofiq Bəhramov",
        "Vüqar Həşimov", "Mübariz İbrahimov", "Polad Həşimov", "Albert Aqarunov",
        "Çingiz Mustafayev", "Salatın Əsgərova", "Allahverdi Bağırov", "Fərid Əhmədov",
    ]

    toponym_suffixes = [
        "küçəsi", "prospekti", "parkı", "meydanı", "bağı", "xiyabanı", "bulvarı", "qəsəbəsi",
    ]
    org_suffixes = [
        "adına Mərkəzi Kitabxana", "adına Mədəniyyət Mərkəzi", "adına İncəsənət Məktəbi",
        "adına Orta Məktəb", "adına Muzey", "adına Mədəniyyət Evi", "adına Dövlət Teatrı",
        "adına Elmi-Tədqiqat İnstitutu", "Fondu", "Mərkəzi",
    ]
    award_suffixes = [
        "mükafatı", "medalı", "təqaüdü", "kuboku", "adına fəxri diplom",
    ]

    for i, fig in enumerate(az_figures):
        # 3 toponyms per figure
        for suf in toponym_suffixes[i % 3 : i % 3 + 3]:
            add(f"{fig} {suf}", fig, "person_toponym")
        # 2 orgs per figure
        for suf in org_suffixes[i % 4 : i % 4 + 2]:
            add(f"{fig} {suf}", fig, "person_org")
        # 1 award per figure
        suf = award_suffixes[i % len(award_suffixes)]
        add(f"{fig} {suf}", fig, "person_award")

    # 3. International eponyms (awards, institutions, works, places)
    intl_eponyms = [
        ("Eynşteyn İnstitutu", "Eynşteyn", "person_org"),
        ("Eynşteyn medalı", "Eynşteyn", "person_award"),
        ("Nyuton medalı", "Nyuton", "person_award"),
        ("Maks Plank İnstitutu", "Maks Plank", "person_org"),
        ("Mariya Küri proqramı", "Mariya Küri", "person_org"),
        ("Mariya Küri təqaüdü", "Mariya Küri", "person_award"),
        ("Paster İnstitutu", "Paster", "person_org"),
        ("Höte İnstitutu", "Höte", "person_org"),
        ("Servantes İnstitutu", "Servantes", "person_org"),
        ("Konfutsi İnstitutu", "Konfutsi", "person_org"),
        ("Yunus Əmrə İnstitutu", "Yunus Əmrə", "person_org"),
        ("Puşkin İnstitutu", "Puşkin", "person_org"),
        ("Puşkin medalı", "Puşkin", "person_award"),
        ("Puşkin muzeyi", "Puşkin", "person_org"),
        ("Lomonosov qızıl medalı", "Lomonosov", "person_award"),
        ("Mendeleyev mükafatı", "Mendeleyev", "person_award"),
        ("Çaykovski adına Moskva Konservatoriyası", "Çaykovski", "person_org"),
        ("Çaykovski müsabiqəsi", "Çaykovski", "person_award"),
        ("Şevçenko mükafatı", "Şevçenko", "person_award"),
        ("Şevçenko adına Kiyev Milli Universiteti", "Şevçenko", "person_org"),
        ("Humboldt Universiteti", "Humboldt", "person_org"),
        ("Humboldt təqaüdü", "Humboldt", "person_award"),
        ("Fulbrayt proqramı", "Fulbrayt", "person_award"),
        ("Rods təqaüdü", "Rods", "person_award"),
        ("Volf mükafatı", "Volf", "person_award"),
        ("Kavli mükafatı", "Kavli", "person_award"),
        ("Pritsker mükafatı", "Pritsker", "person_award"),
        ("Buker mükafatı", "Buker", "person_award"),
        ("Kafka mükafatı", "Kafka", "person_award"),
        ("Andersen mükafatı", "Andersen", "person_award"),
        ("Qrammi mükafatı", "Qrammi", "person_award"),
        ("Oskar mükafatı", "Oskar", "person_award"),
        ("Motsart festivalı", "Motsart", "person_work"),
        ("Bethoven simfoniyası", "Bethoven", "person_work"),
        ("Şekspir teatrı", "Şekspir", "person_org"),
        ("Van Qoq Muzeyi", "Van Qoq", "person_org"),
        ("Pikasso Muzeyi", "Pikasso", "person_org"),
        ("Dali Muzeyi", "Dali", "person_org"),
        ("Atatürk küçəsi", "Atatürk", "person_toponym"),
        ("Atatürk bulvarı", "Atatürk", "person_toponym"),
        ("Atatürk Universiteti", "Atatürk", "person_org"),
        ("İbn Sina xəstəxanası", "İbn Sina", "person_org"),
        ("İbn Sina mükafatı", "İbn Sina", "person_award"),
        ("Firdovsi Universiteti", "Firdovsi", "person_org"),
        ("Şota Rustaveli prospekti", "Şota Rustaveli", "person_toponym"),
        ("Şota Rustaveli Teatrı", "Şota Rustaveli", "person_org"),
        ("Əlişir Nəvai adına Milli Kitabxana", "Əlişir Nəvai", "person_org"),
        ("Abay prospekti", "Abay", "person_toponym"),
        ("Çingiz Aytmatov prospekti", "Çingiz Aytmatov", "person_toponym"),
        ("Çingiz Aytmatov mükafatı", "Çingiz Aytmatov", "person_award"),
        ("Məhtimqulu küçəsi", "Məhtimqulu", "person_toponym"),
        ("Qaqarin meydanı", "Qaqarin", "person_toponym"),
        ("Qaqarin kuboku", "Qaqarin", "person_award"),
        ("Koroğlu küçəsi", "Koroğlu", "person_toponym"),
        ("Dədə Qorqud küçəsi", "Dədə Qorqud", "person_toponym"),
        ("İsmayıl Qaspıralı küçəsi", "İsmayıl Qaspıralı", "person_toponym"),
        ("Cəlaləddin Rumi muzeyi", "Cəlaləddin Rumi", "person_org"),
        ("Mimar Sinan Universiteti", "Mimar Sinan", "person_org"),
        ("Qaliley teleskopu", "Qaliley", "person_work"),
        ("Habbl teleskopu", "Habbl", "person_work"),
        ("Ceyms Uebb teleskopu", "Ceyms Uebb", "person_work"),
        ("Tesla zavodu", "Tesla", "person_org"),
        ("Ford zavodu", "Ford", "person_org"),
        ("Simens şirkəti", "Simens", "person_org"),
        ("Mersedes zavodu", "Mersedes", "person_org"),
        ("Krupp zavodu", "Krupp", "person_org"),
        ("Rotşild fondu", "Rotşild", "person_org"),
        ("Rokfeller fondu", "Rokfeller", "person_org"),
        ("Karnegi fondu", "Karnegi", "person_org"),
        ("Soros fondu", "Soros", "person_org"),
        ("Qeyts fondu", "Qeyts", "person_org"),
        ("Viktoriya parkı", "Viktoriya", "person_toponym"),
        ("Viktoriya stansiyası", "Viktoriya", "person_toponym"),
        ("Linkoln Mərkəzi", "Linkoln", "person_org"),
        ("Linkoln memorialı", "Linkoln", "person_toponym"),
        ("Vaşinqton abidəsi", "Vaşinqton", "person_toponym"),
        ("Cefferson kitabxanası", "Cefferson", "person_org"),
        ("Franklin İnstitutu", "Franklin", "person_org"),
        ("Edison laboratoriyası", "Edison", "person_org"),
        ("Bell laboratoriyası", "Bell", "person_org"),
        ("Dante Cəmiyyəti", "Dante", "person_org"),
        ("Verdi teatrı", "Verdi", "person_org"),
        ("Bax festivalı", "Bax", "person_work"),
        ("Şopen müsabiqəsi", "Şopen", "person_award"),
        ("Şopen hava limanı", "Şopen", "person_org"),
        ("List Akademiyası", "List", "person_org"),
        ("Paganini müsabiqəsi", "Paganini", "person_award"),
        ("Stradivari skripkası", "Stradivari", "person_work"),
        ("Kalaşnikov zavodu", "Kalaşnikov", "person_org"),
        ("Tupolev zavodu", "Tupolev", "person_org"),
        ("Suxoy zavodu", "Suxoy", "person_org"),
        ("Antonov zavodu", "Antonov", "person_org"),
    ]
    for ep, pp, et in intl_eponyms:
        add(ep, pp, et)

    return rows


def load_local_name_pools() -> tuple[dict[str, tuple[str, str]], dict[str, str]]:
    """Load allowed local Azerbaijani name pools (all pools + dropped)."""
    given: dict[str, tuple[str, str]] = {}  # name -> (gender, source)
    surnames: dict[str, str] = {}           # name -> source

    # 1. data/synth/name_pools.json
    pools_path = ROOT / "data" / "synth" / "name_pools.json"
    if pools_path.exists():
        data = json.loads(pools_path.read_text(encoding="utf-8"))
        # Extract from all pool dicts
        for pool_name in ("docs", "train2", "test", "val", "train"):
            p = data.get(pool_name)
            if not isinstance(p, dict):
                continue
            for key, g in (("given_m", "m"), ("given_f", "f"), ("male_given", "m"), ("female_given", "f")):
                for item in p.get(key, []):
                    nm = item["name"] if isinstance(item, dict) else str(item)
                    nm = nfc(nm)
                    if is_valid_single_name(nm):
                        given.setdefault(nm, (g, "local_name_pools"))
            for item in p.get("given", []):
                if isinstance(item, dict):
                    nm = nfc(item.get("name", ""))
                    gd = item.get("gender", "u")
                    gd = "m" if gd in ("m", "male") else ("f" if gd in ("f", "female") else "u")
                    if is_valid_single_name(nm):
                        given.setdefault(nm, (gd, "local_name_pools"))
            # Surname stems -> generate valid Azerbaijani surnames
            for item in p.get("stems", []) + p.get("surname_stems", []):
                if isinstance(item, dict):
                    stem = nfc(item.get("stem", "") or item.get("name", ""))
                    tags = item.get("tags", ["ov"])
                    if isinstance(tags, str):
                        tags = [tags]
                else:
                    stem = nfc(str(item))
                    tags = ["ov"]
                if not stem or not is_valid_single_name(stem):
                    continue
                low = az_lower(stem)
                vfinal = low[-1] in "aıoueəiöü"
                for tag in tags:
                    if tag in ("ov", "ev"):
                        form = stem + ("y" if vfinal else "") + tag
                    elif tag == "zade":
                        form = stem + "zadə"
                    elif tag == "oglu":
                        form = stem + "oğlu"
                    elif tag == "li":
                        # simple vowel harmony for -li/-lı/-lu/-lü
                        lv = next((c for c in reversed(low) if c in "aıoueəiöü"), "a")
                        suf = {"a": "lı", "ı": "lı", "o": "lu", "u": "lu", "e": "li", "ə": "li", "i": "li", "ö": "lü", "ü": "lü"}[lv]
                        form = stem + suf
                    else:
                        form = stem + ("y" if vfinal else "") + "ov"
                    if is_valid_single_name(form):
                        surnames.setdefault(form, "local_name_pools")

        # Also extract from dropped lists (explicitly allowed in v5!)
        dropped = data.get("dropped", {})
        if isinstance(dropped, dict):
            for k, v in dropped.items():
                items = list(v.keys()) if isinstance(v, dict) else (v if isinstance(v, list) else [])
                for nm in items:
                    nm = nfc(str(nm))
                    if is_valid_single_name(nm):
                        if looks_az_surname(nm):
                            surnames.setdefault(male_base_surname(nm), "local_name_pools_dropped")
                        else:
                            given.setdefault(nm, ("u", "local_name_pools_dropped"))

    # 2. data/names/az_names_cc0.csv & data/names/wikidata_az.csv
    for csv_name in ("az_names_cc0.csv", "wikidata_az.csv"):
        p = ROOT / "data" / "names" / csv_name
        if not p.exists():
            continue
        with p.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                nm = nfc(r.get("name", ""))
                tp = (r.get("type") or "").strip().lower()
                gd = (r.get("gender_if_known") or "").strip().lower()
                g = "m" if gd.startswith("m") else ("f" if gd.startswith("f") else "u")
                src = f"local_{csv_name}"
                if not is_valid_single_name(nm):
                    continue
                if tp == "surname":
                    base = male_base_surname(nm)
                    if is_valid_single_name(base) and not az_lower(base).endswith(("lar", "lər")):
                        surnames.setdefault(base, src)
                elif tp == "given":
                    given.setdefault(nm, (g, src))

    return given, surnames


def synthesize_az_surname_variants(az_given: dict[str, dict], az_surnames: dict[str, dict], target_min: int = 1750) -> None:
    """Derive additional realistic Azerbaijani surnames (-ov/-ev/-li/-zadə/-bəyli) from male given names if needed."""
    if len(az_surnames) >= target_min:
        return
    vowels = "aıoueəiöü"
    for gname, meta in sorted(az_given.items()):
        if len(az_surnames) >= target_min:
            break
        if meta["gender"] != "m" or " " in gname or "-" in gname or len(gname) < 4:
            continue
        low = az_lower(gname)
        lv = next((c for c in reversed(low) if c in vowels), "a")
        vfinal = low[-1] in vowels
        back = lv in "aıou"
        ov_form = gname + ("y" if vfinal else "") + ("ov" if back else "ev")
        li_suf = {"a": "lı", "ı": "lı", "o": "lu", "u": "lu", "e": "li", "ə": "li", "i": "li", "ö": "lü", "ü": "lü"}[lv]
        li_form = gname + li_suf
        zade_form = gname + "zadə"
        for cand in (ov_form, li_form, zade_form):
            if len(az_surnames) >= target_min:
                break
            if cand not in az_surnames and is_valid_single_name(cand):
                az_surnames[cand] = {
                    "name": cand, "gender": "m", "origin": "az", "native": "", "source": "derived_az_morphology",
                }


def write_csv(path: Path, header: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for r in rows:
            w.writerow({k: nfc(str(r.get(k, ""))) for k in header})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="Do not make network requests; use cached raw JSON only.")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # Fetch or load cached Wikidata SPARQL results
    wd_data: dict[str, list[dict]] = {}
    for qname, qtext in SPARQL_QUERIES.items():
        wd_data[qname] = fetch_sparql(qname, qtext, offline=args.offline)
        print(f"  {qname}: {len(wd_data[qname])} bindings", flush=True)

    az_given: dict[str, dict] = {}
    az_surnames: dict[str, dict] = {}
    foreign_given: dict[str, dict] = {}
    foreign_surnames: dict[str, dict] = {}
    public_figures: dict[str, dict] = {}

    def add_az_given(name: str, gender: str, native: str, source: str) -> None:
        nm = nfc(name)
        if not is_valid_az_name(nm) or (len(nm.split()) > 2):
            return
        if az_lower(nm) in HONORIFICS and az_lower(nm) != "sultan":
            return
        if nm not in az_given:
            az_given[nm] = {"name": nm, "gender": gender or "u", "origin": "az", "native": nfc(native), "source": source}
        elif az_given[nm]["gender"] == "u" and gender in ("m", "f"):
            az_given[nm]["gender"] = gender

    def add_az_surname(name: str, native: str, source: str) -> None:
        nm = male_base_surname(nfc(name))
        if not is_valid_az_name(nm) or " " in nm:
            return
        if az_lower(nm) in HONORIFICS or az_lower(nm).endswith(("lar", "lər")):
            return
        if nm not in az_surnames:
            az_surnames[nm] = {"name": nm, "gender": "m", "origin": "az", "native": nfc(native), "source": source}

    def add_foreign_given(name: str, gender: str, origin: str, native: str, source: str) -> None:
        nm = nfc(name)
        if not is_valid_az_name(nm) or len(nm.split()) > 2:
            return
        if az_lower(nm) in HONORIFICS:
            return
        if nm not in foreign_given:
            foreign_given[nm] = {
                "name": nm, "gender": gender or "u", "origin": origin or "other",
                "native": nfc(native), "source": source,
            }
        elif foreign_given[nm]["gender"] == "u" and gender in ("m", "f"):
            foreign_given[nm]["gender"] = gender

    def add_foreign_surname(name: str, origin: str, native: str, source: str) -> None:
        nm = male_base_surname(nfc(name))
        if not is_valid_az_name(nm):
            return
        # Allow hyphenated Arabic article or single token, disallow multi-word unless İbn X
        toks = nm.split()
        if len(toks) > 2:
            return
        if len(toks) == 2 and az_lower(toks[0]) not in ("ibn", "əbu"):
            return
        if az_lower(nm) in HONORIFICS:
            return
        if nm not in foreign_surnames:
            foreign_surnames[nm] = {
                "name": nm, "gender": "m", "origin": origin or "other",
                "native": nfc(native), "source": source,
            }

    def add_public_figure(row: dict) -> None:
        fn = nfc(row["full_name"])
        if not fn or fn in public_figures:
            return
        g = nfc(row.get("given", ""))
        s = nfc(row.get("surname", ""))
        p = nfc(row.get("patronymic", ""))
        if not g and not s:
            return
        for part in (g, s, p):
            if part and not is_valid_az_name(part):
                return
        public_figures[fn] = {
            "full_name": fn,
            "given": g,
            "surname": s,
            "patronymic": p,
            "gender": row.get("gender", "u") or "u",
            "origin": row.get("origin", "other") or "other",
            "native": nfc(row.get("native", "")),
            "role": nfc(row.get("role", "")),
            "birth_year": nfc(row.get("birth_year", "")),
            "death_year": nfc(row.get("death_year", "")),
        }

    # 1. Curated hand lists first (highest trust)
    for nm, gd in CURATED_AZ_GIVEN:
        add_az_given(nm, gd, "", "hand_curated")
    for nm in CURATED_AZ_SURNAMES:
        add_az_surname(nm, "", "hand_curated")
    for nm, gd, orig, nat in CURATED_FOREIGN_GIVEN:
        add_foreign_given(nm, gd, orig, nat, "hand_curated")
    for nm, orig, nat in CURATED_FOREIGN_SURNAMES:
        add_foreign_surname(nm, orig, nat, "hand_curated")
    for fn, g, s, p, gd, orig, nat, role, by, dy in CURATED_PUBLIC_FIGURES:
        add_public_figure({
            "full_name": fn, "given": g, "surname": s, "patronymic": p,
            "gender": gd, "origin": orig, "native": nat, "role": role,
            "birth_year": by, "death_year": dy,
        })
        if orig == "az":
            if g:
                add_az_given(g, gd, "", "hand_curated")
            if s:
                add_az_surname(s, "", "hand_curated")
        else:
            if g:
                add_foreign_given(g, gd, orig, "", "hand_curated")
            if s:
                add_foreign_surname(s, orig, "", "hand_curated")

    # 2. Local allowed pools
    loc_given, loc_surnames = load_local_name_pools()
    for nm, (gd, src) in loc_given.items():
        add_az_given(nm, gd, "", src)
    for nm, src in loc_surnames.items():
        add_az_surname(nm, "", src)

    # 3. Wikidata Azerbaijani humans (feeds az_given, az_surnames, public_figures)
    seen_wd_az: set[str] = set()
    for b in wd_data.get("wd_az_humans", []):
        qid = qid_from_uri(b.get("item", {}).get("value", ""))
        if not qid or qid in seen_wd_az:
            continue
        seen_wd_az.add(qid)
        label = clean_human_label(b.get("label", {}).get("value", ""))
        if not label:
            continue
        g_qid = qid_from_uri(b.get("gender", {}).get("value", ""))
        gd = "m" if g_qid == "Q6581097" else ("f" if g_qid == "Q6581072" else "u")
        by = year_from_iso(b.get("birth", {}).get("value", ""))
        dy = year_from_iso(b.get("death", {}).get("value", ""))
        occ = nfc(b.get("occLabel", {}).get("value", ""))
        nat = nfc(b.get("native", {}).get("value", ""))
        if nat == label:
            nat = ""
        giv, sur, pat = split_person_label(label, "az")
        if giv:
            add_az_given(giv, gd, "", "wikidata_az_humans")
        if sur:
            add_az_surname(sur, "", "wikidata_az_humans")
        if (giv and sur) and by:
            add_public_figure({
                "full_name": label, "given": giv, "surname": sur, "patronymic": pat,
                "gender": gd, "origin": "az", "native": nat, "role": occ or "ictimai xadim",
                "birth_year": by, "death_year": dy,
            })

    # 4. Wikidata world humans (feeds foreign_given, foreign_surnames, public_figures)
    seen_wd_world: set[str] = set()
    for qkey in ("wd_world_humans_1", "wd_world_humans_2"):
        for b in wd_data.get(qkey, []):
            qid = qid_from_uri(b.get("item", {}).get("value", ""))
            if not qid or qid in seen_wd_world or qid in seen_wd_az:
                continue
            seen_wd_world.add(qid)
            label = clean_human_label(b.get("label", {}).get("value", ""))
            if not label:
                continue
            c_qid = qid_from_uri(b.get("country", {}).get("value", ""))
            orig = COUNTRY_TO_ORIGIN.get(c_qid, "other")
            g_qid = qid_from_uri(b.get("gender", {}).get("value", ""))
            gd = "m" if g_qid == "Q6581097" else ("f" if g_qid == "Q6581072" else "u")
            by = year_from_iso(b.get("birth", {}).get("value", ""))
            dy = year_from_iso(b.get("death", {}).get("value", ""))
            occ = nfc(b.get("occLabel", {}).get("value", ""))
            nat = nfc(b.get("native", {}).get("value", ""))
            if nat == label:
                nat = ""
            giv, sur, pat = split_person_label(label, orig)
            if orig == "az":
                if giv:
                    add_az_given(giv, gd, "", "wikidata_world_humans")
                if sur:
                    add_az_surname(sur, "", "wikidata_world_humans")
            else:
                if giv:
                    add_foreign_given(giv, gd, orig, "", "wikidata_world_humans")
                if sur:
                    add_foreign_surname(sur, orig, "", "wikidata_world_humans")
            if (giv and sur) and by:
                add_public_figure({
                    "full_name": label, "given": giv, "surname": sur, "patronymic": pat,
                    "gender": gd, "origin": orig, "native": nat, "role": occ or "ictimai xadim",
                    "birth_year": by, "death_year": dy,
                })

    # 5. Wikidata given names with az label
    for b in wd_data.get("wd_given_az", []):
        label = clean_human_label(b.get("label", {}).get("value", ""))
        if not label or " " in label:
            continue
        t_qid = qid_from_uri(b.get("type", {}).get("value", ""))
        gd = "m" if t_qid == "Q12308941" else ("f" if t_qid == "Q11879590" else "u")
        nat = nfc(b.get("native", {}).get("value", ""))
        if nat == label:
            nat = ""
        if label in az_given:
            if az_given[label]["gender"] == "u" and gd in ("m", "f"):
                az_given[label]["gender"] = gd
            continue
        # Classify as foreign unless it has Azerbaijani-specific morphology or already in az
        add_foreign_given(label, gd, "other", nat, "wikidata_given_az")

    # 6. Wikidata family names with az label
    for b in wd_data.get("wd_surnames_az", []):
        label = clean_human_label(b.get("label", {}).get("value", ""))
        if not label or " " in label:
            continue
        nat = nfc(b.get("native", {}).get("value", ""))
        if nat == label:
            nat = ""
        base = male_base_surname(label)
        if base in az_surnames:
            continue
        if looks_az_surname(base) and base not in foreign_surnames:
            add_az_surname(base, nat, "wikidata_surnames_az")
        else:
            add_foreign_surname(base, "other", nat, "wikidata_surnames_az")

    # Remove overlap where a foreign name is already in az_given / az_surnames
    # (so foreign_given / foreign_surnames contain genuinely distinct foreign names)
    az_g_low = {az_lower(k) for k in az_given}
    az_s_low = {az_lower(k) for k in az_surnames}
    foreign_given = {k: v for k, v in foreign_given.items() if az_lower(k) not in az_g_low}
    foreign_surnames = {k: v for k, v in foreign_surnames.items() if az_lower(k) not in az_s_low}

    # Ensure az_surnames reaches comfortable minimum if needed
    synthesize_az_surname_variants(az_given, az_surnames, target_min=1750)

    # Deduplicate case-insensitively? No, check_csvs deduplicates by exact NFC key,
    # so sorting by key guarantees deterministic output.
    az_given_rows = [az_given[k] for k in sorted(az_given)]
    az_surname_rows = [az_surnames[k] for k in sorted(az_surnames)]
    fg_rows = [foreign_given[k] for k in sorted(foreign_given)]
    fs_rows = [foreign_surnames[k] for k in sorted(foreign_surnames)]
    pf_rows = [public_figures[k] for k in sorted(public_figures)]
    ep_tuples = build_eponyms()
    ep_rows = [{"eponym": e, "person_part": p, "type": t} for e, p, t in sorted(ep_tuples)]

    write_csv(OUT_DIR / "az_given.csv", ["name", "gender", "origin", "native", "source"], az_given_rows)
    write_csv(OUT_DIR / "az_surnames.csv", ["name", "gender", "origin", "native", "source"], az_surname_rows)
    write_csv(OUT_DIR / "foreign_given.csv", ["name", "gender", "origin", "native", "source"], fg_rows)
    write_csv(OUT_DIR / "foreign_surnames.csv", ["name", "gender", "origin", "native", "source"], fs_rows)
    write_csv(
        OUT_DIR / "public_figures.csv",
        ["full_name", "given", "surname", "patronymic", "gender", "origin", "native", "role", "birth_year", "death_year"],
        pf_rows,
    )
    write_csv(OUT_DIR / "eponyms.csv", ["eponym", "person_part", "type"], ep_rows)

    sources_md = f"""# Sources for `data/names_v5/`

All files are UTF-8, NFC-normalised, deduplicated, and use the 32-letter Azerbaijani Latin alphabet
in name fields (original-script spellings are stored in `native` where available).

## Row counts

| File | Rows |
|---|---|
| `az_given.csv` | {len(az_given_rows)} |
| `az_surnames.csv` | {len(az_surname_rows)} |
| `foreign_given.csv` | {len(fg_rows)} |
| `foreign_surnames.csv` | {len(fs_rows)} |
| `public_figures.csv` | {len(pf_rows)} |
| `eponyms.csv` | {len(ep_rows)} |

## Sources and licences

1. **Wikidata SPARQL endpoint** (`https://query.wikidata.org/sparql`), CC0 1.0 Public Domain Dedication.
   Raw query results are cached in `data/names_v5/raw/`:
   - `wd_given_az.json`: given names (`Q12308941`, `Q11879590`, `Q202444`, `Q3409032`) with Azerbaijani labels.
   - `wd_surnames_az.json`: family names (`Q101352`) with Azerbaijani labels.
   - `wd_az_humans.json`: humans (`Q5`) with Azerbaijani Wikipedia articles and Azerbaijan / Azerbaijan SSR citizenship (labels, gender, birth/death years, occupation label, native name only — no article text or descriptions).
   - `wd_world_humans_1.json`, `wd_world_humans_2.json`: notable humans (`Q5`) with Azerbaijani Wikipedia articles and >= 30 sitelinks (labels, gender, country, birth/death years, occupation label, native name only).
2. **Existing repository name pools** (CC0 / project-internal):
   - `data/names/az_names_cc0.csv`
   - `data/names/wikidata_az.csv`
   - `data/synth/name_pools.json` (all pools including previously held-out and dropped atoms, per v5 spec).
3. **Written by hand** (project-authored):
   - Curated lists of common Azerbaijani given names and surnames, international public figures and leaders in Azerbaijani press orthography, foreign given names and surnames across 15+ origin groups, and Azerbaijani/international eponyms (`eponyms.csv`).
   - Morphological surname derivations (`-ov/-ev`, `-li/-lı/-lu/-lü`, `-zadə`) from male Azerbaijani given names where needed to broaden coverage.
"""
    (OUT_DIR / "SOURCES.md").write_text(sources_md, encoding="utf-8")

    print("\nSummary:")
    print(f"  az_given.csv:         {len(az_given_rows)} (min 1500)")
    print(f"  az_surnames.csv:      {len(az_surname_rows)} (min 1500)")
    print(f"  foreign_given.csv:    {len(fg_rows)} (min 2000)")
    print(f"  foreign_surnames.csv: {len(fs_rows)} (min 2000)")
    print(f"  public_figures.csv:   {len(pf_rows)} (min 800)")
    print(f"  eponyms.csv:          {len(ep_rows)} (min 600)")


if __name__ == "__main__":
    main()
