"""Value generators for identifiers and contact data (formats: see docs/gen2_format.md and reports/06_gen2_data.md).

Every generator takes a `random.Random`; nothing here reads global state. Checksums: IBAN mod-97, card Luhn.
FIN, VÖEN, passport, ID card, bank account, plate and postcode have no checksum (formats unverified, see report).
"""
from __future__ import annotations

import datetime
import random
import string

from ..generator.pii import iban_valid, luhn_check_digit, luhn_valid, make_iban, ordinal_suffix  # noqa: F401
from . import lexdata as LX

DIG = string.digits
UP = string.ascii_uppercase


def wchoice(rng: random.Random, pairs):
    items, ws = zip(*pairs)
    return rng.choices(items, weights=ws)[0]


def digits(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(DIG) for _ in range(n))


# ----------------------------------------------------------------------------- IBAN, accounts, cards
def bank_codes() -> list[tuple[str, float]]:
    out = [(c, LX.BANK_CODE_WEIGHTS[c]) for c in LX.BANK_CODES_VERIFIED]
    out += [(c, 2.5) for c in LX.BANK_CODES_UNVERIFIED]
    return out


def gen_bank_code(rng: random.Random) -> str:
    return wchoice(rng, bank_codes())


def gen_iban(rng: random.Random, code: str | None = None) -> str:
    code = code or gen_bank_code(rng)
    r = rng.random()
    if r < 0.55:
        tail = digits(rng, 20)
    else:  # zero-padded structured tails as in the central-bank example (AZ21NABZ00000000137010001944)
        z = rng.choice([0, 2, 4, 6, 8])
        tail = ("0" * z + digits(rng, 20 - z))[:20]
    return make_iban(code, tail)


def format_iban(iban: str, style: str) -> str:
    if style == "compact":
        return iban
    if style == "group4":
        return " ".join(iban[i:i + 4] for i in range(0, len(iban), 4))
    if style == "dash4":
        return "-".join(iban[i:i + 4] for i in range(0, len(iban), 4))
    if style == "group2":  # AZ21 NABZ 00000000137010001944 (bank-statement style)
        return f"{iban[:4]} {iban[4:8]} {iban[8:]}"
    raise ValueError(style)


IBAN_STYLES = [("compact", 5), ("group4", 5), ("dash4", 0.3), ("group2", 0.5)]


def gen_bank_account(rng: random.Random) -> str:
    """Legacy 20-digit account number (format unverified)."""
    pre = rng.choice(["3801", "3804", "1005", "2001", "0019", "3809", "2060"])
    return pre + digits(rng, 16)


def gen_card(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.55:
        head = "4" + digits(rng, 5)
    elif r < 0.9:
        head = "5" + str(rng.randint(1, 5)) + digits(rng, 4)
    else:
        head = "5" + digits(rng, 5)
    body = head + digits(rng, 9)
    return body + luhn_check_digit(body)


CARD_STYLES = [("group4", 6), ("compact", 2.5), ("dash4", 1)]


def format_card(num: str, style: str) -> str:
    if style == "compact":
        return num
    sep = " " if style == "group4" else "-"
    return sep.join(num[i:i + 4] for i in range(0, 16, 4))


def mask_card(num: str, rng: random.Random) -> str:
    """Masked card forms. These are distractors (label O): not recoverable digits."""
    last = num[-4:]
    first = num[:4]
    kind = rng.randrange(8)
    if kind == 0:
        return f"{first} ** ** {last}"
    if kind == 1:
        return f"{first} {num[4:6]}** **** {last}"
    if kind == 2:
        return f"**** **** **** {last}"
    if kind == 3:
        return f"************{last}"
    if kind == 4:
        return f"•••• •••• •••• {last}"
    if kind == 5:
        return f"{first} XXXX XXXX {last}"
    if kind == 6:
        return f"{first}-****-****-{last}"
    return f"*{last}"


# ----------------------------------------------------------------------------- national identifiers
_FIN_ALPHA = "ABCDEFGHJKLMNPQRSTUVWXYZ"


def gen_fin(rng: random.Random) -> str:
    alpha = UP if rng.random() < 0.1 else _FIN_ALPHA
    while True:
        s = "".join(rng.choice(alpha + DIG) for _ in range(7))
        if any(c.isalpha() for c in s) and any(c.isdigit() for c in s):
            return s


def gen_idcard(rng: random.Random) -> tuple[str, str]:
    """(value, style). Two layouts, both unverified: `AZE` + 8 digits and `AA` + 7 digits."""
    if rng.random() < 0.6:
        return "AZE" + digits(rng, 8), "aze"
    return rng.choice(["AA", "AA", "AB", "AC", "AD"]) + digits(rng, 7), "aa"


def format_idcard(v: str, rng: random.Random) -> str:
    n = 3 if v.startswith("AZE") else 2
    r = rng.random()
    if r < 0.6:
        return v
    if r < 0.9:
        return v[:n] + " " + v[n:]
    return v[:n] + "-" + v[n:]


def gen_passport(rng: random.Random) -> str:
    """1 letter + 8 digits (secondary sources only; prefix letter unverified)."""
    return rng.choices(["C", "A", "B", "D", "E"], weights=[6, 3, 1, 1, 1])[0] + digits(rng, 8)


def format_passport(v: str, rng: random.Random) -> str:
    r = rng.random()
    if r < 0.75:
        return v
    return v[0] + " " + v[1:]


def gen_voen(rng: random.Random, entity: str = "org") -> str:
    """10 digits, last digit 1 or 2 (no checksum is claimed; which last digit means which owner kind differs between sources)."""
    first = rng.choices("1234567890", weights=[10, 2, 2, 2, 1, 1, 1, 1, 1, 1])[0]
    if first == "0":
        first = "1"
    last = rng.choices("12", weights=[8, 2] if entity == "org" else [2, 8])[0]
    return first + digits(rng, 8) + last


def gen_plate(rng: random.Random) -> str:
    return f"{rng.choice(LX.PLATE_REGIONS)}-{''.join(rng.choice(LX.PLATE_LETTERS) for _ in range(2))}-{rng.randint(100, 999)}"


def format_plate(v: str, rng: random.Random) -> str:
    a, b, c = v.split("-")
    r = rng.random()
    if r < 0.5:
        return v
    if r < 0.7:
        return f"{a} {b} {c}"
    if r < 0.85:
        return f"{a}{b}{c}"
    if r < 0.95:
        return f"{a}-{b}-{c}".replace("-", " - ")
    return f"{a} - {b} - {c}"


POSTCODE_BASE = {"Bakı": (1000, 1199), "Sumqayıt": (5000, 5099), "Gəncə": (2000, 2099), "Mingəçevir": (4500, 4599),
                 "Naxçıvan": (7000, 7099), "Lənkəran": (4200, 4299), "Şəki": (5500, 5599), "Quba": (4000, 4099)}


def gen_postcode(rng: random.Random, city: str) -> str:
    lo, hi = POSTCODE_BASE.get(city, (None, None))
    if lo is None:
        h = sum(ord(c) for c in city)
        lo = 2000 + (h * 37) % 6000
        hi = lo + 99
    return f"{rng.randint(lo, hi):04d}"


def format_postcode(v: str, rng: random.Random) -> str:
    r = rng.random()
    if r < 0.6:
        return "AZ" + v
    if r < 0.85:
        return "AZ " + v
    if r < 0.93:
        return "AZ-" + v
    return v


# ----------------------------------------------------------------------------- phones, e-mail
PHONE_STYLES = ["intl_space", "intl_compact", "intl_dash", "natl_dash", "natl_space", "natl_compact", "natl_paren",
                "intl_paren", "intl_nplus", "natl_paren2"]
PHONE_W = [5, 3, 1, 4, 4, 3, 1.2, 0.8, 0.6, 0.6]
LAND_STYLES = ["paren", "paren_compact", "natl_space", "intl_space", "intl_paren", "natl_dash"]
LAND_W = [5, 1, 3, 2, 1, 1]


def gen_mobile(rng: random.Random) -> tuple[str, str, str, str]:
    """(prefix, a(3), b(2), c(2))"""
    pre = rng.choices(LX.MOBILE_PREFIXES, weights=LX.MOBILE_WEIGHTS)[0]
    return pre, str(rng.randint(2, 9)) + digits(rng, 2), digits(rng, 2), digits(rng, 2)


def gen_landline(rng: random.Random) -> tuple[str, str, str, str]:
    area = wchoice(rng, LX.LANDLINE_AREAS)
    first = rng.choice("2345") if area == "12" else rng.choice("2345678")
    return area, first + digits(rng, 2), digits(rng, 2), digits(rng, 2)


def format_phone(parts, style: str, land: bool = False) -> str:
    p, a, b, c = parts
    if not land:
        return {
            "intl_space": f"+994 {p} {a} {b} {c}", "intl_compact": f"+994{p}{a}{b}{c}", "intl_dash": f"+994-{p}-{a}-{b}-{c}",
            "natl_dash": f"0{p}-{a}-{b}-{c}", "natl_space": f"0{p} {a} {b} {c}", "natl_compact": f"0{p}{a}{b}{c}",
            "natl_paren": f"(0{p}) {a}-{b}-{c}", "intl_paren": f"+994 ({p}) {a}-{b}-{c}", "intl_nplus": f"994{p}{a}{b}{c}",
            "natl_paren2": f"(0{p}) {a} {b} {c}",
        }[style]
    return {
        "paren": f"(0{p}) {a} {b} {c}", "paren_compact": f"(0{p}){a}{b}{c}", "natl_space": f"0{p} {a} {b} {c}",
        "intl_space": f"+994 {p} {a} {b} {c}", "intl_paren": f"+994 ({p}) {a}-{b}-{c}", "natl_dash": f"0{p}-{a}-{b}-{c}",
    }[style]


def ascii_fold(s: str) -> str:
    return s.translate(str.maketrans({"ə": "e", "ı": "i", "ğ": "g", "ş": "s", "ç": "c", "ö": "o", "ü": "u", "İ": "i",
                                      "Ə": "e", "Ö": "o", "Ü": "u", "Ş": "s", "Ç": "c", "Ğ": "g", "I": "i"})).lower()


def gen_email(rng: random.Random, given: str, surname: str) -> str:
    g, s = ascii_fold(given), ascii_fold(surname)
    yy = rng.randint(70, 99) if rng.random() < 0.6 else rng.randint(0, 12)
    styles = [f"{g}.{s}", f"{g[0]}.{s}", f"{s}{rng.randint(1, 99)}", f"{g}_{s}", f"{g}{s[0]}{yy:02d}", f"{s}.{g}",
              f"{g}{s}", f"{g[0]}{s}", f"{s}{g[0]}{yy:02d}", f"{g}{yy:02d}{rng.randint(1, 99)}", f"{g}.{s}{rng.randint(1, 999)}",
              f"{g}_{rng.randint(1970, 2004)}"]
    ws = [6, 3, 4, 3, 4, 2, 3, 2, 1, 2, 2, 1]
    local = rng.choices(styles, weights=ws)[0]
    return f"{local}@{wchoice(rng, LX.EMAIL_DOMAINS)}"


def gen_org_email(rng: random.Random, slug: str) -> str:
    return f"{rng.choice(LX.ORG_MAIL_USERS)}@{slug}.{wchoice(rng, LX.ORG_TLDS)}"


# ----------------------------------------------------------------------------- dates
def rand_birth(rng: random.Random, today: datetime.date, age_lo: int = 18, age_hi: int = 80) -> datetime.date:
    days = rng.randint(age_lo * 365, age_hi * 365 + 364)
    return today - datetime.timedelta(days=days)


def rand_date(rng: random.Random, y0: int, y1: int) -> datetime.date:
    d0, d1 = datetime.date(y0, 1, 1), datetime.date(y1, 12, 31)
    return d0 + datetime.timedelta(days=rng.randint(0, (d1 - d0).days))


DATE_STYLES = ["dot", "slash", "dash", "iso", "long", "text", "dot_il", "short", "textcap"]
DATE_W = [10, 1.2, 1.2, 1.2, 3, 1.5, 0.6, 0.5, 0.8]


def fmt_date(d: datetime.date, style: str) -> str:
    y, m, dd = d.year, d.month, d.day
    if style == "dot":
        return f"{dd:02d}.{m:02d}.{y}"
    if style == "slash":
        return f"{dd:02d}/{m:02d}/{y}"
    if style == "dash":
        return f"{dd:02d}-{m:02d}-{y}"
    if style == "iso":
        return f"{y}-{m:02d}-{dd:02d}"
    if style == "long":
        return f"{dd} {LX.MONTHS[m - 1]} {y}-{ordinal_suffix(y)} il"
    if style == "text":
        return f"{dd} {LX.MONTHS[m - 1]} {y}"
    if style == "textcap":
        return f"{dd} {LX.MONTHS[m - 1].capitalize()} {y}"
    if style == "dot_il":
        return f"{dd:02d}.{m:02d}.{y}-{ordinal_suffix(y)} il"
    if style == "short":
        return f"{dd:02d}.{m:02d}.{y % 100:02d}"
    raise ValueError(style)


# ----------------------------------------------------------------------------- transliteration
_INTL = {"ə": "a", "Ə": "A", "ç": "ch", "Ç": "Ch", "ş": "sh", "Ş": "Sh", "ğ": "gh", "Ğ": "Gh", "ı": "i", "İ": "I",
         "ö": "o", "Ö": "O", "ü": "u", "Ü": "U", "c": "j", "C": "J", "x": "kh", "X": "Kh", "q": "g", "Q": "G",
         "j": "zh", "J": "Zh"}
_RU = {"ə": "e", "Ə": "E", "ç": "ch", "Ç": "Ch", "ş": "sh", "Ş": "Sh", "ğ": "g", "Ğ": "G", "ı": "i", "İ": "I",
       "ö": "o", "Ö": "O", "ü": "u", "Ü": "U", "c": "dzh", "C": "Dzh", "x": "kh", "X": "Kh", "q": "g", "Q": "G",
       "j": "zh", "J": "Zh"}


def translit(word: str, scheme: str) -> str:
    tab = _INTL if scheme == "intl" else _RU
    out = "".join(tab.get(ch, ch) for ch in word)
    if scheme == "ru":
        for a, b in (("yev", "ev"), ("yov", "ov"), ("yeva", "eva"), ("yova", "ova")):
            if out.endswith(a):
                out = out[: -len(a)] + b
                break
    return out


# ----------------------------------------------------------------------------- Cyrillic look-alikes (1:1)
HOMOGLYPH_TO_CYR = {"A": "А", "B": "В", "E": "Е", "K": "К", "M": "М", "H": "Н", "O": "О", "P": "Р", "C": "С", "T": "Т",
                    "X": "Х", "Y": "У", "I": "І", "a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "x": "х", "y": "у",
                    "i": "і", "Ə": "Ә", "ə": "ә"}
