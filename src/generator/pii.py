"""Synthetic PII values with valid checksums where a checksum exists.

All values are made up. IBAN bank codes are fictional (rare letters, not used by
real banks as far as known), card BINs are well-known public test BINs, e-mail
domains are reserved example domains. Phone numbers and FIN/ID/passport/VOEN
are random strings with a plausible format; they may coincide with real ones
by chance (no registry exists to check against). No checksum is claimed for
FIN, ID card, passport or VOEN.
"""
from __future__ import annotations

import random
import string

from .names import normalize

# label -> (group, is_pii by default)
LABELS = {
    "GIVENNAME": ("direct", True),
    "GIVENNAME_INITIAL": ("direct", True),  # single-letter initial ("Əliyev R."), scored separately
    "SURNAME": ("direct", True),
    "PATRONYMIC": ("direct", True),
    "FIN": ("direct", True),
    "IDCARDNUM": ("direct", True),
    "PASSPORTNUM": ("direct", True),
    "TAXNUM": ("direct", True),
    "IBAN": ("direct", True),
    "CREDITCARDNUMBER": ("direct", True),
    "TELEPHONENUM": ("contact", True),
    "EMAIL": ("contact", True),
    "DATE": ("quasi", True),
    "STREET": ("quasi", True),
    "BUILDINGNUM": ("quasi", True),
    "CITY": ("quasi", True),
    "ADDRESS": ("quasi", True),
}
# distractor labels (always is_pii=False)
DISTRACTOR_LABELS = ("CONTRACTNUM", "MONEY", "ORG", "POSITION", "PERCENT", "CODE12", "DATE", "TAXNUM", "IBAN",
                     "TELEPHONENUM", "EMAIL", "STREET", "BUILDINGNUM", "CITY", "ADDRESS", "GIVENNAME")

FICTIONAL_BANK_CODES = ["QXBA", "WQMD", "XZVK", "QWRT", "ZXQM", "XQLN", "WXQP", "QZXD", "XWQL", "ZQXM", "QXWV", "WZQK"]
TEST_BINS = ["411111", "555555", "424242", "400000", "510510", "222300", "401288"]
MOBILE_PREFIXES = ["50", "51", "55", "70", "77", "99", "10"]
MONTHS = ["yanvar", "fevral", "mart", "aprel", "may", "iyun", "iyul", "avqust", "sentyabr", "oktyabr", "noyabr", "dekabr"]

_FIN_ALPHA = "ABCDEFGHJKLMNPQRSTUVWXYZ"


# ------------------------------------------------------------ checksums
def luhn_valid(num: str) -> bool:
    d = [int(c) for c in num if c.isdigit()]
    if len(d) < 2:
        return False
    s = 0
    for i, x in enumerate(reversed(d)):
        if i % 2 == 1:
            x *= 2
            if x > 9:
                x -= 9
        s += x
    return s % 10 == 0


def luhn_check_digit(body: str) -> str:
    for c in "0123456789":
        if luhn_valid(body + c):
            return c
    raise AssertionError


def iban_valid(iban: str) -> bool:
    s = iban.replace(" ", "").upper()
    if len(s) != 28 or not s.startswith("AZ") or not s.isalnum():
        return False
    r = s[4:] + s[:4]
    n = "".join(str(int(c, 36)) for c in r)
    return int(n) % 97 == 1


def make_iban(bank_code: str, bban_tail: str) -> str:
    assert len(bank_code) == 4 and len(bban_tail) == 20
    r = bank_code + bban_tail + "AZ00"
    n = "".join(str(int(c, 36)) for c in r)
    chk = 98 - int(n) % 97
    return f"AZ{chk:02d}{bank_code}{bban_tail}"


def gen_iban(rng: random.Random, bank_code: str) -> str:
    # BBAN tail: 20 chars, real AZ IBANs use mostly digits with a 4-digit account type
    tail = "".join(rng.choice(string.digits) for _ in range(20))
    return make_iban(bank_code, tail)


def format_iban(iban: str, spaced: bool) -> str:
    if not spaced:
        return iban
    return " ".join(iban[i:i + 4] for i in range(0, len(iban), 4))


def gen_card(rng: random.Random) -> str:
    bin_ = rng.choice(TEST_BINS)
    body = bin_ + "".join(rng.choice(string.digits) for _ in range(9))
    return body + luhn_check_digit(body)


def format_card(num: str, spaced: bool) -> str:
    return " ".join(num[i:i + 4] for i in range(0, 16, 4)) if spaced else num


# ------------------------------------------------------------ identifiers
def gen_fin(rng: random.Random) -> str:
    chars = [rng.choice(_FIN_ALPHA + string.digits) for _ in range(7)]
    if not any(c.isalpha() for c in chars):
        chars[rng.randrange(7)] = rng.choice(_FIN_ALPHA)
    if not any(c.isdigit() for c in chars):
        chars[rng.randrange(7)] = rng.choice(string.digits)
    return "".join(chars)


def gen_id_card(rng: random.Random) -> str:
    pre = rng.choice(["AZE", "AA"])
    return pre + "".join(rng.choice(string.digits) for _ in range(7))


def gen_passport(rng: random.Random) -> str:
    # The real passport number pattern was not confirmed (web search inconclusive), so a clearly
    # fictional pattern that differs from the ID-card patterns is used.
    return "AZ" + "".join(rng.choice(string.digits) for _ in range(8))


def gen_voen(rng: random.Random) -> str:
    return rng.choice("123456789") + "".join(rng.choice(string.digits) for _ in range(9))


def gen_code12(rng: random.Random) -> str:
    return "".join(rng.choice(string.digits) for _ in range(12))


# ------------------------------------------------------------ phones, e-mails
PHONE_FORMATS = ["intl_spaced", "national_spaced", "landline_paren", "intl_landline", "intl_compact"]


def gen_phone(rng: random.Random, fmt: str | None = None) -> tuple[str, str]:
    """Return (text, format_name)."""
    fmt = fmt or rng.choice(PHONE_FORMATS)
    d = lambda n: "".join(rng.choice(string.digits) for _ in range(n))  # noqa: E731
    if fmt in ("intl_spaced", "national_spaced", "intl_compact"):
        pre = rng.choice(MOBILE_PREFIXES)
        a, b, c = str(rng.randint(2, 9)) + d(2), d(2), d(2)
        if fmt == "intl_spaced":
            return f"+994 {pre} {a} {b} {c}", fmt
        if fmt == "national_spaced":
            return f"0{pre} {a} {b} {c}", fmt
        return f"+994{pre}{a}{b}{c}", fmt
    area = rng.choice(["12", "18", "22", "24", "36"])
    a, b, c = str(rng.randint(2, 9)) + d(2), d(2), d(2)
    if fmt == "landline_paren":
        return f"(0{area}) {a} {b} {c}", fmt
    return f"+994 {area} {a} {b} {c}", "intl_landline"


def phone_digits(text: str) -> str:
    return "".join(c for c in text if c.isdigit())


EMAIL_DOMAINS = ["example.com", "example.org", "example.net"]


def gen_email(rng: random.Random, given: str, surname: str) -> str:
    g, s = normalize(given), normalize(surname)
    style = rng.randrange(5)
    if style == 0:
        local = f"{g}.{s}"
    elif style == 1:
        local = f"{g[0]}.{s}"
    elif style == 2:
        local = f"{s}{rng.randint(1, 99)}"
    elif style == 3:
        local = f"{g}_{s}"
    else:
        local = f"{g}{s[0]}{rng.randint(70, 99)}"
    return f"{local}@{rng.choice(EMAIL_DOMAINS)}"


def gen_org_email(rng: random.Random, slug: str) -> str:
    return f"{rng.choice(['info', 'office', 'hr', 'contact', 'sekretar'])}@{slug}.example"


# ------------------------------------------------------------ dates
def fmt_date(y: int, m: int, d: int, style: str) -> str:
    if style == "dot":
        return f"{d:02d}.{m:02d}.{y}"
    if style == "long":
        return f"{d} {MONTHS[m - 1]} {y}-{ordinal_suffix(y)} il"
    if style == "iso":
        return f"{y}-{m:02d}-{d:02d}"
    raise ValueError(style)


def rand_date(rng: random.Random, y0: int, y1: int) -> tuple[int, int, int]:
    y = rng.randint(y0, y1)
    m = rng.randint(1, 12)
    dmax = [31, 29 if y % 4 == 0 else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m - 1]
    return y, m, rng.randint(1, dmax)


# ------------------------------------------------------------ Azerbaijani number suffixes
# The suffix follows the LAST non-zero spoken word of the number.
_UNIT_WORDS = {1: "bir", 2: "iki", 3: "üç", 4: "dörd", 5: "beş", 6: "altı", 7: "yeddi", 8: "səkkiz", 9: "doqquz"}
_TENS_WORDS = {10: "on", 20: "iyirmi", 30: "otuz", 40: "qırx", 50: "əlli", 60: "altmış", 70: "yetmiş", 80: "səksən",
               90: "doxsan"}
_ORD = {"bir": "ci", "iki": "ci", "üç": "cü", "dörd": "cü", "beş": "ci", "altı": "cı", "yeddi": "ci", "səkkiz": "ci",
        "doqquz": "cu", "on": "cu", "iyirmi": "ci", "otuz": "cu", "qırx": "cı", "əlli": "ci", "altmış": "cı",
        "yetmiş": "ci", "səksən": "ci", "doxsan": "cı", "yüz": "cü", "min": "ci"}
_POSS = {"bir": "i", "iki": "si", "üç": "ü", "dörd": "ü", "beş": "i", "altı": "sı", "yeddi": "si", "səkkiz": "i",
         "doqquz": "u", "on": "u", "iyirmi": "si", "otuz": "u", "qırx": "ı", "əlli": "si", "altmış": "ı",
         "yetmiş": "i", "səksən": "i", "doxsan": "ı", "yüz": "ü", "min": "i"}


def last_number_word(n: int) -> str:
    if n <= 0:
        raise ValueError(n)
    if n % 10:
        return _UNIT_WORDS[n % 10]
    if n % 100:
        return _TENS_WORDS[n % 100]
    if n % 1000:
        return "yüz"
    return "min"


def ordinal_suffix(n: int) -> str:
    """Abbreviated ordinal suffix after a hyphen: 2026 -> 'cı' (2026-cı il), 1979 -> 'cu', 2014 -> 'cü', 2020 -> 'ci'."""
    return _ORD[last_number_word(n)]


def possessive_suffix(n: int) -> str:
    """Third-person possessive suffix after a hyphen: 10 -> 'u' (10-u), 20 -> 'si', 15 -> 'i', 30 -> 'u'."""
    return _POSS[last_number_word(n)]
