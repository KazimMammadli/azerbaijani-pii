"""R1: rule-based redactor (regexes plus validators).

Provenance (disclosure): the rules were written from the FORMAT SPECIFICATION of the identifiers (the formats of
`src/generator/pii.py`: phone shapes, 16-digit cards with Luhn, 28-character AZ IBAN with mod-97, 7-character FIN,
`AZE`/`AA` + 7 digit ID cards, `AZ` + 8 digit passports, 10-digit VOEN, "<Name> oglu/qizi" patronymics, dotted and
spoken-month dates) and robust to ordinary formatting (spaces, hyphens, dots, non-breaking spaces). They were then
sanity-checked on the dev split: run on the ground-truth text (C0, which catches rule bugs) and on the Tesseract OCR text of the
upright dev pages in the same first run; the only rule change made afterwards is the one in `R1_CHANGELOG`.
Because the formats come from the generator, R1 is as informed about the corpus formats as a rule writer who has the
spec can be; the real-world ID card and passport formats were NOT verified (reports/01_corpus.md, section 8). R1 results
are therefore an optimistic estimate for a real deployment.

Every rule change made after looking at dev OCR output is listed in `R1_CHANGELOG` (the report discloses the list).

Known limitations (by construction, reported rather than hidden):
* The date rule cannot tell a birth date from a contract, issue or payment date. It redacts every valid calendar date,
  so it over-redacts the DATE distractors (the scorer measures this).
* Checksum validators (Luhn, mod-97) make a rule fail on an OCR-corrupted number: this is the designed behaviour of the
  strict variant; `strict=False` (redactor name `R1l`) accepts the shape without the checksum and is reported as an ablation.
* No name rules except the patronymic pattern: first names, surnames, cities and streets are for the model.
"""
from __future__ import annotations

import datetime as _dt
import re

from .base import Redactor, Span

# Every change to a rule made after seeing dev OCR output goes here: (date, rule, what, why).
# Bug fixes found on the ground-truth text (C0) are listed too, with the note "C0".
R1_CHANGELOG: list[tuple[str, str, str, str]] = [
    ("2026-12-03", "PATRONYMIC, DATE (spoken month)",
     "words may be separated by any whitespace including a line break (was: spaces only)",
     "seen on dev OCR (tess_psm6 C1): 3 patronymics written 'Name<newline>oglu' were leaked. A soft line wrap between words "
     "is ordinary formatting that the rule should have tolerated from the start; the same change was applied to the "
     "spoken-month date rule without evidence from the data."),
]

NB = " "
SEP = rf"[ {NB}\-.]"                    # separators tolerated inside phone numbers
SP = rf"[ {NB}]"
MONTHS = "yanvar|fevral|mart|aprel|may|iyun|iyul|avqust|sentyabr|oktyabr|noyabr|dekabr"
UPPER = "A-ZƏÖÜÇŞĞİ"


def luhn_ok(digits: str) -> bool:
    d = [int(c) for c in digits]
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


def iban_mod97_ok(iban: str) -> bool:
    s = re.sub(r"[^A-Za-z0-9]", "", iban).upper()
    if len(s) != 28 or not s.startswith("AZ"):
        return False
    return int("".join(str(int(c, 36)) for c in s[4:] + s[:4])) % 97 == 1


def _real_date(m: re.Match, order: str) -> bool:
    try:
        if order == "dmy":
            d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        else:
            y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        _dt.date(y, mo, d)
        return True
    except ValueError:
        return False


def _rule(label, pattern, validator=None, priority=5, flags=0):
    return {"label": label, "re": re.compile(pattern, flags), "validator": validator, "priority": priority}


def build_rules(strict: bool = True, passport: bool = True) -> list[dict]:
    """The rule list. `strict` toggles the checksum validators of card and IBAN; `passport=False` drops the passport rule."""
    rules = [
        _rule("EMAIL", r"(?<![A-Za-z0-9._%+\-])[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}", priority=1),
        _rule("IBAN", rf"(?<![A-Za-z0-9])AZ{SP}?[0-9]{{2}}(?:[ {NB}\-]?[A-Z0-9]){{24}}(?![A-Za-z0-9])",
              (lambda m: iban_mod97_ok(m.group(0)) or (not strict and re.fullmatch(
                  rf"AZ[ {NB}\-]?[0-9]{{2}}(?:[ {NB}\-]?[A-Z]){{4}}(?:[ {NB}\-]?[0-9]){{20}}", m.group(0)) is not None)),
              priority=2),
        _rule("CREDITCARDNUMBER", rf"(?<![0-9])[0-9]{{4}}(?:[ {NB}\-]?[0-9]{{4}}){{3}}(?![0-9])",
              (lambda m: (not strict) or luhn_ok(re.sub(r"\D", "", m.group(0)))), priority=3),
        _rule("TELEPHONENUM",
              rf"(?<![0-9])(?:\+{SP}*)?994(?:{SEP}*\(?[0-9]{{2}}\)?)(?:{SEP}*[0-9]{{3}})(?:{SEP}*[0-9]{{2}}){{2}}(?![0-9])",
              priority=4),
        _rule("TELEPHONENUM",
              rf"(?<![0-9+])\(?0[0-9]{{2}}\)?{SEP}*[0-9]{{3}}{SEP}*[0-9]{{2}}{SEP}*[0-9]{{2}}(?![0-9])", priority=4),
        _rule("IDCARDNUM", rf"(?<![A-Za-z0-9])(?:AZE|AA){SP}?[0-9]{{7}}(?![A-Za-z0-9])", priority=5),
        # SPEC ORACLE: `AZ` + 8 digits is the pattern INVENTED by the generator (src/generator/pii.py, gen_passport); the real
        # Azerbaijani passport format was not verified. R1np / R4np / R4hnp are the variants without this rule.
        *([_rule("PASSPORTNUM", rf"(?<![A-Za-z0-9])AZ{SP}?[0-9]{{8}}(?![A-Za-z0-9])", priority=5)] if passport else []),
        _rule("TAXNUM", r"(?<![0-9])[1-9][0-9]{9}(?![0-9])", priority=6),
        _rule("FIN", r"(?<![A-Za-z0-9])[A-Z0-9]{7}(?![A-Za-z0-9])",
              (lambda m: any(c.isdigit() for c in m.group(0)) and any(c.isalpha() for c in m.group(0))), priority=7),
        _rule("PATRONYMIC",
              rf"(?<!\w)[{UPPER}]\w+(?:[-'’]\w+)*\s+(?:o[ğg]l[uü]|q[ıi]z[ıi])(?:n\w*)?(?!\w)", priority=5),
        _rule("DATE", rf"(?<![0-9])(0?[1-9]|[12][0-9]|3[01])[./\-](0?[1-9]|1[0-2])[./\-]((?:19|20)[0-9]{{2}})(?![0-9])",
              lambda m: _real_date(m, "dmy"), priority=6),
        _rule("DATE", r"(?<![0-9])((?:19|20)[0-9]{2})-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])(?![0-9])",
              lambda m: _real_date(m, "ymd"), priority=6),
        _rule("DATE", rf"(?<![0-9])[0-9]{{1,2}}\s+(?i:{MONTHS})\s+(?:19|20)[0-9]{{2}}"
                      rf"(?:\s*-\s*(?i:ci|cı|cu|cü))?(?:\s+il(?!\w))?",
              lambda m: 1 <= int(re.match(r"[0-9]+", m.group(0)).group(0)) <= 31, priority=6),
    ]
    return rules


class RuleRedactor(Redactor):
    """R1 (strict, name `R1`), the checksum-free ablation (`R1l`) or R1 without the passport rule (`R1np`).

    The ID-card rule (`AZE`/`AA` + 7 digits) is also taken from the generator's format; it has no measurable effect on the
    results here because v4 alone already redacts every ID card (the earlier OCR leakage report (not included))."""

    def __init__(self, strict: bool = True, passport: bool = True):
        self.strict, self.passport = strict, passport
        self.name = "R1" if strict and passport else ("R1l" if not strict else "R1np")
        self.rules = build_rules(strict, passport)

    def redact(self, text: str) -> list[Span]:
        cands = []
        for r in self.rules:
            for m in r["re"].finditer(text):
                if r["validator"] is None or r["validator"](m):
                    cands.append((m.start(), m.end(), r["label"], r["priority"]))
        # overlap resolution: longer span first, then rule priority, then position
        cands.sort(key=lambda c: (-(c[1] - c[0]), c[3], c[0]))
        taken: list[tuple[int, int]] = []
        out: list[Span] = []
        for s, e, lab, _ in cands:
            if any(s < b and a < e for a, b in taken):
                continue
            taken.append((s, e))
            out.append(Span(s, e, lab, 1.0))
        out.sort(key=lambda sp: sp.start)
        return out
