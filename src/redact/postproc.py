"""General structural template & within-document coreference post-processor for Azerbaijani PII redaction.

All rules are purely structural/syntactic (zero hardcoded person-name lists) and were selected
strictly on dev/validation splits (`data/oog_dev/texts.jsonl`, `data/gen2/val.jsonl`):

  - R1np_nodate : deterministic identifier/contact/patronymic rules from `src/redact/rules.py`
                  (EMAIL, IBAN mod-97, CREDITCARDNUMBER Luhn, TELEPHONENUM, IDCARDNUM, TAXNUM,
                  FIN, `<Name> oğlu/qızı` PATRONYMIC), excluding context-blind DATE.
  - T1_ini      : attach single-letter given-name initial (`X.` or `X. Y.`, Latin & Cyrillic)
                  immediately adjacent to an already-detected SURNAME (or GIVENNAME).
  - T2_ibn      : Arabic nasab patronymic (`ibn / bin / binti <CapName>`), extending `oğlu/qızı`.
  - T3_kin_hon  : unquoted `<CapSurname> qardaşları` and non-eponym `<CapGiven> xan/şah/paşa/xatun`.
  - T4_gen_auth : genitive human author/composer before a quoted literary/musical work + genre noun.
  - T5_doc_prop : within-document coreference propagation for high-confidence person spans
                  (score >= 0.55) to inflected occurrences not followed by eponym headwords.
"""
from __future__ import annotations

import re

from ..gen2.namebank import az_lower
from .base import Redactor, Span
from .building_rule import find_building_numbers
from .city_rule import find_cities
from .rules import build_rules, luhn_ok
from .street_rule import find_streets

UPPER_LAT = "A-ZƏÖÜÇŞĞİ"
LOWER_LAT = "a-zəöüçşğı"
UPPER_CYR = "А-ЯЁ"
UPPER_ANY = UPPER_LAT + UPPER_CYR
ALPHA_LAT = UPPER_LAT + LOWER_LAT

VOWELS = frozenset("aıoueəiöü")
BACK_VOWELS = frozenset("aıou")

# T1: Single-letter initial adjacent to a detected surname (Latin + Cyrillic; one or two initials)
_PRE_INI_RE = re.compile(rf"(?<!\w)([{UPPER_ANY}])\.(?:\s*([{UPPER_ANY}])\.)?\s*$", re.U)
_POST_INI_RE = re.compile(rf"^\s+([{UPPER_ANY}])\.\s*([{UPPER_ANY}])\.", re.U)

# T2: Arabic nasab patronymic (`ibn / bin / binti <CapName>`)
_NASAB_RE = re.compile(
    rf"(?<!\w)(?:ibn|bin|binti)\s+(?:Əbu\s+)?[{UPPER_LAT}][{LOWER_LAT}]+(?:[-'’][{ALPHA_LAT}]+)*(?:\s+ibn\s+[{UPPER_LAT}][{LOWER_LAT}]+)?",
    re.U,
)

# T3: Unquoted `<CapSurname> qardaşları` and non-eponym `<CapGiven> xan/şah/paşa/xatun`
_QARDASLARI_RE = re.compile(rf"(?<![\w«\"“”'])([{UPPER_LAT}][{LOWER_LAT}]{{2,}})\s+qardaşları[{LOWER_LAT}]*", re.U)
_POST_HON_RE = re.compile(
    rf"(?<![\w«\"“”'])([{UPPER_LAT}][{LOWER_LAT}]{{2,}})\s+(?:xan|şah|paşa|xatun)(?:ın|in|un|ün|a|ə|ı|i|dan|dən|la|lə)?(?!\w)",
    re.U,
)

# Eponym headwords indicating a place, institution, award, monument, or work (NOT a person)
_EPONYM_AFTER_RE = re.compile(
    r"^\s*(?:adına|küçə|prospekt|metrostansiya|stansiya|rayon|park|meydan|bağ|xiyaban|bulvar|qəsəbə|"
    r"körpü|mərkəz|fond|orden|medal|mükafat|kubok|təqaüd|universitet|məktəb|lisey|gimnaziya|teatr|"
    r"muzey|kitabxana|filarmoniya|stadion|aeroport|hava\s+limanı|xəstəxana|klinika|institut|akademiya|"
    r"zavod|kinostudiya|məscid|qala|karvansara|hamam|abidə|heykəl)",
    re.I | re.U,
)

# T4: Genitive human author/composer before a quoted literary/musical work + genre noun
_GEN_SUFFIX = r"(?:nın|nin|nun|nün|ın|in|un|ün)"
_GENRE_NOUNS = (
    r"(?:romans|opera|roman|nağıl|poema|şeir|pyes|hekayə|povest|simfoniya|balet|"
    r"komediya|faciə|dram|novella|elegiya|qəzəl|dastan|epopeya|süita|sonata|konsert)"
)
_GEN_AUTHOR_GENRE_RE = re.compile(
    rf"(?<!\w)([{UPPER_LAT}][{LOWER_LAT}]{{2,}}(?:\s+[{UPPER_LAT}][{LOWER_LAT}]{{2,}})?{_GEN_SUFFIX}),?\s+"
    rf"[«\"“][^»\"”\n]{{2,70}}[»\"”][{LOWER_LAT}]*\s+(?:adlı\s+)?{_GENRE_NOUNS}[{LOWER_LAT}]*",
    re.U,
)

_NON_PERSON_CAPS = frozenset({
    "azərbaycan", "türkiyə", "rusiya", "iran", "gürcüstan", "ermənistan", "almaniya", "fransa",
    "ingiltərə", "britaniya", "italiya", "ispaniya", "çin", "yaponiya", "hindistan", "qazaxıstan",
    "özbəkistan", "türkmənistan", "qırğızıstan", "ukrayna", "belarus", "polşa", "macarıstan",
    "bakı", "gəncə", "sumqayıt", "şuşa", "naxçıvan", "şəki", "lənkəran", "quba", "şamaxı",
    "qarabağ", "abşeron", "xəzər", "qafqaz", "avropa", "asiya", "amerika", "şərq", "qərb",
    "dövlət", "respublika", "hökumət", "parlament", "nazirlik", "komitə", "agentlik", "idarə",
    "məhkəmə", "bank", "fond", "mərkəz", "universitet", "akademiya", "institut", "məktəb",
    "teatr", "muzey", "kitabxana", "şirkət", "birlik", "təşkilat", "partiya", "komissiya",
    "prezident", "nazir", "səfir", "deputat", "general", "professor", "akademik", "doktor",
    "sultan", "şah", "xan", "kral", "imperator", "xəlifə", "əmir",
})


def _inflect_forms(word: str) -> set[str]:
    out = {word}
    if len(word) < 3:
        return out
    low = az_lower(word)
    lv = next((c for c in reversed(low) if c in VOWELS), "a")
    vf = low[-1] in VOWELS
    back = lv in BACK_VOWELS
    narrow = {"a": "ı", "ı": "ı", "e": "i", "ə": "i", "i": "i", "o": "u", "u": "u", "ö": "ü", "ü": "ü"}[lv]
    out.add(word + ("y" if vf else "") + ("a" if back else "ə"))
    out.add(word + ("n" if vf else "") + narrow + "n")
    out.add(word + ("n" if vf else "") + narrow)
    out.add(word + "d" + ("a" if back else "ə"))
    out.add(word + "d" + ("an" if back else "ən"))
    out.add(word + ("y" if vf else "") + ("la" if back else "lə"))
    return out


def _strip_case_stem(word: str) -> str:
    for suf in ("nın", "nin", "nun", "nün", "dan", "dən", "yla", "ylə", "ın", "in", "un", "ün", "ya", "yə", "la", "lə"):
        if word.endswith(suf) and len(word) - len(suf) >= 4:
            return word[: -len(suf)]
    return word


# Context gate for the two context-blind identifier rules (FIN: any 7-char letter+digit token; TAXNUM: any 10-digit
# number). Without it, order / booking / product codes and tracking numbers are masked (over-masking on chat-style text).
GATED_ID_LABELS = frozenset({"FIN", "TAXNUM"})
ID_LABELS = frozenset({"FIN", "IDCARDNUM", "PASSPORTNUM", "TAXNUM", "IBAN", "BANKACCOUNT", "CREDITCARDNUMBER",
                       "TELEPHONENUM", "VEHICLEPLATE"})
_ID_CONTEXT_RE = re.compile(
    r"(?i:f[iİı]n\b|f[iİı]n[\s-]*kod|f[əe]rdi\s+identifikasiya|identifikasiya\s+n[öo]mr|[şs][əe]xsiyy[əe]t|"
    r"v[öo]en|vergi|rekvizit|[şs]?[əe]xsi\s+kod|pin\b)", re.U)
ID_CONTEXT_WINDOW = 60

# Models also call order, tracking and contract codes a passport or ID card. Such a span is kept only when it touches a
# number shaped like a personal document (1 letter + 7-8 digits, 2 + 6-8, 3 + 7-8; a hyphen only before 7+ digits, as in
# AA-1234567; a digit run may be broken by a hyphen and a newline) or a FIN-like token, or when an ID word is near.
DOC_LABELS = frozenset({"PASSPORTNUM", "IDCARDNUM"})
_L, _D7 = r"[^\W\d_]", r"\d(?:(?:-?\n)?\d){6,7}"
_DOC_NUM_RE = re.compile(
    rf"(?<![\w-])(?:{_L}{{1,3}}[\s-]?{_D7}|{_L}{{2}}\s?\d(?:(?:-?\n)?\d){{5,7}}"
    rf"|(?=[^\W_]*\d[^\W_]*{_L})\d[^\W_]{{6}})(?!\d|{_L}\d|-\d)", re.U)
_DOC_WORDS = (r"(?:pas[sş]?port|v[əe]siq|[şs][əe]xsiyy[əe]t|seriya|(?<!\w)[şs]\s?[/.]\s?v(?!\w)|s[üu]r[üu]c[üu]l[üu]k|"
              r"identifikasiya|(?<!\w)f[iİı]n(?!\w)|паспорт|удостовер|серия)")
_DOC_CONTEXT_RE = re.compile(_DOC_WORDS, re.I | re.U)
# "vəsiqəmin nömrəsi 74910283", "seriyası AB, nömrəsi 519204", "Şəxsiyyət vəsiqəsi № AA-9041825": the models miss these
_DOC_NUMBER_AFTER_WORD_RE = re.compile(
    rf"(?:{_DOC_WORDS}|s[əe]n[əe]d\w*(?=\s+n[öo]mr))[^.\n]{{0,40}}?(?:n[öo]mr\w*|№)[\s:]*((?:{_L}{{1,3}}[\s-]?)?\d{{6,8}})(?!\d)", re.I | re.U)

# Official document formats, masked without any ID word: AZE + 8 digits, AA + 7 digits, P or C + 7 digits
_OFFICIAL_DOC_RE = re.compile(r"(?<![\w-])(?:AZE[\s-]?\d{8}|AA[\s-]?\d{7}|[PC]\d{7})(?!\w|-\d)", re.I)

# Calendar dates in regular forms: "15 yanvar 1952", "İyunun 15", "2023-cü ilin oktyabr", "2027-ci il yanvarın 22", "mart 2021"
_MONTH = (r"(?:yanvar|fevral|mart|aprel|may(?!or|a[bk])|[iİı]yun|[iİı]yul|avqust|sent[yj]abr|okt[yj]abr|no[yj]abr|dekabr)")
_YEAR, _DAY = r"(?:1[89]|20)\d\d", r"(?:0?[1-9]|[12]\d|3[01])"
_DATE_RE = re.compile(
    rf"(?<![\w.])(?:{_YEAR}(?:-?c[iıuü])?(?:\s+il(?:in)?)?\s+(?:{_DAY}\s+{_MONTH}|{_MONTH}[ıiuü]n\s+{_DAY}(?!\d)|{_MONTH})"
    rf"|{_DAY}\s+{_MONTH}(?:\w{{0,3}}\s+{_YEAR}(?!\d))?|{_MONTH}[ıiuü]n\s+{_DAY}(?!\d)|{_MONTH}\s+{_YEAR}(?!\d))"
    r"(?!\w*\s+(?:k[üu][çc]|yolu|pr[.o]|metro|stansiya|meydan|park|q[əe]s[əe]b[əe]))", re.I | re.U)  # "20 Yanvar küçəsi"


def _is_score(text: str, s: Span) -> bool:
    """A match result, not a clock time: one-digit minutes (10:2), or hours / minutes out of range (98:94)."""
    a, b = s.start, s.end
    while a > 0 and text[a - 1] in "0123456789:":
        a -= 1
    while b < len(text) and text[b] in "0123456789:":
        b += 1
    m = re.fullmatch(r"(\d+):(\d+)", text[a:b].strip(":"))
    return bool(m) and (len(m[2]) == 1 or int(m[1]) > 24 or int(m[2]) > 59)


_NUMBER_CONTEXT_RE = re.compile(r"kart|card|visa|master|карт|s[əe]n[əe]d", re.I)


def _wrong_format(text: str, s: Span) -> bool:
    """A FIN that is not 7 letters / digits, a VÖEN that is not 10 digits, a card number that fails Luhn. The whole token
    around the span is checked, and digits written in groups after it, so a partly marked number is never dropped."""
    a, b = s.start, s.end
    while a > 0 and (text[a - 1].isalnum() or text[a - 1] in "-_/"):
        a -= 1
    while b < len(text) and (text[b].isalnum() or text[b] in "-_/"):
        b += 1
    if s.label == "FIN":  # also glued to a word: "Identifikator6H91TU9"
        return not re.search(r"(?:^|[^\W\d_]{3})[^\W_]{7}(?:-?[^\W\d_]+)?$", text[a:b])
    groups = text[a:b] + re.match(r"(?:[\s-]?\d+)*", text[b:])[0]
    numbers = [re.sub(r"\D", "", x) for x in (text[a:b], groups)]
    if s.label == "TAXNUM":
        return all(len(n) != 10 for n in numbers)
    return not any(len(n) == 16 and luhn_ok(n) for n in numbers)


def plausible_spans(text: str, spans: list[Span]) -> list[Span]:
    """Drop model PASSPORTNUM / IDCARDNUM spans that neither look like a document number nor stand near an ID word,
    FIN / TAXNUM / CREDITCARDNUMBER spans with an impossible format and no such word near, and TIME match results."""
    nums = [m.span() for m in _DOC_NUM_RE.finditer(text)] if any(s.label in ID_LABELS for s in spans) else []

    def keep(s: Span) -> bool:
        if s.label == "TIME":
            return not _is_score(text, s)
        if s.label in ("FIN", "TAXNUM", "CREDITCARDNUMBER"):
            near = text[max(0, s.start - ID_CONTEXT_WINDOW):s.end + ID_CONTEXT_WINDOW // 2]
            return (any(w.search(near) for w in (_NUMBER_CONTEXT_RE, _ID_CONTEXT_RE, _DOC_CONTEXT_RE))
                    or not _wrong_format(text, s) or any(s.start < b and a < s.end for a, b in nums))
        return s.label not in DOC_LABELS or any(s.start < b and a < s.end for a, b in nums) or bool(
            _DOC_CONTEXT_RE.search(text, max(0, s.start - ID_CONTEXT_WINDOW), s.end + ID_CONTEXT_WINDOW // 2))

    return [s for s in spans if keep(s)]


def whole_words(text: str, spans: list[Span]) -> list[Span]:
    """Models sometimes mark only the end of a word or half of a number ("lı" of "Salahlı", "83" of "83/21")."""
    out = []
    for s in spans:
        a, b = s.start, s.end
        while 0 < a < len(text) and any(kind(text[a]) and kind(text[a - 1]) for kind in (str.isalpha, str.isdigit)):
            a -= 1
        if s.label == "BUILDINGNUM" and (m := re.match(r"/\d{1,4}(?!\d)", text[b:])):
            b += m.end()
        out.append(Span(a, b, s.label, s.score) if (a, b) != (s.start, s.end) else s)
    return out


def gate_identifier_hit(text: str, start: int, end: int, base_spans) -> bool:
    """Keep a FIN / TAXNUM rule hit when the model also marks an identifier there, or an identifier word
    (FİN, VÖEN, vergi, şəxsiyyət, ...) occurs within ID_CONTEXT_WINDOW characters before it."""
    if any(sp.start < end and start < sp.end and sp.label in ID_LABELS for sp in base_spans):
        return True
    return _ID_CONTEXT_RE.search(text[max(0, start - ID_CONTEXT_WINDOW):start]) is not None


class R1NoDateRedactor(Redactor):
    """R1np without the context-blind DATE rule."""

    def __init__(self) -> None:
        self.name = "R1np_nodate"
        self.rules = [r for r in build_rules(strict=True, passport=False) if r["label"] != "DATE"]

    def redact(self, text: str) -> list[Span]:
        cands = []
        for r in self.rules:
            for m in r["re"].finditer(text):
                if r["validator"] is None or r["validator"](m):
                    cands.append((m.start(), m.end(), r["label"], r["priority"]))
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


_ADDR_LABELS = frozenset(("STREET", "BUILDINGNUM", "POSTCODE"))
_ADDR_KW_RE = re.compile(r"ünvan|unvan|yaşayış yeri|yasayis yeri|qeydiyyat|yaşayır|yasayir|mənzil|poçt", re.I)
_ADDR_WIN = 80


def _in_address(text: str, sp: Span, addr: list[Span]) -> bool:
    """A rule CITY hit counts as address when a street/building/postcode span or an address keyword is on the same line nearby."""
    lo = max(text.rfind("\n", 0, sp.start) + 1, sp.start - _ADDR_WIN)
    nl = text.find("\n", sp.end)
    hi = min(len(text) if nl < 0 else nl, sp.end + _ADDR_WIN)
    return any(a.start < hi and lo < a.end for a in addr) or bool(_ADDR_KW_RE.search(text, lo, hi))


class StructuralPostProcessor(Redactor):
    """Wrap any base Redactor with frozen structural templates and within-document propagation."""

    def __init__(
        self,
        inner: Redactor,
        name: str = "postproc",
        *,
        use_r1_nodate: bool = True,
        use_ini: bool = True,
        use_nasab: bool = True,
        use_kin_hon: bool = True,
        use_gen_author: bool = True,
        use_doc_prop: bool = True,
        gate_ids: bool = False,
        use_streets: bool = False,
        use_cities: bool = False,
        city_scope: str = "all",
    ) -> None:
        assert city_scope in ("all", "address_only"), city_scope
        self.inner = inner
        self.name = name
        self.r1 = R1NoDateRedactor() if use_r1_nodate else None
        self.use_ini = use_ini
        self.use_nasab = use_nasab
        self.use_kin_hon = use_kin_hon
        self.use_gen_author = use_gen_author
        self.use_doc_prop = use_doc_prop
        self.gate_ids = gate_ids
        self.use_streets = use_streets
        self.use_cities = use_cities
        self.city_scope = city_scope

    def redact(self, text: str) -> list[Span]:
        return self.redact_many([text])[0]

    def redact_many(self, texts: list[str]) -> list[list[Span]]:
        base_preds = self.inner.redact_many(texts)
        out_all: list[list[Span]] = []
        for text, spans in zip(texts, base_preds):
            if self.gate_ids:
                spans = whole_words(text, plausible_spans(text, spans))
            cur = list(spans)
            if self.r1 is not None:
                hits = self.r1.redact(text)
                if self.gate_ids:
                    # a 16-digit code with a valid check digit but no card word: only when the model sees a card too
                    hits = [h for h in hits if h.label != "CREDITCARDNUMBER" or _NUMBER_CONTEXT_RE.search(text)
                            or any(s.label in ID_LABELS and s.start < h.end and h.start < s.end for s in spans)]
                    hits = [h for h in hits if h.label not in GATED_ID_LABELS
                            or gate_identifier_hit(text, h.start, h.end, spans)]
                cur.extend(hits)

            def overlaps(a: int, b: int) -> bool:
                return any(a < s.end and s.start < b for s in cur)

            if self.use_streets:
                for sp in find_streets(text):
                    if not overlaps(sp.start, sp.end):
                        cur.append(sp)

            if self.use_cities:
                addr = [s for s in cur if s.label in _ADDR_LABELS] + find_streets(text)
                for sp in find_cities(text):
                    if self.city_scope == "address_only" and not _in_address(text, sp, addr):
                        continue
                    if not overlaps(sp.start, sp.end):
                        cur.append(sp)

            if self.use_streets:
                cur += [sp for sp in find_building_numbers(text, cur) if not overlaps(sp.start, sp.end)]

            if self.gate_ids:
                # a partial model span must not block the whole number
                docs = [m.span(1) for m in _DOC_NUMBER_AFTER_WORD_RE.finditer(text)] + [m.span() for m in _OFFICIAL_DOC_RE.finditer(text)]
                cur += [Span(a, b, "IDCARDNUM") for a, b in dict.fromkeys(docs) if not any(s.start <= a and b <= s.end for s in cur)]

            if self.gate_ids:
                cur += [Span(*m.span(), "DATE") for m in _DATE_RE.finditer(text)
                        if not any(s.start <= m.start() and m.end() <= s.end for s in cur)]

            if self.use_ini:
                extra_ini: list[Span] = []
                for sp in cur:
                    if sp.label in ("SURNAME", "GIVENNAME"):
                        hits = [_PRE_INI_RE.search(text, 0, sp.start)]
                        if sp.label == "SURNAME":
                            hits.append(_POST_INI_RE.search(text[sp.end :]))
                        for m, off in zip(hits, (0, sp.end)):
                            for a, b in m.regs[1:] if m else ():
                                if a >= 0 and not overlaps(a + off, b + off):
                                    extra_ini.append(Span(a + off, b + off, "GIVENNAME_INITIAL", 1.0))
                cur.extend(extra_ini)

            if self.use_nasab:
                for m in _NASAB_RE.finditer(text):
                    cur.append(Span(m.start(), m.end(), "PATRONYMIC", 1.0))

            if self.use_kin_hon:
                for m in _QARDASLARI_RE.finditer(text):
                    after = text[m.end() : m.end() + 4]
                    if any(q in after for q in ('"', "»", "”")):
                        continue
                    a, b = m.start(1), m.end(1)
                    if az_lower(m.group(1)) not in _NON_PERSON_CAPS and not overlaps(a, b):
                        cur.append(Span(a, b, "SURNAME", 0.9))
                for m in _POST_HON_RE.finditer(text):
                    after = text[m.end() : m.end() + 35]
                    if _EPONYM_AFTER_RE.match(after):
                        continue
                    a, b = m.start(1), m.end(1)
                    if az_lower(m.group(1)) not in _NON_PERSON_CAPS and not overlaps(a, b):
                        cur.append(Span(a, b, "GIVENNAME", 0.9))

            if self.use_gen_author:
                for m in _GEN_AUTHOR_GENRE_RE.finditer(text):
                    author_phrase = m.group(1)
                    base_start = m.start(1)
                    parts = list(re.finditer(rf"[{UPPER_LAT}][{LOWER_LAT}]+", author_phrase))
                    if any(az_lower(p.group(0)) in _NON_PERSON_CAPS for p in parts):
                        continue
                    if len(parts) == 1:
                        a, b = base_start + parts[0].start(), base_start + parts[0].end()
                        if not overlaps(a, b):
                            cur.append(Span(a, b, "SURNAME", 0.9))
                    elif len(parts) == 2:
                        a1, b1 = base_start + parts[0].start(), base_start + parts[0].end()
                        a2, b2 = base_start + parts[1].start(), base_start + parts[1].end()
                        if not overlaps(a1, b1):
                            cur.append(Span(a1, b1, "GIVENNAME", 0.9))
                        if not overlaps(a2, b2):
                            cur.append(Span(a2, b2, "SURNAME", 0.9))

            if self.use_doc_prop:
                confident_forms: dict[str, str] = {}
                for sp in cur:
                    if sp.label in ("GIVENNAME", "SURNAME") and sp.score >= 0.55:
                        surf = text[sp.start : sp.end].strip()
                        if " " in surf or len(surf) < 4 or not surf[0].isupper():
                            continue
                        if az_lower(surf) in _NON_PERSON_CAPS:
                            continue
                        stem = _strip_case_stem(surf)
                        if az_lower(stem) in _NON_PERSON_CAPS or len(stem) < 4:
                            continue
                        for f in _inflect_forms(stem) | _inflect_forms(surf):
                            confident_forms.setdefault(f, sp.label)
                if confident_forms:
                    pat = re.compile(
                        r"(?<![\w«\"“'])("
                        + "|".join(re.escape(k) for k in sorted(confident_forms, key=len, reverse=True))
                        + r")(?!\w)",
                        re.U,
                    )
                    for m in pat.finditer(text):
                        a, b = m.start(1), m.end(1)
                        if overlaps(a, b):
                            continue
                        after = text[b : b + 40]
                        if _EPONYM_AFTER_RE.match(after):
                            continue
                        m_next = re.match(rf"^\s+[{UPPER_LAT}][{LOWER_LAT}]+(.*)$", after, re.S)
                        if m_next and _EPONYM_AFTER_RE.match(m_next.group(1)):
                            continue
                        cur.append(Span(a, b, confident_forms[m.group(1)], 0.85))

            cur.sort(key=lambda s: (s.start, s.end))
            out_all.append(cur)
        return out_all
