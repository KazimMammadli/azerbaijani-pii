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
from .rules import build_rules

UPPER_LAT = "A-ZƏÖÜÇŞĞİ"
LOWER_LAT = "a-zəöüçşğı"
UPPER_CYR = "А-ЯЁ"
UPPER_ANY = UPPER_LAT + UPPER_CYR
ALPHA_LAT = UPPER_LAT + LOWER_LAT

VOWELS = frozenset("aıoueəiöü")
BACK_VOWELS = frozenset("aıou")

# T1: Single-letter initial adjacent to a detected surname (Latin + Cyrillic; first initial only)
_PRE_INI_RE = re.compile(rf"(?<!\w)([{UPPER_ANY}])\.(?:\s*[{UPPER_ANY}]\.)?\s*$", re.U)
_POST_INI_RE = re.compile(rf"^\s+([{UPPER_ANY}])\.\s*[{UPPER_ANY}]\.", re.U)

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
    ) -> None:
        self.inner = inner
        self.name = name
        self.r1 = R1NoDateRedactor() if use_r1_nodate else None
        self.use_ini = use_ini
        self.use_nasab = use_nasab
        self.use_kin_hon = use_kin_hon
        self.use_gen_author = use_gen_author
        self.use_doc_prop = use_doc_prop

    def redact(self, text: str) -> list[Span]:
        return self.redact_many([text])[0]

    def redact_many(self, texts: list[str]) -> list[list[Span]]:
        base_preds = self.inner.redact_many(texts)
        out_all: list[list[Span]] = []
        for text, spans in zip(texts, base_preds):
            cur = list(spans)
            if self.r1 is not None:
                cur.extend(self.r1.redact(text))

            def overlaps(a: int, b: int) -> bool:
                return any(a < s.end and s.start < b for s in cur)

            if self.use_ini:
                extra_ini: list[Span] = []
                for sp in cur:
                    if sp.label in ("SURNAME", "GIVENNAME"):
                        m_pre = _PRE_INI_RE.search(text[: sp.start])
                        if m_pre:
                            a, b = m_pre.start(1), m_pre.end(1)
                            if not overlaps(a, b):
                                extra_ini.append(Span(a, b, "GIVENNAME_INITIAL", 1.0))
                        if sp.label == "SURNAME":
                            m_post = _POST_INI_RE.match(text[sp.end :])
                            if m_post:
                                a, b = sp.end + m_post.start(1), sp.end + m_post.end(1)
                                if not overlaps(a, b):
                                    extra_ini.append(Span(a, b, "GIVENNAME_INITIAL", 1.0))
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
