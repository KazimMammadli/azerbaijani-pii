"""Rule-based Azerbaijani street (+ following building number) span detector."""
from __future__ import annotations

import re
from collections import defaultdict

from .base import Span

VOWELS, BACK, SEP_CHARS = "aeiouəıöü", "aıou", "'’ʼ`-"
NARROW = {"a": "ı", "ı": "ı", "e": "i", "ə": "i", "i": "i", "o": "u", "u": "u", "ö": "ü", "ü": "ü"}
FOLD = str.maketrans("əıöüşçğ", "eiouscg")


def az_lower(s: str) -> str:
    return s.replace("İ", "i").replace("I", "ı").lower()


def _harmony(s: str) -> tuple[str, str, bool]:
    lv = next((c for c in reversed(s) if c in VOWELS), "a")
    return ("a" if lv in BACK else "ə"), NARROW[lv], s[-1] in VOWELS


def _cases(s: str, after_poss: bool) -> list[str]:
    A, N, vf = _harmony(s)
    ki = "kı" if A == "a" else "ki"
    if after_poss:
        return ["n" + A, "n" + N, "n" + N + "n", "nd" + A, "nd" + A + "n", "yl" + A, "nd" + A + ki]
    if vf:
        return ["y" + A, "n" + N, "n" + N + "n", "d" + A, "d" + A + "n", "yl" + A, "d" + A + ki]
    return [A, N, N + "n", "d" + A, "d" + A + "n", "l" + A, "d" + A + ki]


def _suffix_set(stem: str) -> set[str]:
    A, N, vf = _harmony(stem)
    out: set[str] = {"l" + A + "rı" if A == "a" else "ləri"}
    poss3 = ("s" if vf else "") + N
    for base, ap in (("", False), (poss3, True), ("l" + A + "r", False), ("l" + A + "r" + N, True)):
        if base:
            out.add(base)
        out.update(base + c for c in _cases(stem + base, ap))
    return out


UNIVERSAL_F = frozenset(
    x.translate(FOLD) for v in VOWELS for stem in ("k" + v, "k" + v + "k") for x in _suffix_set(stem)
)

BASE_NOM = ("küçəsi", "prospekti", "bulvarı", "döngəsi", "xiyabanı", "tupiki", "kucesi", "kuchesi", "prospekt", "bulvar", "pr-ti")
STREET_ABBR = ("küç.", "kuc.", "pr.", "küç", "kuc", "pros.")
EXTRA_POSS = ("meydanı", "şossesi", "yolu", "dalanı")
PLURAL_WORDS = ("küçələri", "kucheleri", "prospektləri", "bulvarları", "döngələri", "dalanları")
BARE_NOUNS = ("küçə", "kuche", "döngə", "dalan")

PLURAL_STEMS = frozenset(w.translate(FOLD) for w in PLURAL_WORDS)
BARE_ORD_STEMS = frozenset(("kuce", "kuche", "donge"))
CAP_ONLY_STEMS = frozenset(("yolu", "meydani", "sossesi"))
NO_PLURAL_BASE = frozenset(("prospekt", "bulvar", "dalan", "kuce", "kuche", "donge"))
COPULA_F = ("dir", "dur", "dirler", "dirlar", "mis", "mus", "di", "du", "sa", "se", "dirse", "dirsa")

BASE_RESTS: dict[str, set[str]] = defaultdict(set)
for _t in BASE_NOM + STREET_ABBR:
    _r = UNIVERSAL_F if (_t in STREET_ABBR or not _t.endswith(("si", "sı", "i", "ı", "u", "ü"))) else {x.translate(FOLD) for x in _cases(_t, True)}
    BASE_RESTS[_t.translate(FOLD)] |= _r
BASE_STEMS = sorted(BASE_RESTS, key=len, reverse=True)

ALL_RESTS: dict[str, set[str]] = defaultdict(set, {k: set(v) for k, v in BASE_RESTS.items()})
for _t in EXTRA_POSS + PLURAL_WORDS:
    _r = {x.translate(FOLD) for x in _cases(_t, True)}
    if _t == "yolu":
        _r.discard("yla")
    ALL_RESTS[_t.translate(FOLD)] |= _r
for _t in BARE_NOUNS:
    ALL_RESTS[_t.translate(FOLD)] |= {x.translate(FOLD) for x in _cases(_t, False)}
ALL_STEMS = sorted(ALL_RESTS, key=len, reverse=True)

MONTHS_F = {"yanvar", "fevral", "mart", "aprel", "may", "iyun", "iyul", "avqust", "sentyabr", "oktyabr", "noyabr", "dekabr"}
STOP_WORDS_F = {
    "o", "bu", "biz", "men", "sen", "siz", "onlar", "hemin", "ve", "lakin", "amma", "ancaq", "cunki", "eger",
    "hemcinin", "hazirda", "unvan", "tel", "telefon", "fax", "faks", "email", "indeks", "menzil", "bina", "ofis",
    "meselen", "texminen", "yalniz", "sadece", "sonra", "evvel", "indi", "burada", "orada", "dunen", "sabah",
    "butun", "diger", "basqa", "her", "hec", "cox", "daha", "en", "bezi", "artiq", "hele", "belke", "gore",
    "ucun", "ile", "kimi", "qeder", "qarsi", "dogru", "teref", "son", "ilk", "seher", "rayon", "heftesonu",
}
CASE_WHITELIST_F = {
    "vurgun", "elvin", "elcin", "ilkin", "sirin", "pervin", "nermin", "nezrin", "metin", "tekin", "memmedemin",
    "aydin", "lacin", "yalcin", "cosqun", "orxun", "gulgun", "lenin", "yesenin", "seide", "feride", "hemide",
    "vahide", "reside", "xalide", "valide", "mecide", "zehide", "nehide", "cavidan",
}

L, U = r"A-Za-zƏəİıÖöÜüÇçŞşĞğ", r"A-ZƏİÖÜÇŞĞ"
TYPE_RE = re.compile(
    rf"(?<![{L}0-9])(?:[kK][uüUÜ][cçCÇ]h?[eəEƏ]|[pP][rR][oO][sS][pP][eE][kK][tT]"
    r"|[bB][uU][lL][vV][aA][rR]|[dD][oöOÖ][nN][gğGĞ][eəEƏ]|[dD][aA][lL][aA][nN]"
    r"|[xX][iıİI][yY][aA][bB][aA][nN][iıİI]|[tT][uU][pP][iıİI][kK][iıİI]|[mM][eE][yY][dD][aA][nN][iıİI]"
    r"|[sşSŞ][oO][sS]{2}[eE][sS][iıİI]|[yY][oO][lL][uU]|[dD][aA][iıİI][rR][eəEƏ][sS][iıİI]"
    r"|[pP][rR]-[tT][iıİI]|[pP][rR][oO][sS]\.|[pP][rR]\.|[kK][uüUÜ][cçCÇ]\.?)"
    rf"(?:['’ʼ`-]?[{L}]+)*(?![{L}])"
)
INITIAL_RE = re.compile(rf"^(?:[{U}]\.)" + r"{1,3}$")
ORDINAL_RE = re.compile(r"^\d{1,4}-(?:n?c[iıuü]|n?C[İIUÜI])$")
WORD_TAIL_RE = re.compile(
    rf"(?<![{L}0-9])(?:(?:[{U}]\.)" + r"{0,2}"
    rf"[{U}][{L}]*(?:-[{L}]+)*|\d" + r"{1,4}-(?:n?c[iıuü]|n?C[İIUÜI])|\d{1,2})$"
)
BNUM_RE = re.compile(
    r"^(?:,)?[^\S\r\n]*(?:(?P<kw>ev\.?|bina|no\.?|№)[:.]?[^\S\r\n]*)?"
    rf"(?P<num>\d{{1,4}}[A-Za-zƏəÇçŞş]?(?:/\d{{1,4}})?)(?![{L}0-9:/%]|\.\d|-(?:\d|n?c[iıuü]))",
    re.I,
)
LIST_SEP_RE = re.compile(r"(?:,[ \t\u00a0]*v[əe][ \t\u00a0]+|[ \t\u00a0]+v[əe][ \t\u00a0]+|,[ \t\u00a0]+)$")
ILE_AFTER_RE = re.compile(rf"[^\S\r\n]+il[əe](?![{L}])", re.I)


def match_type_word(
    tok: str, *, stems: list[str] = ALL_STEMS, rests: dict[str, set[str]] = ALL_RESTS, stop_on_miss: bool = False,
) -> tuple[int, int, bool, str] | None:
    lw = az_lower(tok)
    if len(lw) != len(tok):
        return None
    fw = lw.translate(FOLD)
    for st in stems:
        if not fw.startswith(st):
            continue
        n = len(st)
        if len(fw) == n:
            return (n, n, False, st)
        rest = fw[n:]
        if st == "kuc" and rest[0] not in SEP_CHARS:
            continue
        has_sep, rest2 = rest[0] in SEP_CHARS, rest.lstrip(SEP_CHARS)
        if not rest2:
            return (n, n, False, st)
        if st in NO_PLURAL_BASE and rest2.startswith(("ler", "lar")):
            if stop_on_miss:
                return None
            continue
        rset = rests[st]
        if rest2 in rset or any(rest2.endswith(c) and rest2[:-len(c)] in rset for c in COPULA_F):
            return (n, len(tok), True, st)
        if has_sep:
            return (n, n, False, st)
        if stop_on_miss:
            return None
    return None


def _last_vowel(s: str) -> str | None:
    return next((c for c in reversed(s) if c in VOWELS), None)


def has_case_suffix(word: str, t_start: int = 0, t_end: int = 0, spans: list[dict] = (), text: str = "") -> bool:
    for sp in spans:
        if sp["start"] == t_start and sp["end"] < t_end:
            if az_lower(text[sp["end"]:t_end]).lstrip(SEP_CHARS).translate(FOLD) in UNIVERSAL_F:
                return True
    lw = az_lower(word)
    fw = lw.translate(FOLD)
    if fw in CASE_WHITELIST_F or fw.endswith(("zade", "eddin")):
        return False
    for i in range(len(lw) - 1, 0, -1):
        if lw[i] in SEP_CHARS:
            tail = lw[i + 1:]
            return bool(tail and tail.isalpha() and tail.translate(FOLD) in UNIVERSAL_F and i >= 2)
    if not lw.isalpha() or len(lw) < 5:
        return False
    pure_ascii = lw == fw
    for suf, back in (("dakı", True), ("dəki", False), ("daki", None), ("deki", False),
                      ("dan", True), ("dən", False), ("da", True), ("də", False), ("den", False), ("de", False)):
        if lw.endswith(suf) and len(lw) - len(suf) >= 3:
            stem = lw[:-len(suf)]
            if stem.endswith("n") and len(stem) >= 4 and stem[-2] in VOWELS:
                stem = stem[:-1]
            lv = _last_vowel(stem)
            if lv and ((back is None and pure_ascii) or (back is not None and ((lv in BACK) == back or (pure_ascii and back and lv == "i")))):
                return True
    for suf in ("nın", "nin", "nun", "nün", "ın", "in", "un", "ün"):
        if lw.endswith(suf) and len(lw) - len(suf) >= 3:
            stem = lw[:-len(suf)]
            lv, need_v = _last_vowel(stem), suf.startswith("n")
            v = suf[1] if need_v else suf[0]
            if lv and (stem[-1] in VOWELS) == need_v and (NARROW[lv] == v or (pure_ascii and need_v and v == "i" and lv in "ai")):
                return True
    return False


def scan_name_tokens(
    text: str, end_pos: int, spans: list[dict] = (), *,
    max_tokens: int = 3, allow_flush: bool = False, replaceable=(), ord_max_digits: int = 4, match_fn=match_type_word,
) -> list[tuple[int, int, str, str]]:
    line_start, pos, tokens = text.rfind("\n", 0, end_pos) + 1, end_pos, []
    while len(tokens) < max_tokens:
        ws = pos
        while ws > line_start and text[ws - 1] in " \t\u00a0":
            ws -= 1
        if ws == pos and (tokens or not allow_flush):
            break
        ts = ws
        while ts > line_start and text[ts - 1] not in " \t\u00a0":
            ts -= 1
        raw, stop_after, kind = text[ts:ws], False, ""
        if raw.endswith("."):
            cs = ts
            while cs < ws and not text[cs].isalnum():
                cs += 1
            cand = text[cs:ws]
            if not INITIAL_RE.fullmatch(cand) or not tokens:
                break
            kind, stop_after = "init", cs > ts
        else:
            m = WORD_TAIL_RE.search(raw)
            if not m:
                break
            cs, cand = ts + m.start(), m.group(0)
            stop_after = cs > ts
            if ORDINAL_RE.fullmatch(cand):
                if cand.index("-") > ord_max_digits:
                    break
                kind, stop_after = "ord", True
            elif cand.isdigit():
                if not tokens or not (1 <= int(cand) <= 31):
                    break
                prev_f = az_lower(tokens[-1][2]).translate(FOLD)
                in_date = any(sp["label"] == "DATE" and sp["start"] == cs and sp["end"] >= tokens[-1][1] for sp in spans)
                if prev_f not in MONTHS_F and not in_date:
                    break
                kind, stop_after = "num", True
            else:
                if match_fn(cand) is not None or az_lower(cand).translate(FOLD) in STOP_WORDS_F:
                    break
                if has_case_suffix(cand, cs, ws, spans, text):
                    break
                kind = "word"
        if spans and any(
            sp["start"] < ws and sp["end"] > cs and (
                (sp["end"] <= end_pos and sp["label"] not in replaceable)
                or (sp["label"] == "CITY" and tokens and sp["end"] <= ws)
            )
            for sp in spans
        ):
            break
        tokens.append((cs, ws, cand, kind))
        pos = cs
        if stop_after:
            break
    while tokens and any(sp["start"] < tokens[-1][0] < sp["end"] <= end_pos for sp in spans):
        tokens.pop()
    return [] if not tokens or all(t[3] == "init" for t in tokens) else tokens


# Russian order, common in chats: "ul sulh dom 23", "ul. Füzuli d 18"
_UL_RE = re.compile(r"(?<!\w)(?:ul|ул)\.?\s+[^\W\d_]{3,}(?:\s+[^\W\d_]{3,})?(?=,?\s+(?:dom|d|дом|д|ev|bina)\.?\s*\d)", re.I)


def find_streets(text: str) -> list[Span]:
    out: list[Span] = [Span(*m.span(), "STREET", 1.0) for m in _UL_RE.finditer(text)]

    def overlaps(a: int, b: int) -> bool:
        return any(a < s.end and s.start < b for s in out)

    for m in TYPE_RE.finditer(text):
        res = match_type_word(m.group(0))
        if res is None:
            continue
        stem_len, tok_len, has_suf, st = res
        t_start, after = m.start(), m.start() + tok_len
        if st == "yolu" and ILE_AFTER_RE.match(text[after:]):
            continue
        is_plural = st in PLURAL_STEMS
        tokens = scan_name_tokens(text, t_start, max_tokens=4 if is_plural else 3)
        if not tokens:
            continue
        if (st in BARE_ORD_STEMS and tokens[0][3] != "ord") or (st in CAP_ONLY_STEMS and tokens[0][3] != "word"):
            continue
        if st == "yolu" and not all(t[2].isupper() for t in tokens):  # DSK yolu, not Süd Yolu / Həyat yolu
            continue
        m_start, m_end = tokens[-1][0], t_start + stem_len
        if is_plural:
            line_start, items, cur_start = text.rfind("\n", 0, t_start) + 1, [(m_start, m_end)], m_start
            while len(items) < 15:
                sm = LIST_SEP_RE.search(text[line_start:cur_start])
                if not sm:
                    break
                prev_toks = scan_name_tokens(text, line_start + sm.start(), max_tokens=4, allow_flush=True)
                if not prev_toks:
                    break
                items.append((prev_toks[-1][0], prev_toks[0][1]))
                cur_start = prev_toks[-1][0]
            for a, b in reversed(items):
                if not overlaps(a, b):
                    out.append(Span(a, b, "STREET", 1.0))
        else:
            if overlaps(m_start, m_end):
                continue
            out.append(Span(m_start, m_end, "STREET", 1.0))
        bm = BNUM_RE.match(text[after:])
        if bm and ((not has_suf and not is_plural) or bm.group("kw")):
            bs, be = after + bm.start("num"), after + bm.end("num")
            if not overlaps(bs, be):
                out.append(Span(bs, be, "BUILDINGNUM", 1.0))
    out.sort(key=lambda s: (s.start, s.end))
    return out
