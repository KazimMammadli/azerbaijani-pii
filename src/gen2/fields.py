"""Slot resolution: `{ent.field:mods}` -> pieces. Names, identifiers, contact data, addresses."""
from __future__ import annotations

import re

from ..generator.names import inflect, inflect_oglu
from . import config as C
from . import values as V
from .core import ADDR_PATTERNS, Ctx, Entity, Org, Person, Piece, TemplateError
from .namebank import az_lower, az_upper

CASE_NAMES = set(C.CASES)


_STREET_ABBREV_EXPAND = {
    "pr.": "prospekti",
    "küç.": "küçəsi",
}

_ORG_POSS_LAST = {"Cəmiyyəti", "Sistemləri", "Evi", "Müəssisəsi", "Fondu", "Mərkəzi"}


def parse_mods(mods: str | None) -> list[str]:
    return [m for m in (mods or "").split(",") if m]


def poss_inflect(word: str, case: str) -> str:
    """Case suffix after a 3rd-person possessive noun (küçəsi, prospekti, yolu): buffer n."""
    if case == "nom":
        return word
    word = _STREET_ABBREV_EXPAND.get(word, word)
    vowels = [c for c in word.lower() if c in "aıouəeiöü"]
    if not vowels:
        return word
    back = vowels[-1] in "aıou"
    if case == "dat":
        return word + "n" + ("a" if back else "ə")
    if case == "gen":
        return word + "n" + _narrow(word) + "n"
    if case == "acc":
        return word + "n" + _narrow(word)
    if case == "loc":
        return word + "n" + ("da" if back else "də")
    if case == "abl":
        return word + "n" + ("dan" if back else "dən")
    raise TemplateError(case)


def _narrow(word: str) -> str:
    vowels = [c for c in word.lower() if c in "aıouəeiöü"]
    if not vowels:
        return "i"
    return {"a": "ı", "ı": "ı", "e": "i", "ə": "i", "i": "i", "o": "u", "u": "u", "ö": "ü", "ü": "ü"}[vowels[-1]]


def _case_of(mods):
    cs = [m for m in mods if m in CASE_NAMES]
    return cs[0] if cs else "nom"


# ----------------------------------------------------------------------------- names
NAME_FORMS = {"full", "sf", "sfp", "fsp", "ini", "ini1", "ini2", "given", "surname", "patr", "father", "name"}


def _pick_name_form(ctx: Ctx, p: Person) -> str:
    first = p.mentions == 0
    ini = ctx.ini_p
    if first:
        opts = [("full", 30), ("sf", 22), ("sfp", 22), ("ini2", 9 * ini), ("ini1", 7 * ini), ("fsp", 3), ("surname", 4), ("given", 3)]
    else:
        opts = [("surname", 20), ("full", 16), ("ini1", 16 * ini), ("ini2", 8 * ini), ("given", 12), ("sf", 8), ("sfp", 6),
                ("fsp", 2)]
    forms, ws = zip(*opts)
    return ctx.rng.choices(forms, weights=ws)[0]


def _initial_pieces(p: Person, which: str, sep: str) -> list[Piece]:
    """Initials (label GIVENNAME_INITIAL, exported as O by default) as pieces, e.g. `Ə.R.` or `F.`."""
    gi = p.given.split()[0][0]
    fi = p.father[0]
    if which == "ini1":
        return [Piece(gi, C.INITIAL_LABEL), Piece(".")]
    sp = " " if sep == "sp" else ""
    return [Piece(gi, C.INITIAL_LABEL), Piece("."), Piece(sp), Piece(fi, C.INITIAL_LABEL), Piece(".")]


def name_pieces(ctx: Ctx, p: Person, form: str, mods: list[str]) -> list[Piece]:
    """Render person name pieces. Note: transliteration (`intl`/`ru`/`ascii`) suppresses AZ case inflection (`case = 'nom'`)."""
    case = _case_of(mods)
    up = "up" in mods
    low = "low" in mods
    tr = "intl" if "intl" in mods else "ru" if "ru" in mods else ("intl" if "ascii" in mods else None)
    if form == "name":
        form = _pick_name_form(ctx, p)
    rng = ctx.rng
    if not (up or low or tr) and not mods_has_case_override(mods):
        x = rng.random()
        if x < ctx.caps_p:
            up = True
        elif x < ctx.caps_p + ctx.name_lower_p:
            low = True
        elif case == "nom" and x < ctx.caps_p + ctx.name_lower_p + ctx.translit_p:
            # Random transliteration only applies to nominative slots so explicit template cases are preserved.
            tr = rng.choice(["intl", "intl", "ru"])
    p.mentions += 1
    if tr:
        # Transliterated international/Russian forms do not carry Azerbaijani case suffixes.
        case = "nom"
    male = p.gender == "m"
    word_pat = "oğlu" if male else "qızı"

    def tx(s):
        if tr:
            return V.translit(s, tr)
        return s

    def cs(s):
        if up:
            return az_upper(s)
        if low:
            return az_lower(s)
        return s

    def patr(last: bool) -> Piece:
        if tr:
            tail = "oglu" if male else "qizi"
            return Piece(cs(tx(p.father) + " " + tail), "PATRONYMIC")
        c = case if last else "nom"
        tail = inflect_oglu(word_pat, c) if c != "nom" else word_pat
        return Piece(cs(p.father + " " + tail), "PATRONYMIC")

    def given(last):
        t = p.given
        if case != "nom" and last and not tr:
            t = _infl_last(t, case)
        return Piece(cs(tx(t)), "GIVENNAME")

    def surname(last):
        t = p.surname
        if case != "nom" and last and not tr:
            t = _infl_last(t, case)
        return Piece(cs(tx(t)), "SURNAME")

    sp = Piece(" ")
    if form == "full":
        return [given(False), sp, surname(True)]
    if form == "sf":
        return [surname(False), sp, given(True)]
    if form == "sfp":
        return [surname(False), sp, given(False), sp, patr(True)]
    if form == "fsp":
        return [given(False), sp, surname(False), sp, patr(True)]
    if form == "given":
        return [given(True)]
    if form == "surname":
        return [surname(True)]
    if form == "patr":
        return [patr(True)]
    if form == "father":
        t = p.father
        if case != "nom" and not tr:
            t = inflect(t, case)
        return [Piece(cs(tx(t)), "PATRONYMIC")]
    if form in ("ini", "ini1", "ini2"):
        if form == "ini":
            form = rng.choice(["ini1", "ini2"])
        sep = rng.choice(["sp", "sp", "nosp"]) if form == "ini2" else rng.choice(["sp", "nosp"])
        ini = _initial_pieces(p, form, sep)
        if tr:
            ini = [Piece(V.translit(x.text, tr), x.label) for x in ini]
        if up or low:
            ini = [Piece(cs(x.text), x.label) for x in ini]
        order = rng.choice(["before", "before", "after"])
        gap = Piece(" ") if (sep == "sp" or order == "after") else Piece("")
        if order == "before":
            return ini + [gap, surname(True)]
        sn = surname(False)
        return [sn, Piece(" ")] + ini
    raise TemplateError(f"unknown name form {form!r}")


def mods_has_case_override(mods):
    return "nocaps" in mods


def _infl_last(t: str, case: str) -> str:
    if " " in t or "-" in t:
        sep = "-" if "-" in t.split(" ")[-1] else " "
        head, _, last = t.rpartition(sep)
        return head + sep + inflect(last, case)
    return inflect(t, case)


# ----------------------------------------------------------------------------- addresses
def addr_pieces(ctx: Ctx, ent: Entity, pattern: str | None = None, container: bool = True) -> list[Piece]:
    a = ent.addr
    person = isinstance(ent, Person)
    lab = person or ctx.org_address_pii
    neg_addr = None if lab else "org_addr"
    pat = pattern or ADDR_PATTERNS[a["pattern"]]
    out: list[Piece] = []
    if lab and container:
        out.append(Piece("", mark="open:ADDRESS"))
    for part in re.split(r"(\{[a-z]+\})", pat):
        if part == "{city}":
            out.append(Piece(a["city"], "CITY" if lab else None, neg=neg_addr))
        elif part == "{street}":
            out.append(Piece(a["street"], "STREET" if lab else None, neg=neg_addr))
        elif part == "{bldg}":
            out.append(Piece(a["bldg"], "BUILDINGNUM" if lab else None, neg=neg_addr))
        elif part == "{zip}":
            out.append(Piece(V.format_postcode(a["zip"], ctx.r("zipfmt", ent.eid)), "POSTCODE" if lab else None, v=a["zip"], neg=neg_addr))
        elif part == "{apt}":
            out.append(Piece(a["apt"]))
        elif part == "{district}":
            out.append(Piece(a["district"], neg="district"))
        elif part:
            out.append(Piece(part))
    if lab and container:
        out.append(Piece("", mark="close:ADDRESS"))
    return out


# ----------------------------------------------------------------------------- identifiers
def _style(ctx, ent, field, mods, valid, options, weights):
    for m in mods:
        if m in valid:
            return m
    return ctx.style_choice((ent.eid, field), options, weights)


def field_pieces(ctx: Ctx, ent: Entity, field: str, mods: list[str]) -> list[Piece]:
    is_p = isinstance(ent, Person)
    up, low = "up" in mods, "low" in mods
    case = _case_of(mods)

    def cs(s):
        return az_upper(s) if up else az_lower(s) if low else s

    if is_p and field in NAME_FORMS:
        return name_pieces(ctx, ent, field, mods)
    if field == "fin":
        return [Piece(cs(ent.fin), "FIN", v=ent.fin)]
    if field == "id":
        v, st = ent.idcard
        s = V.format_idcard(v, ctx.r("idfmt", ent.eid)) if "plain" not in mods else v
        return [Piece(cs(s), "IDCARDNUM", v=v)]
    if field == "passport":
        s = V.format_passport(ent.passport, ctx.r("ppfmt", ent.eid)) if "plain" not in mods else ent.passport
        return [Piece(cs(s), "PASSPORTNUM", v=ent.passport)]
    if field == "voen":
        return [Piece(ent.voen, "TAXNUM", v=ent.voen)]
    if field == "iban":
        iban = ent.iban
        st = _style(ctx, ent, "iban", mods, {"compact", "group4", "dash4", "group2"}, *zip(*V.IBAN_STYLES))
        return [Piece(cs(V.format_iban(iban, st)), "IBAN", v=iban)]
    if field == "corr":
        if is_p:
            raise TemplateError("corr requires an org/bank")
        iban = ent.corr_iban
        st = _style(ctx, ent, "corr", mods, {"compact", "group4", "dash4", "group2"}, *zip(*V.IBAN_STYLES))
        return [Piece(cs(V.format_iban(iban, st)), "IBAN", v=iban)]
    if field == "acct":
        return [Piece(ent.acct, "BANKACCOUNT", v=ent.acct)]
    if field == "card":
        num = ent.card if is_p else None
        if num is None:
            raise TemplateError("card needs a person")
        if "masked" in mods:
            return [Piece(V.mask_card(num, ctx.rng), neg="masked_card")]
        st = _style(ctx, ent, "card", mods, {"compact", "group4", "dash4"}, *zip(*V.CARD_STYLES))
        return [Piece(V.format_card(num, st), "CREDITCARDNUMBER", v=num)]
    if field in ("phone", "phone2", "mobile", "landline"):
        which = 2 if field == "phone2" else 1
        if field == "landline" or "land" in mods:
            land: bool | None = True
        elif field == "mobile" or "mob" in mods:
            land = False
        else:
            land = False if is_p else None
        parts = ent.phone_parts(which, land)
        is_land = parts[0] in ("12", "18", "22", "24", "36", "25", "20")
        if is_land:
            st = _style(ctx, ent, "land", mods, set(V.LAND_STYLES), V.LAND_STYLES, V.LAND_W)
        else:
            st = _style(ctx, ent, "mob", mods, set(V.PHONE_STYLES), V.PHONE_STYLES, V.PHONE_W)
        s = V.format_phone(parts, st, is_land)
        return [Piece(s, "TELEPHONENUM", v="".join(c for c in s if c.isdigit()))]
    if field == "email":
        return [Piece(cs(ent.email), "EMAIL", v=ent.email)]
    if field == "plate":
        s = V.format_plate(ent.plate, ctx.r("plfmt", ent.eid)) if "plain" not in mods else ent.plate
        return [Piece(cs(s), "VEHICLEPLATE", v=ent.plate)]
    if is_p and field == "birth":
        style = _style(ctx, ent, "birth", mods, set(V.DATE_STYLES), V.DATE_STYLES, V.DATE_W)
        return [Piece(V.fmt_date(ent.birth, style), "DATE", v=ent.birth.isoformat())]
    if field in ("addr", "address"):
        pats = [m for m in mods if m.startswith("p") and m[1:].isdigit()]
        pat = ADDR_PATTERNS[int(pats[0][1:])] if pats else None
        return addr_pieces(ctx, ent, pat)
    lab = is_p or ctx.org_address_pii
    neg_addr = None if lab else "org_addr"
    a = ent.addr if field in ("street", "bldg", "city", "zip", "district", "apt") else None
    if field == "street":
        t = a["street"]
        if case != "nom":
            head, _, last = t.rpartition(" ")
            last = _STREET_ABBREV_EXPAND.get(last, last)
            t = head + " " + poss_inflect(last, case)
        return [Piece(cs(t), "STREET" if lab else None, neg=neg_addr)]
    if field == "bldg":
        return [Piece(a["bldg"], "BUILDINGNUM" if lab else None, neg=neg_addr)]
    if field == "city":
        t = a["city"]
        if case != "nom":
            t = inflect(t, case)
        return [Piece(cs(t), "CITY" if lab else None, neg=neg_addr)]
    if field == "zip":
        s = V.format_postcode(a["zip"], ctx.r("zipfmt", ent.eid))
        return [Piece(s, "POSTCODE" if lab else None, v=a["zip"], neg=neg_addr)]
    if field == "district":
        return [Piece(a["district"], neg="district")]
    if field == "apt":
        return [Piece(a["apt"])]
    if field == "birthplace":
        if not is_p:
            raise TemplateError(f"unknown field {field!r} for {ent.kind}")
        t = ent.birthplace
        if case != "nom":
            t = inflect(t, case)
        return [Piece(cs(t), "CITY")]
    # organisation (non-PII) fields
    if not is_p:
        o: Org = ent  # type: ignore
        if field == "name":
            t = o.name
            if case != "nom":
                t = _org_case(t, case)
            return [Piece(cs(t), neg=o.neg)]
        if field == "word":
            return [Piece(o.word)]
        if field == "bic":
            return [Piece(o.bic, neg="bic")]
        if field == "mfo":
            return [Piece(o.mfo, neg="mfo")]
        if field == "site":
            return [Piece(f"www.{o.slug}.az")]
    if is_p and field == "bankname":
        return [Piece(_bank_name_for(ctx, ent.bank_code))]
    raise TemplateError(f"unknown field {field!r} for {ent.kind}")


def _org_case(t: str, case: str) -> str:
    """Case suffix after an organisation name: abbreviation, 3sg possessive noun, or plain noun."""
    if case == "nom":
        return t
    last = t.split()[-1]
    if last in ("MMC", "ASC", "QSC"):
        suf = {"dat": "-yə", "gen": "-nin", "acc": "-ni", "loc": "-də", "abl": "-dən"}[case]
        return t + suf
    fn = poss_inflect if last in _ORG_POSS_LAST else inflect
    return t[: -len(last)] + fn(last, case)


def _bank_name_for(ctx: Ctx, code: str) -> str:
    rr = ctx.r("bankname", code)
    return ctx.make_word(rr) + " Bank"
