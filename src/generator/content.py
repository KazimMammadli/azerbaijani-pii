"""Document content: persons, clauses, annotations. Output is a list of units
(lists of blocks that must stay on one page) built from segments, so the ground
truth (page text, offsets, facts) is exact by construction.

Document CONTENT is Azerbaijani (synthetic, formal register). Repo text is English.
"""
from __future__ import annotations

import datetime
import math
import random
from dataclasses import dataclass, field

from . import lexicon as L
from . import pii as P
from .names import NamePools, az_upper, has_diacritic, inflect, inflect_oglu, normalize, surname_form
from .split import rng_for
from .segments import E, Fact, T, block

DOC_TYPES = ["employment_contract", "loan_extract", "application", "certificate", "power_of_attorney"]
TYPE_CODE = {"employment_contract": "emp", "loan_extract": "loan", "application": "app",
             "certificate": "cert", "power_of_attorney": "poa"}


def _forms_for(pools: NamePools, female: bool):
    out = []
    for st, tag, fem, text in pools.surname_forms("docs"):
        if tag in ("ov", "ev"):
            if fem == female:
                out.append((st, tag, text))
        else:
            out.append((st, tag, text))
    return out


def sample_name(rng: random.Random, pools: NamePools, dia_given: bool, dia_surname: bool | None, gender: str,
                avoid: set[str], family: tuple | None = None):
    """Sample (GivenName, (stem, tag, surname text)). `dia_*` are exact targets for the name text.
    `family` = (stem, tag) forces the surname family (surname text from the stem with this gender's form)."""
    gl = [g for g in pools.docs_given if g.gender == gender and g.diacritic == dia_given]
    if family is not None:
        st, tag = family
        sn = surname_form(st.stem, tag, gender == "f")
        fl = [(st, tag, sn)]
    else:
        fl = [f for f in _forms_for(pools, gender == "f") if has_diacritic(f[2]) == dia_surname]
    for _ in range(500):
        g, f = rng.choice(gl), rng.choice(fl)
        if normalize(g.name) in avoid or (family is None and normalize(f[2]) in avoid):
            continue
        return g, f
    raise RuntimeError("name sampling failed")


@dataclass
class Person:
    pid: str
    role: str
    gender: str
    given: str
    surname: str
    stem: str
    tag: str
    father: str
    patronymic: str  # "Vəli oğlu"
    fin: str
    id_card: str
    passport: str
    birth: tuple
    phone: str
    phone_fmt: str
    email: str
    address: dict
    iban: str
    card: str
    voen: str | None
    diacritic: bool
    dia_given: bool
    dia_surname: bool
    family_parent: int | None = None


TODAY = datetime.date(2026, 12, 3)


class Ctx:
    """Document context. Person data comes from a per-person RNG stream (independent of the content RNG),
    so the document structure does not depend on which names are drawn; `patterns[i] = (dia_given, dia_surname)`
    fixes the diacritic targets of person i (chosen by the balancer in build.py)."""

    def __init__(self, rng, pools: NamePools, doc_id: str, doc_type: str, seed: int, patterns=None, forbid=None):
        self.rng, self.pools, self.seed = rng, pools, seed
        self.doc_id, self.doc_type = doc_id, doc_type
        self.patterns = patterns
        self.persons: list[Person] = []
        self.orgs: list[dict] = []
        self._d = 0
        self.used_norm: set[str] = set()
        # words that must not be used as organization words: all name forms and held-out forms
        self.heldout = forbid if forbid is not None else (pools.heldout["forms"] | pools.forms("docs") | pools.forms("train2"))
        self.streets = [x for x in L.STREETS if normalize(x.split()[0]) not in self.heldout]

    # ---- ids
    def did(self) -> str:
        self._d += 1
        return f"D{self._d:04d}"

    def org(self, kind="company") -> dict:
        o = L.make_org(self.rng, self.heldout, f"O{len(self.orgs)}", kind, self.streets)
        self.orgs.append(o)
        return o

    # ---- persons
    def person(self, role: str, gender: str | None = None, age=(25, 58), ref=None, birth=None, with_voen=False,
               family_of: Person | None = None) -> Person:
        idx = len(self.persons)
        r = rng_for(self.seed, "person", self.doc_id, idx)
        gender = gender or r.choice(["m", "f"])
        dg, ds = (self.patterns[idx] if self.patterns and idx < len(self.patterns) else (False, False))
        family = None
        if family_of is not None:
            family = (next(x for x in self.pools.docs_stems if x.stem == family_of.stem), family_of.tag)
        g, (st, tag, sname) = sample_name(r, self.pools, dg, ds, gender, self.used_norm, family)
        self.used_norm.update({normalize(g.name), normalize(sname)})
        father = r.choice([x for x in self.pools.docs_given if x.gender == "m"]).name
        pat = f"{father} oğlu" if gender == "m" else f"{father} qızı"
        if birth is None:
            ref = ref or TODAY
            d = datetime.date(*ref) if isinstance(ref, tuple) else ref
            bd = d - datetime.timedelta(days=r.randint(age[0], age[1]) * 365 + r.randint(0, 364))
            birth = (bd.year, bd.month, bd.day)
        ph, phf = P.gen_phone(r, r.choice(["intl_spaced", "national_spaced", "intl_spaced", "landline_paren", "intl_compact"]))
        adr = {"city": L.weighted_city(r), "street": r.choice(self.streets), "bldg": str(r.randint(1, 120)),
               "apt": r.randint(1, 80), "rayon": r.choice(L.RAYONS), "style": r.randrange(4)}
        p = Person(pid=f"P{idx}", role=role, gender=gender, given=g.name, surname=sname, stem=st.stem,
                   tag=tag, father=father, patronymic=pat, fin=P.gen_fin(r), id_card=P.gen_id_card(r),
                   passport=P.gen_passport(r), birth=birth, phone=ph, phone_fmt=phf,
                   email=P.gen_email(r, g.name, sname), address=adr,
                   iban=P.gen_iban(r, r.choice(P.FICTIONAL_BANK_CODES)), card=P.gen_card(r),
                   voen=P.gen_voen(r) if with_voen else None,
                   diacritic=has_diacritic(g.name) or has_diacritic(sname), dia_given=has_diacritic(g.name),
                   dia_surname=has_diacritic(sname),
                   family_parent=int(family_of.pid[1:]) if family_of is not None else None)
        self.persons.append(p)
        return p

    # ---- annotated segment builders
    def name_comp(self, p: Person, kind: str, case: str | None, upper: bool = False):
        """One name component as a segment (entity)."""
        assert not (case and upper)
        up = az_upper if upper else (lambda x: x)
        surf = "upper" if upper else ("inflected" if case else "base")
        if kind == "given":
            base, label, eid = p.given, "GIVENNAME", f"{p.pid}.GIVENNAME"
        elif kind == "surname":
            base, label, eid = p.surname, "SURNAME", f"{p.pid}.SURNAME"
        elif kind == "initial":
            return E("GIVENNAME_INITIAL", p.given[0], f"{p.pid}.GIVENNAME", person=p.pid, role="given",
                     surface="initial", stem=p.given)
        elif kind == "patronymic":
            word = "oğlu" if p.gender == "m" else "qızı"
            tail = inflect_oglu(word, case) if case else up(word)
            return E("PATRONYMIC", f"{up(p.father)} {tail}", f"{p.pid}.PATRONYMIC", person=p.pid, role="patronymic",
                     surface=surf, stem=p.patronymic, case=case,
                     children=[E("GIVENNAME", up(p.father), f"{p.pid}.FATHERNAME", person=p.pid, role="patronymic_part",
                                 surface="upper" if upper else "base", stem=p.father if upper else None),
                               T(" " + tail)])
        else:
            raise ValueError(kind)
        text = inflect(base, case) if case else up(base)
        return E(label, text, eid, person=p.pid, role=kind, surface=surf,
                 stem=base if (case or upper) else None, case=case)

    def pn(self, p: Person, form: str = "full", case: str | None = None, upper: bool = False) -> list:
        """Person mention. forms: full (Rəşad Əliyev), sf (Əliyev Rəşad), sfp (Əliyev Rəşad Vəli oğlu),
        ini_after (Əliyev R.), ini_before (R. Əliyev), surname, given. `case` inflects the last word;
        `upper` writes the name in capitals (surface="upper")."""
        order = {"full": ["given", "surname"], "sf": ["surname", "given"], "sfp": ["surname", "given", "patronymic"],
                 "ini_after": ["surname", "initial"], "ini_before": ["initial", "surname"],
                 "surname": ["surname"], "given": ["given"]}[form]
        segs: list = []
        for i, k in enumerate(order):
            last = i == len(order) - 1
            if i:
                segs.append(T(" "))
            segs.append(self.name_comp(p, k, case if (last and k != "initial") else None, upper))
            if k == "initial":
                segs.append(T("."))
        return segs

    def sign(self, p: Person) -> list:
        """Name in a signature line: sometimes in capitals."""
        return self.pn(p, "ini_after", upper=self.rng.random() < 0.35)

    def org_city(self, o):
        return E("CITY", o["city"], f"{o['oid']}.CITY", pii=False, role="org_city_ref")

    def city_ref(self, p: Person):
        """The person's address city mentioned on its own (PII)."""
        return E("CITY", p.address["city"], f"{p.pid}.CITY", person=p.pid, role="address_city_ref")

    def d(self, label: str, text: str, **kw):
        kw.setdefault("pii", False)
        return E(label, text, self.did(), **kw)

    def org_name(self, o, **kw):
        return E("ORG", o["name"], f"{o['oid']}.NAME", pii=False, role="org_name", **kw)

    def position(self, text, fact=None):
        return self.d("POSITION", text, role="position", fact=fact)

    def money(self, amt: float, role="amount", fact=None):
        s = f"{amt:,.2f}".replace(",", " ").replace(".", ",") + " ₼"
        return self.d("MONEY", s, role=role, value=f"{amt:.2f}", fact=fact)

    def percent(self, v: float, style: str, role="rate", fact=None):
        num = f"{v:.2f}".rstrip("0").rstrip(".").replace(".", ",")
        s = f"{num}%" if style == "sign" else f"{num} faiz"
        return self.d("PERCENT", s, role=role, value=str(v), fact=fact)

    def date_d(self, ymd, style="long", role="date", fact=None):
        return self.d("DATE", P.fmt_date(*ymd, style), role=role, fmt=style, value="%04d-%02d-%02d" % ymd, fact=fact)

    def birth(self, p: Person, style="dot"):
        return E("DATE", P.fmt_date(*p.birth, style), f"{p.pid}.BIRTHDATE", person=p.pid, role="birth_date",
                 fmt=style, value="%04d-%02d-%02d" % p.birth)

    def contract_no(self, prefix: str, y: int):
        t = f"{prefix}-{y}/{self.rng.randint(1, 9999):04d}"
        return self.d("CONTRACTNUM", t, role="doc_number")

    def code12(self, role="tracking_code"):
        c = P.gen_code12(self.rng)
        return self.d("CODE12", c, role=role)

    def ident(self, p: Person, field: str, spaced: bool | None = None):
        r = self.rng
        if field == "fin":
            return E("FIN", p.fin, f"{p.pid}.FIN", person=p.pid, role="fin")
        if field == "id":
            return E("IDCARDNUM", p.id_card, f"{p.pid}.IDCARDNUM", person=p.pid, role="id_card")
        if field == "passport":
            return E("PASSPORTNUM", p.passport, f"{p.pid}.PASSPORTNUM", person=p.pid, role="passport")
        if field == "voen":
            return E("TAXNUM", p.voen, f"{p.pid}.TAXNUM", person=p.pid, role="personal_voen")
        if field == "iban":
            sp = r.random() < 0.5 if spaced is None else spaced
            return E("IBAN", P.format_iban(p.iban, sp), f"{p.pid}.IBAN", person=p.pid, role="iban", value=p.iban,
                     fmt="spaced" if sp else "compact")
        if field == "card":
            sp = r.random() < 0.5 if spaced is None else spaced
            return E("CREDITCARDNUMBER", P.format_card(p.card, sp), f"{p.pid}.CREDITCARDNUMBER", person=p.pid,
                     role="card", value=p.card, fmt="spaced" if sp else "compact")
        if field == "phone":
            return E("TELEPHONENUM", p.phone, f"{p.pid}.TELEPHONENUM", person=p.pid, role="phone",
                     fmt=p.phone_fmt, value=P.phone_digits(p.phone))
        if field == "email":
            return E("EMAIL", p.email, f"{p.pid}.EMAIL", person=p.pid, role="email")
        raise ValueError(field)

    def org_ident(self, o, field: str, spaced=None):
        r = self.rng
        if field == "voen":
            return E("TAXNUM", o["voen"], f"{o['oid']}.TAXNUM", pii=False, role="org_voen")
        if field == "iban":
            sp = r.random() < 0.5 if spaced is None else spaced
            return E("IBAN", P.format_iban(o["iban"], sp), f"{o['oid']}.IBAN", pii=False, role="org_iban",
                     value=o["iban"], fmt="spaced" if sp else "compact")
        if field == "phone":
            return E("TELEPHONENUM", o["phone"], f"{o['oid']}.TELEPHONENUM", pii=False, role="org_phone",
                     fmt=o["phone_fmt"], value=P.phone_digits(o["phone"]))
        if field == "email":
            return E("EMAIL", o["email"], f"{o['oid']}.EMAIL", pii=False, role="org_email")
        raise ValueError(field)

    def address(self, a: dict, owner: str, pii: bool, person: str | None, role: str) -> dict:
        kw = dict(pii=pii, person=person)
        city = lambda: E("CITY", a["city"], f"{owner}.CITY", role=role + "_city", **kw)  # noqa: E731
        street = lambda: E("STREET", a["street"], f"{owner}.STREET", role=role + "_street", **kw)  # noqa: E731
        bldg = lambda: E("BUILDINGNUM", a["bldg"], f"{owner}.BUILDINGNUM", role=role + "_building", **kw)  # noqa: E731
        st = a["style"]
        if st == 0:
            ch = [city(), T(" şəhəri, "), street(), T(" "), bldg(), T(f", mənzil {a['apt']}")]
        elif st == 1:
            ch = [street(), T(", ev "), bldg(), T(", "), city()]
        elif st == 2:
            ch = [city(), T(", "), street(), T(" "), bldg()]
        else:
            ch = [city(), T(f" şəhəri, {a['rayon']} rayonu, "), street(), T(" "), bldg()]
        text = "".join(c["text"] for c in ch)
        return E("ADDRESS", text, f"{owner}.ADDRESS", pii=pii, person=person, role=role, children=ch)

    def person_addr(self, p: Person):
        return self.address(p.address, p.pid, True, p.pid, "address")

    def org_addr(self, o):
        a = {"city": o["city"], "street": o["street"], "bldg": o["bldg"], "apt": 1, "rayon": o["rayon"], "style": 2}
        return self.address(a, o["oid"], False, None, "org_address")

    def city_loc(self, a: dict, owner: str, pii: bool, person):
        return E("CITY", inflect(a["city"], "loc"), f"{owner}.CITY", pii=pii, person=person, role="address_city",
                 surface="inflected", stem=a["city"], case="loc")

    def kv(self, label: str, *vals):
        return block("kv", T(label + ": ", "k"), *vals)


# ------------------------------------------------------------------ date helpers
def add_months(y, m, d, k):
    t = (y * 12 + (m - 1)) + k
    return t // 12, t % 12 + 1, min(d, 28)


_DOC_FIRST, _DOC_LAST = datetime.date(2025, 1, 1), datetime.date(2026, 10, 31)


def rand_doc_date(rng):
    """Document date in [2025-01-01, 2026-10-31]; all issue/contract dates are before 2026-12-03."""
    d = _DOC_FIRST + datetime.timedelta(days=rng.randint(0, (_DOC_LAST - _DOC_FIRST).days))
    return d.year, d.month, d.day


def mention_weights(units, n_persons):
    """Per person: (# base given-name mentions, # base surname mentions) in the units (for the diacritic balancer)."""
    w = [[0, 0] for _ in range(n_persons)]

    def walk(seg):
        if "label" in seg:
            if seg["surface"] == "base" and seg.get("person_id") and seg["role"] in ("given", "surname"):
                i = int(seg["person_id"][1:])
                w[i][0 if seg["role"] == "given" else 1] += 1
            for c in seg.get("children") or []:
                walk(c)

    for u in units:
        for b in u:
            for sg in b["segs"]:
                walk(sg)
    return w


def _money_step(rng, lo, hi, step):
    return float(rng.randrange(lo, hi + 1, step))


# ================================================================== builders
# Each builder returns (units, head_fn) where units = list[list[block]] (kept together)
# and head_fn(page_no, n_pages) -> block | None (running head for pages > 1).

def build_employment(ctx: Ctx, profile: dict):
    r = ctx.rng
    caps = profile.get("caps", False)
    up = (lambda s: az_upper(s)) if caps else (lambda s: s)
    org = ctx.org()
    dy, dm, dd = rand_doc_date(r)
    sy, sm, _ = add_months(dy, dm, 1, 1)
    start = (sy, sm, r.randint(1, 28))
    emp = ctx.person("employee", ref=start, age=(20, 55))
    dr = ctx.person("employer_rep", age=(35, 62), ref=(dy, dm, dd))
    cno = ctx.contract_no("ƏM", dy)
    pos, dept = r.choice(L.POSITIONS)
    probation = r.choice([1, 2, 3, 3, 6])
    salary = _money_step(r, 600, 4500, 50)
    payday = r.choice([5, 10, 15, 20, 25])
    bonus = r.choice([5, 8, 10, 12, 15])
    hours = r.choice([36, 40, 40, 40])
    leave = r.choice([21, 24, 28, 30])
    notice = r.choice([14, 30, 30, 60])
    fixed = r.random() < 0.3
    term = r.choice([6, 12, 12, 24]) if fixed else None

    units: list[list[dict]] = []
    units.append([block("letterhead", ctx.org_name(org)),
                  block("letterhead_sub", ctx.org_addr(org), T(", VÖEN "), ctx.org_ident(org, "voen"), T(", tel. "),
                        ctx.org_ident(org, "phone"))])
    units.append([block("title", up("ƏMƏK MÜQAVİLƏSİ")),
                  block("subtitle", T("№ "), cno),
                  block("dateline", ctx.org_city(org), T(" şəhəri, "), ctx.date_d((dy, dm, dd), r.choice(["long", "dot"]),
                                                                           role="contract_date",
                                                                           fact=Fact("contract_date", f"{dy}-{dm:02d}-{dd:02d}")))])
    units.append([block("para", ctx.org_name(org), T(" (bundan sonra — “İşəgötürən”) adından Nizamnamə əsasında fəaliyyət göstərən "),
                        T(r.choice(L.DIRECTOR_TITLES) + " "), ctx.pn(dr, "full"), T(" bir tərəfdən, və "), ctx.pn(emp, "sfp"),
                        T(" (bundan sonra — “İşçi”) digər tərəfdən, Azərbaycan Respublikasının Əmək Məcəlləsinə uyğun olaraq "
                          "aşağıdakı şərtlərlə bu müqaviləni bağladılar:")),
                  ])
    u1 = [block("heading", up("1. Müqavilənin predmeti")),
          block("clause", T("1.1. İşçi İşəgötürənin "), T(dept + " şöbəsində "), ctx.position(pos, Fact("position", pos)),
                T(" vəzifəsinə işə qəbul edilir.")),
          block("clause", T("1.2. İşçi işə "), ctx.date_d(start, "long", "start_date", Fact("start_date", "%04d-%02d-%02d" % start)),
                T(" tarixindən başlayır.")),
          block("clause", T("1.3. İşçiyə "), T(f"{probation} ay", fact=Fact("probation_months", probation)),
                T(" sınaq müddəti müəyyən edilir."))]
    if fixed:
        u1.append(block("clause", T("1.4. Müqavilə "), T(f"{term} ay", fact=Fact("contract_term_months", term)),
                        T(" müddətinə bağlanır.")))
    else:
        u1.append(block("clause", T("1.4. Müqavilə "), T("müddətsiz", fact=Fact("contract_term", "indefinite")),
                        T(" bağlanır.")))
    units.append(u1)
    units.append([block("heading", up("2. Əmək haqqı")),
                  block("clause", T("2.1. İşçinin aylıq əmək haqqı vergilər tutulmazdan əvvəl "),
                        ctx.money(salary, "salary", Fact("salary", f"{salary:.2f}")), T(" təşkil edir.")),
                  block("clause", T("2.2. Əmək haqqı hər ayın "), T(f"{payday}-dək", fact=Fact("payday", payday)),
                        T(" İşçinin "), ctx.ident(emp, "iban"), T(" nömrəli hesabına köçürülür.")),
                  block("clause", T("2.3. İşəgötürən əmək haqqının "), ctx.percent(bonus, r.choice(["sign", "word"]), "bonus_rate",
                                                                               Fact("bonus_percent", bonus)),
                        T(" həddində mükafat verə bilər."))])
    units.append([block("heading", up("3. İş və istirahət vaxtı")),
                  block("clause", T("3.1. Həftəlik iş vaxtı "), T(f"{hours} saat", fact=Fact("weekly_hours", hours)),
                        T(f" təşkil edir; iş günləri {r.choice(L.SCHEDULES)}.")),
                  block("clause", T("3.2. İşçiyə hər il "), T(f"{leave} təqvim günü", fact=Fact("leave_days", leave)),
                        T(" ödənişli məzuniyyət verilir."))])
    extras = [
        [T("4.1. İşəgötürən "), ctx.pn(emp, r.choice(["full", "sf"]), "dat"), T(" lazımi iş yeri və avadanlıq təqdim edir.")],
        [T("4.2. "), ctx.pn(emp, "ini_before", "gen"), T(" vəzifə təlimatı ilə tanış olduğu imza ilə təsdiq edilir.")],
        [T("4.3. Müqavilənin icrasına nəzarət direktor "), ctx.pn(dr, "full", "dat"), T(" həvalə olunur.")],
        [T("4.4. İşçi iş zamanı əldə etdiyi kommersiya məlumatlarını üçüncü şəxslərə verməməyi öhdəsinə götürür.")],
        [T("4.5. İşçi vəzifə borclarını yerinə yetirərkən Daxili Əmək Qaydalarına riayət etməlidir.")],
        [T("4.6. İşəgötürən İşçinin məcburi sosial sığortasını qanunvericiliyə uyğun olaraq həyata keçirir.")],
        [T("4.7. Xidməti ezamiyyət xərcləri İşəgötürən tərəfindən ödənilir.")],
        [T("4.8. Müqavilənin şərtləri yalnız tərəflərin yazılı razılığı ilə dəyişdirilə bilər.")],
        [T("4.9. İşçi iş yerində əmək mühafizəsi və yanğın təhlükəsizliyi qaydalarına əməl etməlidir.")],
        [T("4.10. İşəgötürən "), ctx.pn(emp, "surname", "acc"), T(" peşə hazırlığı kurslarına göndərə bilər.")],
        [T("4.11. Tərəflər arasında yaranan mübahisələr danışıqlar yolu ilə, razılıq əldə edilmədikdə isə məhkəmədə həll olunur.")],
        [T("4.12. İşçinin şəxsi məlumatları yalnız qanunvericiliklə nəzərdə tutulmuş hallarda üçüncü şəxslərə verilə bilər.")],
    ]
    r.shuffle(extras)
    k = r.randint(2, 11)
    chosen = sorted(extras[:k], key=lambda b: b[0]["text"])
    u4 = [block("heading", up("4. Tərəflərin öhdəlikləri"))]
    for i, c in enumerate(chosen):
        c = list(c)
        c[0] = T(f"4.{i + 1}." + c[0]["text"].split(".", 2)[2])
        u4.append(block("clause", *c))
    units.append(u4[:2])
    for b in u4[2:]:
        units.append([b])
    units.append([block("heading", up("5. Müqaviləyə xitam")),
                  block("clause", T("5.1. Tərəflərdən biri müqaviləyə xitam vermək istədikdə digər tərəfi "),
                        T(f"{notice} gün", fact=Fact("notice_days", notice)), T(" əvvəl yazılı xəbərdar etməlidir.")),
                  block("clause", T("5.2. Müqavilə iki nüsxədə tərtib edilmişdir və hər iki nüsxə eyni hüquqi qüvvəyə malikdir."))])
    # requisites
    req_emp = [block("heading", up("6. Tərəflərin rekvizitləri")),
               block("subheading", T("İşəgötürən")),
               ctx.kv("Ad", ctx.org_name(org)), ctx.kv("VÖEN", ctx.org_ident(org, "voen")),
               ctx.kv("Ünvan", ctx.org_addr(org)), ctx.kv("Hesab", ctx.org_ident(org, "iban")),
               ctx.kv("Telefon", ctx.org_ident(org, "phone")), ctx.kv("E-poçt", ctx.org_ident(org, "email"))]
    units.append(req_emp)
    req_w = [block("subheading", T("İşçi")),
             ctx.kv("Soyadı, adı, atasının adı", ctx.pn(emp, "sfp")),
             ctx.kv("FİN", ctx.ident(emp, "fin")), ctx.kv("Şəxsiyyət vəsiqəsi", ctx.ident(emp, "id"))]
    if r.random() < 0.6:
        req_w.append(ctx.kv("Pasport", ctx.ident(emp, "passport")))
    req_w += [ctx.kv("Doğum tarixi", ctx.birth(emp, r.choice(["dot", "long"]))), ctx.kv("Ünvan", ctx.person_addr(emp)),
              ctx.kv("Telefon", ctx.ident(emp, "phone")), ctx.kv("E-poçt", ctx.ident(emp, "email"))]
    units.append(req_w)
    units.append([block("sign", T("İşəgötürən: ____________ "), ctx.sign(dr)),
                  block("sign", T("İşçi: ____________ "), ctx.sign(emp)),
                  block("note", T("Qeydiyyat kodu: "), ctx.code12())])

    def head(page_no, n):
        return block("running_head", T("Əmək müqaviləsi № "), ctx.d("CONTRACTNUM", cno["text"], role="doc_number"),
                     T(f" (davamı, səhifə {page_no})"))
    return units, head


def build_loan(ctx: Ctx, profile: dict):
    r = ctx.rng
    up = (lambda s: az_upper(s)) if profile.get("caps") else (lambda s: s)
    bank = ctx.org("bank")
    dy, dm, dd = rand_doc_date(r)
    bor = ctx.person("borrower", with_voen=r.random() < 0.35, ref=(dy, dm, dd), age=(21, 60))
    guar = ctx.person("guarantor", ref=(dy, dm, dd), age=(21, 65)) if r.random() < 0.5 else None
    officer = ctx.person("bank_officer", age=(28, 55), ref=(dy, dm, dd))
    cno = ctx.contract_no("KR", dy)
    purpose = r.choice(L.LOAN_PURPOSES)
    amount = _money_step(r, 1000, 30000, 100)
    rate = r.choice([x / 2 for x in range(18, 45)])
    term = r.choice([6, 12, 18, 24, 36, 48, 60])
    rm = rate / 1200
    pay = amount * rm / (1 - (1 + rm) ** (-term))
    pay = round(pay, 2)
    pday = r.choice([5, 10, 15, 20, 25])
    disb = (dy, dm, dd)
    first = add_months(dy, dm, pday, 1)
    last = add_months(dy, dm, pday, term)
    penalty = r.choice([0.1, 0.05, 0.15, 0.2])
    units = [[block("letterhead", ctx.org_name(bank)),
              block("letterhead_sub", ctx.org_addr(bank), T(", VÖEN "), ctx.org_ident(bank, "voen"), T(", tel. "),
                    ctx.org_ident(bank, "phone"))]]
    units.append([block("title", up("KREDİT MÜQAVİLƏSİNDƏN ÇIXARIŞ")),
                  block("subtitle", T("Müqavilə № "), cno, T(", tarix: "),
                        ctx.date_d(disb, r.choice(["dot", "long"]), "contract_date", Fact("contract_date", "%04d-%02d-%02d" % disb)))])
    units.append([block("heading", up("1. Tərəflər")),
                  ctx.kv("Kreditor", ctx.org_name(bank)),
                  ctx.kv("Borcalan", ctx.pn(bor, "sfp")),
                  ctx.kv("FİN", ctx.ident(bor, "fin")),
                  ctx.kv("Şəxsiyyət vəsiqəsi", ctx.ident(bor, "id")),
                  *([ctx.kv("Pasport", ctx.ident(bor, "passport"))] if r.random() < 0.45 else []),
                  *([ctx.kv("VÖEN (fərdi sahibkar)", ctx.ident(bor, "voen"))] if bor.voen else []),
                  ctx.kv("Doğum tarixi", ctx.birth(bor, r.choice(["dot", "long"]))),
                  ctx.kv("Ünvan", ctx.person_addr(bor)),
                  ctx.kv("Telefon", ctx.ident(bor, "phone")),
                  ctx.kv("E-poçt", ctx.ident(bor, "email"))])
    units.append([block("heading", up("2. Kreditin şərtləri")),
                  ctx.kv("Kreditin növü", T(purpose, fact=Fact("loan_type", purpose))),
                  ctx.kv("Kreditin məbləği", ctx.money(amount, "loan_amount", Fact("loan_amount", f"{amount:.2f}"))),
                  ctx.kv("İllik faiz dərəcəsi", ctx.percent(rate, r.choice(["sign", "word"]), "annual_rate", Fact("annual_rate", rate))),
                  ctx.kv("Kreditin müddəti", T(f"{term} ay", fact=Fact("term_months", term))),
                  ctx.kv("Aylıq ödəniş", ctx.money(pay, "monthly_payment", Fact("monthly_payment", f"{pay:.2f}"))),
                  ctx.kv("Ödəniş günü", T(f"hər ayın {pday}-{P.possessive_suffix(pday)}", fact=Fact("payment_day", pday))),
                  ctx.kv("Son ödəniş tarixi", ctx.date_d(last, "dot", "final_payment_date", Fact("final_payment_date", "%04d-%02d-%02d" % last))),
                  ctx.kv("Gecikmə cəriməsi", ctx.percent(penalty, "word", "penalty_rate", Fact("penalty_rate", penalty)),
                         T(" (hər gecikmiş gün üçün)"))])
    units.append([block("heading", up("3. Hesab və kart")),
                  ctx.kv("Borcalanın hesabı", ctx.ident(bor, "iban")),
                  ctx.kv("Kredit kartı", ctx.ident(bor, "card")),
                  ctx.kv("Kreditorun hesabı", ctx.org_ident(bank, "iban")),
                  ctx.kv("Kreditorun e-poçtu", ctx.org_ident(bank, "email"))])
    if guar:
        units.append([block("heading", up("4. Zamin")),
                      ctx.kv("Zamin", ctx.pn(guar, "sfp")), ctx.kv("FİN", ctx.ident(guar, "fin")),
                      ctx.kv("Telefon", ctx.ident(guar, "phone")), ctx.kv("Ünvan", ctx.person_addr(guar))])
        units.append([block("para", T("Zamin "), ctx.pn(bor, r.choice(["full", "sf"]), "gen"),
                            T(" öhdəliklərinin yerinə yetirilməməsi halında Kreditor qarşısında birgə məsuliyyət daşıyır."))])
    n_rows = r.choice([4, 8, 12, 16, 22, 28])
    n_rows = min(n_rows, term)
    rows = [block("heading", up("5. Ödəniş cədvəlinin ilk hissəsi" if guar else "4. Ödəniş cədvəlinin ilk hissəsi"))]
    bal = amount
    y, m, d = dy, dm, pday
    for i in range(1, n_rows + 1):
        y, m, d = add_months(dy, dm, pday, i)
        interest = bal * rm
        princ = pay - interest
        bal = max(0.0, bal - princ)
        rows.append(block("row", T(f"{i}. "), ctx.date_d((y, m, d), "dot", "installment_date"), T(" — ödəniş "),
                          ctx.money(pay, "installment"), T(", qalıq borc "), ctx.money(round(bal, 2), "balance")))
    units.append(rows[:3])
    for b in rows[3:]:
        units.append([b])
    units.append([block("para", T("Bu çıxarış kredit müqaviləsinin əsl nüsxəsinə uyğundur. Müqavilənin qalan şərtləri və qaydaları "
                                  "tam mətndə göstərilmişdir.")),
                  block("sign", T("Bank əməkdaşı: ____________ "), ctx.pn(officer, "full")),
                  block("sign", T("Borcalan: ____________ "), ctx.sign(bor)),
                  block("note", T("Çıxarışın doğrulama kodu: "), ctx.code12("verification_code"))])

    def head(page_no, n):
        return block("running_head", T("Kredit müqaviləsindən çıxarış, № "), ctx.d("CONTRACTNUM", cno["text"], role="doc_number"),
                     T(f" (səhifə {page_no})"))
    return units, head


def build_application(ctx: Ctx, profile: dict):
    r = ctx.rng
    up = (lambda s: az_upper(s)) if profile.get("caps") else (lambda s: s)
    sc = r.choice(L.APPLICATION_SCENARIOS)
    dy, dm, dd = rand_doc_date(r)
    doc_date = datetime.date(dy, dm, dd)
    if sc["needs_child"]:
        # first-grade admission age (6-7 completed years); the parent is at least 20 at the child's birth
        cb = doc_date - datetime.timedelta(days=r.randint(6 * 365 + 2, 8 * 365 - 1))
        ab = cb - datetime.timedelta(days=20 * 365 + 5 + r.randint(0, 15 * 365))
        ap = ctx.person("applicant", birth=(ab.year, ab.month, ab.day))
        child = ctx.person("child", birth=(cb.year, cb.month, cb.day), family_of=ap)
    else:
        ap = ctx.person("applicant", ref=doc_date, age=(21, 65))
        child = None
    rayon = r.choice(L.RAYONS)
    days = r.choice([5, 10, 15, 30])
    atts = r.sample(L.ATTACHMENTS, r.choice([1, 2, 3, 4, 5, 6, 7]))
    units = []
    units.append([block("to", T(f"{rayon} rayonu "), T(sc["body"])),
                  block("to", ctx.pn(ap, "sfp", "abl")),
                  block("to", T("FİN: "), ctx.ident(ap, "fin"), T(", ş/v: "), ctx.ident(ap, "id"),
                        *([T(", pasport: "), ctx.ident(ap, "passport")] if r.random() < 0.35 else [])),
                  block("to", T("Ünvan: "), ctx.person_addr(ap)),
                  block("to", T("Tel.: "), ctx.ident(ap, "phone"), T(", e-poçt: "), ctx.ident(ap, "email"))])
    units.append([block("title", up("ƏRİZƏ"))])
    body = [block("para", T("Mən, "), ctx.pn(ap, "full"), T(", "), ctx.birth(ap, r.choice(["dot", "long"])),
                  T(" tarixində anadan olmuşam və "), ctx.city_loc(ap.address, ap.pid, True, ap.pid),
                  T(" yaşayıram. Aşağıdakı məsələ ilə əlaqədar sizə müraciət edirəm."))]
    req = [block("para", T("Müraciətimin mövzusu: "), T(sc["request"], fact=Fact("request_subject", sc["request"])), T(". "), T(sc["text"]))]
    if child:
        req.append(block("para", T("Müraciət övladım "), ctx.pn(child, "sf"), T(" ilə bağlıdır; "), T("onun doğum tarixi "),
                         ctx.birth(child, "dot"), T(".")))
    if sc["money"]:
        debt = _money_step(r, 40, 900, 5) + r.choice([0, 0.4, 0.8])
        req.append(block("para", T("Hesablanmış borcun məbləği "), ctx.money(debt, "disputed_amount", Fact("disputed_amount", f"{debt:.2f}")),
                         T(" göstərilib, lakin mən ödənişləri vaxtında etmişəm.")))
    req.append(block("para", T("Müraciətimin "), T(f"{days} gün", fact=Fact("response_deadline_days", days)),
                     T(" müddətində baxılmasını və nəticə barədə yazılı məlumat verilməsini xahiş edirəm.")))
    units.append(body + req[:1])
    for b in req[1:]:
        units.append([b])
    for t in r.sample(L.APP_EXTRA, r.choice([0, 1, 2, 3, 5])):
        units.append([block("para", T(t))])
    att = [block("heading", T("Əlavələr (" + str(len(atts)) + " sənəd):"))]
    att[0]["segs"] = [T("Əlavələr ("), T(str(len(atts)), fact=Fact("attachment_count", len(atts))), T(" sənəd):")]
    for i, a in enumerate(atts, 1):
        att.append(block("clause", T(f"{i}. {a}")))
    units.append(att[:2])
    for b in att[2:]:
        units.append([b])
    units.append([block("dateline", ctx.date_d((dy, dm, dd), r.choice(["dot", "long"]), "application_date",
                                                Fact("application_date", f"{dy}-{dm:02d}-{dd:02d}"))),
                  block("sign", T("İmza: ____________ "), ctx.sign(ap)),
                  block("note", T("Qəbul nömrəsi: "), ctx.code12("registration_code"))])

    def head(page_no, n):
        return block("running_head", T(f"Ərizə (davamı, səhifə {page_no})"))
    return units, head


def build_certificate(ctx: Ctx, profile: dict):
    r = ctx.rng
    up = (lambda s: az_upper(s)) if profile.get("caps") else (lambda s: s)
    org = ctx.org()
    dy, dm, dd = rand_doc_date(r)
    start = (dy - r.randint(1, 8), r.randint(1, 12), r.randint(1, 28))
    emp = ctx.person("employee", ref=start, age=(20, 45))
    dr = ctx.person("employer_rep", age=(35, 62), ref=(dy, dm, dd))
    acc = ctx.person("accountant", gender="f" if r.random() < 0.7 else "m", age=(28, 58), ref=(dy, dm, dd))
    pos, dept = r.choice(L.POSITIONS)
    salary = _money_step(r, 600, 4500, 50)
    avg = salary + r.choice([0, 0, 50, 100, 150])
    purpose = r.choice(L.CERT_PURPOSES)
    validity = r.choice([15, 30, 30, 60])
    cno = ctx.contract_no("AR", dy)
    units = [[block("letterhead", ctx.org_name(org)),
              block("letterhead_sub", ctx.org_addr(org), T(", tel. "), ctx.org_ident(org, "phone"), T(", e-poçt: "),
                    ctx.org_ident(org, "email"))]]
    units.append([block("title", up("ARAYIŞ")), block("subtitle", T("№ "), cno),
                  block("dateline", ctx.org_city(org), T(" şəhəri, "),
                        ctx.date_d((dy, dm, dd), r.choice(["long", "dot"]), "issue_date", Fact("issue_date", f"{dy}-{dm:02d}-{dd:02d}")))])
    units.append([block("para", T("Verilir: "), ctx.pn(emp, "sfp", "dat"), T(" (FİN: "), ctx.ident(emp, "fin"),
                        T(", doğum tarixi: "), ctx.birth(emp, r.choice(["dot", "long"])),
                        T(") ona görə ki, o, həqiqətən "), ctx.org_name(org), T("-də "),
                        ctx.position(pos, Fact("position", pos)), T(" vəzifəsində çalışır."))])
    units.append([block("para", T("İşçi bu müəssisədə "), ctx.date_d(start, "long", "start_date", Fact("start_date", "%04d-%02d-%02d" % start)),
                        T(" tarixindən işləyir. Son altı ay üzrə orta aylıq əmək haqqı "),
                        ctx.money(avg, "average_salary", Fact("average_salary", f"{avg:.2f}")),
                        T(", cari aylıq rəsmi əmək haqqı isə "), ctx.money(salary, "salary", Fact("salary", f"{salary:.2f}")),
                        T(" təşkil edir."))])
    extra = []
    if r.random() < 0.6:
        extra.append(block("para", T("İşçinin ünvanı: "), ctx.person_addr(emp), T(", telefon: "), ctx.ident(emp, "phone"), T(".")))
    if r.random() < 0.5:
        extra.append(block("para", T("Əmək haqqı "), ctx.ident(emp, "iban"), T(" hesabına köçürülür.")))
    for b in extra:
        units.append([b])
    for t in r.sample(L.CERT_EXTRA, r.choice([0, 1, 2, 3])):
        units.append([block("para", T(t))])
    units.append([block("para", T("Arayış "), T(purpose, fact=Fact("purpose", purpose)), T(" verilmişdir və verildiyi tarixdən "),
                        T(f"{validity} gün", fact=Fact("validity_days", validity)), T(" müddətində etibarlıdır."))])
    units.append([block("sign", T("Direktor: ____________ "), ctx.sign(dr)),
                  block("sign", T("Baş mühasib: ____________ "), ctx.sign(acc)),
                  block("note", T("M.Y. Doğrulama kodu: "), ctx.code12("verification_code"))])

    def head(page_no, n):
        return block("running_head", T(f"Arayış (səhifə {page_no})"))
    return units, head


def build_poa(ctx: Ctx, profile: dict):
    r = ctx.rng
    up = (lambda s: az_upper(s)) if profile.get("caps") else (lambda s: s)
    dy, dm, dd = rand_doc_date(r)
    pr = ctx.person("principal", with_voen=r.random() < 0.5, ref=(dy, dm, dd), age=(21, 65))
    at = ctx.person("attorney", ref=(dy, dm, dd), age=(21, 65))
    nt = ctx.person("notary", age=(32, 64), ref=(dy, dm, dd))
    years = r.choice([1, 2, 3, 5])
    exp = (dy + years, dm, dd)
    k = r.randint(2, 8)
    scope = r.sample(L.POA_SCOPE, k)
    delegate = r.random() < 0.4
    fee = float(r.choice([6, 8, 12, 15, 20, 25]))
    reg = ctx.d("CONTRACTNUM", f"{r.randint(1, 99)}-{r.randint(1000, 9999)}/{dy}", role="registry_number")
    units = [[block("title", up("ETİBARNAMƏ")), block("subtitle", T("Reyestr № "), reg),
              block("dateline", ctx.city_ref(pr), T(" şəhəri, "),
                    ctx.date_d((dy, dm, dd), r.choice(["long", "dot"]), "issue_date", Fact("issue_date", f"{dy}-{dm:02d}-{dd:02d}")))]]
    units.append([block("para", T("Mən, "), ctx.pn(pr, "sfp"), T(", "), ctx.birth(pr, r.choice(["dot", "long"])),
                        T(" tarixində anadan olmuşam, FİN: "), ctx.ident(pr, "fin"), T(", şəxsiyyət vəsiqəsi: "), ctx.ident(pr, "id"),
                        T(", "), ctx.person_addr(pr), T(" ünvanında yaşayıram."))])
    if pr.voen:
        units.append([block("para", T("Fərdi sahibkar kimi VÖEN-im: "), ctx.ident(pr, "voen"), T("."))])
    units.append([block("para", T("Bu etibarnamə ilə "), ctx.pn(at, "sfp", "dat"), T(" (FİN: "), ctx.ident(at, "fin"),
                        T(", şəxsiyyət vəsiqəsi: "), ctx.ident(at, "id"),
                        *([T(", pasport: "), ctx.ident(at, "passport")] if r.random() < 0.4 else []),
                        T(", telefon: "), ctx.ident(at, "phone"),
                        T(") aşağıdakı səlahiyyətləri verirəm:"))])
    for i, (key, text) in enumerate(scope, 1):
        segs = [T(f"{i}. "), T(text, fact=Fact(f"scope_{i}", key))]
        if key == "bank":
            segs += [T(" ("), ctx.ident(pr, "iban"), T(")")]
        if key == "loan":
            segs += [T(", müqavilə № "), ctx.contract_no("KR", dy - 1)]
        segs.append(T(";" if i < len(scope) else "."))
        units.append([block("clause", *segs)])
    for t in r.sample(L.POA_EXTRA, r.choice([0, 1, 2, 4])):
        units.append([block("para", T(t))])
    units.append([block("para", T("Etibarnamə "), T(f"{years} il", fact=Fact("validity_years", years)),
                        T(" müddətinə, yəni "), ctx.date_d(exp, "dot", "expiry_date", Fact("expiry_date", "%04d-%02d-%02d" % exp)),
                        T(" tarixinədək verilmişdir. "),
                        T("Etibarlı şəxs bu səlahiyyətləri üçüncü şəxslərə həvalə etmək hüququna malikdir." if delegate
                          else "Etibarlı şəxs bu səlahiyyətləri üçüncü şəxslərə həvalə etmək hüququna malik deyil.",
                          fact=Fact("delegation_allowed", delegate)))])
    units.append([block("para", T("Etibarnamə notarius "), ctx.pn(nt, "full", "gen"),
                        T(" tərəfindən "), ctx.city_ref(pr), T(" şəhərində təsdiq edilmişdir. Dövlət rüsumu "),
                        ctx.money(fee, "state_fee", Fact("state_fee", f"{fee:.2f}")), T(" məbləğində ödənilmişdir.")),
                  block("sign", T("Etibarnamə verən: ____________ "), ctx.sign(pr)),
                  block("sign", T("Notarius: ____________ "), ctx.sign(nt)),
                  block("note", T("Notarial hərəkətin kodu: "), ctx.code12("notarial_code"))])

    def head(page_no, n):
        return block("running_head", T(f"Etibarnamə (davamı, səhifə {page_no})"))
    return units, head


BUILDERS = {
    "employment_contract": build_employment, "loan_extract": build_loan, "application": build_application,
    "certificate": build_certificate, "power_of_attorney": build_poa,
}
