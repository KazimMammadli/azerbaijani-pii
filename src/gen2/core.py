"""Pieces, sample context, entities (Person, Org) and the value cache.

A *piece* is a text fragment with an optional span label. A rendered sample is a list of pieces; spans are the
offsets of the labelled pieces in the concatenated text, so ground truth is exact by construction.
"""
from __future__ import annotations

import datetime
import hashlib
import random
from dataclasses import dataclass
from weakref import WeakKeyDictionary

from ..generator.lexicon import BRAND_BLOCKLIST
from . import config as C
from . import lexdata as LX
from . import values as V
from .namebank import AtomSet, NameBank, normalize

TODAY = datetime.date(2026, 12, 9)


class TemplateError(ValueError):
    pass


@dataclass
class Piece:
    text: str
    label: str | None = None
    v: str | None = None        # canonical value (identifiers), for checksum / format verification
    neg: str | None = None      # hard-negative tag: pool-B name forms are allowed here although the label is O
    mark: str | None = None     # "open:ADDRESS" / "close:ADDRESS" container markers (text is empty)


def derive_seed(seed: int, *key) -> int:
    h = hashlib.sha256((str(seed) + ":" + ":".join(map(str, key))).encode()).digest()
    return int.from_bytes(h[:8], "big")


def rng_for(seed: int, *key) -> random.Random:
    return random.Random(derive_seed(seed, *key))


_WORDS_BAD = {normalize(b) for b in BRAND_BLOCKLIST if " " not in b}
_SYL = ["sər", "vaz", "tüm", "göy", "dil", "qəz", "yaş", "çay", "nur", "tək", "mərz", "lən", "val", "mar", "ron", "tav",
        "dor", "zir", "kon", "bal", "sar", "tor", "nex", "aur", "lig", "pol", "vex", "dan", "gar", "fel", "hor", "lum",
        "vir", "zan", "tek", "ord", "bar", "pel", "kar", "mit", "sol", "var", "gel", "tex", "nov", "rim", "lat", "dev",
        "ker", "fon", "mal", "pir", "sen", "tal", "ulm", "yar", "zem"]
_END = ["ra", "on", "ix", "um", "ar", "ex", "an", "ət", "ol", "ür", "ia", "ek", "ax", "is", "or", "in"]


class Ctx:
    """Per-sample state. All randomness comes from `rng` (sample stream) or `rng_for(seed, ...)` (per-attribute)."""

    def __init__(self, seed: int, bank: NameBank, split: str, family: dict | None = None):
        self.seed = seed
        self.rng = random.Random(derive_seed(seed, "sample"))
        self.bank = bank
        self.split = split
        self.atoms: AtomSet = bank.part("train" if split == "train" else "val")
        self.family = family or {}
        self.entities: dict[str, object] = {}
        self.used: set[str] = set()
        self.fmt_cache: dict = {}
        self.scope = 0
        self._scope_seq = 0
        self.rep_i = 1
        style = (family or {}).get("style", {})
        self.caps_p = style.get("caps", 0.10)
        self.name_lower_p = style.get("lower", 0.03)
        self.translit_p = style.get("translit", 0.04)
        self.ini_p = style.get("ini", 1.0)           # multiplier for initials-based forms
        self.decl = {}
        self.vars: dict = {}
        self._doc_cache: dict = {}
        self.org_address_pii = C.ORG_ADDRESS_PII
        self.neg_used = False

    # -- entities
    def ent(self, name: str):
        e = self.entities.get(name)
        if e is None:
            decl = self.decl.get(name, "")
            if isinstance(decl, dict):
                decl = decl.get("kind", "")
            kind = decl.split(":")[0] if decl else ("bank" if name[0] == "b" else "org" if name[0] in "co" else "person")
            if kind == "person":
                e = Person(self, f"{self.scope}.{name}", self.decl.get(name))
            elif kind in ("org", "bank", "ie"):
                e = Org(self, f"{self.scope}.{name}", kind)
            else:
                raise TemplateError(f"unknown entity kind {kind!r} for {name}")
            self.entities[name] = e
        return e

    def r(self, *key) -> random.Random:
        return rng_for(self.seed, *key)

    def style_choice(self, key, options, weights):
        """Format choice cached per key for consistency inside a sample (85% reuse)."""
        if key in self.fmt_cache and self.rng.random() < 0.85:
            return self.fmt_cache[key]
        v = self.rng.choices(options, weights=weights)[0]
        self.fmt_cache[key] = v
        return v

    def clean_word(self, w: str) -> bool:
        n = normalize(w)
        return n not in self.bank.forbidden and n not in self.bank.b_forms and n not in _WORDS_BAD

    def make_word(self, rng: random.Random) -> str:
        for _ in range(300):
            w = ("".join(rng.choice(_SYL) for _ in range(rng.choice([1, 2]))) + rng.choice(_END)).capitalize()
            if self.clean_word(w):
                return w
        raise RuntimeError("could not build a word")

    def surname_base(self, rng, female=False) -> str:
        sf = self.atoms.surname_forms(female)
        return rng.choice(sf)[2]


class Entity:
    kind = "?"

    def __init__(self, ctx: Ctx, eid: str):
        self.ctx, self.eid = ctx, eid
        self._c: dict = {}
        self.mentions = 0

    def r(self, attr) -> random.Random:
        return self.ctx.r("ent", self.eid, attr)

    def cached(self, attr, fn):
        if attr not in self._c:
            self._c[attr] = fn(self.r(attr))
        return self._c[attr]


class Person(Entity):
    kind = "person"

    def __init__(self, ctx: Ctx, eid: str, decl):
        super().__init__(ctx, eid)
        gender, family_of = None, None
        d = decl or ""
        if isinstance(d, dict):
            gender, family_of = d.get("gender"), d.get("family_of")
        elif d:
            parts = d.split(":")
            gender = parts[1] if len(parts) > 1 and parts[1] in ("m", "f") else None
            fam = [x for x in parts if x.startswith("fam=")]
            family_of = fam[0][4:] if fam else None
        r = self.r("name")
        self.gender = gender or r.choice(["m", "f"])
        atoms = ctx.atoms
        fem = self.gender == "f"
        gl = atoms.given_by_gender(self.gender)
        if family_of:
            base = ctx.ent(family_of)
            cand = [x for x in atoms.surname_forms(fem) if x[0].stem == base.stem.stem and x[1] == base.tag]
            sf = cand[0] if cand else r.choice(atoms.surname_forms(fem))
        else:
            sf = None
        all_sf = atoms.surname_forms(fem)
        g, s = None, None
        for _ in range(300):
            cand_g = r.choice(gl)
            cand_s = sf or r.choice(all_sf)
            if normalize(cand_g.name) in ctx.used or (sf is None and normalize(cand_s[2]) in ctx.used):
                continue
            g, s = cand_g, cand_s
            break
        if g is None:
            # Deterministic fallback when random sampling collides on small or crowded AtomSets.
            unused_g = [x for x in gl if normalize(x.name) not in ctx.used]
            g = r.choice(unused_g) if unused_g else r.choice(gl)
        if s is None:
            if sf is not None:
                s = sf
            else:
                unused_s = [x for x in all_sf if normalize(x[2]) not in ctx.used]
                s = r.choice(unused_s) if unused_s else r.choice(all_sf)
        self.given = g.name
        self.stem, self.tag, self.surname = s[0], s[1], s[2]
        ctx.used.add(normalize(self.given))
        if sf is None:
            ctx.used.add(normalize(self.surname))
        if r.random() < 0.04:   # double given name (one GIVENNAME span)
            g2 = [x for x in gl if normalize(x.name) not in ctx.used and x.name != g.name]
            if g2:
                x = r.choice(g2)
                self.given = f"{self.given} {x.name}"
                ctx.used.add(normalize(x.name))
        if fem and r.random() < 0.03 and not family_of:   # double barrelled surname with hyphen
            s2 = [x for x in atoms.surname_forms(True) if normalize(x[2]) not in ctx.used and x[2] != self.surname]
            if s2:
                x = r.choice(s2)
                self.surname = f"{self.surname}-{x[2]}"
                ctx.used.add(normalize(x[2]))
        male_given = atoms.given_by_gender("m") or atoms.given
        fa = [x for x in male_given if normalize(x.name) != normalize(g.name)] or male_given
        self.father = r.choice(fa).name
        ctx.used.add(normalize(self.father))

    # attribute cache
    def a(self, attr, fn):
        return self.cached(attr, fn)

    @property
    def birth(self) -> datetime.date:
        return self.a("birth", lambda r: V.rand_birth(r, TODAY))

    @property
    def fin(self):
        return self.a("fin", V.gen_fin)

    @property
    def idcard(self):
        return self.a("idcard", V.gen_idcard)

    @property
    def passport(self):
        return self.a("passport", V.gen_passport)

    @property
    def voen(self):
        return self.a("voen", lambda r: V.gen_voen(r, "ie"))

    @property
    def bank_code(self):
        return self.a("bank_code", V.gen_bank_code)

    @property
    def iban(self):
        return self.a("iban", lambda r: V.gen_iban(r, self.bank_code))

    @property
    def acct(self):
        return self.a("acct", V.gen_bank_account)

    @property
    def card(self):
        return self.a("card", V.gen_card)

    def phone_parts(self, which=1, land=False):
        return self.a(f"phone{which}{'L' if land else ''}", V.gen_landline if land else V.gen_mobile)

    @property
    def email(self):
        return self.a("email", lambda r: V.gen_email(r, self.given.split()[0], self.surname.split("-")[0]))

    @property
    def plate(self):
        return self.a("plate", V.gen_plate)

    @property
    def addr(self) -> dict:
        def mk(r):
            city = _wchoice(r, _CITIES_OK(self.ctx))
            return build_addr(self.ctx, r, city, person=True)
        return self.a("addr", mk)

    @property
    def birthplace(self):
        return self.a("birthplace", lambda r: _wchoice(r, _CITIES_OK(self.ctx)))


class Org(Entity):
    kind = "org"

    def __init__(self, ctx: Ctx, eid: str, kind: str):
        super().__init__(ctx, eid)
        self.okind = kind
        r = self.r("name")
        self.word = ctx.make_word(r)
        self.slug = V.ascii_fold(self.word)
        self.neg = None
        if kind == "bank":
            self.name = f"{self.word} Bank" + r.choice(["", "", " ASC", " ASC"])
            self.slug += "bank"
        elif kind == "ie":
            self.name = "Fərdi sahibkar"
        else:
            self.name = self._company_name(r)

    def _company_name(self, r) -> str:
        ctx = self.ctx
        legal = V.wchoice(r, LX.LEGAL_FORMS)
        tail = r.choice(LX.ORG_TAILS)
        k = r.random()
        if k < 0.52:
            return f"{self.word} {tail} {legal}"
        if k < 0.67:
            return f"{self.word} {legal}"
        if k < 0.75:
            return f"{self.word}-{tail} {legal}"
        if k < 0.80:
            return f"{self.word} {tail}"
        sn = ctx.surname_base(r)
        self.neg = "org_surname"
        self.slug = V.ascii_fold(sn)
        if k < 0.88:
            return f"{sn} {tail} {legal}"
        if k < 0.94:
            return f"{sn} və Oğulları {legal}"
        return f"{sn} {r.choice(['Ticarət Evi', 'Ailə Müəssisəsi', 'Fondu', 'Mərkəzi'])}"

    @property
    def voen(self):
        return self.cached("voen", lambda r: V.gen_voen(r, "org"))

    @property
    def bank_code(self):
        return self.cached("bank_code", V.gen_bank_code)

    @property
    def iban(self):
        return self.cached("iban", lambda r: V.gen_iban(r, self.bank_code))

    @property
    def corr_iban(self):
        return self.cached("corr_iban", lambda r: V.gen_iban(r, self.bank_code))

    @property
    def acct(self):
        return self.cached("acct", V.gen_bank_account)

    @property
    def email(self):
        return self.cached("email", lambda r: V.gen_org_email(r, self.slug))

    @property
    def addr(self) -> dict:
        return self.cached("addr", lambda r: build_addr(self.ctx, r, _wchoice(r, _CITIES_OK(self.ctx)), person=False))

    @property
    def plate(self):
        return self.cached("plate", V.gen_plate)

    def phone_parts(self, which=1, land: bool | None = None):
        if land is True:
            return self.cached(f"phone{which}L", V.gen_landline)
        if land is False:
            return self.cached(f"phone{which}M", V.gen_mobile)
        return self.cached(f"phone{which}", lambda r: V.gen_landline(r) if r.random() < 0.7 else V.gen_mobile(r))

    @property
    def bic(self):
        code = self.bank_code
        return self.cached("bic", lambda r: f"{code}AZ{r.choice(['22', '2X', '2C'])}")

    @property
    def mfo(self):
        return self.cached("mfo", lambda r: V.digits(r, 6))


def _wchoice(rng, pairs):
    return V.wchoice(rng, pairs)


# --------------------------------------------------------------------------- addresses
def build_addr(ctx: Ctx, r: random.Random, city: str, person: bool) -> dict:
    """Address parts (strings); labels are assigned when rendered."""
    k = r.random()
    atoms = ctx.atoms
    stype = V.wchoice(r, LX.STREET_TYPES)
    if k < 0.14:  # street named after a person (split atoms)
        k2 = r.random()
        if k2 < 0.5:
            sname = ctx.surname_base(r)
        elif k2 < 0.75:
            sname = r.choice(atoms.given).name
        else:
            sname = f"{r.choice(atoms.given_by_gender('m')).name} {ctx.surname_base(r)}"
        person_named = True
    else:
        sname = r.choice(_STREET_WORDS_OK(ctx))
        person_named = False
    street = f"{sname} {stype}"
    kb = r.random()
    if kb < 0.72:
        bldg = str(r.randint(1, 150))
    elif kb < 0.85:
        bldg = f"{r.randint(1, 120)}{r.choice('ABCDEFabcd')}"
    elif kb < 0.95:
        bldg = f"{r.randint(1, 120)}/{r.randint(1, 9)}"
    else:
        bldg = f"{r.randint(1, 60)} {r.choice('ABC')}"
    districts = [d for d in _DISTRICTS_OK(ctx)]
    pat_idxs = range(len(ADDR_PATTERNS)) if person else [i for i, p in enumerate(ADDR_PATTERNS) if "{apt}" not in p]
    return {"city": city, "street": street, "bldg": bldg, "apt": str(r.randint(1, 120)),
            "district": r.choice(districts), "zip": V.gen_postcode(r, city), "pattern": r.choice(list(pat_idxs)),
            "person_named": person_named, "stype": stype}


_cache_ok: WeakKeyDictionary[NameBank, dict[str, list]] = WeakKeyDictionary()


def _bank_lex_cache(ctx: Ctx) -> dict[str, list]:
    entry = _cache_ok.get(ctx.bank)
    if entry is None:
        entry = {
            "sw": ctx.bank.filter_words([w for w in LX.STREET_WORDS])[0],
            "dist": ctx.bank.filter_words(LX.DISTRICTS)[0],
            "city": ctx.bank.filter_words(LX.CITIES)[0],
            "pos": ctx.bank.filter_words(LX.POSITIONS)[0],
        }
        _cache_ok[ctx.bank] = entry
    return entry


def _STREET_WORDS_OK(ctx: Ctx) -> list:
    return _bank_lex_cache(ctx)["sw"]


def _DISTRICTS_OK(ctx: Ctx) -> list:
    return _bank_lex_cache(ctx)["dist"]


def _CITIES_OK(ctx: Ctx) -> list:
    return _bank_lex_cache(ctx)["city"]


def _POSITIONS_OK(ctx: Ctx) -> list:
    return _bank_lex_cache(ctx)["pos"]


# placeholders: {city} {street} {bldg} {apt} {district} {zip}
ADDR_PATTERNS = [
    "{city} şəhəri, {street} {bldg}, mənzil {apt}",
    "{street}, ev {bldg}, {city}",
    "{zip}, {city}, {street} {bldg}",
    "{city} şəhəri, {district} rayonu, {street} {bldg}",
    "{city} ş., {district} r-nu, {street}, {bldg}",
    "{street} {bldg}/{apt}, {city}",
    "ş. {city}, {street}, ev {bldg}, mənz. {apt}",
    "{city} şəh., {street}, {bldg}",
    "{district} rayonu, {street}, {bldg}, {city}, {zip}",
    "{city}, {street} {bldg}",
    "{street} {bldg}, mənzil {apt}, {zip} {city}",
    "{city} şəhəri, {street}, bina {bldg}, mənzil {apt}",
    "{street}, {bldg}, {city}",
    "{zip} {city}, {street} {bldg}",
]
