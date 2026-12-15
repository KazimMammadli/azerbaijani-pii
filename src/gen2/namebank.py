"""Pool-B name atoms, the train/val atom split and the forbidden-form sets.

Only pool B ("train2" of data/synth/name_pools.json) may feed training data. Pool B atoms are split into a train
part and a val part by name atom (normalised form); both given names and surname stems are split, the two parts
have disjoint normalised inflected-form sets. Held-out CC0 names and pool A ("docs") are never used; their
inflected forms form `forbidden`, which every sample is verified against.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from ..generator import names as N
from . import values as V

ROOT = Path(__file__).resolve().parents[2]
POOLS_JSON = ROOT / "data" / "synth" / "name_pools.json"
CC0_CSV = ROOT / "data" / "names" / "az_names_cc0.csv"
VAL_SALT = "az-rag-gen2-val-split-v1:"
POOL_ID = "train2"

AZ_LOWER_MAP = str.maketrans({"İ": "i", "I": "ı"})


def az_lower(s: str) -> str:
    return s.translate(AZ_LOWER_MAP).lower()


az_upper = N.az_upper
normalize = N.normalize


@dataclass(frozen=True)
class Given:
    name: str
    gender: str


@dataclass(frozen=True)
class Stem:
    stem: str
    tags: tuple


@dataclass
class AtomSet:
    """Given names and surname stems usable in one split."""
    given: list
    stems: list
    forms: set = field(default_factory=set)

    def given_by_gender(self, g: str):
        return [x for x in self.given if x.gender == g]

    def surname_forms(self, female: bool):
        """[(Stem, tag, text)] valid for the gender (ov/ev have a female form, the other tags are shared)."""
        out = []
        for st in self.stems:
            for tag in st.tags:
                if tag in ("ov", "ev"):
                    out.append((st, tag, N.surname_form(st.stem, tag, female)))
                else:
                    out.append((st, tag, N.surname_form(st.stem, tag, False)))
        return out

    def atoms(self) -> set:
        return {normalize(x.name) for x in self.given} | {normalize(x.stem) for x in self.stems}


def _hash(atom: str) -> str:
    return hashlib.sha256((VAL_SALT + atom).encode()).hexdigest()


def _given_all_forms(name: str) -> set[str]:
    out = set(N.given_forms(name))
    for sch in ("intl", "ru"):
        out |= N.given_forms(V.translit(name, sch))
    return out


def _stem_all_forms(stem: str, tags: tuple) -> set[str]:
    out = set(N.stem_forms(stem, tags))
    for tag in tags:
        fems = (False, True) if tag in ("ov", "ev") else (False,)
        for fem in fems:
            sf = N.surname_form(stem, tag, fem)
            for sch in ("intl", "ru"):
                out |= N.forms_of_word(V.translit(sf, sch))
    return out


class NameBank:
    def __init__(self, pools_json: Path | str = POOLS_JSON, cc0_csv: Path | str = CC0_CSV, val_frac: float = 0.15):
        d = json.loads(Path(pools_json).read_text(encoding="utf-8"))
        b, a = d["pools"][POOL_ID], d["pools"]["docs"]
        held = N.load_heldout(cc0_csv)
        heldout_forms = set(held["forms"])
        with open(cc0_csv, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                raw = r["name"].strip()
                if r["type"] == "given":
                    heldout_forms |= _given_all_forms(raw)
                else:
                    for sch in ("intl", "ru"):
                        heldout_forms |= N.forms_of_word(V.translit(raw, sch))
        self.heldout_forms = heldout_forms
        forms_a = set()
        for x in a["given"]:
            forms_a |= _given_all_forms(x["name"])
        for x in a["surname_stems"]:
            forms_a |= _stem_all_forms(x["stem"], tuple(x["suffix_tags"]))
        self.pool_a_forms = forms_a
        self.forbidden = self.heldout_forms | forms_a
        # Drop any Pool B atom whose native or transliterated (intl/ru) forms collide with held-out CC0 or Pool A.
        raw_given_b = [Given(x["name"], x["gender"]) for x in b["given"]]
        raw_stems_b = [Stem(x["stem"], tuple(x["suffix_tags"])) for x in b["surname_stems"]]
        self.dropped_translit = [
            g.name for g in raw_given_b if _given_all_forms(g.name) & self.forbidden
        ] + [
            s.stem for s in raw_stems_b if _stem_all_forms(s.stem, s.tags) & self.forbidden
        ]
        given_b = [g for g in raw_given_b if not (_given_all_forms(g.name) & self.forbidden)]
        stems_b = [s for s in raw_stems_b if not (_stem_all_forms(s.stem, s.tags) & self.forbidden)]
        self.pool_b_given, self.pool_b_stems = given_b, stems_b
        # --- train/val atom split (stratified: given by (gender, diacritic), stems by diacritic)
        assigned: dict = {}
        groups: dict = {}
        for g in given_b:
            groups.setdefault(("g", g.gender, N.has_diacritic(g.name)), []).append(normalize(g.name))
        for s in stems_b:
            groups.setdefault(("s", N.has_diacritic(s.stem)), []).append(normalize(s.stem))
        for key in sorted(groups, key=str):
            atoms = sorted({x for x in groups[key] if x not in assigned}, key=_hash)
            n_val = max(1, round(val_frac * len(atoms)))
            for i, at in enumerate(atoms):
                assigned[at] = "val" if i < n_val else "train"
        tr = AtomSet([g for g in given_b if assigned[normalize(g.name)] == "train"],
                     [s for s in stems_b if assigned[normalize(s.stem)] == "train"])
        va = AtomSet([g for g in given_b if assigned[normalize(g.name)] == "val"],
                     [s for s in stems_b if assigned[normalize(s.stem)] == "val"])
        tr.forms, va.forms = self._forms(tr), self._forms(va)
        # inflected-form collisions between the parts (e.g. two stems giving the same surname): drop from val
        coll = tr.forms & va.forms
        self.dropped_val = []
        if coll:
            va.given = [g for g in va.given if not (_given_all_forms(g.name) & coll)]
            va.stems = [s for s in va.stems if not (_stem_all_forms(s.stem, s.tags) & coll)]
            self.dropped_val = sorted(coll)
            va.forms = self._forms(va)
        self.parts = {"train": tr, "val": va}
        self.b_forms = tr.forms | va.forms

    @staticmethod
    def _forms(a: AtomSet) -> set:
        out = set()
        for g in a.given:
            out |= _given_all_forms(g.name)
        for s in a.stems:
            out |= _stem_all_forms(s.stem, s.tags)
        return out

    def part(self, name: str) -> AtomSet:
        return self.parts[name]

    def collides_forbidden(self, word: str) -> bool:
        return normalize(word) in self.forbidden

    def clean_word(self, word: str) -> bool:
        """True if no token of `word` is a forbidden name form."""
        import re
        return not any(normalize(t) in self.forbidden for t in re.findall(r"[^\W\d_]+", word, re.U))

    def filter_words(self, words):
        """Split a word list into (kept, dropped) by the forbidden-form rule."""
        kept, dropped = [], []
        for w in words:
            (kept if self.clean_word(w if isinstance(w, str) else w[0]) else dropped).append(w)
        return kept, dropped
