"""Name-origin probe: does the 29% miss of LocalDoc v4 on dev names depend on WHERE the names come from?

The dev documents use names generated for this project (root + suffix, pool A "docs"). If v4 (R3) detected real names much
better than generated ones, the dev miss rate would be a corpus artifact. The probe fills the same fresh neutral sentences
with person names from three disjoint sources and measures name recall per source:

  CC0    held-out CC0 given names (data/names/az_names_cc0.csv, never used in any document or pool) + a hand-written list of
         real common Azerbaijani surnames (written by the coding model from general knowledge, NOT verified against a register);
  A      pool A "docs" (given names and surname stems of the dev/test documents);
  B      pool B "train2" (reserved for stage-2 training data).

Design (all fixed by the seed, no model is involved in the sampling): the CC0 given names define 90 strata slots (gender x
has-diacritic). Pools A and B are sampled with the SAME strata counts, so a CC0 name and its A and B partner have the same
gender and diacritic status. Instance k (k = 0..179) uses given name number k // 2, surname slot k % 30 (the same slot types
in all sources: 27 -ov/-ev, 2 -li, 1 -zadə) and sentence template k % 12 (the case of the name follows the template). So the
three sources see exactly the same templates and cases, and instance k of one source is paired with instance k of the others.
Surnames and inflection use the project's own helpers (`surname_form`, `inflect`).

Recall of a mention = the redaction spans cover >= 50% of the non-blank characters of the word (the project's COVER_MIN rule;
the word includes its case suffix), any label counts as redaction. CIs: percentile bootstrap, 1000 resamples, seed 20261204, over
given-name clusters (each given name appears in two instances) for given-name / both / any; over surname slots (30) for the surname.

Usage: systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python scripts/05_name_origin_probe.py
"""
import argparse
import csv
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src import redact as R  # noqa: E402
from src.generator import names as N  # noqa: E402
from src.leak import score as S  # noqa: E402
from src.leak import stats as ST  # noqa: E402
from src.leak import trainnames as TN  # noqa: E402
from src.redact.base import union_intervals  # noqa: E402

REPORT = ROOT / "reports" / "04_name_origin_probe.md"
GEN_BEGIN = "<!-- GENERATED:BEGIN (scripts/05_name_origin_probe.py; do not edit by hand) -->"
GEN_END = "<!-- GENERATED:END -->"
SEED = ST.SEED
N_GIVEN, N_SLOTS, N_INST, N_TEMPL = 90, 30, 180, 12     # N_GIVEN and N_INST are reset by build_design (strata matching)

# CC0 given names that are not Azerbaijani names (foreign names, or a surname in the given-name column): excluded.
NOT_AZ = {"Adam", "Alina", "Corc", "Lusiano", "Oleq", "Olqa", "Tatyana", "Raul", "Vasilyev"}
# CC0 given names written in an English/ASCII transliteration instead of the Azerbaijani spelling (kept in the primary set, dropped in the sensitivity run).
TRANSLIT = {"Aygun", "Elchin", "Elshan", "Gunay", "Gunel", "Huseyn", "Ilgar", "Konul", "Mahammad", "Pervin", "Rashad", "Vugar"}
# Hand labels (coding model, general knowledge) of the CC0 given names; the CSV has no gender for most of them. Used for the surname form only.
FEMALE = set("""Afaq Aygun Ayla Aylin Aysel Elnarə Fatima Fəridə Gunay Gunel Gövhər Həbibə Konul Leyla Ləman Lətafət Malak Maryam
Mehriban Nazmiyə Nigar Nilay Nuray Pervin Raya Sevda Sevinj Tamilla Tarana Vusala Zahra Zeynab İnci Şəhla""".split())

# Real common Azerbaijani surnames, written by the coding model (general knowledge, NOT verified against a register). (full masculine form, stem, tag)
# The probe takes the first 27 -ov/-ev entries, then 2 -li and 1 -zadə entry that do not collide with a pool A/B surname form.
HAND_SURNAMES = [
    ("Əliyev", "Əli", "ev"), ("Məmmədov", "Məmməd", "ov"), ("Hüseynov", "Hüseyn", "ov"), ("Həsənov", "Həsən", "ov"),
    ("Quliyev", "Quli", "ev"), ("Əhmədov", "Əhməd", "ov"), ("Vəliyev", "Vəli", "ev"), ("İsmayılov", "İsmayıl", "ov"),
    ("Rəhimov", "Rəhim", "ov"), ("Abdullayev", "Abdulla", "ev"), ("Mustafayev", "Mustafa", "ev"), ("Qasımov", "Qasım", "ov"),
    ("Sultanov", "Sultan", "ov"), ("Cəfərov", "Cəfər", "ov"), ("Əsgərov", "Əsgər", "ov"), ("Mirzəyev", "Mirzə", "ev"),
    ("Hacıyev", "Hacı", "ev"), ("Kərimov", "Kərim", "ov"), ("Bağırov", "Bağır", "ov"), ("Nağıyev", "Nağı", "ev"),
    ("Süleymanov", "Süleyman", "ov"), ("Orucov", "Oruc", "ov"), ("Salmanov", "Salman", "ov"), ("Zeynalov", "Zeynal", "ov"),
    ("Məlikov", "Məlik", "ov"), ("Ağayev", "Ağa", "ev"), ("Mehdiyev", "Mehdi", "ev"), ("Babayev", "Baba", "ev"),
    ("Qurbanov", "Qurban", "ov"), ("Rüstəmov", "Rüstəm", "ov"), ("Rzayev", "Rza", "ev"), ("Nəbiyev", "Nəbi", "ev"),
    ("Əsədov", "Əsəd", "ov"), ("Əzizov", "Əziz", "ov"), ("Xəlilov", "Xəlil", "ov"), ("Cəlilov", "Cəlil", "ov"), ("Dadaşov", "Dadaş", "ov"),
    ("Həmidov", "Həmid", "ov"), ("Heydərov", "Heydər", "ov"), ("Kazımov", "Kazım", "ov"), ("Məcidov", "Məcid", "ov"),
    ("Niftəliyev", "Niftəli", "ev"), ("Qarayev", "Qara", "ev"), ("Şərifov", "Şərif", "ov"), ("İmanov", "İman", "ov"), ("İsayev", "İsa", "ev"),
    ("Vəkilov", "Vəkil", "ov"), ("Əmirov", "Əmir", "ov"), ("Ələkbərov", "Ələkbər", "ov"), ("Balayev", "Bala", "ev"),
    ("Allahverdiyev", "Allahverdi", "ev"),
    ("Məmmədli", "Məmməd", "li"), ("Həsənli", "Həsən", "li"), ("Hüseynli", "Hüseyn", "li"),
    ("Əlizadə", "Əli", "zade"), ("Hüseynzadə", "Hüseyn", "zade"), ("Məmmədzadə", "Məmməd", "zade"),
]
SLOT_CLASSES = ["ovev"] * 27 + ["li"] * 2 + ["zade"]

# (template, case of the name, order: GS = given then surname, SG = surname then given). Written for this probe, not taken from the generator.
TEMPLATES = [
    ("{N} bu həftə yeni layihəyə rəhbərlik etməyə başlayıb.", "nom", "GS"),
    ("Toplantıda {N} təklifi geniş müzakirə olundu.", "gen", "GS"),
    ("Müdir {N} əlavə məzuniyyət vermək barədə qərar qəbul etdi.", "dat", "GS"),
    ("Komissiya dünən {N} dinlədi.", "acc", "GS"),
    ("Bu barədə daha ətraflı məlumat {N} qalıb.", "loc", "GS"),
    ("Sənədin surətini {N} almışam.", "abl", "GS"),
    ("Görüş mart ayının əvvəlində {N} ilə keçiriləcək.", "nom", "GS"),
    ("Dünən axşam {N} mənə zəng edib və yeni cədvəli göndərib.", "nom", "GS"),
    ("Şikayət ərizəsini {N} yazıb və komissiyaya təqdim edib.", "nom", "SG"),
    ("Yoxlama zamanı {N} tərəfindən təqdim olunan hesabat qəbul edildi.", "nom", "SG"),
    ("Siyahıda {N} adı birinci sırada yazılıb.", "gen", "SG"),
    ("Mən {N} yaxşı tanıyıram, çünki illərlə eyni sinifdə oxumuşuq.", "acc", "GS"),
]
SOURCES = ["CC0", "A", "B"]


# ------------------------------------------------------------------------------------------ design
def load_cc0_givens():
    rows = list(csv.DictReader(open(ROOT / "data" / "names" / "az_names_cc0.csv", encoding="utf-8")))
    g = [r["name"] for r in rows if r["type"] == "given" and r["name"] not in NOT_AZ]
    assert len(g) == 90, len(g)
    return g


def pool_forms(pools: dict, key: str) -> set:
    out = set()
    for x in pools["pools"][key]["given"]:
        out |= N.given_forms(x["name"])
    for x in pools["pools"][key]["surname_stems"]:
        out |= N.stem_forms(x["stem"], tuple(x["suffix_tags"]))
    return out


def build_design(seed=SEED):
    global N_GIVEN, N_INST
    pools = json.loads((ROOT / "data" / "synth" / "name_pools.json").read_text(encoding="utf-8"))
    cc0_all = load_cc0_givens()
    gender = {n: ("f" if n in FEMALE else "m") for n in cc0_all}
    rnd = random.Random(seed)
    # pools A and B hold many more diacritic names than the CC0 list (the generator aims at 50/50 on purpose), so some CC0 strata have more names
    # than a pool: every stratum is cut to the smallest of the three sources (random, seeded), so that the sources are matched name by name
    pool_by = {}
    for key in ("docs", "train2"):
        by = defaultdict(list)
        for x in pools["pools"][key]["given"]:
            by[(x["gender"], bool(x["diacritic"]))].append(x)
        pool_by[key] = by
    cc0_by = defaultdict(list)
    for n in cc0_all:
        cc0_by[(gender[n], N.has_diacritic(n))].append(n)
    avail = {st: min(len(v), len(pool_by["docs"][st]), len(pool_by["train2"][st])) for st, v in cc0_by.items()}
    chosen = set()
    for st in sorted(cc0_by):
        chosen |= set(rnd.sample(sorted(cc0_by[st]), avail[st]))
    cc0_g = [n for n in cc0_all if n in chosen]
    cc0_dropped = [n for n in cc0_all if n not in chosen]
    N_GIVEN, N_INST = len(cc0_g), 2 * len(cc0_g)
    strata = [(gender[n], N.has_diacritic(n)) for n in cc0_g]
    given = {"CC0": [{"name": n, "gender": gender[n]} for n in cc0_g]}
    for key, src in (("docs", "A"), ("train2", "B")):
        by = pool_by[key]
        need = Counter(strata)
        pick = {st: rnd.sample(sorted(by[st], key=lambda x: x["name"]), c) for st, c in need.items()}
        cur = Counter()
        seq = []
        for st in strata:
            seq.append(pick[st][cur[st]])
            cur[st] += 1
        given[src] = [{"name": x["name"], "gender": x["gender"]} for x in seq]
    given["_cc0_dropped"] = cc0_dropped
    # --- surname slots
    forms_A, forms_B = pool_forms(pools, "docs"), pool_forms(pools, "train2")
    taken, dropped = [], []
    want = Counter(SLOT_CLASSES)
    got = Counter()
    cls_of = lambda tag: "ovev" if tag in ("ov", "ev") else tag
    for full, stem, tag in HAND_SURNAMES:
        assert N.surname_form(stem, tag, False) == full, (full, N.surname_form(stem, tag, False))
        c = cls_of(tag)
        if got[c] >= want[c]:
            continue
        f = N.stem_forms(stem, (tag,))
        if f & (forms_A | forms_B):
            dropped.append(full)
            continue
        taken.append((stem, tag, c))
        got[c] += 1
    assert got == want, (got, want, dropped)
    order = {c: [t for t in taken if t[2] == c] for c in want}
    pos = Counter()
    slots_cc0 = []
    for c in SLOT_CLASSES:
        slots_cc0.append(order[c][pos[c]])
        pos[c] += 1
    surn = {"CC0": slots_cc0}
    for key, src in (("docs", "A"), ("train2", "B")):
        cand = defaultdict(list)
        for x in pools["pools"][key]["surname_stems"]:
            for tag in x["suffix_tags"]:
                if tag in ("ov", "ev", "li", "zade"):
                    cand[cls_of(tag)].append((x["stem"], tag, cls_of(tag)))
        picked, used = {}, set()
        for c in want:
            lst = sorted({t for t in cand[c] if t[0] not in used})
            picked[c] = rnd.sample(lst, want[c])
            used |= {t[0] for t in picked[c]}
        pos = Counter()
        sl = []
        for c in SLOT_CLASSES:
            sl.append(picked[c][pos[c]])
            pos[c] += 1
        surn[src] = sl
    return pools, given, surn, dropped


def build_instances(given, surn):
    inst = {s: [] for s in SOURCES}
    for src in SOURCES:
        for k in range(N_INST):
            g, (stem, tag, _) = given[src][k // 2], surn[src][k % N_SLOTS]
            tpl, case, order = TEMPLATES[k % N_TEMPL]
            female = g["gender"] == "f"
            sname = N.surname_form(stem, tag, female and tag in ("ov", "ev"))
            gname = g["name"]
            first, second = (gname, sname) if order == "GS" else (sname, gname)
            last = N.inflect(second, case) if case != "nom" else second
            name_txt = f"{first} {last}"
            pre = tpl.index("{N}")
            text = tpl.replace("{N}", name_txt)
            a = pre
            b = a + len(first)
            c0 = b + 1
            c1 = c0 + len(last)
            assert text[a:b] == first and text[c0:c1] == last
            (gs, ge), (ss, se) = ((a, b), (c0, c1)) if order == "GS" else ((c0, c1), (a, b))
            inst[src].append({"k": k, "source": src, "text": text, "given": gname, "surname": sname, "gspan": (gs, ge), "sspan": (ss, se),
                              "case": case, "order": order, "template": k % N_TEMPL, "gender": g["gender"],
                              "diacritic": N.has_diacritic(gname), "cluster": k // 2, "slot": k % N_SLOTS})
    return inst


# ------------------------------------------------------------------------------------------ scoring
def covered(text, spans, a, b, T=S.COVER_MIN):
    cov, tot = S.coverage(text, union_intervals(spans), a, b)
    return tot > 0 and cov / tot >= T


def score(inst, spans_by_sys):
    """{system: {source: dict of boolean arrays given/surname/both/any}}"""
    out = {}
    for name, per_text in spans_by_sys.items():
        out[name] = {}
        for src in SOURCES:
            g, s = [], []
            for it in inst[src]:
                sp = per_text[it["text"]]
                g.append(covered(it["text"], sp, *it["gspan"]))
                s.append(covered(it["text"], sp, *it["sspan"]))
            g, s = np.array(g), np.array(s)
            out[name][src] = {"given": g, "surname": s, "both": g & s, "any": g | s}
    return out


def unit_sums(vals, units, n_units, mask=None):
    v = vals.astype(float) if mask is None else (vals & mask).astype(float)
    d = np.ones(len(vals)) if mask is None else mask.astype(float)
    return np.bincount(units, weights=v, minlength=n_units), np.bincount(units, weights=d, minlength=n_units)


class Boot:
    def __init__(self):
        self.idx = {n: ST.boot_indices(n) for n in (N_GIVEN, N_SLOTS)}
        self.cl = np.array([k // 2 for k in range(N_INST)])
        self.sl = np.array([k % N_SLOTS for k in range(N_INST)])

    def units(self, metric):
        return (self.sl, N_SLOTS) if metric == "surname" else (self.cl, N_GIVEN)

    def rate(self, vals, metric, mask=None):
        u, n = self.units(metric)
        nu, de = unit_sums(vals, u, n, mask)
        p, lo, hi, tot = ST.ratio_ci(nu, de, self.idx[n])
        return p, lo, hi, tot

    def diff(self, v1, v2, metric, mask=None):
        u, n = self.units(metric)
        a, b = unit_sums(v1, u, n, mask), unit_sums(v2, u, n, mask)
        return ST.paired_diff_ci(a[0], a[1], b[0], b[1], self.idx[n])


def fr(p, lo, hi, n):
    return f"{100 * p:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}] (n={n})"


def fd(d, lo, hi):
    return ST.fmt_diff(d, lo, hi, digits=1)


# ------------------------------------------------------------------------------------------ report
def design_table(inst, given, surn, dropped, seen):
    rows = []
    for src in SOURCES:
        its = inst[src]
        gs = given[src]
        rows.append([src, len(its), len({g["name"] for g in gs}), sum(N.has_diacritic(g["name"]) for g in gs), sum(g["gender"] == "f" for g in gs),
                     len({(s[0], s[1]) for s in surn[src]}), Counter(i["order"] for i in its)["SG"],
                     (sum(TN.is_seen(g["name"], seen) for g in gs) if seen is not None else "not measured")])
    return RPmd(["source", "instances", "distinct given names", "with a diacritic letter", "female", "surname slots", "surname-first instances",
                 "given names seen as PER in az-ner training data"], rows)


def RPmd(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def build_report(inst, given, surn, dropped, res, seen, info):
    B = Boot()
    systems = list(res)
    parts = []
    parts.append("### 1. Design and checks\n\n" + design_table(inst, given, surn, dropped, seen)
                 + f"\n\nSeed {SEED}; {N_INST} instances per source, {N_TEMPL} templates ({N_INST // N_TEMPL} or {N_INST // N_TEMPL + 1} instances each), {N_GIVEN} given names x 2 instances, {N_SLOTS} surname slots "
                   f"(27 -ov/-ev, 2 -li, 1 -zadə). CC0 given names: the 90 entries of `data/names/az_names_cc0.csv` of type `given` that are not "
                   f"foreign (excluded: {', '.join(sorted(NOT_AZ))}); pools A and B have fewer non-diacritic names than the CC0 list, so every (gender, diacritic) stratum was cut to the "
                   f"smallest of the three sources by a seeded random draw, which removed {len(given['_cc0_dropped'])} CC0 names ({', '.join(given['_cc0_dropped'])}) and left {N_GIVEN}. "
                   f"{len([n for n in given['CC0'] if n['name'] in TRANSLIT])} of the remaining CC0 names are English/ASCII transliterations "
                   f"({', '.join(n['name'] for n in given['CC0'] if n['name'] in TRANSLIT)}), kept in the primary set and removed in the sensitivity table. The CC0 surnames are the coding model's hand-written list "
                   f"(first {N_SLOTS} usable of {len(HAND_SURNAMES)} candidates; written from general knowledge, not verified against a register; "
                   f"candidates dropped because a form collides with a pool A or B surname form: {', '.join(dropped) if dropped else 'none'}).")
    # disjointness
    nrm = {s: {N.normalize(g["name"]) for g in given[s]} for s in SOURCES}
    stem_n = {s: {N.normalize(x[0]) for x in surn[s]} for s in SOURCES}
    parts.append("Disjointness of the sampled atoms after `normalize` (ASCII + case fold): given names CC0 & A = %d, CC0 & B = %d, A & B = %d; surname stems CC0 & A = %d, "
                 "CC0 & B = %d, A & B = %d." % (len(nrm["CC0"] & nrm["A"]), len(nrm["CC0"] & nrm["B"]), len(nrm["A"] & nrm["B"]),
                                                 len(stem_n["CC0"] & stem_n["A"]), len(stem_n["CC0"] & stem_n["B"]), len(stem_n["A"] & stem_n["B"])))
    parts.append("Templates (name slot `{N}`; case of the name; order):\n\n" + "\n".join(f"{i + 1}. {t} [{c}, {o}]" for i, (t, c, o) in enumerate(TEMPLATES)))
    parts.append("Example instances (k = 0, 1, 8 of each source):\n\n" + "\n".join(f"* {s}: {inst[s][k]['text']}" for s in SOURCES for k in (0, 1, 8)))

    # recall per source
    rows = []
    for name in systems:
        for src in SOURCES:
            r = res[name][src]
            rows.append([name, src] + [fr(*B.rate(r[m], m)) for m in ("given", "surname", "both", "any")])
    parts.append("### 2. Recall per source\n\nShare of name mentions whose redaction covers >= 50% of the word, % [95% CI] (n = instances). Given name / both / any: bootstrap over the "
                 f"{N_GIVEN} given-name clusters; surname: over the {N_SLOTS} surname slots.\n\n"
                 + RPmd(["system", "source", "given name", "surname", "both", "at least one"], rows))

    # paired differences
    rows = []
    for name in systems:
        for a, b in (("CC0", "A"), ("CC0", "B"), ("B", "A")):
            ra, rb = res[name][a], res[name][b]
            rows.append([name, f"{a} - {b}"] + [fd(*B.diff(ra[m], rb[m], m)) for m in ("given", "surname", "both", "any")])
    parts.append("### 3. Paired differences between sources (recall, percentage points)\n\nInstance k of one source is paired with instance k of the other "
                 "(same template, case, gender and diacritic stratum, same surname slot type); the bootstrap resamples the paired units. A positive CC0 - A means real names are "
                 "recalled better than the project's generated names.\n\n"
                 + RPmd(["system", "contrast", "given name", "surname", "both", "at least one"], rows))

    # sensitivity: drop transliterated CC0 givens and their partners
    keep = np.array([given["CC0"][k // 2]["name"] not in TRANSLIT for k in range(N_INST)])
    rows = []
    for name in systems:
        for src in SOURCES:
            r = res[name][src]
            rows.append([name, src, int(keep.sum())] + [fr(*B.rate(r[m], m, keep)) for m in ("given", "both")])
        d = B.diff(res[name]["CC0"]["given"], res[name]["A"]["given"], "given", keep)
        rows.append([name, "CC0 - A (given name)", int(keep.sum()), fd(*d), ""])
    parts.append("### 4. Sensitivity: CC0 without the transliterated spellings\n\nThe same instances minus the pairs whose CC0 given name is an ASCII transliteration "
                 "(the A and B partners of those pairs are dropped as well).\n\n" + RPmd(["system", "source", "instances", "given name", "both"], rows))

    # by case type
    nom = np.array([i["case"] == "nom" for i in inst["A"]])
    rows = []
    for name in systems:
        for src in SOURCES:
            r = res[name][src]
            rows.append([name, src, fr(*B.rate(r["given"], "given", nom)), fr(*B.rate(r["given"], "given", ~nom))])
    parts.append("### 5. Given-name recall: nominative vs case-inflected name\n\n" + RPmd(["system", "source", "nominative (n instances = %d)" % int(nom.sum()),
                                                                                              "inflected (n instances = %d)" % int((~nom).sum())], rows))
    so = np.array([i["order"] == "SG" for i in inst["A"]])
    rows = []
    for name in systems:
        for src in SOURCES:
            r = res[name][src]
            rows.append([name, src, fr(*B.rate(r["both"], "given", ~so)), fr(*B.rate(r["both"], "given", so))])
    parts.append("### 6. Both names redacted: given-name-first vs surname-first order\n\n" + RPmd(["system", "source", "given first", "surname first"], rows))

    # seen in training (R2 only meaningful)
    if seen is not None:
        rows = []
        for name in ("R2",):
            for src in SOURCES:
                sn = np.array([TN.is_seen(i["given"], seen) for i in inst[src]])
                r = res[name][src]
                rows.append([name, src, int(sn.sum()), fr(*B.rate(r["given"], "given", sn)) if sn.sum() else "n/a",
                             int((~sn).sum()), fr(*B.rate(r["given"], "given", ~sn)) if (~sn).sum() else "n/a"])
        parts.append("### 7. Given-name recall by whether the exact name token occurs as PER in az-ner's training file\n\n"
                     "R2 only (R3 was trained on other data). Instances, not names. A bootstrap CI of 100% [100, 100] is degenerate: no instance of the row failed.\n\n"
                     + RPmd(["system", "source", "seen: instances", "seen: recall", "not seen: instances", "not seen: recall"], rows))
    else:
        parts.append("### 7. Seen in az-ner's training data\n\nnot measured (training file not found)")
    parts.append("### 8. Run\n\n" + info)
    return "\n\n".join(parts)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default=None)
    ap.add_argument("--azner-model", default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    pools, given, surn, dropped = build_design()
    inst = build_instances(given, surn)
    texts = sorted({i["text"] for s in SOURCES for i in inst[s]})
    reds = R.build(["R3", "R2"], device=a.device, azner_model_dir=a.azner_model)
    spans = {}
    for name in ("R3", "R2"):
        sp = reds[name].redact_many(texts)
        spans[name] = dict(zip(texts, sp))
    spans["R2 + R3 (union, analysis)"] = {t: spans["R2"][t] + spans["R3"][t] for t in texts}
    order = ["R3", "R2", "R2 + R3 (union, analysis)"]
    res = score(inst, {k: spans[k] for k in order})
    seen = TN.seen_per_tokens()
    info = (f"{len(texts)} distinct sentences ({N_INST} per source), run time {time.time() - t0:.0f}s including model loading; v4 = LocalDoc/pii-ner-azerbaijani-v4 with its "
            f"post-processing (all labels count as redaction), R2 = az-ner PER spans (sentence segmentation, fp16 GPU). `scripts/05_name_origin_probe.py`.")
    block = GEN_BEGIN + "\n\n" + build_report(inst, given, surn, dropped, res, seen, info) + "\n\n" + GEN_END
    # export every instance for inspection
    out_dir = ROOT / "data" / "leak" / "azner"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "probe_instances.jsonl").open("w", encoding="utf-8") as f:
        for s in SOURCES:
            for it in inst[s]:
                rec = {k: v for k, v in it.items()}
                for name in order:
                    rec[f"{name}_given"] = bool(res[name][s]["given"][it["k"]])
                    rec[f"{name}_surname"] = bool(res[name][s]["surname"][it["k"]])
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if REPORT.exists() and GEN_BEGIN in REPORT.read_text(encoding="utf-8"):
        old = REPORT.read_text(encoding="utf-8")
        head, rest = old.split(GEN_BEGIN, 1)
        tail = rest.split(GEN_END, 1)[1] if GEN_END in rest else ""
        REPORT.write_text(head + block + tail, encoding="utf-8")
    else:
        REPORT.write_text("# 04 name-origin probe\n\n(preface: to be written)\n\n" + block + "\n", encoding="utf-8")
    print(f"report: {REPORT}")


if __name__ == "__main__":
    main()
