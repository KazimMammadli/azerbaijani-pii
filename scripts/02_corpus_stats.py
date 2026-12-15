#!/usr/bin/env python
"""Print corpus statistics as markdown (all numbers measured from data/synth)."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.generator import names  # noqa: E402

D = Path(sys.argv[1] if len(sys.argv) > 1 else "data/synth")
m = json.loads((D / "manifest.json").read_text(encoding="utf-8"))
docs = [json.loads((D / "docs" / f"{e['doc_id']}.json").read_text(encoding="utf-8")) for e in m["docs"]]

print(f"docs={len(docs)} pages={m['n_pages']} entities={sum(e['n_entities'] for e in m['docs'])}")
print("\n### docs / pages / entities by doc_type x split")
agg = defaultdict(lambda: [0, 0, 0])
for d in docs:
    for key in ((d["doc_type"], d["split"]), (d["doc_type"], "all"), ("ALL", d["split"]), ("ALL", "all")):
        a = agg[key]
        a[0] += 1
        a[1] += len(d["pages"])
        a[2] += sum(len(p["entities"]) for p in d["pages"])
print("| doc_type | split | docs | pages | entities |\n|---|---|---|---|---|")
for k in sorted(agg, key=lambda k: (k[0] == "ALL", k[0], k[1])):
    print(f"| {k[0]} | {k[1]} | {agg[k][0]} | {agg[k][1]} | {agg[k][2]} |")

print("\n### pages per document")
print(sorted(Counter((d["doc_type"], len(d["pages"])) for d in docs).items()))

print("\n### entity mentions per label (PII / distractor), by split")
c = defaultdict(Counter)
for d in docs:
    for p in d["pages"]:
        for e in p["entities"]:
            c[(e["label"], "pii" if e["is_pii"] else "distractor")][d["split"]] += 1
print("| label | kind | group | dev | test | total |\n|---|---|---|---|---|---|")
grp = {}
for d in docs:
    for p in d["pages"]:
        for e in p["entities"]:
            grp[(e["label"], "pii" if e["is_pii"] else "distractor")] = e["group"]
for k in sorted(c, key=lambda k: (k[1], k[0])):
    print(f"| {k[0]} | {k[1]} | {grp[k]} | {c[k]['dev']} | {c[k]['test']} | {c[k]['dev'] + c[k]['test']} |")
tot = Counter()
for k, v in c.items():
    for s, n in v.items():
        tot[(k[1], s)] += n
print("\nPII mentions: dev", tot[("pii", "dev")], "test", tot[("pii", "test")],
      "| distractor mentions: dev", tot[("distractor", "dev")], "test", tot[("distractor", "test")])

print("\n### name entities by role/surface (mentions)")
rc = Counter()
for d in docs:
    for p in d["pages"]:
        for e in p["entities"]:
            if e["label"] in ("GIVENNAME", "SURNAME", "PATRONYMIC"):
                rc[(e["label"], e["role"], e["surface"])] += 1
for k, v in sorted(rc.items()):
    print(f"- {k}: {v}")
print("\n### surface forms (mentions)")
sf = Counter()
for d in docs:
    for p in d["pages"]:
        for e in p["entities"]:
            sf[(e["label"], e["surface"], e.get("case"))] += 1
for k, v in sorted(((k, v) for k, v in sf.items() if k[1] != "base"), key=lambda kv: str(kv[0])):
    print(f"- {k[0]} {k[1]} {k[2]}: {v}")

print("\n### diacritic balance (target 50%; has_diacritic is computed on name text only)")
print("person-level = persons whose given name or surname has a diacritic; mention-level = base-form given-name and surname mentions")
gmap = {(d["doc_id"], p["person_id"]): p["gender"] for d in docs for p in d["persons"]}
print("| split | gender | persons | person share | base mentions | mention share | all name mentions (any form, no initials) | share |\n|---|---|---|---|---|---|---|---|")
for sp in ("dev", "test"):
    for g in ("m", "f", "all"):
        ps = [p for d in docs if d["split"] == sp for p in d["persons"] if g in ("all", p["gender"])]
        base, anyf = [], []
        for d in docs:
            if d["split"] != sp:
                continue
            for pg in d["pages"]:
                for e in pg["entities"]:
                    if e["label"] in ("GIVENNAME", "SURNAME") and e["role"] in ("given", "surname") and (g == "all" or gmap[(d["doc_id"], e["person_id"])] == g):
                        anyf.append(e["has_diacritic"])
                        if e["surface"] == "base":
                            base.append(e["has_diacritic"])
        print(f"| {sp} | {g} | {len(ps)} | {sum(p['has_diacritic'] for p in ps) / len(ps):.4f} | {len(base)} | {sum(base) / len(base):.4f} | {len(anyf)} | {sum(anyf) / len(anyf):.4f} |")
for sp in ("dev", "test"):
    ps = [p for d in docs if d["split"] == sp for p in d["persons"]]
    nm = Counter((p["given_name"], p["surname"]) for p in ps)
    print(f"- {sp}: distinct given={len({p['given_name'] for p in ps})}, distinct surnames={len({p['surname'] for p in ps})}, repeated full names={sum(1 for v in nm.values() if v > 1)}, "
          f"diacritic in given={sum(p['diacritic_in_given'] for p in ps)}, in surname={sum(p['diacritic_in_surname'] for p in ps)}")
pat = [e for d in docs for pg in d["pages"] for e in pg["entities"] if e["label"] == "PATRONYMIC"]
print(f"- patronymic mentions with a diacritic in the father's name: {sum(e['has_diacritic'] for e in pat)} of {len(pat)}")
letters = Counter(ch for d in docs for pg in d["pages"] for e in pg["entities"] if e["label"] in ("GIVENNAME", "SURNAME") for ch in (e.get("stem") or e["text"]) if ch in "əığşçöüƏİĞŞÇÖÜ")
print("- diacritic letters in name bases (given names incl. fathers' names, surnames; case suffixes and oğlu/qızı not counted):", dict(sorted(letters.items())))
print("- uppercase Ğ in any name entity:", letters.get("Ğ", 0))

top = Counter()
for d in docs:
    for pg in d["pages"]:
        for e in pg["entities"]:
            if e["parent"] is None and e["is_pii"]:
                top[(d["split"], "initial" if e["label"] == "GIVENNAME_INITIAL" else "pii")] += 1
print("\n### top-level PII mentions (the scoring unit; initials separate)")
print({k: v for k, v in sorted(top.items())})
print("\n### persons by role")
print(sorted(Counter((p["role"]) for d in docs for p in d["persons"]).items()))

print("\n### facts per doc (min/mean/max) and fact names by type")
for dt in sorted({d["doc_type"] for d in docs}):
    ns = [len(d["facts"]) for d in docs if d["doc_type"] == dt]
    nm = sorted({n for d in docs if d["doc_type"] == dt for n in d["facts"]})
    print(f"- {dt}: min {min(ns)} mean {sum(ns) / len(ns):.2f} max {max(ns)}; names: {', '.join(nm)}")

print("\n### templates used (docs per template_id, dev/test)")
tc = Counter((d["template_id"], d["split"]) for d in docs)
print(sorted(tc.items()))

pools = json.loads((D / "name_pools.json").read_text(encoding="utf-8"))
print("\n### name pools")
for p in ("docs", "train2"):
    g, s = pools["pools"][p]["given"], pools["pools"][p]["surname_stems"]
    print(f"- {p}: given={len(g)} (m={sum(x['gender'] == 'm' for x in g)}, f={sum(x['gender'] == 'f' for x in g)}, "
          f"diacritic={sum(x['diacritic'] for x in g)}), surname stems={len(s)} (diacritic stem={sum(x['diacritic_stem'] for x in s)})")
dr = pools["dropped"]
print(f"- dropped: non-native orthography {len(dr['non_native'])}; collision with CC0 forms or document vocabulary {len(dr['collision_cc0_or_vocab'])}; "
      f"collision between pools (docs pool side) {len(dr['collision_between_pools'])}; held-out CC0 atoms: {pools['heldout_cc0_atoms']}")
for p in ("docs", "train2"):
    g = pools["pools"][p]["given"]
    print(f"  {p} given by (gender, diacritic): " + ", ".join(
        f"{k}={sum(1 for x in g if (x['gender'], x['diacritic']) == k)}" for k in (("m", True), ("m", False), ("f", True), ("f", False))))
used_g = {p["given_name"] for d in docs for p in d["persons"]}
used_s = {p["surname_stem"] for d in docs for p in d["persons"]}
print(f"- used in documents: distinct given={len(used_g)}, distinct surname stems={len(used_s)}")
print("\npdf_check:", m["pdf_check"])
print("fonts:", {k: (v["missing"], v["schwa_distinct_from_o_e"]) for k, v in m["fonts"].items()})
print("frozen_test_sha256:", m["frozen_test_sha256"], "docs_sha256:", m["docs_sha256"])
