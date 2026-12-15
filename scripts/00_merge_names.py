"""Merge Wikidata (CC0) names already fetched with the AZ rows of sigpwned/popular-names-by-country-dataset (CC0)."""
import csv, urllib.request, io
BASE = "https://raw.githubusercontent.com/sigpwned/popular-names-by-country-dataset/main/"
rows = {(r["name"], r["type"]): r for r in csv.DictReader(open("data/names/wikidata_az.csv"))}
for fn, typ in [("common-forenames-by-country.csv", "given"), ("common-surnames-by-country.csv", "surname")]:
    txt = urllib.request.urlopen(BASE + fn).read().decode("utf-8-sig")
    for r in csv.DictReader(io.StringIO(txt)):
        if r["Country"] != "AZ": continue
        n = r["Localized Name"].strip()
        g = {"M": "male", "F": "female"}.get(r.get("Gender", ""), "")
        rows.setdefault((n, typ), {"name": n, "type": typ, "gender_if_known": g, "source": "sigpwned-popular-names-cc0"})
D = set("əıığşçöüƏİĞŞÇÖÜ")
with open("data/names/az_names_cc0.csv", "w", newline="") as f:
    w = csv.DictWriter(f, ["name", "type", "gender_if_known", "source"]); w.writeheader()
    for k in sorted(rows): w.writerow(rows[k])
for t in ("given", "surname"):
    ns = [k[0] for k in rows if k[1] == t]
    dia = [n for n in ns if set(n) & set("əığşçöüƏĞŞÇÖÜİ")]
    print(t, len(ns), "with diacritic:", len(dia), f"{len(dia)/max(1,len(ns)):.0%}")
