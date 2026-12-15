"""Fetch Azerbaijani given names / surnames from Wikidata (CC0) via SPARQL, with az labels."""
import csv, json, urllib.parse, urllib.request

Q = {
 "given": """SELECT ?item ?l ?g WHERE {
  { ?item wdt:P31 wd:Q202444 } UNION { ?item wdt:P31 wd:Q12308941 } UNION { ?item wdt:P31 wd:Q11879590 }
  ?item wdt:P407 wd:Q9292 .
  ?item rdfs:label ?l FILTER(lang(?l)="az")
  OPTIONAL { ?item wdt:P31 ?g } }""",
 "surname": """SELECT ?item ?l WHERE {
  ?item wdt:P31 wd:Q101352 . ?item wdt:P407 wd:Q9292 .
  ?item rdfs:label ?l FILTER(lang(?l)="az") }""",
}
G = {"Q12308941": "male", "Q11879590": "female"}
def run(q):
    url = "https://query.wikidata.org/sparql?format=json&query=" + urllib.parse.quote(q)
    req = urllib.request.Request(url, headers={"User-Agent": "az-rag-tooling-check/0.1 (research)"})
    return json.load(urllib.request.urlopen(req, timeout=90))["results"]["bindings"]
rows = {}
for typ, q in Q.items():
    for b in run(q):
        name = b["l"]["value"].strip()
        g = G.get(b.get("g", {}).get("value", "").rsplit("/", 1)[-1], "")
        key = (name, typ)
        rows[key] = rows.get(key) or g
        if g: rows[key] = g
with open("data/names/wikidata_az.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["name", "type", "gender_if_known", "source"])
    for (n, t), g in sorted(rows.items()):
        w.writerow([n, t, g, "wikidata"])
print(len(rows))
