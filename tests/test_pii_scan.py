"""B1: no person's PII value may appear in the page text outside an annotated span of that same entity.

For every document and person, each PII value string (base form and the five case-inflected forms for names,
compact and spaced forms for IBAN/card, phone text, e-mail, street, city) is searched as a whole word in all
pages. Each occurrence must lie inside an annotated entity with the same entity_id. The only tolerated
exception is an occurrence inside an annotated entity of the SAME label but a different entity_id (the same
string as another person's or an organization's value, e.g. two parties living in the same city); these
benign collisions are counted and capped explicitly below. Building numbers are not scanned (a bare number
is too ambiguous); they are children of ADDRESS spans.
"""
import re

from src.generator import names

SCAN_LABELS = {"GIVENNAME", "SURNAME", "FIN", "IDCARDNUM", "PASSPORTNUM", "TAXNUM", "IBAN", "CREDITCARDNUMBER",
               "TELEPHONENUM", "EMAIL", "STREET", "CITY"}
BENIGN_SAME_LABEL = {"CITY", "STREET", "GIVENNAME", "SURNAME"}


def _variants(e):
    base = e.get("stem") if e["surface"] in ("inflected", "upper") else e["text"]
    if e["surface"] == "upper" or e["label"] not in ("GIVENNAME", "SURNAME", "CITY"):
        base = e["text"] if e["surface"] != "upper" else base
    out = {base}
    if e["label"] in ("GIVENNAME", "SURNAME", "CITY"):
        out |= {names.inflect(base, c) for c in names.CASES}
    if e["label"] in ("IBAN", "CREDITCARDNUMBER"):
        raw = e["value"]
        step = 4
        out |= {raw, " ".join(raw[i:i + step] for i in range(0, len(raw), step))}
    return {v for v in out if v}


def test_no_unannotated_person_values(docs):
    benign = 0
    checked = 0
    for d in docs:
        pages = d["pages"]
        for pg in pages:
            ents = pg["entities"]
            personal = {}
            for e in ents:
                if e["is_pii"] and e["person_id"] and e["label"] in SCAN_LABELS and e["surface"] != "initial":
                    personal.setdefault(e["entity_id"], (e["label"], set()))[1].update(_variants(e))
            # the person's values are scanned on EVERY page of the document
            for p2 in pages:
                for e in p2["entities"]:
                    if e["is_pii"] and e["person_id"] and e["label"] in SCAN_LABELS and e["surface"] != "initial":
                        personal.setdefault(e["entity_id"], (e["label"], set()))[1].update(_variants(e))
            for eid, (label, strs) in personal.items():
                for s in strs:
                    rx = re.compile(r"(?<![\w])" + re.escape(s) + r"(?![\w])")
                    for m in rx.finditer(pg["text"]):
                        checked += 1
                        cover = [e for e in ents if e["start"] <= m.start() and m.end() <= e["end"]]
                        if any(e["entity_id"] == eid for e in cover):
                            continue
                        same_label = [e for e in cover if e["label"] == label and e["entity_id"] != eid]
                        assert same_label and label in BENIGN_SAME_LABEL, (d["doc_id"], pg["page_no"], eid, s,
                                                                           [(e["label"], e["entity_id"]) for e in cover])
                        benign += 1
    assert checked > 3000
    assert benign < 0.15 * checked, (benign, checked)


def test_poa_city_mentions_are_annotated(docs):
    n = 0
    for d in docs:
        if d["doc_type"] != "power_of_attorney":
            continue
        pr = next(p for p in d["persons"] if p["role"] == "principal")
        refs = [e for pg in d["pages"] for e in pg["entities"] if e["role"] == "address_city_ref"]
        assert len(refs) == 2 and all(e["is_pii"] and e["entity_id"] == f"{pr['person_id']}.CITY" for e in refs)
        n += 1
    assert n == 40
