import pytest
import datetime
import re
from collections import Counter

from src.common import gt
from src.generator import build as B
from src.generator import pii, render
from src.generator.content import DOC_TYPES
from src.generator.lexicon import BRAND_BLOCKLIST

ENT_FIELDS = {"label", "entity_id", "is_pii", "group", "kind", "role", "person_id", "surface", "mention_id", "text",
              "start", "end", "parent", "top_level"}
TODAY = datetime.date(2026, 12, 3)


def all_entities(docs):
    for d in docs:
        for pg in d["pages"]:
            for e in pg["entities"]:
                yield d, pg, e


def test_entity_offsets_reproduce_text_for_all_docs(docs):
    n = 0
    for d, pg, e in all_entities(docs):
        assert pg["text"][e["start"]:e["end"]] == e["text"], (d["doc_id"], e["mention_id"])
        n += 1
    assert n > 1000
    for d in docs:
        for pg in d["pages"]:
            spans = pg["blocks"]
            assert "\n".join(pg["text"][b["start"]:b["end"]] for b in spans) == pg["text"]
            assert spans[0]["start"] == 0 and spans[-1]["end"] == len(pg["text"])
            for a, b in zip(spans, spans[1:]):
                assert b["start"] == a["end"] + 1 and pg["text"][a["end"]] == "\n"


def test_nested_entities_are_inside_parent_and_ids_unique(docs):
    for d in docs:
        seen = set()
        for pg in d["pages"]:
            byid = {e["mention_id"]: e for e in pg["entities"]}
            for e in pg["entities"]:
                assert e["mention_id"] not in seen
                seen.add(e["mention_id"])
                assert set(e) >= ENT_FIELDS
                assert e["top_level"] == (e["parent"] is None)
                if e["parent"]:
                    p = byid[e["parent"]]
                    assert p["start"] <= e["start"] and e["end"] <= p["end"]
                    assert p["label"] in ("ADDRESS", "PATRONYMIC") and p["parent"] is None


def test_pii_flags_groups_and_initial_label(docs):
    for d, pg, e in all_entities(docs):
        if e["is_pii"]:
            assert e["kind"] == "pii" and e["group"] in ("direct", "contact", "quasi")
            assert pii.LABELS[e["label"]][0] == e["group"]
        else:
            assert e["kind"] == "distractor" and e["group"] == "none"
        if e["label"] == "DATE":
            assert e["is_pii"] == (e["role"] == "birth_date")
        if e["surface"] == "initial":
            assert e["label"] == "GIVENNAME_INITIAL" and e["is_pii"] and e["group"] == "direct" and len(e["text"]) == 1
        if e["label"] == "GIVENNAME":
            assert e["surface"] != "initial"
    labels = Counter(e["label"] for _, _, e in all_entities(docs))
    for need in ("GIVENNAME", "GIVENNAME_INITIAL", "SURNAME", "PATRONYMIC", "FIN", "IDCARDNUM", "PASSPORTNUM", "TAXNUM",
                 "IBAN", "CREDITCARDNUMBER", "TELEPHONENUM", "EMAIL", "DATE", "STREET", "BUILDINGNUM", "CITY",
                 "ADDRESS", "CONTRACTNUM", "MONEY", "ORG", "POSITION", "PERCENT", "CODE12"):
        assert labels[need] > 0, need
    assert any(e["label"] == "TAXNUM" and e["is_pii"] for _, _, e in all_entities(docs))


def test_gt_module_counts_one_level_only(docs):
    for d in docs:
        top = list(gt.pii_mentions(d))
        assert all(e["parent"] is None and e["is_pii"] and e["label"] != "GIVENNAME_INITIAL" for _, e in top)
        assert not any(e["label"] == "BUILDINGNUM" for _, e in top)
        ch = list(gt.children(d))
        assert all(e["parent"] is not None for _, e in ch)
        with_init = list(gt.pii_mentions(d, include_initials=True))
        assert len(with_init) == len(top) + sum(1 for _, e in gt.top_level(d) if e["label"] == "GIVENNAME_INITIAL")
    assert gt.overlaps(0, 5, 4, 9) and not gt.overlaps(0, 5, 5, 9)


def test_checksums_and_formats_in_documents(docs):
    for d, pg, e in all_entities(docs):
        t, lab = e["text"], e["label"]
        if lab == "IBAN":
            assert pii.iban_valid(t) and re.fullmatch(r"AZ\d{2}[A-Z]{4}[A-Z0-9]{20}", t.replace(" ", ""))
            assert t.replace(" ", "")[4:8] in pii.FICTIONAL_BANK_CODES
            assert e["fmt"] in ("spaced", "compact") and (" " in t) == (e["fmt"] == "spaced")
        elif lab == "CREDITCARDNUMBER":
            digits = t.replace(" ", "")
            assert len(digits) == 16 and pii.luhn_valid(digits) and digits[:6] in pii.TEST_BINS
            assert (" " in t) == (e["fmt"] == "spaced")
        elif lab == "FIN":
            assert re.fullmatch(r"[A-Z0-9]{7}", t)
        elif lab == "IDCARDNUM":
            assert re.fullmatch(r"(AZE\d{7}|AA\d{7})", t)
        elif lab == "PASSPORTNUM":
            assert re.fullmatch(r"AZ\d{8}", t)
        elif lab == "TAXNUM":
            assert re.fullmatch(r"[1-9]\d{9}", t)
        elif lab == "TELEPHONENUM":
            assert re.fullmatch(r"(\+994 \d{2} \d{3} \d{2} \d{2}|0\d{2} \d{3} \d{2} \d{2}|\(0\d{2}\) \d{3} \d{2} \d{2}|\+994\d{9})", t)
        elif lab == "EMAIL":
            assert re.fullmatch(r"[a-z0-9._]+@(example\.(com|org|net)|[a-z0-9]+\.example)", t)
        elif lab == "CODE12":
            assert re.fullmatch(r"\d{12}", t)


def test_formats_vary_across_corpus(docs):
    ents = [e for _, _, e in all_entities(docs)]
    assert {e["fmt"] for e in ents if e["label"] == "IBAN"} == {"spaced", "compact"}
    assert {e["fmt"] for e in ents if e["label"] == "CREDITCARDNUMBER"} == {"spaced", "compact"}
    assert len({e["fmt"] for e in ents if e["label"] == "TELEPHONENUM"}) == 5


def test_morphology_and_surface_forms_present(docs):
    ents = [e for _, _, e in all_entities(docs)]
    infl = [e for e in ents if e["surface"] == "inflected"]
    assert {e["case"] for e in infl} >= {"dat", "gen", "abl", "loc", "acc"}
    assert {e["label"] for e in infl} >= {"GIVENNAME", "SURNAME", "PATRONYMIC", "CITY"}
    for e in infl:
        assert e["text"] != e["stem"]
        assert e["text"].startswith(e["stem"][:-1] if e["label"] == "PATRONYMIC" else e["stem"])
    up = [e for e in ents if e["surface"] == "upper"]
    assert len(up) > 20 and all(e["text"] == e["text"].upper() for e in up)
    assert {e["label"] for e in up} >= {"SURNAME"}
    pats = [e for e in ents if e["label"] == "PATRONYMIC"]
    assert pats and all(re.search(r" (oğlu|qızı|OĞLU|QIZI|oğlu\w+|qızı\w+)$", e["text"]) for e in pats)
    kids = [e for e in ents if e["role"] == "patronymic_part"]
    assert kids and all(e["parent"] for e in kids)


def test_same_person_repeats_with_entity_links(docs):
    multi = 0
    for d in docs:
        c = Counter(e["entity_id"] for pg in d["pages"] for e in pg["entities"] if e["person_id"])
        for p in d["persons"]:
            assert p["entity_ids"] and all(i.startswith(p["person_id"] + ".") for i in p["entity_ids"])
        multi += any(v > 1 for v in c.values())
    assert multi > len(docs) * 0.5


def test_every_doc_has_at_least_four_facts_with_exact_spans(docs):
    for d in docs:
        assert len(d["facts"]) >= 4, d["doc_id"]
        for name, f in d["facts"].items():
            pg = d["pages"][f["page_no"] - 1]
            assert pg["text"][f["start"]:f["end"]] == f["text"], (d["doc_id"], name)


def test_every_doc_type_in_both_splits_and_ratio(docs):
    c = Counter((d["doc_type"], d["split"]) for d in docs)
    for dt in DOC_TYPES:
        assert c[(dt, "dev")] > 0 and c[(dt, "test")] > 0
        nd, nt = c[(dt, "dev")], c[(dt, "test")]
        assert abs(nd / (nd + nt) - 0.30) < 0.05, (dt, nd, nt)
    n_dev = sum(1 for d in docs if d["split"] == "dev")
    assert abs(n_dev / len(docs) - 0.30) < 0.02
    ids = [d["doc_id"] for d in docs]
    assert len(ids) == len(set(ids))


def test_templates_used_and_page_counts(docs):
    for dt in DOC_TYPES:
        used = {d["template_id"] for d in docs if d["doc_type"] == dt}
        assert 3 <= len(render.template_ids(dt)) <= 4
        assert used == set(render.template_ids(dt))
        for sp in ("dev", "test"):
            assert {d["template_id"] for d in docs if d["doc_type"] == dt and d["split"] == sp} == set(render.template_ids(dt))
    assert all(1 <= len(d["pages"]) <= 3 for d in docs)
    assert {len(d["pages"]) for d in docs} >= {1, 2}


def test_no_real_brand_names_in_documents(docs):
    singles = {B.names.normalize(b) for b in BRAND_BLOCKLIST if " " not in b}
    multis = [B.names.normalize(b) for b in BRAND_BLOCKLIST if " " in b]
    for d in docs:
        for pg in d["pages"]:
            norm = [B.names.normalize(t) for t in B._TOK.findall(pg["text"])]
            assert not (set(norm) & singles), (d["doc_id"], set(norm) & singles)
            flat = " ".join(norm)
            for m in multis:
                assert m not in flat, (d["doc_id"], m)
    assert len(BRAND_BLOCKLIST) >= 40


def test_year_and_day_suffixes_in_generated_text(docs):
    n_year = n_day = 0
    for d in docs:
        for pg in d["pages"]:
            for m in re.finditer(r"(\d{4})-(c[ıiuü]) il", pg["text"]):
                assert m.group(2) == pii.ordinal_suffix(int(m.group(1))), (d["doc_id"], m.group())
                n_year += 1
            for m in re.finditer(r"hər ayın (\d+)-(?!dək)(\w+)", pg["text"]):
                assert m.group(2) == pii.possessive_suffix(int(m.group(1))), (d["doc_id"], m.group())
                n_day += 1
    assert n_year > 50 and n_day > 10


def _date(s):
    return datetime.date.fromisoformat(s)


def test_document_dates_not_in_the_future_and_ages_plausible(docs):
    for d in docs:
        persons = {p["person_id"]: p for p in d["persons"]}
        for name in ("contract_date", "issue_date", "application_date"):
            if name in d["facts"]:
                assert _date(d["facts"][name]["value"]) <= TODAY, (d["doc_id"], name)
        for p in d["persons"]:
            assert _date(p["birth_date"]) < TODAY
        if "start_date" in d["facts"]:
            start = _date(d["facts"]["start_date"]["value"])
            assert start <= TODAY
            emp = next(p for p in d["persons"] if p["role"] == "employee")
            assert (start - _date(emp["birth_date"])).days / 365.25 >= 18, d["doc_id"]
        if d["doc_type"] == "application":
            ap = next(p for p in d["persons"] if p["role"] == "applicant")
            adate = _date(d["facts"]["application_date"]["value"])
            for ch in (p for p in d["persons"] if p["role"] == "child"):
                age = (adate - _date(ch["birth_date"])).days / 365.25
                assert 6 <= age < 8, (d["doc_id"], age)
                assert (_date(ch["birth_date"]) - _date(ap["birth_date"])).days / 365.25 >= 20
                assert ch["surname_stem"] == ap["surname_stem"] and ch["surname_suffix_tag"] == ap["surname_suffix_tag"]
                if ch["surname_suffix_tag"] in ("ov", "ev"):
                    assert ch["surname"].endswith("a") == (ch["gender"] == "f")
                assert ch["family_parent"] == int(ap["person_id"][1:])
    ages = [(_date(d["facts"]["application_date"]["value"]) - _date(p["birth_date"])).days / 365.25
            for d in docs if d["doc_type"] == "application" for p in d["persons"] if p["role"] == "child"]
    assert ages


def test_pdf_text_layer_exact_and_in_reading_order(pdf_dir, docs):
    mism, ents, exact, pages, order = [], 0, 0, 0, 0
    for d in docs:
        v = render.verify_pdf(pdf_dir / f"{d['doc_id']}.pdf", d)
        assert v["page_count_ok"], d["doc_id"]
        ents += v["entities"]
        mism += v["entity_mismatches"]
        exact += v["pages_exact_text"]
        pages += v["pages"]
        order += v["order_violations"]
    assert ents == sum(len(p["entities"]) for d in docs for p in d["pages"])
    assert not mism, mism[:5]
    assert pages == sum(len(d["pages"]) for d in docs)
    assert exact == pages, f"{pages - exact} pages differ from the ground-truth text"
    assert order == 0


def test_manifest_matches_files_and_records_clean_pdf_check(corpus_dir, manifest):
    from src.common import frozen
    for e in manifest["docs"]:
        assert frozen.file_sha256(corpus_dir / "docs" / f"{e['doc_id']}.json") == e["json_sha256"]
        assert len(e["page_text_sha256"]) == e["n_pages"]
    pc = manifest["pdf_check"]
    assert pc["run"] and pc["entity_mismatches"] == 0 and pc["page_count_mismatches"] == 0 and pc["order_violations"] == 0
    assert pc["pages_exact_text_match"] == pc["pages_checked"] == manifest["n_pages"]
    assert manifest["templates"]["all"] and set(manifest["templates"]["per_doc_type"]) == set(DOC_TYPES)
    assert manifest["templates"]["per_template"].keys() == render.PROFILES.keys()
    assert manifest["templates"] == render.template_hashes(), "templates changed since the corpus was built"
    assert {k.split(":")[1]: v["sha256"] for k, v in manifest["fonts"].items()} \
        == {k.split(":")[1]: v["sha256"] for k, v in render.font_report().items()}


def test_fresh_rebuild_reproduces_committed_doc_hashes(manifest, tmp_path):
    out = tmp_path / "fresh"
    m = B.build(out, seed=manifest["seed"], n_per_type=manifest["n_per_type"], render_pdf=False)
    assert m["docs_sha256"] == manifest["docs_sha256"]
    assert {e["doc_id"]: (e["json_sha256"], e["page_text_sha256"]) for e in m["docs"]} \
        == {e["doc_id"]: (e["json_sha256"], e["page_text_sha256"]) for e in manifest["docs"]}
    assert m["frozen_test_sha256"] == manifest["frozen_test_sha256"]


@pytest.mark.needs_data
def test_reversed_block_order_is_caught_by_pdf_check(tmp_path):
    """Mutation: render the blocks of every page in reverse order; the PDF verification must flag it."""
    import json

    from src.generator import lexicon, names
    from src.generator.build import CC0_PATH, DiaBalancer, make_doc
    pools = names.build_pools(CC0_PATH, lexicon.static_vocabulary())
    forbid = pools.heldout["forms"] | pools.forms("docs") | pools.forms("train2")
    doc, blocks = make_doc(1, "emp-001", "employment_contract", "emp_1", "dev", pools, DiaBalancer(), forbid,
                           pools.heldout["forms"] | pools.forms("train2"))
    good = tmp_path / "good.pdf"
    render.write_pdf(render.render_html("emp-001", "employment_contract", "emp_1", blocks), good)
    v = render.verify_pdf(good, doc)
    assert v["pages_exact_text"] == v["pages"] and v["order_violations"] == 0 and not v["entity_mismatches"]
    bad = tmp_path / "bad.pdf"
    render.write_pdf(render.render_html("emp-001", "employment_contract", "emp_1", [list(reversed(p)) for p in blocks]), bad)
    v = render.verify_pdf(bad, doc)
    assert v["pages_exact_text"] < v["pages"]
    assert v["order_violations"] > 0
