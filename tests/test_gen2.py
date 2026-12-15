"""Unit tests for src/gen2/ (value generators, NameBank, template engine, 12+1 families, noise)."""
from __future__ import annotations

import gc
import random
import re
from collections import Counter

import pytest

from src.gen2 import config as C
from src.gen2 import core, fields, lexdata as LX, noise, render, template, values as V
from src.gen2.families import CORE_FAMILIES, FAMILIES, all_templates, get_templates
from src.gen2.namebank import NameBank, normalize


@pytest.fixture(scope="module")
def bank() -> NameBank:
    return NameBank()


def _assert_sample_invariants(sample: dict) -> None:
    text = sample["text"]
    spans = sample["spans"]
    prev_end = 0
    for sp in spans:
        s, e = sp["start"], sp["end"]
        assert 0 <= s < e <= len(text), f"invalid bounds {sp}"
        assert s >= prev_end, f"overlapping or unsorted spans: prev_end={prev_end}, sp={sp}"
        assert text[s:e] == sp["text"], f"text mismatch: {text[s:e]!r} != {sp['text']!r}"
        assert set(sp) >= {"start", "end", "label", "text", "neg", "mark"}
        prev_end = e
    for ini in sample["initials"]:
        s, e = ini["start"], ini["end"]
        assert 0 <= s < e <= len(text)
        assert text[s:e] == ini["text"]
        assert ini["label"] == C.INITIAL_LABEL
    meta = sample["metadata"]
    for hn in meta.get("hard_negatives", []):
        s, e = hn["start"], hn["end"]
        assert 0 <= s < e <= len(text)
        assert text[s:e] == hn["text"]
    for ctr in meta.get("containers", []):
        s, e = ctr["start"], ctr["end"]
        assert 0 <= s <= e <= len(text)
        assert text[s:e] == ctr["text"]


# --------------------------------------------------------------------------- 1. Bugs & NameBank
def test_lexdata_no_duplicate_districts_or_cities():
    assert len(LX.DISTRICTS) == len(set(LX.DISTRICTS)), "duplicate in DISTRICTS"
    cities = [c for c, _ in LX.CITIES]
    assert len(cities) == len(set(cities)), "duplicate in CITIES"
    assert len(LX.STREET_WORDS) == len(set(LX.STREET_WORDS)), "duplicate in STREET_WORDS"


@pytest.mark.needs_data
def test_namebank_pool_disjointness_including_translit(bank: NameBank):
    tr = bank.part("train")
    va = bank.part("val")
    assert tr.forms and va.forms
    assert not (tr.forms & va.forms)
    assert not (bank.b_forms & bank.pool_a_forms)
    assert not (bank.b_forms & bank.heldout_forms)
    assert not (bank.b_forms & bank.forbidden)
    # Transliterated Pool B given names must not collide with CC0/Pool A forbidden forms
    for g in bank.pool_b_given:
        for sch in ("intl", "ru"):
            assert normalize(V.translit(g.name, sch)) not in bank.forbidden, (g.name, sch)


@pytest.mark.needs_data
def test_core_cache_avoids_id_aliasing():
    """Cached filtered words must not leak across distinct NameBank instances even if id() is reused."""
    b1 = NameBank()
    ctx1 = core.Ctx(seed=42, bank=b1, split="train")
    sw1 = core._STREET_WORDS_OK(ctx1)
    assert "Azadlıq" in sw1

    del b1, ctx1
    gc.collect()
    b2 = NameBank()
    b2.forbidden = set(b2.forbidden) | {normalize("Azadlıq")}
    ctx2 = core.Ctx(seed=42, bank=b2, split="train")
    sw2 = core._STREET_WORDS_OK(ctx2)
    assert "Azadlıq" not in sw2


@pytest.mark.needs_data
def test_person_collision_fallback_with_tiny_atomset(bank: NameBank):
    """Person.__init__ handles exhausted ctx.used deterministically without crashing or silent loops."""
    ctx = core.Ctx(seed=7, bank=bank, split="train")
    tiny_given = [g for g in ctx.atoms.given if g.gender == "m"][:2] + [g for g in ctx.atoms.given if g.gender == "f"][:1]
    tiny_stems = ctx.atoms.stems[:2]
    ctx.atoms = type(ctx.atoms)(given=tiny_given, stems=tiny_stems)
    people = [ctx.ent(f"p{i}") for i in range(5)]
    assert len(people) == 5
    for p in people:
        assert p.given and p.surname and p.father
    ctx_b = core.Ctx(seed=7, bank=bank, split="train")
    ctx_b.atoms = type(ctx_b.atoms)(given=tiny_given, stems=tiny_stems)
    people_b = [ctx_b.ent(f"p{i}") for i in range(5)]
    assert [(p.given, p.surname, p.father) for p in people] == [(p.given, p.surname, p.father) for p in people_b]


def test_poss_inflect_handles_abbreviations_and_no_vowels():
    assert fields.poss_inflect("küçəsi", "loc") == "küçəsində"
    assert fields.poss_inflect("prospekti", "dat") == "prospektinə"
    assert fields.poss_inflect("pr.", "loc") == "prospektində"
    assert fields.poss_inflect("küç.", "dat") == "küçəsinə"
    # Defensive guard when a word has no vowels: never crashes with IndexError
    assert fields.poss_inflect("xyz", "gen") == "xyz"


@pytest.mark.needs_data
def test_street_inflection_expands_abbrev_and_org_errors(bank: NameBank):
    ctx = core.Ctx(seed=11, bank=bank, split="train")
    p = ctx.ent("p")
    p.addr["street"] = "Nizami pr."
    for case in C.CASES:
        pcs = fields.field_pieces(ctx, p, "street", [case])
        assert len(pcs) == 1 and pcs[0].label == "STREET"
        if case != "nom":
            assert "pr." not in pcs[0].text
            assert pcs[0].text.startswith("Nizami prospektin")

    # Org landline always emits landline, corr_iban is distinct from iban, person-only fields raise TemplateError
    o = ctx.ent("c")
    assert o.corr_iban != o.iban
    for i in range(10):
        c_ent = core.Ctx(seed=100 + i, bank=bank, split="train").ent("c")
        land_pcs = fields.field_pieces(core.Ctx(seed=100 + i, bank=bank, split="train"), c_ent, "landline", [])
        digits = land_pcs[0].text
        assert not any(f"0{m}" in digits or f"+994 {m}" in digits for m in ("50", "51", "55", "70", "77", "99"))

    for bad_field in ("birth", "birthplace", "bankname", "full", "sfp", "card"):
        with pytest.raises(core.TemplateError):
            fields.field_pieces(ctx, o, bad_field, [])


@pytest.mark.needs_data
def test_fields_patr_translit_and_explicit_case_not_stripped(bank: NameBank):
    ctx = core.Ctx(seed=11, bank=bank, split="train")
    p = ctx.ent("p")
    pcs_intl = fields.field_pieces(ctx, p, "patr", ["intl", "dat"])
    assert len(pcs_intl) == 1 and pcs_intl[0].label == "PATRONYMIC"
    assert pcs_intl[0].text.endswith("oglu" if p.gender == "m" else "qizi")

    pcs_ru = fields.field_pieces(ctx, p, "sfp", ["ru", "gen"])
    assert pcs_ru[-1].label == "PATRONYMIC"
    assert pcs_ru[-1].text.endswith("oglu" if p.gender == "m" else "qizi")

    # Random translit_p must NEVER strip explicit non-nominative case
    for seed in range(200):
        c2 = core.Ctx(seed=seed, bank=bank, split="train", family={"style": {"translit": 0.9, "caps": 0.0, "lower": 0.0}})
        p2 = c2.ent("p")
        nom_s = fields.field_pieces(c2, p2, "full", ["nocaps"])[-1].text
        c3 = core.Ctx(seed=seed, bank=bank, split="train", family={"style": {"translit": 0.9, "caps": 0.0, "lower": 0.0}})
        p3 = c3.ent("p")
        dat_pcs = fields.field_pieces(c3, p3, "full", ["dat"])
        assert dat_pcs[-1].text != nom_s
        assert dat_pcs[-1].text.lower().endswith(("a", "ə"))

    # Initials + up + intl must uppercase multi-char transliterations (e.g. Ch -> CH)
    p_ch = ctx.ent("p2")
    p_ch.given = "Çinarə"
    p_ch.father = "Şahin"
    ini_pcs = fields.field_pieces(ctx, p_ch, "ini2", ["up", "intl"])
    ini_texts = [x.text for x in ini_pcs if x.label == C.INITIAL_LABEL]
    assert ini_texts == ["CH", "SH"]


@pytest.mark.needs_data
def test_fields_all_six_cases_and_org_case(bank: NameBank):
    ctx = core.Ctx(seed=19, bank=bank, split="train")
    p = ctx.ent("p")
    surfaces = {case: fields.field_pieces(ctx, p, "full", [case, "nocaps"])[-1].text for case in C.CASES}
    assert len(set(surfaces.values())) == 6
    street_surfaces = {case: fields.field_pieces(ctx, p, "street", [case])[0].text for case in C.CASES}
    assert len(set(street_surfaces.values())) == 6

    # _org_case uses poss_inflect for 3sg possessive org endings
    assert fields._org_case("Azər Açıq Səhmdar Cəmiyyəti", "loc") == "Azər Açıq Səhmdar Cəmiyyətində"
    assert fields._org_case("Əliyev Fondu", "gen") == "Əliyev Fondunun"
    assert fields._org_case("Texno MMC", "dat") == "Texno MMC-yə"


# --------------------------------------------------------------------------- 2. Template engine & renderer
@pytest.mark.needs_data
def test_template_engine_dsl_slots_conditionals_repeats(bank: NameBank):
    t = template.Template(
        id="test_dsl",
        family="custom",
        split="train",
        text=(
            "[[decl p=person:m p2=person:f:fam=p c=org]]"
            "Şirkət: {c.name}, ünvan: {c.addr}.\n"
            "İşçi: {p.sfp:dat}, FİN: {p.fin}, doğum: {p.birth:dot}.\n"
            "[[if p.gender == 'm']]Bəy[[else]]Xanım[[/if]]: {p2.ini2}.\n"
            "Müqavilə {doc.contract}, tarix {doc.date:dot}, məbləğ {doc.money}, kart {p.card:masked}.\n"
            "[[rep:2..2:rowp]]"
            "Sətir {rep_i}: {rowp.full} - {rowp.iban:compact} ({c.bic})\n"
            "[[/rep]]"
        ),
    )
    sample = render.render_template(t, seed=101, bank=bank, label_initials=False)
    _assert_sample_invariants(sample)
    assert sample["doc_id"]
    assert sample["family"] == "custom"
    assert sample["split"] == "train"
    assert "Bəy:" in sample["text"]
    assert "Sətir 1:" in sample["text"] and "Sətir 2:" in sample["text"]

    row_givens = [sp["text"] for sp in sample["spans"] if sp["label"] == "GIVENNAME"]
    assert len(row_givens) >= 3

    assert len(sample["initials"]) == 2
    assert all(sp["label"] != C.INITIAL_LABEL for sp in sample["spans"])

    sample_ini = render.render_template(t, seed=101, bank=bank, label_initials=True)
    _assert_sample_invariants(sample_ini)
    assert sum(1 for sp in sample_ini["spans"] if sp["label"] == C.INITIAL_LABEL) == 2

    hn_tags = {hn["neg"] for hn in sample["metadata"]["hard_negatives"]}
    assert {"doc_num", "date", "money", "masked_card", "bic", "org_addr"} <= hn_tags


@pytest.mark.needs_data
def test_org_address_pii_policy_and_date_birth_only(bank: NameBank):
    t = template.Template(
        id="policy_check",
        family="custom",
        split="train",
        text=(
            "[[decl p=person c=org]]"
            "Şirkət {c.name}, VÖEN {c.voen}, IBAN {c.iban}, ünvan {c.addr}.\n"
            "Vətəndaş {p.full}, doğum tarixi {p.birth:dot}, ünvan {p.addr}.\n"
            "Müqavilə tarixi: {doc.date:dot}."
        ),
    )
    s_default = render.render_template(t, seed=55, bank=bank)
    _assert_sample_invariants(s_default)
    labels = Counter(sp["label"] for sp in s_default["spans"])
    assert labels["TAXNUM"] == 1
    assert labels["IBAN"] == 1
    assert labels["DATE"] == 1
    assert labels["STREET"] == 1
    assert labels["BUILDINGNUM"] == 1
    assert labels["CITY"] == 1
    assert len(s_default["metadata"]["containers"]) == 1

    s_org_pii = render.render_template(t, seed=55, bank=bank, org_address_pii=True)
    _assert_sample_invariants(s_org_pii)
    labels_org = Counter(sp["label"] for sp in s_org_pii["spans"])
    assert labels_org["STREET"] == 2
    assert labels_org["BUILDINGNUM"] == 2
    assert labels_org["CITY"] == 2


# --------------------------------------------------------------------------- 3. 12 Families + PII-free + Disjointness
_BAD_PREFIX_RE = re.compile(r"(№\s*№|№\s+ƏMR\s+№|№\s+Qeydiyyat\s+N|№\s+Protokol\s+N|№\s+İş\s+№|ƏMR\s+№\s+\S+\s+nömrəli)")
_BENIGN_LOWER_AZ = frozenset({"etibar", "azad"})


@pytest.mark.needs_data
def test_all_12_families_plus_pii_free_multiseed_per_split(bank: NameBank):
    assert len(CORE_FAMILIES) == 12
    assert "pii_free" in FAMILIES

    required_layouts = {"formal", "form", "table", "prose", "email", "chat", "ocr_like"}

    for split in ("train", "val", "test"):
        label_counts: Counter = Counter()
        layouts_seen: set[str] = set()
        split_cases: Counter = Counter()

        for fam in FAMILIES:
            tmpls = get_templates(fam, split)
            assert tmpls, f"missing templates for {fam}/{split}"
            for tmpl in tmpls:
                layouts_seen.add(tmpl.layout)
                for m in re.finditer(r"\{[A-Za-z0-9_]+\.([A-Za-z0-9_]+)(?::([^}]+))?\}", tmpl.text):
                    fld, mods_s = m.group(1), (m.group(2) or "")
                    if fld in ("full", "sf", "sfp", "fsp", "given", "surname", "patr", "father", "city", "street", "birthplace"):
                        mods = [x for x in mods_s.split(",") if x in C.CASES]
                        split_cases[mods[0] if mods else "nom"] += 1

                # Render 100 seeds per template to catch random translit, street abbrevs, double-prefixes, and forbidden collisions
                for s_off in range(100):
                    sample = render.render_template(tmpl, seed=2000 + s_off, bank=bank, split=split, label_initials=True)
                    _assert_sample_invariants(sample)
                    assert not _BAD_PREFIX_RE.search(sample["text"]), f"double prefix in {tmpl.id}: {sample['text']}"
                    if fam == "pii_free":
                        assert sample["spans"] == [], f"pii_free template {tmpl.id} emitted PII spans: {sample['spans']}"
                        assert sample["metadata"]["pii_free"] is True
                        assert sample["metadata"]["hard_negatives"]
                    else:
                        assert len(sample["spans"]) > 0
                        for sp in sample["spans"]:
                            label_counts[sp["label"]] += 1

                    for sp in sample["spans"]:
                        if sp["label"] in ("GIVENNAME", "SURNAME", "PATRONYMIC", "CITY", "STREET"):
                            for tok in re.findall(r"[^\W\d_]+", sp["text"], re.U):
                                assert normalize(tok) not in bank.forbidden, f"forbidden PII token {tok!r} in {tmpl.id}"
                    for tok in re.findall(r"[^\W\d_]+", sample["text"], re.U):
                        ntok = normalize(tok)
                        if ntok in _BENIGN_LOWER_AZ and tok.islower():
                            continue
                        assert ntok not in bank.forbidden, f"forbidden token {tok!r} in {tmpl.id} (seed={2000 + s_off})"

        for lab in C.LABELS:
            assert label_counts[lab] > 0, f"label {lab} missing in split {split}"
        assert label_counts[C.INITIAL_LABEL] > 0, f"GIVENNAME_INITIAL missing in split {split}"
        assert required_layouts <= layouts_seen, f"missing layouts in {split}: {required_layouts - layouts_seen}"
        for c in C.CASES:
            assert split_cases[c] > 0, f"case {c} missing from {split} templates"


@pytest.mark.needs_data
def test_span_checksums_and_formats(bank: NameBank):
    docs = render.generate_corpus(seed=404, bank=bank, split="train", n=60, pii_free_frac=0.1)
    by_label: dict[str, list[str]] = {}
    for d in docs:
        _assert_sample_invariants(d)
        for sp in d["spans"]:
            by_label.setdefault(sp["label"], []).append(sp["text"])

    for iban_txt in by_label.get("IBAN", []):
        compact = iban_txt.replace(" ", "").replace("-", "")
        assert V.iban_valid(compact), iban_txt
    for card_txt in by_label.get("CREDITCARDNUMBER", []):
        digits = "".join(c for c in card_txt if c.isdigit())
        assert len(digits) == 16 and V.luhn_valid(digits), card_txt
    for fin_txt in by_label.get("FIN", []):
        assert re.fullmatch(r"[A-Z0-9]{7}", fin_txt), fin_txt
    for tax_txt in by_label.get("TAXNUM", []):
        assert re.fullmatch(r"\d{9}[12]", tax_txt), tax_txt
    for zip_txt in by_label.get("POSTCODE", []):
        assert re.fullmatch(r"(?:AZ[\s-]?)?\d{4}", zip_txt), zip_txt
    for mail_txt in by_label.get("EMAIL", []):
        assert "@" in mail_txt and "example." not in mail_txt.lower(), mail_txt


def test_template_8gram_jaccard_disjointness_all_pairs():
    splits = {sp: all_templates(sp) for sp in ("train", "val", "test")}
    for a, b in (("train", "test"), ("train", "val"), ("val", "test")):
        for strip in (False, True):
            max_j, worst = render.max_template_jaccard(splits[a], splits[b], n=8, strip_slots=strip)
            assert max_j <= 0.05, f"{a}/{b} (strip={strip}) 8-gram Jaccard too high: {max_j:.4f} on {worst}"
            pooled_j = render.pooled_template_jaccard(splits[a], splits[b], n=8, strip_slots=strip)
            assert pooled_j <= 0.05, f"{a}/{b} pooled (strip={strip}) Jaccard too high: {pooled_j:.4f}"

    # Verify az_lower in template_ngrams keeps 'FİN' intact as 'fin'
    grams = render.template_ngrams("Bir iki üç dörd beş altı yeddi FİN", n=8)
    assert ("bir", "iki", "üç", "dörd", "beş", "altı", "yeddi", "fin") in grams


@pytest.mark.needs_data
def test_generate_corpus_pii_free_share_noise_and_determinism(bank: NameBank):
    docs1 = render.generate_corpus(seed=2026, bank=bank, split="train", n=50, pii_free_frac=0.20)
    docs2 = render.generate_corpus(seed=2026, bank=bank, split="train", n=50, pii_free_frac=0.20)
    assert docs1 == docs2
    n_free = sum(1 for d in docs1 if not d["spans"])
    assert 8 <= n_free <= 12
    for d in docs1:
        _assert_sample_invariants(d)

    noisy_docs = render.generate_corpus(
        seed=123,
        bank=bank,
        split="train",
        n=200,
        pii_free_frac=0.20,
        noise_fn=lambda s, sd: noise.apply_noise(s, seed=sd, profile="medium"),
        noise_frac=0.5,
    )
    assert len(noisy_docs) == 200
    assert sum(1 for d in noisy_docs if not d["spans"]) == 40
    assert sum(1 for d in noisy_docs if "noise" in d["metadata"]) == 100
    for d in noisy_docs:
        _assert_sample_invariants(d)


# --------------------------------------------------------------------------- 4. Noise & offset preservation
@pytest.mark.needs_data
def test_noise_homoglyphs_and_diacritic_drop_preserve_offsets(bank: NameBank):
    base = render.render_sample("employment_contract", seed=33, bank=bank, split="train", label_initials=True)
    _assert_sample_invariants(base)

    s_homo = noise.apply_homoglyphs(base, random.Random(1), p=0.5)
    _assert_sample_invariants(s_homo)
    assert len(s_homo["text"]) == len(base["text"])
    assert s_homo["text"] != base["text"]
    assert any(ch in V.HOMOGLYPH_TO_CYR.values() for ch in s_homo["text"])
    assert not any(ch in V.HOMOGLYPH_TO_CYR.values() for ch in base["text"])

    s_dia = noise.drop_diacritics(base, random.Random(2), p=1.0)
    _assert_sample_invariants(s_dia)
    assert len(s_dia["text"]) == len(base["text"])
    assert not any(c in "əığşçöüƏİĞŞÇÖÜ" for c in s_dia["text"])


@pytest.mark.needs_data
def test_noise_length_changing_artifacts_and_adversarial_edits(bank: NameBank):
    base = render.render_sample("filled_form", seed=77, bank=bank, split="train", label_initials=True)
    _assert_sample_invariants(base)

    s_hyph = noise.apply_hyphenation(base, random.Random(3), p=0.5)
    _assert_sample_invariants(s_hyph)
    assert "-\n" in s_hyph["text"]
    assert len(s_hyph["text"]) > len(base["text"])
    assert len(s_hyph["spans"]) == len(base["spans"])

    s_conf = noise.apply_confusion_noise(base, random.Random(4), p=0.12)
    _assert_sample_invariants(s_conf)
    assert len(s_conf["spans"]) == len(base["spans"])

    # Empty custom table {} must do nothing (not fall back to DEFAULT_CONFUSION_TABLE)
    s_empty_tab = noise.apply_confusion_noise(base, random.Random(4), table={}, p=1.0)
    assert s_empty_tab["text"] == base["text"]

    s_ws = noise.apply_whitespace_artifacts(base, random.Random(5), p=0.25)
    _assert_sample_invariants(s_ws)
    assert len(s_ws["spans"]) == len(base["spans"])

    for prof in ("light", "medium", "ocr", "homoglyph"):
        s_full = noise.apply_noise(base, seed=99, profile=prof)
        _assert_sample_invariants(s_full)
        assert s_full["metadata"]["noise"]["profile"] == prof
        assert len(s_full["spans"]) == len(base["spans"])

    # Calling apply_noise twice preserves cumulative steps
    s_twice = noise.apply_noise(noise.apply_noise(base, seed=10, profile="light"), seed=20, profile="ocr")
    _assert_sample_invariants(s_twice)
    assert len(s_twice["metadata"]["noise"]["steps"]) > 5

    # Adversarial edits: boundary insertions at s / e, boundary-crossing edit, whole-span deletion
    sp0 = base["spans"][0]
    s, e = sp0["start"], sp0["end"]
    adv = noise.apply_edits(
        base,
        [
            noise.TextEdit(s, s, ">>"),                 # insertion right at start -> shifts span right, does NOT widen it
            noise.TextEdit(e, e, "<<"),                 # insertion right at end -> stays outside span
            noise.TextEdit(max(0, s - 1), s + 1, "X"),  # straddles start boundary -> rejected
            noise.TextEdit(s, e, ""),                   # whole-span deletion -> rejected
        ],
    )
    _assert_sample_invariants(adv)
    assert adv["spans"][0]["text"] == sp0["text"]
    assert adv["spans"][0]["start"] == s + 2 and adv["spans"][0]["end"] == e + 2

    # Noise on pii_free sample (0 spans)
    free_sample = render.render_sample("pii_free", seed=12, bank=bank, split="val")
    assert free_sample["spans"] == []
    free_noisy = noise.apply_noise(free_sample, seed=12, profile="ocr")
    _assert_sample_invariants(free_noisy)
    assert free_noisy["spans"] == []
