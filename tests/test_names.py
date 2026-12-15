import collections
import json
import re

from src.generator import build as B
from src.generator import lexicon, names

TOK = re.compile(r"[^\W\d_]+", re.U)
NAME_LABELS = ("GIVENNAME", "SURNAME", "PATRONYMIC", "GIVENNAME_INITIAL", "ORG", "EMAIL")
# ordinary words that start with a held-out name but are not names (document type word, "between", "valid")
BENIGN_PREFIX_WORDS = {"etibarname", "etibarli", "etibarlidir", "arasinda"}


def test_normalize():
    assert names.normalize("Əliyev") == "eliyev"
    assert names.normalize("İsmayıl") == "ismayil"
    assert names.normalize("ŞÜKÜR") == "sukur"
    assert names.normalize("Ğ") == "g"
    assert names.normalize("Çiçək") == "cicek"


def test_inflection_examples():
    assert names.inflect("Əliyev", "dat") == "Əliyevə"
    assert names.inflect("Rəşad", "dat") == "Rəşada"
    assert names.inflect("Leyla", "dat") == "Leylaya"
    assert names.inflect("Leyla", "gen") == "Leylanın"
    assert names.inflect("Hüseynov", "gen") == "Hüseynovun"
    assert names.inflect("Bakı", "loc") == "Bakıda"
    assert names.inflect_oglu("oğlu", "dat") == "oğluna"
    assert names.inflect_oglu("qızı", "abl") == "qızından"


def test_inflected_form_sets_pairwise_disjoint_both_directions(pools):
    """Full inflected-surface-form sets (all case forms, ASCII/case folded) of pool A, pool B and held-out CC0."""
    a, b, c = pools.forms("docs"), pools.forms("train2"), pools.heldout["forms"]
    assert a and b and c
    assert not (a & b), sorted(a & b)[:10]
    assert not (a & c), sorted(a & c)[:10]
    assert not (b & c), sorted(b & c)[:10]
    # names the first version let into documents although they were inflected forms of held-out / pool-B atoms
    docs_given = {x.name for x in pools.docs_given}
    other = pools.atoms("train2") | pools.heldout["all"]
    for bad in ("Nigarə", "Əminə", "Məhbubə", "Rəfiqə", "Tahirə", "Aliyə", "Lətifə", "Samirə"):
        if bad in docs_given:  # allowed only if its masculine source is not in pool B / held-out
            assert names.normalize(bad[:-1]) not in other, bad
    # base atoms too
    assert not (pools.atoms("docs") & pools.atoms("train2"))
    assert not ((pools.atoms("docs") | pools.atoms("train2")) & pools.heldout["all"])


def test_names_do_not_equal_document_vocabulary_words(pools):
    vocab = lexicon.static_vocabulary()
    for pool in ("docs", "train2"):
        assert not (pools.forms(pool) & vocab), sorted(pools.forms(pool) & vocab)[:10]
    for w in ("dovlet", "gence", "azadliq", "baxis", "aydin"):
        assert w not in pools.forms("docs") | pools.forms("train2")


def test_only_native_orthography_in_pools(pools):
    for x in pools.docs_given + pools.train2_given + pools.docs_stems + pools.train2_stems:
        assert x.orthography == "native"
    foreign = {"Diana", "Elina", "Karina", "Nina", "Rima", "Svetlana", "Roza", "Amalya", "Lala", "Madina", "Lamiya",
               "Aysen", "Sarvan", "Gabil", "Camal"}
    all_names = {x.name for x in pools.docs_given + pools.train2_given}
    assert not (foreign & all_names)
    assert "Balaş" not in all_names
    assert {"Aynur", "Arzu", "Bahar", "Sevil", "Sevinc", "Fidan", "Sima"} & {x.name for x in pools.docs_given}
    assert {"Aynur", "Arzu", "Bahar", "Sevil", "Sevinc", "Fidan", "Sima"} & {x.name for x in pools.train2_given}
    for stem in ("Yagub", "Gadir", "Mamed", "Hamid"):
        assert stem not in {x.stem for x in pools.docs_stems + pools.train2_stems}


def test_pools_stratified_by_gender_and_diacritic(pools):
    for gender in ("m", "f"):
        for dia in (True, False):
            n = {pool: sum(1 for x in (pools.docs_given if pool == "docs" else pools.train2_given)
                           if x.gender == gender and x.diacritic == dia) for pool in ("docs", "train2")}
            assert n["docs"] >= 8 and n["train2"] >= 8, (gender, dia, n)
            assert abs(n["docs"] - n["train2"]) <= 4, (gender, dia, n)
    for pool_stems in (pools.docs_stems, pools.train2_stems):
        assert sum(names.has_diacritic(x.stem) for x in pool_stems) > 20
        assert sum(not names.has_diacritic(x.stem) for x in pool_stems) > 20


def test_pool_split_depends_only_on_names_not_seed(pools):
    again = names.build_pools(B.CC0_PATH, lexicon.static_vocabulary())
    assert [x.name for x in again.docs_given] == [x.name for x in pools.docs_given]
    assert [x.stem for x in again.train2_stems] == [x.stem for x in pools.train2_stems]


def test_generated_surnames_never_equal_heldout_surnames(pools):
    held = pools.heldout["surname_full"] | pools.heldout["given"]
    for pool in ("docs", "train2"):
        for _, _, _, text in pools.surname_forms(pool):
            assert names.normalize(text) not in held
            assert names.strip_surname(names.normalize(text)) not in pools.heldout["all"]


def test_name_pools_export_matches_build(corpus_dir, pools):
    exp = json.loads((corpus_dir / "name_pools.json").read_text(encoding="utf-8"))
    b_given = {names.normalize(x["name"]) for x in exp["pools"]["train2"]["given"]}
    b_stems = {names.normalize(x["stem"]) for x in exp["pools"]["train2"]["surname_stems"]}
    assert b_given | b_stems == pools.atoms("train2")
    for pool in ("docs", "train2"):
        assert all(x["source"] == "compiled" and x["name_orthography"] == "native" for x in exp["pools"][pool]["given"])
    assert "Diana" in exp["dropped"]["non_native"]


def _non_name_tokens(d):
    for pg in d["pages"]:
        spans = [(e["start"], e["end"]) for e in pg["entities"] if e["label"] in NAME_LABELS]
        for m in TOK.finditer(pg["text"]):
            if not any(a <= m.start() and m.end() <= b for a, b in spans):
                yield m.group()


def test_heldout_and_poolb_forms_never_in_any_document(docs, pools):
    held, b = pools.heldout["forms"], pools.forms("train2")
    for d in docs:
        for pg in d["pages"]:
            for t in TOK.findall(pg["text"]):
                n = names.normalize(t)
                assert n not in held, (d["doc_id"], t)
                assert n not in b, (d["doc_id"], t)
        for p in d["persons"]:
            for n in (p["given_name"], p["surname"], p["father_name"], p["surname_stem"]):
                assert not (names.forms_of_word(n) & held), (d["doc_id"], n)


def test_no_heldout_atom_as_prefix_of_ordinary_words(docs, pools):
    """Catches words like 'aydındır' (held-out Aydın + suffix) outside person/organization spans."""
    atoms = [a for a in pools.heldout["all"] if len(a) >= 4]
    for d in docs:
        for t in _non_name_tokens(d):
            n = names.normalize(t)
            if n in BENIGN_PREFIX_WORDS:
                continue
            for a in atoms:
                assert not (n.startswith(a) and len(n) - len(a) <= 5), (d["doc_id"], t, a)


def test_docs_use_only_pool_a(docs, pools):
    a = pools.atoms("docs")
    for d in docs:
        for p in d["persons"]:
            assert names.normalize(p["given_name"]) in a
            assert names.normalize(p["surname_stem"]) in a
            assert names.normalize(p["father_name"]) in a


def _share(items):
    return sum(items) / len(items)


def test_diacritic_balance_person_and_mention_level(docs):
    """50% target; tolerance +-3 percentage points per split, per gender and overall, at person level and at
    mention level (base given-name + surname mentions; initials, inflected and capitalised forms excluded)."""
    for split in ("dev", "test"):
        for gender in ("m", "f", None):
            ps = [p for d in docs if d["split"] == split for p in d["persons"] if gender in (None, p["gender"])]
            assert abs(_share([p["has_diacritic"] for p in ps]) - 0.5) <= 0.03, (split, gender, "person")
            gmap = {(d["doc_id"], p["person_id"]): p["gender"] for d in docs for p in d["persons"]}
            ms = [e for d in docs if d["split"] == split for pg in d["pages"] for e in pg["entities"]
                  if e["label"] in ("GIVENNAME", "SURNAME") and e["role"] in ("given", "surname")
                  and e["surface"] == "base" and gender in (None, gmap[(d["doc_id"], e["person_id"])])]
            assert len(ms) > 150
            assert abs(_share([e["has_diacritic"] for e in ms]) - 0.5) <= 0.03, (split, gender, "mention")


def test_has_diacritic_is_computed_on_name_text_only(docs):
    for d in docs:
        for pg in d["pages"]:
            for e in pg["entities"]:
                if e["label"] in ("GIVENNAME", "SURNAME"):
                    assert e["has_diacritic"] == names.has_diacritic(e.get("stem") or e["text"])
                elif e["label"] == "PATRONYMIC":
                    father = e["text"].rsplit(" ", 1)[0]
                    assert e["has_diacritic"] == names.has_diacritic(father) or e["surface"] == "upper"
                elif e["label"] == "GIVENNAME_INITIAL":
                    assert "has_diacritic" not in e
    # "oğlu"/"qızı" alone would make every patronymic a diacritic: make sure the flag is not always True
    pats = [e for d in docs for pg in d["pages"] for e in pg["entities"] if e["label"] == "PATRONYMIC"]
    assert 0.3 < _share([e["has_diacritic"] for e in pats]) < 0.9
    persons = collections.Counter(p["has_diacritic"] for d in docs for p in d["persons"])
    assert persons[True] and persons[False]
