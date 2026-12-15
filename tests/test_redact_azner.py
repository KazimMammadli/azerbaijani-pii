"""R2 (az-ner PER redactor). The fast tests use a fake backend (no model); the tests marked slow load the 1.1 GB checkpoint."""
import random

import numpy as np
import pytest

from src import redact
from src.redact import azner as A
from src.redact.base import validate_spans
from src.redact.compose import Homoglyph, Memo

LABELS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]
LEXICON = {"Rəşad": 1, "Əliyev": 2, "Bakı": 5, "Azercell": 3, "Vəli": 1, "Quliyev": 2}     # word -> label id


class FakeBackend:
    """Context-free fake: every word gets ceil(len/4) sub-word ids; the first id encodes the label of the word."""
    labels = LABELS

    def __init__(self):
        self.calls = []

    def encode(self, words):
        ids, counts = [], []
        for w in words:
            n = max(1, -(-len(w) // 4))
            ids += [100 + LEXICON.get(w, 0)] + [99] * (n - 1)
            counts.append(n)
        return ids, counts

    def logits(self, windows):
        self.calls.append([len(w) for w in windows])
        out = []
        for w in windows:
            lg = np.zeros((len(w), len(LABELS)), dtype=np.float32)
            for i, t in enumerate(w):
                lg[i, t - 100 if t >= 100 else 0] = 5.0
            out.append(lg)
        return out


def red(**kw):
    return A.AzNerRedactor(backend=FakeBackend(), **kw)


# ------------------------------------------------------------------ registration
def test_names_registered_and_old_names_unchanged():
    old = ["R0", "R1", "R1h", "R1l", "R1np", "R1hnp", "R3", "R3h", "R4", "R4h", "R4np", "R4hnp", "R_oracle"]
    assert redact.ALL_NAMES[:len(old)] == old
    assert redact.ALL_NAMES[len(old):len(old) + 4] == ["R2", "R2h", "R2R1np", "R2R4np"]
    assert set(redact.AZNER_NAMES) == {"R2", "R2h", "R2R1np", "R2R4np"}
    reds = redact.build(["R0", "R1", "R1np"])           # no model is loaded for the rule redactors
    assert set(reds) == {"R0", "R1", "R1np"}
    with pytest.raises(ValueError):
        redact.build(["R9"])




def test_missing_model_dir_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="az-ner model directory"):
        A.AzNerRedactor(model_dir=tmp_path / "nope")


# ------------------------------------------------------------------ windows
def test_plan_windows_properties_on_random_inputs():
    rnd = random.Random(0)
    for _ in range(300):
        counts = [rnd.choice([1, 1, 2, 3, 7]) for _ in range(rnd.randint(1, 120))]
        mb, ov = rnd.randint(8, 40), rnd.randint(0, 7)
        wins = A.plan_windows(counts, mb, ov)
        cum = np.concatenate([[0], np.cumsum(counts)])
        assert wins[0][0] == 0 and wins[-1][1] == len(counts)
        covered = set()
        for (s, e), nxt in zip(wins, wins[1:] + [None]):
            assert e > s
            assert cum[e] - cum[s] <= mb or e - s == 1            # fits, unless a single word is longer
            covered |= set(range(s, e))
            if nxt:
                assert nxt[0] > s                                   # progress
                assert nxt[0] <= e                                  # no gap
                assert cum[e] - cum[nxt[0]] <= ov or nxt[0] == e    # overlap bound
        assert covered == set(range(len(counts)))


def test_long_segment_is_cut_into_windows_and_every_word_is_covered():
    r = red(segmentation="page", max_tokens=24, overlap=8)
    text = "Bu gün " * 100 + "Rəşad Əliyev " + "və s " * 100
    assert r.window_count(text) > 3
    sp = r.redact(text)
    assert [text[s.start:s.end] for s in sp] == ["Rəşad Əliyev"]
    assert max(max(c) for c in r.backend.calls) <= 24


def test_windowed_run_equals_unwindowed_run_with_a_context_free_model():
    rnd = random.Random(1)
    words = ["Rəşad", "Əliyev", "Vəli", "Quliyev", "Bakı", "Azercell", "və", "işləyir", "şirkətində", "orada", "Sabah", "gəlir"]
    for _ in range(40):
        text = " ".join(rnd.choice(words) for _ in range(rnd.randint(1, 150)))
        a = red(segmentation="page", max_tokens=10_000).redact(text)
        b = red(segmentation="page", max_tokens=30, overlap=10).redact(text)
        assert a == b
        validate_spans(text, b)


def test_a_name_that_straddles_a_window_boundary_is_one_entity():
    r = red(segmentation="page", max_tokens=12, overlap=6)
    for pad in range(0, 14):
        text = "Bu gün " * pad + "Rəşad Əliyev gəldi"
        sp = r.redact(text)
        assert [text[s.start:s.end] for s in sp] == ["Rəşad Əliyev"], pad


# ------------------------------------------------------------------ output contract
def test_only_per_is_returned_org_and_loc_go_to_diagnostics():
    r = red()
    text = "Rəşad Əliyev Bakı Azercell şirkətində işləyir."
    sp = r.redact(text)
    assert {s.label for s in sp} == {"PER"}
    assert [text[s.start:s.end] for s in sp] == ["Rəşad Əliyev"]
    diag = r.diagnostics_for(text)
    assert {s.label for s in diag} == {"LOC", "ORG"}
    assert sorted(text[s.start:s.end] for s in diag) == ["Azercell", "Bakı"]
    validate_spans(text, diag)


def test_offsets_are_valid_on_the_passed_text_with_odd_characters():
    r = red()
    text = "Rə​şad Əliyev,\n(Vəli  Quliyev) \"Rəşad\" «Əliyev» i̇ ç̧ Rəşad"
    sp = r.redact(text)
    validate_spans(text, sp)
    for s in sp:
        assert text[s.start] not in "\"'«»“”()[] \n" and text[s.end - 1] not in "\"'«»“”()[] \n"
    assert text[sp[0].start:sp[0].end].startswith("Rə")


def test_empty_and_whitespace_texts():
    r = red()
    assert r.redact("") == [] and r.redact("  \n ") == []
    assert r.redact_many(["", "Rəşad Əliyev"])[0] == []


def test_sentence_splitting_keeps_initials_and_abbreviations():
    s = [x[0] for x in A.split_sentences_with_offsets("İmza: Ə. Rəşad gəldi. Sonra dr. Vəli getdi!\nYeni sətir")]
    assert s == ["İmza: Ə. Rəşad gəldi.", "Sonra dr. Vəli getdi!", "Yeni sətir"]


def test_constrained_viterbi_repairs_an_orphan_inner_tag():
    em = np.zeros((3, 7), dtype=np.float32)
    em[0, 0] = em[2, 0] = 5
    em[1, 2] = 5                                    # I-PER after O is not allowed
    path = A.constrained_viterbi(em, LABELS)
    assert LABELS[path[1]] != "I-PER" or LABELS[path[0]] in ("B-PER", "I-PER")


def test_text_hygiene_repairs_mixed_script_tokens_and_keeps_raw_offsets():
    text = "Әliyev  Rәşad"                            # Cyrillic Ә and ә inside Latin words
    toks = A.tokenize_with_offsets(text)
    assert [t for t, _, _ in toks] == ["Əliyev", "Rəşad"]
    assert [(text[a:b]) for _, a, b in toks] == ["Әliyev", "Rәşad"]


def test_homoglyph_wrapper_offsets_are_valid_on_the_original_text():
    r2 = Memo(red())
    r2h = Homoglyph(r2, "R2h")
    text = "Rəşad Əliyev gəldi. Rәşad Ӏ"                # the second name has a Cyrillic schwa
    sp = r2h.redact(text)
    validate_spans(text, sp)
    assert all(s.label == "PER" for s in sp)
    assert len(sp) >= 1


def test_memo_forwards_diagnostics():
    r2 = Memo(red())
    text = "Bakı Rəşad"
    r2.redact(text)
    assert [s.label for s in r2.diagnostics_for(text)] == ["LOC"]


# ------------------------------------------------------------------ slow: the real checkpoint
@pytest.fixture(scope="module")
def real():
    import os
    path = os.environ.get(A.ENV_MODEL_DIR) or A.DEFAULT_MODEL_DIR
    if not path or not os.path.exists(os.path.join(path, "config.json")):
        pytest.skip("az-ner checkpoint not found")
    pytest.importorskip("torch")
    return A.AzNerRedactor(model_dir=path)


@pytest.mark.slow
def test_real_model_finds_names_only_and_records_org_loc(real):
    text = "Mən, Əkrəm Yaqublu, Bakıda yaşayıram. Azərbaycan Respublikası Prezidentinin Aparatı cavab verdi."
    sp = real.redact(text)
    validate_spans(text, sp)
    assert {s.label for s in sp} == {"PER"}
    assert any(text[s.start:s.end] == "Əkrəm Yaqublu" for s in sp)
    assert {s.label for s in real.diagnostics_for(text)} <= {"ORG", "LOC"}
    assert real.diagnostics_for(text), "the place and the organisation must be recorded"


@pytest.mark.slow
def test_real_model_long_page_in_page_mode_uses_windows_and_exact_offsets(real):
    filler = "Müqavilənin şərtləri tərəflər tərəfindən nəzərdən keçirilib və razılaşdırılıb "
    text = "Rəşad Əliyev gəldi. " + filler * 60 + "Sonra Vəli Quliyev getdi. " + filler * 60 + "Sonda Elnur Hüseynov imza atdı."
    page = A.AzNerRedactor(segmentation="page")
    assert page.window_count(text) >= 3
    sp = page.redact(text)
    validate_spans(text, sp)
    got = [text[s.start:s.end] for s in sp]
    assert "Rəşad Əliyev" in got and "Vəli Quliyev" in got and "Elnur Hüseynov" in got


@pytest.mark.slow
def test_real_model_registry_builds_all_four_names():
    try:
        from src.redact.v4 import snapshot_path
        snapshot_path()
    except FileNotFoundError:
        pytest.skip("v4 is not in the HF cache")
    import os
    if not os.path.exists(os.path.join(os.environ.get(A.ENV_MODEL_DIR) or A.DEFAULT_MODEL_DIR or "", "config.json")):
        pytest.skip("az-ner checkpoint not found")
    reds = redact.build(["R2", "R2h", "R2R1np", "R2R4np", "R3", "R4np"])
    text = "Rəşad Əliyev, FİN: 5ARPXK1, tel: +994 50 123 45 67."
    spans = {n: [(s.start, s.end, s.label) for s in r.redact(text)] for n, r in reds.items()}
    assert all(lab == "PER" for _, _, lab in spans["R2"])
    for n in ("R2", "R2h", "R2R1np", "R2R4np"):
        validate_spans(text, reds[n].redact(text))
    assert set(spans["R2"]) <= set(spans["R2R1np"]) and set(spans["R2"]) <= set(spans["R2R4np"])
    assert set(spans["R4np"]) <= set(spans["R2R4np"])
