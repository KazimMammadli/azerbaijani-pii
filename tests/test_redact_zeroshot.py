"""Z1 (GLiNER zero-shot). The fast tests use a fake model (no `gliner` package, no weights); the slow tests need the `gliner` package
(`~/.venvs/gliner`) and the cached `urchade/gliner_multi-v2.1`."""
import os
import random
import re

import pytest

from src.redact import zeroshot as Z
from src.redact.base import validate_spans

# frozen before the first run on az-rag pages; a change must be deliberate and must be reported
FROZEN_PROMPT_SHA256 = "3e168608d4a2e0f75756628890d20d4c7aa05cf3cfa9f6aae64e8bbf07060cfa"


class FakeGliner:
    """Context-free fake of `GLiNER.inference`: every word of LEX is an entity of the given label index with a fixed score.
    A window is a text; spans are character offsets inside it; the fake refuses windows above `max_words` (the real model truncates)."""
    LEX = {"Rəşad": (0, 0.9), "Əliyev": (1, 0.8), "Bakı": (13, 0.6), "Vəli": (0, 0.4)}

    def __init__(self, max_words=384):
        self.max_words = max_words
        self.calls = []

    def inference(self, texts, labels, flat_ner=True, threshold=0.5, multi_label=False, batch_size=8):
        assert len(labels) == 16
        out = []
        for t in texts:
            ws = list(Z.WORD_RE.finditer(t))
            assert len(ws) <= self.max_words
            self.calls.append(len(ws))
            ents = []
            for m in ws:
                if m.group() in self.LEX:
                    k, sc = self.LEX[m.group()]
                    if sc >= threshold:
                        ents.append({"start": m.start(), "end": m.end(), "text": m.group(), "label": labels[k], "score": sc})
            out.append(ents)
        return out


def runner(**kw):
    return Z.GlinerRunner(model=FakeGliner(), **kw)


# ------------------------------------------------------------------ prompts
def test_prompt_variants_are_sixteen_distinct_labels_each_in_canonical_order():
    assert len(Z.CANON) == 16 and len(set(Z.CANON)) == 16
    for v, labs in Z.PROMPTS.items():
        assert len(labs) == 16 and len(set(labs)) == 16, v
    assert set(Z.PROMPTS) == {"v1", "v2", "v3"}
    assert Z.PROMPTS["v1"][:4] == ["first name", "surname", "patronymic", "FIN code"]          # the pre-declared plain variant
    assert Z.PROMPTS["v2"][0] == "person's given name"


def test_prompts_are_frozen():
    assert Z.PROMPT_SHA256 == FROZEN_PROMPT_SHA256


# ------------------------------------------------------------------ windows
def test_word_windows_have_own_regions_that_tile_the_page():
    rnd = random.Random(0)
    for _ in range(300):
        stride = rnd.choice([2, 4, 8, 16])
        window = stride + 2 * rnd.choice([1, 2, 4])
        n = rnd.randint(0, 200)
        wins = Z.plan_word_windows(n, window, stride)
        assert wins[0][2] == 0 and wins[-1][3] == n
        covered = []
        for (s, e, os_, oe), nxt in zip(wins, wins[1:] + [None]):
            assert e - s <= window and s <= os_ <= oe <= e
            covered += list(range(os_, oe))
            if nxt:
                assert nxt[0] == s + stride and oe == nxt[2]
        assert covered == list(range(n))


def test_bad_window_sizes_are_rejected():
    with pytest.raises(ValueError):
        Z.plan_word_windows(100, 10, 10)
    with pytest.raises(ValueError):
        Z.plan_word_windows(100, 11, 4)


# ------------------------------------------------------------------ redactor
def test_offsets_labels_and_threshold():
    r = runner(floor=0.3)
    text = "Salam, Rəşad Əliyev Bakı şəhərində, Vəli oğlu."
    z5 = Z.GlinerRedactor(r, "v1", 0.5)
    sp = z5.redact(text)
    validate_spans(text, sp)
    assert [(text[s.start:s.end], s.label) for s in sp] == [("Rəşad", "GIVENNAME"), ("Əliyev", "SURNAME"), ("Bakı", "CITY")]
    z3 = Z.GlinerRedactor(r, "v1", 0.3)
    assert [text[s.start:s.end] for s in z3.redact(text)] == ["Rəşad", "Əliyev", "Bakı", "Vəli"]
    z7 = Z.GlinerRedactor(r, "v1", 0.7)
    assert [text[s.start:s.end] for s in z7.redact(text)] == ["Rəşad", "Əliyev"]


def test_variants_map_their_own_label_strings_to_the_same_canonical_labels():
    r = runner()
    text = "Rəşad Əliyev Bakı"
    got = {v: [s.label for s in Z.GlinerRedactor(r, v, 0.5).redact(text)] for v in Z.PROMPTS}
    assert got["v1"] == got["v2"] == got["v3"] == ["GIVENNAME", "SURNAME", "CITY"]


def test_threshold_below_the_floor_is_rejected_and_unknown_variant_too():
    with pytest.raises(ValueError):
        Z.GlinerRedactor(runner(floor=0.5), "v1", 0.3)
    with pytest.raises(ValueError):
        Z.GlinerRedactor(runner(), "v9", 0.5)


def test_windowed_run_equals_unwindowed_run_for_a_context_free_model():
    rnd = random.Random(2)
    words = ["Rəşad", "Əliyev", "Vəli", "Bakı", "və", "işləyir", "orada", "Sabah", "gəlir", ",", "-"]
    for _ in range(40):
        text = " ".join(rnd.choice(words) for _ in range(rnd.randint(1, 400)))
        big = Z.GlinerRunner(model=FakeGliner(max_words=10 ** 6), window_words=10 ** 5 - 1, stride_words=10 ** 5 - 3, floor=0.3)
        a = Z.GlinerRedactor(big, "v1", 0.3).redact(text)
        r = runner(window_words=40, stride_words=20, floor=0.3)
        b = Z.GlinerRedactor(r, "v1", 0.3).redact(text)
        assert a == b
        validate_spans(text, b)
        assert max(r.model.calls) <= 40


def test_long_page_is_cut_so_that_the_model_never_sees_more_than_the_window():
    r = runner(floor=0.3)
    text = "Bu gün hava yaxşıdır. " * 400 + "Rəşad Əliyev"
    assert r.window_count(text) > 3
    sp = Z.GlinerRedactor(r, "v1", 0.5).redact(text)
    assert [text[s.start:s.end] for s in sp] == ["Rəşad", "Əliyev"]
    assert max(r.model.calls) <= 256


def test_empty_and_blank_pages():
    z = Z.GlinerRedactor(runner(), "v1", 0.5)
    assert z.redact("") == [] and z.redact("  \n ") == []


def test_cache_is_used_per_variant():
    r = runner()
    z1, z2 = Z.GlinerRedactor(r, "v1", 0.5), Z.GlinerRedactor(r, "v2", 0.5)
    z1.redact("Rəşad")
    n = len(r.model.calls)
    z1.redact("Rəşad")
    assert len(r.model.calls) == n
    z2.redact("Rəşad")
    assert len(r.model.calls) == n + 1


# ------------------------------------------------------------------ registry
def test_registry_names_and_default_lists():
    from src import redact
    assert {"Z1", "Z1d", "Z1az", "Z1R1np"} <= set(redact.ALL_NAMES)
    assert redact.ZEROSHOT_NAMES == ("Z1", "Z1d", "Z1az", "Z1R1np")


# ------------------------------------------------------------------ slow
def _gliner():
    pytest.importorskip("gliner")
    from src.redact.localdoc import hub_snapshot
    try:
        hub_snapshot(Z.REPO)
    except FileNotFoundError:
        pytest.skip("gliner_multi-v2.1 is not in the HF cache")
    return Z.GlinerRunner(floor=0.3)


@pytest.fixture(scope="module")
def real():
    return _gliner()


@pytest.mark.slow
def test_real_model_finds_a_phone_and_a_date_with_exact_offsets(real):
    text = "Müştəri Rəşad Əliyev, doğum tarixi 05.03.1987, telefon +994 50 123 45 67, e-poçt rashad@mail.az."
    sp = Z.GlinerRedactor(real, "v1", 0.3).redact(text)
    validate_spans(text, sp)
    got = {(text[s.start:s.end], s.label) for s in sp}
    assert any(t.startswith("+994") and l == "TELEPHONENUM" for t, l in got)
    assert any("05.03.1987" in t for t, _ in got)
    assert any("rashad@mail.az" in t for t, _ in got)


@pytest.mark.slow
def test_real_model_higher_threshold_equals_filtering_a_lower_threshold_run(real):
    text = "Müştəri Rəşad Əliyev, doğum tarixi 05.03.1987, telefon +994 50 123 45 67, Bakı şəhəri, Nizami küçəsi 45. " * 3
    lo = Z.GlinerRedactor(real, "v1", 0.3).redact(text)
    for th in (0.5, 0.7):
        direct = Z.GlinerRunner(model=real.model, floor=th)
        direct.device, direct.fp16 = real.device, real.fp16
        assert Z.GlinerRedactor(direct, "v1", th).redact(text) == Z.GlinerRedactor(real, "v1", th).redact(text) == [s for s in lo if s.score >= th - 1e-12]


@pytest.mark.slow
def test_real_model_long_page_finds_the_entity_in_the_last_window(real):
    tail = " Əlaqə telefonu: +994 50 123 45 67."
    text = "Bu müqavilə sabah imzalanacaq və tərəflər razılığa gəliblər. " * 120 + tail
    assert real.window_count(text) >= 3
    sp = Z.GlinerRedactor(real, "v1", 0.3).redact(text)
    validate_spans(text, sp)
    assert any(s.start > len(text) - 60 for s in sp)


@pytest.mark.slow
def test_gliner_backbone_tokenizer_matches_raw_sentencepiece(real):
    """transformers 5 prints a (spurious for this model) 'incorrect regex pattern' warning for the mdeberta tokenizer; its ids must equal raw sentencepiece."""
    spm = pytest.importorskip("sentencepiece")
    import glob
    d = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--microsoft--mdeberta-v3-base/snapshots/*"))
    if not d:
        pytest.skip("mdeberta-v3-base tokenizer files are not cached")
    sp = spm.SentencePieceProcessor(model_file=d[0] + "/spm.model")
    tok = real.model.data_processor.transformer_tokenizer
    for w in "Rəşad Əliyev Bakı şəhəri Nizami küçəsi 45 +994 50 123 45 67 FİN 5ARX2BP AZ21NABZ00000000137010001944 rashad@mail.az ƏMƏK HAQQI Quliyevin oğlu".split():
        assert tok(w, add_special_tokens=False)["input_ids"] == sp.encode(w), w
