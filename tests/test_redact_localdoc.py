"""R_v2, R_v3, R_v3pp (LocalDoc v2 / v3). The fast tests use a fake backend (no model); the tests marked slow load the cached weights."""
import random
import re

import numpy as np
import pytest

from src import redact
from src.redact import localdoc as L
from src.redact.base import validate_spans
from src.redact.compose import Memo, Union

LABELS = ["O", "B-GIVENNAME", "B-SURNAME", "B-CITY", "B-STREET", "I-STREET", "I-GIVENNAME"]
LEX = {"rəşad": 1, "əliyev": 2, "bakı": 3, "nizami": 4, "küçəsi": 5, "vəli": 1}     # lower-case word -> label id


class FakeBackend:
    """One token per white-space word; the label id of a word comes from LEX (context free)."""
    labels = LABELS

    def __init__(self):
        self.calls = []

    def encode(self, text):
        m = list(re.finditer(r"\S+", text))
        return [100 + LEX.get(x.group(), 0) for x in m], [(x.start(), x.end()) for x in m]

    def probs(self, windows):
        self.calls.append([len(w) for w in windows])
        out = []
        for w in windows:
            p = np.zeros((len(w), len(LABELS)))
            for i, t in enumerate(w):
                p[i, t - 100] = 0.9
                p[i, 0] += 0.1 if t != 100 else 0.0
            out.append(p)
        return out


def red(**kw):
    return L.TokenNerRedactor("fake/repo", "R_v2", backend=FakeBackend(), **kw)


# ------------------------------------------------------------------ registration
def test_new_names_are_registered_after_the_old_ones_and_nothing_old_changed():
    old = ["R0", "R1", "R1h", "R1l", "R1np", "R1hnp", "R3", "R3h", "R4", "R4h", "R4np", "R4hnp", "R_oracle", "R2", "R2h", "R2R1np", "R2R4np"]
    assert redact.ALL_NAMES[:len(old)] == old
    assert redact.ALL_NAMES[len(old):] == ["R_v2", "R_v3", "R_v3pp", "R_v2R1np", "R_v3R1np", "Z1", "Z1d", "Z1az", "Z1R1np"]
    assert redact.AZNER_NAMES == ("R2", "R2h", "R2R1np", "R2R4np")
    assert set(redact.LOCALDOC_NAMES) == {"R_v2", "R_v3", "R_v3pp", "R_v2R1np", "R_v3R1np"}
    assert set(redact.ZEROSHOT_NAMES) == {"Z1", "Z1d", "Z1az", "Z1R1np"}
    assert not set(redact.LOCALDOC_NAMES) & set(redact.AZNER_NAMES)


def test_building_the_rule_redactors_does_not_load_a_model():
    reds = redact.build(["R0", "R1", "R1np"])
    assert set(reds) == {"R0", "R1", "R1np"}




def test_missing_cache_is_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="not in the local HF cache"):
        L.hub_snapshot("LocalDoc/private_ner_azerbaijani_v2")


# ------------------------------------------------------------------ helpers
def test_lowercase_keeps_the_length_and_is_str_lower_otherwise():
    s = "İLHAM Əliyev IŞIQ İ.Ə."
    assert len(L.lower_len(s)) == len(s)
    assert L.lower_len(s) == "ilham əliyev ışıq i.ə.".replace("ışıq", "işiq")
    assert L.lower_len("Salam, Bakı") == "salam, bakı"


def test_decode_bio_follows_the_card_rules():
    offs = [(0, 3), (4, 8), (9, 12), (13, 16), (17, 20)]
    sc = [0.9] * 5
    assert L.decode_bio(["B-A", "I-A", "O", "B-B", "I-A"], offs, sc) == [(0, 8, "A", 0.9), (13, 16, "B", 0.9)]
    assert [x[:3] for x in L.decode_bio(["B-A", "B-A", "I-A"], offs[:3], sc[:3])] == [(0, 3, "A"), (4, 12, "A")]
    assert L.decode_bio(["I-A", "O"], offs[:2], sc[:2]) == []                           # an orphan I opens nothing


def test_plan_token_windows_cover_everything_with_the_requested_overlap():
    rnd = random.Random(0)
    for _ in range(200):
        body, ov = rnd.randint(5, 40), rnd.randint(0, 4)
        n = rnd.randint(0, 200)
        wins = L.plan_token_windows(n, body, ov)
        assert wins[0][0] == 0 and wins[-1][1] == n
        for (a, b), nxt in zip(wins, wins[1:] + [None]):
            assert b - a <= body
            if nxt:
                assert nxt[0] == a + body - ov and nxt[0] <= b


# ------------------------------------------------------------------ redactor with the fake backend
def test_entities_are_found_with_exact_character_offsets_and_labels():
    r = red()
    text = "Salam,  Rəşad Əliyev Bakı şəhərində, Nizami küçəsi 45."
    sp = r.redact(text)
    validate_spans(text, sp)
    assert [(text[s.start:s.end], s.label) for s in sp] == [("Rəşad", "GIVENNAME"), ("Əliyev", "SURNAME"), ("Bakı", "CITY"),
                                                              ("Nizami küçəsi", "STREET")]


def test_capital_dotted_i_does_not_shift_offsets():
    r = red()
    text = "İLHAM İLHAM " * 5 + "Rəşad Əliyev"
    sp = r.redact(text)
    assert [text[s.start:s.end] for s in sp] == ["Rəşad", "Əliyev"]


def test_windowed_run_equals_unwindowed_run_with_a_context_free_model():
    rnd = random.Random(1)
    words = ["Rəşad", "Əliyev", "Vəli", "Bakı", "Nizami", "küçəsi", "və", "işləyir", "orada", "Sabah", "gəlir"]
    for _ in range(40):
        text = " ".join(rnd.choice(words) for _ in range(rnd.randint(1, 150)))
        a = red(window=10 ** 6, overlap=0).redact(text)
        b = red(window=30, overlap=10).redact(text)
        assert a == b
        validate_spans(text, b)


def test_a_two_token_entity_across_a_window_edge_is_one_entity():
    r = red(window=12, overlap=6)
    for pad in range(0, 14):
        text = "bu gün " * pad + "Nizami küçəsi gəldi"
        sp = r.redact(text)
        assert [text[s.start:s.end] for s in sp] == ["Nizami küçəsi"], pad


def test_window_count_and_memo():
    r = red(window=10, overlap=4)
    assert r.window_count("a " * 5) == 1 and r.window_count("a " * 25) > 2
    r.redact("Rəşad Əliyev")
    n = len(r.backend.calls)
    r.redact("Rəşad Əliyev")
    assert len(r.backend.calls) == n
    r.clear_cache()
    r.redact("Rəşad Əliyev")
    assert len(r.backend.calls) == n + 1


def test_bad_overlap_is_rejected():
    with pytest.raises(ValueError):
        red(window=10, overlap=10)


def test_union_with_rules_keeps_both_spans():
    from src.redact.rules import RuleRedactor
    r = Union([Memo(red()), RuleRedactor(strict=True, passport=False)], "R_v2R1np")
    text = "Rəşad Əliyev, tel +994 50 123 45 67."
    sp = r.redact(text)
    assert any(s.label == "GIVENNAME" for s in sp) and any(s.label == "TELEPHONENUM" for s in sp)
    validate_spans(text, sp)


# ------------------------------------------------------------------ slow: the cached weights
pytestmark_slow = pytest.mark.slow


def _have(repo):
    try:
        L.hub_snapshot(repo)
        return True
    except FileNotFoundError:
        return False


@pytest.fixture(scope="module")
def v2():
    if not (_have(L.V2_REPO) and _have(L.TOKENIZER_V2)):
        pytest.skip("LocalDoc v2 is not in the HF cache")
    return L.v2_redactor()


@pytest.fixture(scope="module")
def v3():
    if not _have(L.V3_REPO):
        pytest.skip("LocalDoc v3 is not in the HF cache")
    return L.v3_redactor()


@pytest.mark.slow
def test_v2_finds_the_card_example_with_exact_offsets(v2):
    text = "Salam, mənim adım Əli Hüseynovdu. Doğum tarixim 15.05.1990-dır. Telefon nömrəm +994552345678-dir."
    sp = v2.redact(text)
    validate_spans(text, sp)
    got = {(text[s.start:s.end], s.label) for s in sp}
    assert ("Əli", "GIVENNAME") in got and ("15.05.1990", "DATE") in got and ("+994552345678", "TELEPHONENUM") in got


@pytest.mark.slow
def test_v3_finds_the_card_example_with_exact_offsets(v3):
    text = "Hörmətli Əhməd Süleymanlı, 05.03.1987 tarixli müraciətiniz qəbul edildi. Əlaqə: 055-234-67-89."
    sp = v3.redact(text)
    validate_spans(text, sp)
    got = {(text[s.start:s.end], s.label) for s in sp}
    assert ("Əhməd", "GIVENNAME") in got and ("05.03.1987", "DATE") in got


@pytest.mark.slow
@pytest.mark.parametrize("which", ["v2", "v3"])
def test_long_text_windows_find_an_entity_in_the_last_window(which, request):
    r = request.getfixturevalue(which)
    tail = " Əlaqə telefonu: +994 50 123 45 67."
    text = "Bu müqavilə sabah imzalanacaq və tərəflər razılığa gəliblər. " * 120 + tail
    assert r.window_count(text) >= 3
    sp = r.redact(text)
    validate_spans(text, sp)
    ph = [s for s in sp if s.label == "TELEPHONENUM"]
    assert ph and ph[-1].start > len(text) - 60 and "50 123" in text[ph[-1].start:ph[-1].end + 8]


@pytest.mark.slow
def test_v3_text_that_fits_one_window_equals_the_card_decoder(v3):
    """The card's own predict() (token-level BIO, strip) on a short text must give the same spans as the windowed redactor."""
    import torch
    b = v3.backend
    text = "Müştəri: Gülarə Məmmədli, 67 yaş. Pasport: AZE 1234567. Email: gulare@mail.az. Tel: 012-456-78-90."
    low = text.lower()
    enc = b.tok(low, return_tensors="pt", return_offsets_mapping=True, return_special_tokens_mask=True, truncation=True, max_length=512)
    offs, sm = enc.pop("offset_mapping")[0], enc.pop("special_tokens_mask")[0]
    with torch.no_grad():
        lg = b.model(**{k: v.to(b.device) for k, v in enc.items()}).logits
    pred = lg.argmax(-1)[0].cpu()
    keep = [i for i in range(len(sm)) if not sm[i]]
    labs = [b.labels[int(pred[i])] for i in keep]
    ref = [(s, e, t) for s, e, t, _ in L.decode_bio(labs, [(int(offs[i][0]), int(offs[i][1])) for i in keep], [1.0] * len(keep))]
    got = [(s.start, s.end, s.label) for s in v3.redact(text)]
    def strip(s, e):                                    # the card strips white space from the span (`raw.strip()` and a shifted start)
        raw = text[s:e]
        return s + len(raw) - len(raw.lstrip()), s + len(raw) - len(raw.lstrip()) + len(raw.strip())
    want = [(*strip(s, e), t) for s, e, t in ref if s < e]
    assert got == [w for w in want if w[0] < w[1]]


@pytest.mark.slow
def test_v3pp_uses_v4_postprocessing_on_v3_weights_and_keeps_offsets():
    from src.redact.v4 import snapshot_path
    if not (_have(L.V3_REPO)):
        pytest.skip("v3 is not in the HF cache")
    try:
        snapshot_path()
    except FileNotFoundError:
        pytest.skip("v4 is not in the HF cache")
    r = L.V3ppRedactor()
    text = "Elçinə zəng edin, Nigarın nömrəsi dəyişib: +994 70 555 12 34. Bakıda yaşayır."
    sp = r.redact(text)
    validate_spans(text, sp)
    got = {(text[s.start:s.end], s.label) for s in sp}
    assert ("Elçin", "GIVENNAME") in got                      # suffix trimmed by v4's dictionary ("Elçinə" -> "Elçin")
    assert any(l == "TELEPHONENUM" for _, l in got)


@pytest.mark.slow
def test_v2_text_that_fits_one_window_equals_the_card_code(v2):
    """The v2 card's `predict` (lower(), padding to 512, token-level B/I) on the card's example text gives the same spans."""
    import torch
    b = v2.backend
    text = ("Salam, mənim adım Əli Hüseynovdu. Doğum tarixim 15.05.1990-dır. Bakı şəhərində, 28 may küçəsi 4 ünvanında yaşayıram. "
            "Telefon nömrəm +994552345678-dir. Mən 4169741358254152 nömrəli kartdan ödəniş etmişəm. Sifarişim nə vaxt çatdırılcaq ?")
    inp = b.tok(text.lower(), return_tensors="pt", max_length=512, padding="max_length", truncation=True, return_offsets_mapping=True)
    offs = inp.pop("offset_mapping").numpy()[0]
    with torch.no_grad():
        pred = b.model(**{k: v.to(b.device) for k, v in inp.items()}).logits.argmax(2)[0].cpu().numpy()
    ref, cur = [], None
    for off, pid in zip(offs, pred):
        if off[0] == 0 and off[1] == 0:
            continue
        lab = b.labels[pid]
        if lab.startswith("B-"):
            if cur:
                ref.append(cur)
            cur = [int(off[0]), int(off[1]), lab[2:]]
        elif lab.startswith("I-") and cur is not None:
            if lab[2:] == cur[2]:
                cur[1] = int(off[1])
            else:
                ref.append(cur); cur = None
        elif lab == "O" and cur is not None:
            ref.append(cur); cur = None
    if cur:
        ref.append(cur)
    got = [(s.start, s.end, s.label) for s in v2.redact(text)]
    assert got == [tuple(x) for x in ref]
