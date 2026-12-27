"""Unit tests for src/pii_train/ and scripts/06_build_pii_datasets.py."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.gen2 import config as C
from src.gen2 import render
from src.gen2.namebank import NameBank, normalize
from src.pii_train import api, bio, ext_localdoc, redactor, train_gliner, train_token_cls
from src.redact.base import Redactor, Span


@pytest.fixture(scope="module")
def bank() -> NameBank:
    return NameBank()


# --------------------------------------------------------------------------- 1. bio.py & NameBank
def test_bio_label_schema_39_tags():
    assert len(bio.ALL_LABELS) == 19
    assert bio.ALL_LABELS == tuple(C.LABELS) + (C.INITIAL_LABEL,)
    assert len(bio.BIO_TAGS) == 39
    assert bio.BIO_TAGS[0] == "O"
    assert bio.LABEL2ID["O"] == 0
    for lab in bio.ALL_LABELS:
        assert f"B-{lab}" in bio.LABEL2ID
        assert f"I-{lab}" in bio.LABEL2ID
        assert bio.ID2LABEL[bio.LABEL2ID[f"B-{lab}"]] == f"B-{lab}"


def test_bio_subword_align_roundtrip_and_repair():
    text = "Vətəndaş Rəşad Əliyev Rəşid oğluna ödəniş."
    spans = [
        {"start": 9, "end": 14, "label": "GIVENNAME", "text": "Rəşad"},
        {"start": 15, "end": 21, "label": "SURNAME", "text": "Əliyev"},
        {"start": 22, "end": 34, "label": "PATRONYMIC", "text": "Rəşid oğluna"},
    ]
    offsets = [
        (0, 0),
        (0, 5), (5, 8),
        (8, 11), (11, 14),
        (14, 18), (18, 21),
        (21, 24), (24, 27),
        (27, 31), (31, 34),
        (34, 41), (41, 42),
        (0, 0),
    ]
    label_ids = bio.align_spans_to_subwords(text, spans, offsets)
    # Zero -100 on non-special tokens!
    assert label_ids[0] == -100 and label_ids[-1] == -100
    assert all(lid != -100 for lid in label_ids[1:-1])

    got_tags = [None if lid == -100 else bio.ID2LABEL[lid] for lid in label_ids]
    assert got_tags[1:-1] == [
        "O", "O",
        "B-GIVENNAME", "I-GIVENNAME",
        "B-SURNAME", "I-SURNAME",
        "B-PATRONYMIC", "I-PATRONYMIC", "I-PATRONYMIC", "I-PATRONYMIC",
        "O", "O",
    ]

    decoded = bio.decode_bio_to_spans(got_tags, offsets, text=text)
    assert [(s.start, s.end, s.label) for s in decoded] == [
        (9, 14, "GIVENNAME"),
        (15, 21, "SURNAME"),
        (22, 34, "PATRONYMIC"),
    ]
    for s in decoded:
        assert text[s.start:s.end] == spans[["GIVENNAME", "SURNAME", "PATRONYMIC"].index(s.label)]["text"]

    # Repair orphan I- tags
    repaired = bio.repair_bio(["O", "I-GIVENNAME", "I-GIVENNAME", "I-SURNAME", "B-FIN", "I-TAXNUM"])
    assert repaired == ["O", "B-GIVENNAME", "I-GIVENNAME", "B-SURNAME", "B-FIN", "B-TAXNUM"]


@pytest.mark.needs_data
def test_xlmr_real_tokenizer_oracle_roundtrip_30_docs(bank: NameBank):
    """Real cached FacebookAI/xlm-roberta-base subword BIO alignment + decode must achieve >= 99% strict recall."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base", local_files_only=True)

    # First check explicit punctuation-adjacent edge cases
    edge_text = "_Rəşad_ (ENZS168) F.Məmmədov Bakı, mail@aurin.com.az)"
    edge_spans = [
        {"start": 1, "end": 6, "label": "GIVENNAME", "text": "Rəşad"},
        {"start": 9, "end": 16, "label": "FIN", "text": "ENZS168"},
        {"start": 20, "end": 28, "label": "SURNAME", "text": "Məmmədov"},
        {"start": 29, "end": 33, "label": "CITY", "text": "Bakı"},
        {"start": 35, "end": 52, "label": "EMAIL", "text": "mail@aurin.com.az"},
    ]
    enc = tok(edge_text, return_offsets_mapping=True)
    offs = [tuple(o) for o in enc["offset_mapping"]]
    lids = bio.align_spans_to_subwords(edge_text, edge_spans, offs)
    assert all(lid != -100 for lid, (s, e) in zip(lids, offs) if s < e)
    tags = [None if lid == -100 else bio.ID2LABEL[lid] for lid in lids]
    dec = bio.decode_bio_to_spans(tags, offs, text=edge_text)
    assert [(s.start, s.end, s.label) for s in dec] == [
        (sp["start"], sp["end"], sp["label"]) for sp in edge_spans
    ]

    # Now run oracle roundtrip across 30 gen2 docs covering filled_form and other families
    docs = render.generate_corpus(seed=2026, bank=bank, split="train", n=30, pii_free_frac=0.1)
    # Include an explicit filled_form sample as well
    docs.append(render.render_sample("filled_form", seed=77, bank=bank, split="train"))

    pred_docs: list[list[Span]] = []
    for d in docs:
        t = d["text"]
        e = tok(t, add_special_tokens=True, truncation=False, return_offsets_mapping=True)
        o = [tuple(x) for x in e["offset_mapping"]]
        al = bio.align_spans_to_subwords(t, d["spans"], o)
        tg = [None if lid == -100 else bio.ID2LABEL[lid] for lid in al]
        pred_docs.append(bio.decode_bio_to_spans(tg, o, text=t))

    metrics = bio.compute_span_f1(pred_docs, docs)
    assert metrics["micro"]["recall"] >= 0.99, metrics
    assert metrics["micro"]["precision"] >= 0.99, metrics


def test_bio_homoglyph_fold_and_long_text_windowing():
    raw = "Vәtәndaş Аydın Məmmәdov FİN: 1А2B3C4"
    folded = bio.prepare_text(raw, homoglyph_fold=True)
    assert len(folded) == len(raw)
    assert "ə" in folded and "ә" not in folded

    words = [f"w{i}" for i in range(420)]
    words[10] = "Həsən"
    words[260] = "Zaur"
    long_text = " ".join(words)
    wins = bio.split_word_windows(long_text, window_words=256, stride_words=128)
    assert len(wins) >= 2

    def fake_infer(win_text: str) -> list[Span]:
        out = []
        for target in ("Həsən", "Zaur"):
            idx = win_text.find(target)
            if idx != -1:
                out.append(Span(idx, idx + len(target), "GIVENNAME", 0.92))
        return out

    merged = bio.predict_long_text(long_text, fake_infer, window_words=256, stride_words=128)
    assert [long_text[s.start:s.end] for s in merged] == ["Həsən", "Zaur"]


def test_bio_span_f1():
    gold = [
        {"spans": [{"start": 0, "end": 5, "label": "GIVENNAME"}, {"start": 6, "end": 12, "label": "SURNAME"}], "metadata": {"pii_free": False}},
        {"spans": [], "metadata": {"pii_free": True}},
    ]
    preds = [
        [Span(0, 5, "GIVENNAME", 0.9), Span(6, 12, "SURNAME", 0.9)],
        [Span(0, 4, "GIVENNAME", 0.8)],
    ]
    metrics = bio.compute_span_f1(preds, gold)
    assert metrics["micro"]["tp"] == 2
    assert metrics["micro"]["fp"] == 1
    assert metrics["micro"]["fn"] == 0
    assert metrics["pii_free"]["total_docs"] == 1
    assert metrics["pii_free"]["fp_docs"] == 1
    assert metrics["pii_free"]["fp_spans"] == 1


# --------------------------------------------------------------------------- 2. ext_localdoc.py & forbidden translit
@pytest.mark.needs_data
def test_ext_localdoc_suffix_expansion_and_mapping(bank: NameBank):
    t1 = "Vətəndaş sevilin ərizəsi"
    sp1 = ext_localdoc.expand_stem_span(t1, [{"start": 9, "end": 14, "label": "GIVENNAME"}])
    assert sp1 == [{"start": 9, "end": 16, "label": "GIVENNAME", "text": "sevilin"}]

    t2 = "Validə Nəsirli'nin müraciəti"
    sp2 = ext_localdoc.expand_stem_span(
        t2,
        [{"start": 0, "end": 6, "label": "GIVENNAME"}, {"start": 7, "end": 14, "label": "SURNAME"}],
    )
    assert sp2 == [
        {"start": 0, "end": 6, "label": "GIVENNAME", "text": "Validə"},
        {"start": 7, "end": 18, "label": "SURNAME", "text": "Nəsirli'nin"},
    ]

    t3 = "nuranə aslanova-nın hesabı"
    sp3 = ext_localdoc.expand_stem_span(
        t3,
        [{"start": 0, "end": 6, "label": "GIVENNAME"}, {"start": 7, "end": 15, "label": "SURNAME"}],
    )
    assert sp3[1] == {"start": 7, "end": 19, "label": "SURNAME", "text": "aslanova-nın"}

    # Hyphenated uppercase compound ("Bakı-Sumqayıt") must NOT merge across '-'
    t_city = "Marşrut Bakı-Sumqayıt yoludur"
    sp_city = ext_localdoc.expand_stem_span(t_city, [{"start": 8, "end": 12, "label": "CITY"}])
    assert sp_city == [{"start": 8, "end": 12, "label": "CITY", "text": "Bakı"}]

    # Non-word labels never expanded; adjacent spans do not collide
    t4 = "Rəşad-Əliyev poçtu: a@b.az-dır"
    sp4 = ext_localdoc.expand_stem_span(
        t4,
        [
            {"start": 0, "end": 5, "label": "GIVENNAME"},
            {"start": 6, "end": 12, "label": "SURNAME"},
            {"start": 20, "end": 26, "label": "EMAIL"},
        ],
    )
    assert [s["text"] for s in sp4] == ["Rəşad", "Əliyev", "a@b.az"]

    row_zip = {
        "text": "Saat 14:00, yaşı 32, indeks AZ1000.",
        "spans": [
            {"start": 5, "end": 10, "label": "TIME"},
            {"start": 17, "end": 19, "label": "AGE"},
            {"start": 28, "end": 34, "label": "ZIPCODE"},
        ],
        "source": "llm_pii",
    }
    rec, reason = ext_localdoc.normalize_localdoc_row(row_zip, bank=bank)
    assert reason is None and rec is not None
    assert [(s["label"], s["text"]) for s in rec["spans"]] == [("POSTCODE", "AZ1000")]

    # Exact LocalDoc parquet schema: translated_text + JSON-encoded privacy_mask + uid + source
    row_parquet_schema = {
        "uid": "u1",
        "translated_text": "Fəhminin nümunə götürdüyü şəxslər",
        "privacy_mask": json.dumps([{"label": "GIVENNAME", "start": 0, "end": 6, "value": "Fəhmin"}]),
        "source": "original",
    }
    rec_pq, reason_pq = ext_localdoc.normalize_localdoc_row(row_parquet_schema, bank=bank)
    assert reason_pq is None and rec_pq is not None
    assert [(s["label"], s["text"]) for s in rec_pq["spans"]] == [("GIVENNAME", "Fəhminin")]

    # DRIVERLICENSENUM rows must be dropped entirely
    row_dl = {
        "text": "Sürücülük vəsiqəsi AB123456.",
        "spans": [{"start": 19, "end": 27, "label": "DRIVERLICENSENUM"}],
        "source": "llm_pii",
    }
    rec_dl, reason_dl = ext_localdoc.normalize_localdoc_row(row_dl, bank=bank)
    assert rec_dl is None and reason_dl == "driver_license"


@pytest.mark.needs_data
def test_ext_localdoc_date_filter_and_forbidden_translit_leakage(bank: NameBank):
    # Birth-context DATE before or after kept within same clause
    row_birth = {
        "text": "Doğum tarixi: 14.05.1991, kod AZ1000.",
        "spans": [
            {"start": 14, "end": 24, "label": "DATE"},
            {"start": 30, "end": 36, "label": "ZIPCODE"},
        ],
        "source": "llm_pii",
    }
    rec_b, reason_b = ext_localdoc.normalize_localdoc_row(row_birth, bank=bank)
    assert reason_b is None and rec_b is not None
    assert [s["label"] for s in rec_b["spans"]] == ["DATE", "POSTCODE"]

    row_after = {
        "text": "Vətəndaş 14.05.1991 təvəllüdlü şəxsdir.",
        "spans": [{"start": 9, "end": 19, "label": "DATE"}],
        "source": "llm_pii",
    }
    rec_a, reason_a = ext_localdoc.normalize_localdoc_row(row_after, bank=bank)
    assert reason_a is None and rec_a is not None
    assert [s["label"] for s in rec_a["spans"]] == ["DATE"]

    # Mixed birth + contract date separated by comma must drop row (contract date has no birth context in its clause)
    row_mixed_dates = {
        "text": "Doğum: 14.05.1991, müqavilə: 15.05.2025",
        "spans": [
            {"start": 7, "end": 17, "label": "DATE"},
            {"start": 29, "end": 39, "label": "DATE"},
        ],
        "source": "llm_pii",
    }
    rec_m, reason_m = ext_localdoc.normalize_localdoc_row(row_mixed_dates, bank=bank)
    assert rec_m is None and reason_m == "non_birth_date"

    # Pool A / CC0 transliterated names (Civan->Jivan, Cahid->Jahid, Rövşən->Rovshan, Rəşid->Rashid, Orxan->Orkhan)
    for trans_name in ("jivan", "jahid", "rovshan", "rashid", "orkhan"):
        assert normalize(trans_name) in bank.forbidden
        row_t = {
            "text": f"Salam {trans_name.capitalize()} gəldi.",
            "spans": [{"start": 6, "end": 6 + len(trans_name), "label": "GIVENNAME"}],
            "source": "translit_intl",
        }
        rec_t, reason_t = ext_localdoc.normalize_localdoc_row(row_t, bank=bank)
        assert rec_t is None and reason_t == "forbidden_name"


# --------------------------------------------------------------------------- 3. redactor.py & api.py & trainers
class _FakeTokenBackend:
    """Minimal deterministic mock backend matching PiiTokenRedactor's HFTokenClassificationBackend interface."""

    def __init__(self, target: str = "Tural", label: str = "GIVENNAME"):
        self.target = target
        self.label = label
        self.labels = list(bio.BIO_TAGS)
        self.max_body = 510

    def encode(self, text: str):
        tokens = []
        offsets = []
        for m in bio.WORD_RE.finditer(text):
            tokens.append(m.group())
            offsets.append((m.start(), m.end()))
        return tokens, offsets

    def probs(self, windows: list[list]):
        out = []
        o_idx = bio.LABEL2ID["O"]
        b_idx = bio.LABEL2ID[f"B-{self.label}"]
        for win in windows:
            arr = np.zeros((len(win), len(self.labels)), dtype=np.float32)
            arr[:, o_idx] = 0.99
            for i, tok in enumerate(win):
                if tok == self.target:
                    arr[i, o_idx] = 0.05
                    arr[i, b_idx] = 0.95
            out.append(arr)
        return out


def test_pii_token_redactor_mask_api_and_cli(tmp_path: Path, capsys):
    red = redactor.PiiTokenRedactor(model_dir="unused", backend=_FakeTokenBackend("Tural", "GIVENNAME"), min_prob=0.5)
    text = "Salam Тural necəsən?"
    spans = red.redact(text)
    assert len(spans) == 1
    assert spans[0].label == "GIVENNAME"
    assert text[spans[0].start:spans[0].end] == "Тural"

    masked_tag = api.mask(text, redactor=red, style="tag")
    assert masked_tag == "Salam [GIVENNAME] necəsən?"

    masked_red, ret_spans = api.mask(text, redactor=red, style="redact", return_spans=True)
    assert masked_red == "Salam ***** necəsən?"
    assert len(masked_red) == len(text)
    assert ret_spans == spans

    # Overlapping spans are masked as their union, labelled by the highest score; invalid spans raise ValueError
    s_ov = [Span(0, 5, "GIVENNAME", 0.6), Span(0, 12, "PATRONYMIC", 0.9)]
    assert api.mask_spans("Rəşad oğluna gəldi", s_ov, style="tag") == "[PATRONYMIC] gəldi"
    # a lower-scoring span that reaches further must not leave its tail visible
    assert api.mask_spans("AA 1234567 nömrəli", [Span(0, 2, "PASSPORTNUM", 0.9), Span(0, 10, "IDCARDNUM", 0.4)],
                          style="redact") == "*" * 10 + " nömrəli"
    with pytest.raises(ValueError):
        api.mask_spans("abc", [Span(0, 10, "FIN", 0.9)])

    # CLI smoke test via monkeypatched load_redactor
    orig_load = api.load_redactor
    api.load_redactor = lambda *a, **kw: red
    try:
        rc = api.main(["--model", str(tmp_path), "--text", text, "--json"])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["masked_text"] == "Salam [GIVENNAME] necəsən?"
        assert payload["spans"][0]["label"] == "GIVENNAME"
    finally:
        api.load_redactor = orig_load


def test_gliner_example_conversion_and_boundary_containment():
    words = [f"w{i}" for i in range(320)]
    words[5] = "Rəşad"
    words[127] = "Əli"
    words[128] = "oğlu"
    words[310] = "Bakı"
    text = " ".join(words)
    r_s = text.index("Rəşad")
    p_s = text.index("Əli oğlu")
    b_s = text.index("Bakı")
    rec = {
        "text": text,
        "spans": [
            {"start": r_s, "end": r_s + 5, "label": "GIVENNAME", "text": "Rəşad"},
            {"start": p_s, "end": p_s + 8, "label": "PATRONYMIC", "text": "Əli oğlu"},
            {"start": b_s, "end": b_s + 4, "label": "CITY", "text": "Bakı"},
        ],
    }
    exs = train_gliner.jsonl_to_gliner_examples([rec], window_words=256, stride_words=128)
    assert len(exs) >= 2
    # Every entity in every window must match the full span words (never truncated partial spans)
    all_ents = [(" ".join(ex["tokenized_text"][s : e + 1]), lab) for ex in exs for s, e, lab in ex["ner"]]
    assert ("Rəşad", C.GLINER_NAMES["GIVENNAME"]) in all_ents
    assert ("Əli oğlu", C.GLINER_NAMES["PATRONYMIC"]) in all_ents
    assert ("Bakı", C.GLINER_NAMES["CITY"]) in all_ents
    assert all(tok != "Əli" for tok, _ in all_ents)


def test_train_token_cls_skips_all_ignore_windows():
    class _MockTok:
        cls_token_id = 0
        sep_token_id = 2
        pad_token_id = 1

        def __call__(self, text, add_special_tokens=False, truncation=False, return_offsets_mapping=True):
            words = list(bio.WORD_RE.finditer(text))
            ids = [10 + i for i in range(len(words))]
            offs = [(m.start(), m.end()) for m in words]
            return {"input_ids": ids, "offset_mapping": offs}

    words = [f"w{i}" for i in range(25)]
    words[3] = "Rəşad"
    words[20] = "Bakı"
    text = " ".join(words)
    recs = [
        {
            "text": text,
            "spans": [
                {"start": text.index("Rəşad"), "end": text.index("Rəşad") + 5, "label": "GIVENNAME"},
                {"start": text.index("Bakı"), "end": text.index("Bakı") + 4, "label": "CITY"},
            ],
        }
    ]
    exs = train_token_cls.encode_dataset(recs, _MockTok(), max_len=16, overlap=4)
    assert len(exs) >= 2
    assert all(len(ex["input_ids"]) <= 16 for ex in exs)
    assert all(any(x != -100 for x in ex["labels"]) for ex in exs)
    batch = train_token_cls._collate_batch(exs[:2], pad_id=1)
    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape

    # Pathological all-empty-offset sequence yields 0 windows (never NaN)
    class _EmptyOffTok(_MockTok):
        def __call__(self, text, add_special_tokens=False, truncation=False, return_offsets_mapping=True):
            return {"input_ids": [10, 11], "offset_mapping": [(0, 0), (0, 0)]}

    assert train_token_cls.encode_dataset([{"text": "hi", "spans": []}], _EmptyOffTok(), max_len=16) == []


# --------------------------------------------------------------------------- 4. scripts/06_build_pii_datasets.py
@pytest.mark.needs_data
def test_build_pii_datasets_smoke(tmp_path: Path):
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "06_build_pii_datasets.py"
    spec = importlib.util.spec_from_file_location("build_pii_datasets", script_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    out_dir = tmp_path / "gen2"
    stats = mod.build_datasets(
        out_dir=out_dir,
        n_train=15,
        n_val=10,
        n_test=0,
        seed=2026,
        skip_external=True,
        skip_test=True,
    )
    assert (out_dir / "train.jsonl").exists()
    assert (out_dir / "val.jsonl").exists()
    assert (out_dir / "val_clean.jsonl").exists()
    assert not (out_dir / "test.jsonl").exists()
    assert (out_dir / "dataset_stats.json").exists()
    assert stats["splits"]["train"]["docs"] == 15
    assert stats["splits"]["val"]["docs"] == 10
    assert stats["splits"]["val_clean"]["docs"] == 10
    assert stats["splits"]["val_clean"]["noisy_docs"] == 0
    assert stats["leakage_violations"] == 0


@pytest.mark.needs_data
def test_build_pii_datasets_noisy_regression(tmp_path: Path):
    """Larger noisy build (350 train + 100 val) verifies pre-noise leakage check avoids false hyphenation splits."""
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "06_build_pii_datasets.py"
    spec = importlib.util.spec_from_file_location("build_pii_datasets_reg", script_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    out_dir = tmp_path / "gen2_reg"
    stats = mod.build_datasets(
        out_dir=out_dir,
        n_train=350,
        n_val=100,
        n_test=0,
        seed=20261209,
        skip_external=True,
        skip_test=True,
    )
    assert stats["leakage_violations"] == 0
    assert stats["splits"]["train"]["docs"] == 350
    assert stats["splits"]["train"]["noisy_docs"] == round(350 * 0.25)
    assert stats["splits"]["val"]["docs"] == 100
    assert stats["splits"]["val"]["noisy_docs"] == round(100 * 0.25)
    assert stats["splits"]["val_clean"]["noisy_docs"] == 0


def test_thresholded_redactor_filters_per_label():
    class _Fixed(Redactor):
        def redact(self, text):
            return [Span(0, 4, "GIVENNAME", 0.30), Span(5, 9, "CITY", 0.50), Span(10, 14, "FIN", 0.36)]

    red = api.ThresholdedRedactor(_Fixed(), {"GIVENNAME": 0.35, "CITY": 0.9}, default=0.35)
    assert [s.label for s in red.redact("aaaa bbbb cccc")] == ["FIN"]


def test_read_thresholds_and_rules_only_mode(tmp_path):
    f = tmp_path / "th.json"
    f.write_text('{"default": 0.4, "label_thresholds": {"CITY": 0.9}}', encoding="utf-8")
    assert api.read_thresholds(f) == ({"CITY": 0.9}, 0.4)
    text = "FİN: 5ZK8L2P, tel. +994 50 123 45 67, e-poçt test@example.com"
    assert api.mask(text, redactor=api.rules_only()) == "FİN: [FIN], tel. [TELEPHONENUM], e-poçt [EMAIL]"


def test_cli_rules_only_needs_no_model(capsys):
    assert api.main(["--rules-only", "--text", "FİN: 5ZK8L2P"]) == 0
    assert capsys.readouterr().out.strip() == "FİN: [FIN]"
    with pytest.raises(SystemExit):
        api.main(["--text", "x"])
