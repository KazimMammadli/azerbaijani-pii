from src.gen2 import config as C
from src.pii_train.train_gliner import jsonl_to_gliner_examples


def test_pii_free_window_gets_full_label_set():
    ex = jsonl_to_gliner_examples([{"text": "Bu gün hava çox gözəldir.", "spans": []}])
    assert len(ex) == 1
    assert ex[0]["ner"] == []
    assert ex[0]["ner_labels"] == [C.GLINER_NAMES[k] for k in C.LABELS]


def test_positive_window_keeps_spans_and_all_labels():
    text = "Ad Əli Məmmədov"
    ex = jsonl_to_gliner_examples([{"text": text, "spans": [{"start": 3, "end": 6, "label": "GIVENNAME"}]}])
    assert ex[0]["tokenized_text"][1] == "Əli"
    assert ex[0]["ner"] == [[1, 1, "given name"]]
    assert set(C.GLINER_NAMES[k] for k in C.LABELS) <= set(ex[0]["ner_labels"])


def test_full_label_set_can_be_disabled():
    ex = jsonl_to_gliner_examples([{"text": "Salam dünya", "spans": []}], full_label_set=False)
    assert "ner_labels" not in ex[0]
