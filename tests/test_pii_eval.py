"""Unit tests for scripts/07_eval_pii_dev.py, scripts/08_eval_pii_final.py, and src/pii_train/eval_utils.py."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from src.redact.base import Redactor, Span


def _load_script(name: str):
    p = Path(__file__).resolve().parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


class _ScoreMockRedactor(Redactor):
    """Deterministic mock redactor emitting PII spans at 0.85 and false positives at 0.35."""

    def __init__(self, *, noisy_low: bool = True):
        self.name = "mock"
        self.noisy_low = noisy_low

    def redact(self, text: str) -> list[Span]:
        out: list[Span] = []
        for target, lab, sc in (("Rəşad", "GIVENNAME", 0.88), ("Əliyev", "SURNAME", 0.86), ("ABC1234", "FIN", 0.92)):
            idx = text.find(target)
            if idx != -1:
                out.append(Span(idx, idx + len(target), lab, sc))
        if self.noisy_low:
            # Emits low-confidence false positive on PII-free neutral text ("protokol")
            fp_idx = text.find("protokol")
            if fp_idx != -1:
                out.append(Span(fp_idx, fp_idx + len("protokol"), "GIVENNAME", 0.35))
        return out


def _make_gen2_doc(doc_id: str, text: str, entities: list[tuple[str, str]]) -> dict:
    spans = []
    for surf, lab in entities:
        s = text.index(surf)
        spans.append({"start": s, "end": s + len(surf), "label": lab, "text": surf, "neg": None, "mark": None})
    return {
        "doc_id": doc_id,
        "family": "pii_free" if not spans else "employment_contract",
        "split": "val",
        "text": text,
        "spans": spans,
        "initials": [],
        "metadata": {"pii_free": len(spans) == 0, "hard_negatives": [], "containers": []},
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def test_eval_pii_dev_threshold_budget_and_arm_ranking(tmp_path: Path, monkeypatch):
    ev_dev = _load_script("07_eval_pii_dev.py")
    from src.pii_train import eval_utils

    models_dir = tmp_path / "models"
    for name in ("xlmr-s42", "xlmr-s43", "l2-s42"):
        mdir = models_dir / name
        mdir.mkdir(parents=True)
        (mdir / "config.json").write_text("{}", encoding="utf-8")

    val_rows = [
        _make_gen2_doc("v1", "Vətəndaş Rəşad Əliyev FİN ABC1234.", [("Rəşad", "GIVENNAME"), ("Əliyev", "SURNAME"), ("ABC1234", "FIN")]),
        _make_gen2_doc("v2", "Bu sənəd protokol üzrə ümumi qaydaları izah edir və şəxsi məlumat yoxdur.", []),
    ]
    val_clean_rows = list(val_rows)
    val_path = tmp_path / "val.jsonl"
    val_clean_path = tmp_path / "val_clean.jsonl"
    _write_jsonl(val_path, val_rows)
    _write_jsonl(val_clean_path, val_clean_rows)

    def fake_loader(model_dir, **kwargs):
        nm = Path(model_dir).name
        # xlmr emits low-score FP at 0.35 (filtered out at >=0.5); l2 stays clean or misses SURNAME
        if nm.startswith("xlmr"):
            return _ScoreMockRedactor(noisy_low=True)
        return _ScoreMockRedactor(noisy_low=True)

    monkeypatch.setattr(eval_utils, "load_redactor", fake_loader)

    out_json = tmp_path / "dev_sel.json"
    res = ev_dev.evaluate_dev(
        models_dir=models_dir,
        val_jsonl=val_path,
        val_clean_jsonl=val_clean_path,
        out_json=out_json,
        thresholds=[0.3, 0.5, 0.7],
        max_neutral_pct=2.4,
        skip_v1=True,
    )
    assert out_json.is_file()
    assert out_json.with_suffix(".md").is_file()
    assert set(res["arm_summary"]) >= {"X", "L2"}
    assert res["arm_summary"]["X"]["n_seeds"] == 2
    # Threshold 0.3 violates 2.4% neutral char budget on `protokol` (8/64 = 12.5%), so >= 0.5 must be selected!
    for ckpt in res["checkpoints"]:
        assert ckpt["selected_threshold"] >= 0.5
        assert ckpt["val"]["micro"]["f1"] == 1.0
        assert ckpt["val"]["pii_free"]["neutral_char_pct"] == 0.0
    assert res["winner"]["checkpoint"] is not None


def test_eval_pii_final_gating_sha_and_mock_run(tmp_path: Path, monkeypatch):
    ev_fin = _load_script("08_eval_pii_final.py")
    from src.pii_train import eval_utils

    model_dir = tmp_path / "winner"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")

    test_rows = [
        _make_gen2_doc("t1", "İşçi Rəşad Əliyev FİN ABC1234.", [("Rəşad", "GIVENNAME"), ("Əliyev", "SURNAME"), ("ABC1234", "FIN")]),
        _make_gen2_doc("t2", "Məlumat protokol üzrə tərtib olunmuşdur və ad yoxdur.", []),
    ]
    test_path = tmp_path / "test.jsonl"
    _write_jsonl(test_path, test_rows)
    sha_path = tmp_path / "FROZEN_GEN2_TEST.sha256"
    real_sha = hashlib.sha256(test_path.read_bytes()).hexdigest()
    sha_path.write_text(f"{real_sha}  test.jsonl\n", encoding="utf-8")

    oog_rows = [
        {
            "id": "oog1",
            "family": "news",
            "text": "Rəşad Əliyev tədbirdə çıxış etdi və məlumat verdi.",
            "spans": [
                {"start": 0, "end": 5, "label": "GIVENNAME", "uncertain": False, "is_placeholder": False},
                {"start": 6, "end": 12, "label": "SURNAME", "uncertain": False, "is_placeholder": False},
            ],
        },
        {
            "id": "oog2",
            "family": "pii_free",
            "text": "Yeni protokol üzrə ümumi qaydalar qəbul edilmişdir.",
            "spans": [],
        },
    ]
    oog_path = tmp_path / "oog_texts.jsonl"
    _write_jsonl(oog_path, oog_rows)
    oog_manifest = tmp_path / "oog_manifest.json"
    oog_manifest.write_text(
        json.dumps({"texts_jsonl_sha256": hashlib.sha256(oog_path.read_bytes()).hexdigest()}),
        encoding="utf-8",
    )

    # 1. Must refuse without BOTH --final and --allow-test
    with pytest.raises(SystemExit):
        ev_fin.main(["--model-dir", str(model_dir), "--final"])
    with pytest.raises(SystemExit):
        ev_fin.main(["--model-dir", str(model_dir), "--allow-test"])

    # 2. Must refuse when FROZEN_GEN2_TEST.sha256 mismatches
    bad_sha_path = tmp_path / "BAD.sha256"
    bad_sha_path.write_text("0" * 64 + "  test.jsonl\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        ev_fin.evaluate_final(
            model_dir=model_dir,
            final=True,
            allow_test=True,
            gen2_test_jsonl=test_path,
            gen2_frozen_sha=bad_sha_path,
            skip_v1=True,
            skip_oog=True,
        )

    # 3. Successful gated evaluation on mock test + OOG data
    monkeypatch.setattr(eval_utils, "load_redactor", lambda *a, **kw: _ScoreMockRedactor(noisy_low=False))
    out_json = tmp_path / "final.json"
    res = ev_fin.evaluate_final(
        model_dir=model_dir,
        threshold=0.5,
        final=True,
        allow_test=True,
        gen2_test_jsonl=test_path,
        gen2_frozen_sha=sha_path,
        oog_jsonl=oog_path,
        oog_manifest=oog_manifest,
        out_json=out_json,
        skip_v1=True,
        n_boot=100,
    )
    assert out_json.is_file()
    assert res["v2_test"]["standalone"]["micro"]["f1"] == 1.0
    assert "micro_f1_ci" in res["v2_test"]["standalone"]["bootstrap_ci"]
    assert res["oog"]["standalone"]["names_leak_rate"] == 0.0
    assert res["oog"]["standalone"]["pii_free_fp_per_1k_words"] == 0.0
