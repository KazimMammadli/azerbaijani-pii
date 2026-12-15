"""Unit tests for kaggle/make_pii_kaggle.py and generated Kaggle training kernels."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from kaggle import make_pii_kaggle as MK


def test_write_kernels_ast_and_metadata(tmp_path: Path):
    out_dir = tmp_path / "kernels"
    written = MK.write_kernels(out_dir=out_dir)
    assert set(written) == {"az-rag-pii-xlmr-l2", "az-rag-pii-gliner"}

    for slug, kdir in written.items():
        run_py = kdir / "run.py"
        meta_json = kdir / "kernel-metadata.json"
        assert run_py.is_file()
        assert meta_json.is_file()

        src_text = run_py.read_text(encoding="utf-8")
        # Must be valid Python syntax (no raw JSON true/false literals)
        ast.parse(src_text)
        assert "CUDA_VISIBLE_DEVICES" in src_text
        assert "MANIFEST.json" in src_text
        assert "val_clean.jsonl" in src_text
        assert "results.zip" in src_text

        meta = json.loads(meta_json.read_text(encoding="utf-8"))
        assert meta["id"] == f"kazimmammadli/{slug}"
        assert meta["code_file"] == "run.py"
        assert meta["enable_gpu"] is True
        assert "kazimmammadli/az-rag-pii-src" in meta["dataset_sources"]

    xlmr_src = (written["az-rag-pii-xlmr-l2"] / "run.py").read_text(encoding="utf-8")
    assert "FacebookAI/xlm-roberta-base" in xlmr_src
    assert "LocalDoc/private_ner_azerbaijani_v2" in xlmr_src
    assert "--fp16" in xlmr_src

    gliner_src = (written["az-rag-pii-gliner"] / "run.py").read_text(encoding="utf-8")
    assert "urchade/gliner_multi-v2.1" in gliner_src
    assert "gliner>=0.2.13" in gliner_src
    assert "--fp16" not in gliner_src
    assert "--grad-accum" in gliner_src


def test_pack_dataset_hashes_exclusions_and_isolated_imports(tmp_path: Path):
    fake_data = tmp_path / "data_gen2"
    fake_data.mkdir()
    for fname in ("train_mixed.jsonl", "val.jsonl", "val_clean.jsonl"):
        (fake_data / fname).write_text('{"doc_id":"d1","text":"Salam","spans":[]}\n', encoding="utf-8")
    # Forbidden test split must NEVER be copied into bundle even if present in data_dir
    (fake_data / "test.jsonl").write_text('{"doc_id":"secret_test","text":"SECRET","spans":[]}\n', encoding="utf-8")
    (fake_data / "FROZEN_GEN2_TEST.sha256").write_text("deadbeef  test.jsonl\n", encoding="utf-8")

    bundle_dir = tmp_path / "bundle"
    manifest = MK.pack_dataset(out_dir=bundle_dir, data_dir=fake_data)

    # Check dataset-metadata.json
    dmeta = json.loads((bundle_dir / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert dmeta["id"] == "kazimmammadli/az-rag-pii-src"
    assert dmeta["licenses"] == [{"name": "CC0-1.0"}]

    # Verify MANIFEST.json hashes match every bundled file
    mdata = json.loads((bundle_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    assert mdata == manifest
    assert "data/gen2/train_mixed.jsonl" in mdata["files"]
    assert "data/gen2/val.jsonl" in mdata["files"]
    assert "data/gen2/val_clean.jsonl" in mdata["files"]
    for rel, expected_sha in mdata["files"].items():
        got = hashlib.sha256((bundle_dir / rel).read_bytes()).hexdigest()
        assert got == expected_sha, rel

    # Confirm NO forbidden files (test.jsonl, synth, oog, generator) were bundled
    all_rels = set(mdata["files"])
    assert not any("test.jsonl" in r or "synth" in r or "oog" in r or "generator" in r for r in all_rels)
    assert not (bundle_dir / "data" / "gen2" / "test.jsonl").exists()
    assert not (bundle_dir / "data" / "synth").exists()
    assert not (bundle_dir / "data" / "oog").exists()

    # Verify isolated import inside packed bundle (without repo root on PYTHONPATH)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(bundle_dir)
    proc = subprocess.run(
        [sys.executable, "-c", "import src.pii_train.train_token_cls, src.pii_train.train_gliner; print('IMPORT_OK')"],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "IMPORT_OK" in proc.stdout
