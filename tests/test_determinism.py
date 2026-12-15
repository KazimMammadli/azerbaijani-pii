import pytest
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from src.generator import build as B

pytestmark = pytest.mark.needs_data

ROOT = Path(__file__).resolve().parents[1]


def _tree_hash(d: Path):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((d / "docs").iterdir())}


def test_same_seed_gives_identical_json_and_manifest(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    ma = B.build(a, seed=5, n_per_type=4, render_pdf=True)
    mb = B.build(b, seed=5, n_per_type=4, render_pdf=True)
    assert (a / "manifest.json").read_bytes() == (b / "manifest.json").read_bytes()
    assert hashlib.sha256((a / "manifest.json").read_bytes()).hexdigest() == hashlib.sha256((b / "manifest.json").read_bytes()).hexdigest()
    assert _tree_hash(a) == _tree_hash(b)
    assert (a / "splits.json").read_bytes() == (b / "splits.json").read_bytes()
    assert ma["frozen_test_sha256"] == mb["frozen_test_sha256"]
    assert ma["pdf_check"]["entity_mismatches"] == 0


def test_different_seed_changes_output(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    ma = B.build(a, seed=5, n_per_type=4, render_pdf=False)
    mb = B.build(b, seed=6, n_per_type=4, render_pdf=False)
    assert ma["docs_sha256"] != mb["docs_sha256"]


def test_identical_across_processes_with_different_hash_seed(tmp_path):
    a = tmp_path / "a"
    B.build(a, seed=9, n_per_type=4, render_pdf=False)
    b = tmp_path / "b"
    env = dict(os.environ, PYTHONHASHSEED="12345")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "02_build_synth.py"), "--out", str(b), "--seed", "9",
                    "--n-per-type", "4", "--no-pdf"], check=True, env=env, capture_output=True)
    assert (a / "manifest.json").read_bytes() == (b / "manifest.json").read_bytes()
    assert _tree_hash(a) == _tree_hash(b)
