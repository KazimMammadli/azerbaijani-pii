"""Kaggle GPU runner: az-pii-gliner-v5 (dev/val only — frozen test and OOG untouched).

Fine-tunes from gliner-v2-s42 on data/gen2_v5/train_v5.jsonl (74,789 docs, including v5 broad-name
and hard-negative families) with full 18-label prompt list per window, tunes per-label thresholds
on data/gen2/val.jsonl, and writes val/val_clean metrics only.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/kaggle/working")
OUT = WORK
BUNDLE = Path("/tmp/bundle")
MODELS_OUT = OUT / "models"
MODELS_OUT.mkdir(parents=True, exist_ok=True)

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gliner==0.2.30", "rapidfuzz"], check=True)


def _find(name, pred=lambda p: True):
    hits = [p for p in Path("/kaggle/input").rglob(name) if pred(p)]
    assert hits, f"{name} not found under /kaggle/input"
    return hits[0]


DS_V5 = _find("train_v5.jsonl").parent.parent.parent
DS_EVAL = _find("val.jsonl", lambda p: p.parent.name == "gen2").parent.parent.parent
gliner_v2_dir = _find("gliner_config.json", lambda p: p.parent.name == "gliner-v2-s42").parent
print("v5 src:", DS_V5, "| eval:", DS_EVAL, "| base:", gliner_v2_dir, flush=True)

# Verify v5 bundle manifest
manifest = json.loads((DS_V5 / "MANIFEST.json").read_text(encoding="utf-8"))
for rel, sha in manifest["files"].items():
    got = hashlib.sha256((DS_V5 / rel).read_bytes()).hexdigest()
    assert got == sha, f"{rel}: sha256 mismatch"
print("v5 manifest ok", flush=True)

# Copy only src + val/val_clean + gen2_v5 (never test.jsonl or oog)
if (DS_EVAL / "src").exists():
    shutil.copytree(DS_EVAL / "src", BUNDLE / "src", dirs_exist_ok=True)
shutil.copytree(DS_V5 / "src", BUNDLE / "src", dirs_exist_ok=True)
(BUNDLE / "data" / "gen2").mkdir(parents=True, exist_ok=True)
for vf in ("val.jsonl", "val_clean.jsonl"):
    shutil.copy2(DS_EVAL / "data" / "gen2" / vf, BUNDLE / "data" / "gen2" / vf)
shutil.copytree(DS_V5 / "data" / "gen2_v5", BUNDLE / "data" / "gen2_v5", dirs_exist_ok=True)

assert "ner_labels" in (BUNDLE / "src/pii_train/train_gliner.py").read_text(), "stale train_gliner.py: negative-label fix missing"
os.chdir(str(BUNDLE))
sys.path.insert(0, str(BUNDLE))

t0 = time.time()
out_dir = MODELS_OUT / "gliner-v5-s42"
cmd = [
    sys.executable, "-m", "src.pii_train.train_gliner",
    "--train-jsonl", str(BUNDLE / "data/gen2_v5/train_v5.jsonl"),
    "--val-jsonl", str(BUNDLE / "data/gen2/val.jsonl"),
    "--model-name", str(gliner_v2_dir),
    "--out-dir", str(out_dir),
    "--seed", "42",
    "--lr", "5e-6",
    "--epochs", "2",
    "--batch-size", "4",
    "--grad-accum", "4",
]
print("=== STARTING gliner-v5-s42 ===", flush=True)
rc = subprocess.run(cmd, env={**os.environ, "PYTHONPATH": str(BUNDLE)}, cwd=BUNDLE).returncode
shutil.rmtree(out_dir / "checkpoints", ignore_errors=True)
assert rc == 0, f"GLiNER v5 training failed rc={rc}"

from src.pii_train import eval_utils as EU
from src.pii_train.bio import ALL_LABELS, compute_span_f1

val_records = EU.read_jsonl(BUNDLE / "data/gen2/val.jsonl")
val_texts = [r["text"] for r in val_records]
val_clean_records = EU.read_jsonl(BUNDLE / "data/gen2/val_clean.jsonl")
val_clean_texts = [r["text"] for r in val_clean_records]


def _filt(raw, th_map, default_th=0.4):
    return [[sp for sp in doc if sp.score >= th_map.get(sp.label, default_th)] for doc in raw]


gliner_red = EU.load_redactor(out_dir, kind="gliner", threshold=0.25, device="cuda")
raw_val = gliner_red.redact_many(val_texts)
raw_val_clean = gliner_red.redact_many(val_clean_texts)

grid = [0.35, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90]
best_map = {lab: 0.4 for lab in ALL_LABELS}
for lab in ALL_LABELS:
    best_th, best_obj = 0.4, -1e9
    for th in grid:
        cand = dict(best_map)
        cand[lab] = th
        m = compute_span_f1(_filt(raw_val, cand, 0.4), val_records)
        obj = m["per_label"].get(lab, {}).get("f1", 0.0) - 0.004 * m["pii_free"]["fp_spans"]
        if obj > best_obj:
            best_obj, best_th = obj, th
    best_map[lab] = best_th

(OUT / "gliner_v5_label_thresholds.json").write_text(
    json.dumps({"default": 0.4, "label_thresholds": best_map}, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)

summary = {
    "elapsed_sec": round(time.time() - t0, 1),
    "label_thresholds": best_map,
    "v2_val": EU.eval_gen2_records(val_records, _filt(raw_val, best_map, 0.4)),
    "v2_val_clean": EU.eval_gen2_records(val_clean_records, _filt(raw_val_clean, best_map, 0.4)),
}
(OUT / "v5_gliner_val_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
print(
    "GLINER_V5_VAL_SUMMARY:",
    "val_micro:", summary["v2_val"]["micro"],
    "val_clean_micro:", summary["v2_val_clean"]["micro"],
    flush=True,
)
print("GLINER_V5_COMPLETE", flush=True)
