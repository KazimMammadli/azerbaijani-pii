"""Kaggle 2x T4 runner: az-pii-mdeberta-v5 (FP32, 2 seeds parallel) + ONNX INT8 + val-only eval.

Trains microsoft/mdeberta-v3-base on data/gen2_v5/train_v5.jsonl (74,789 docs, 3 epochs), selects
the best seed and probability threshold on data/gen2/val.jsonl + val_clean.jsonl, and exports
ONNX INT8. Frozen test.jsonl and oog are never accessed.
"""
import gc
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

WORK = Path("/kaggle/working")
MODELS_OUT = WORK / "models"
LOGS_OUT = WORK / "logs"
MODELS_OUT.mkdir(parents=True, exist_ok=True)
LOGS_OUT.mkdir(parents=True, exist_ok=True)

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "sentencepiece", "rapidfuzz", "onnx>=1.16", "onnxscript>=0.1", "onnxruntime>=1.18"],
    check=True,
)

v5_hits = list(Path("/kaggle/input").rglob("train_v5.jsonl"))
assert v5_hits, "az-rag-pii-v5-src not found under /kaggle/input"
DS_V5 = v5_hits[0].parent.parent.parent

eval_hits = [p.parent.parent.parent for p in Path("/kaggle/input").rglob("val.jsonl") if p.parent.name == "gen2"]
assert eval_hits, "az-rag-eval-bundle not found under /kaggle/input"
DS_EVAL = eval_hits[0]

# Verify v5 bundle manifest
manifest = json.loads((DS_V5 / "MANIFEST.json").read_text(encoding="utf-8"))
for rel, sha in manifest["files"].items():
    got = hashlib.sha256((DS_V5 / rel).read_bytes()).hexdigest()
    assert got == sha, f"{rel}: sha256 mismatch"
print("v5 manifest ok", flush=True)

BUNDLE = Path("/tmp/v5_bundle")
if (DS_EVAL / "src").exists():
    shutil.copytree(DS_EVAL / "src", BUNDLE / "src", dirs_exist_ok=True)
shutil.copytree(DS_V5 / "src", BUNDLE / "src", dirs_exist_ok=True)
(BUNDLE / "data" / "gen2").mkdir(parents=True, exist_ok=True)
for vf in ("val.jsonl", "val_clean.jsonl"):
    shutil.copy2(DS_EVAL / "data" / "gen2" / vf, BUNDLE / "data" / "gen2" / vf)
shutil.copytree(DS_V5 / "data" / "gen2_v5", BUNDLE / "data" / "gen2_v5", dirs_exist_ok=True)
os.chdir(str(BUNDLE))
sys.path.insert(0, str(BUNDLE))

assert "_restore_renamed_embeddings" in (BUNDLE / "src/pii_train/train_token_cls.py").read_text(), "stale train_token_cls.py"

TRAIN_V5 = BUNDLE / "data" / "gen2_v5" / "train_v5.jsonl"
VAL_FILE = BUNDLE / "data" / "gen2" / "val.jsonl"
VAL_CLEAN_FILE = BUNDLE / "data" / "gen2" / "val_clean.jsonl"

# Warm HF cache before parallel threads
subprocess.run(
    [
        sys.executable, "-c",
        "from transformers import AutoModelForTokenClassification, AutoTokenizer; "
        "AutoTokenizer.from_pretrained('microsoft/mdeberta-v3-base'); "
        "AutoModelForTokenClassification.from_pretrained('microsoft/mdeberta-v3-base', num_labels=39, ignore_mismatched_sizes=True); "
        "print('mdeberta-v3-base warm ok')",
    ],
    check=True,
)

gpus_txt = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines()
n_gpu = len([l for l in gpus_txt if l.strip()])
print("gpus visible:", n_gpu, gpus_txt, flush=True)
assert n_gpu >= 1

SEEDS = [42, 43]
errors: list[str] = []


def run_seed(seed: int, gpu: int) -> None:
    out_dir = Path("/tmp/v5_models") / f"mdeberta-v5-s{seed}"
    cmd = [
        sys.executable, "-m", "src.pii_train.train_token_cls",
        "--train-jsonl", str(TRAIN_V5),
        "--val-jsonl", str(VAL_FILE),
        "--model-name", "microsoft/mdeberta-v3-base",
        "--out-dir", str(out_dir),
        "--seed", str(seed),
        "--lr", "2e-5",
        "--epochs", "3",
        "--batch-size", "8",
        "--grad-accum", "2",
    ]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": str(BUNDLE)}
    log = LOGS_OUT / f"mdeberta-v5-s{seed}.log"
    with open(log, "w", encoding="utf-8") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=BUNDLE).returncode
    shutil.rmtree(out_dir / "checkpoints", ignore_errors=True)
    print(f"mdeberta-v5-s{seed} (gpu {gpu}): rc={rc}", flush=True)
    if rc != 0:
        print("".join(log.read_text(errors="replace").splitlines(True)[-40:]), flush=True)
        errors.append(f"s{seed}")


# Fail-fast smoke test (5,000 docs, 1 epoch)
smoke_dir = Path("/tmp/v5_smoke")
smoke = subprocess.run(
    [
        sys.executable, "-m", "src.pii_train.train_token_cls",
        "--train-jsonl", str(TRAIN_V5), "--val-jsonl", str(VAL_FILE),
        "--model-name", "microsoft/mdeberta-v3-base", "--out-dir", str(smoke_dir),
        "--seed", "1", "--lr", "2e-5", "--epochs", "1", "--max-docs", "5000",
        "--batch-size", "8", "--grad-accum", "2",
    ],
    env={**os.environ, "CUDA_VISIBLE_DEVICES": "0", "PYTHONPATH": str(BUNDLE)},
    cwd=BUNDLE, capture_output=True, text=True,
)
print(
    "\n".join(l for l in (smoke.stdout + smoke.stderr).splitlines() if "restored renamed" in l or " loss=" in l or "Error" in l)[-4000:],
    flush=True,
)
assert smoke.returncode == 0, "smoke test crashed"
smoke_f1 = json.loads((smoke_dir / "val_metrics.json").read_text())["micro"]["f1"]
_losses = [float(x) for x in re.findall(r" loss=([0-9.]+)", smoke.stdout)]
print("smoke micro F1:", smoke_f1, "| loss trace:", _losses, flush=True)
_falling = len(_losses) >= 4 and sum(_losses[-2:]) / 2 < 0.5 * sum(_losses[:2]) / 2
assert smoke_f1 > 0.05 or _falling, f"smoke F1 {smoke_f1}, losses {_losses}: mDeBERTa not learning, aborting"
shutil.rmtree(smoke_dir, ignore_errors=True)

t0 = time.time()
if n_gpu >= 2:
    threads = [threading.Thread(target=run_seed, args=(s, i % n_gpu)) for i, s in enumerate(SEEDS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
else:
    for s in SEEDS:
        run_seed(s, 0)

assert not errors, f"Training failed: {errors}"

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForTokenClassification, AutoTokenizer
from src.pii_train import eval_utils as EU

val_records = EU.read_jsonl(VAL_FILE)
val_texts = [r["text"] for r in val_records]
val_clean_records = EU.read_jsonl(VAL_CLEAN_FILE)
val_clean_texts = [r["text"] for r in val_clean_records]


def _filt(raw, th):
    return [[sp for sp in doc if sp.score >= th] for doc in raw]


seed_evals = {}
best_seed, best_th, best_score = 42, 0.7, -1.0
for s in SEEDS:
    mdir = Path("/tmp/v5_models") / f"mdeberta-v5-s{s}"
    red = EU.load_redactor(mdir, kind="token", min_prob=0.3, device="cuda")
    raw_val = red.redact_many(val_texts)
    raw_clean = red.redact_many(val_clean_texts)
    del red
    gc.collect()
    torch.cuda.empty_cache()
    sw = {}
    for th in (0.5, 0.6, 0.7, 0.8):
        m = EU.eval_gen2_records(val_records, _filt(raw_val, th))
        mc = EU.eval_gen2_records(val_clean_records, _filt(raw_clean, th))
        sw[str(th)] = {
            "v2_val_f1": m["micro"]["f1"],
            "v2_val_clean_f1": mc["micro"]["f1"],
            "pii_free": m["pii_free"],
        }
        sc = m["micro"]["f1"] - 0.002 * m["pii_free"]["fp_spans"]
        if sc > best_score:
            best_score, best_seed, best_th = sc, s, th
    seed_evals[str(s)] = sw

win_src = Path("/tmp/v5_models") / f"mdeberta-v5-s{best_seed}"
win_dst = MODELS_OUT / "mdeberta-v5-best"
shutil.copytree(win_src, win_dst, dirs_exist_ok=True)

# Export winner to ONNX INT8
onnx_dir = MODELS_OUT / "mdeberta-v5-onnx-int8"
onnx_dir.mkdir(parents=True, exist_ok=True)
pt_model = AutoModelForTokenClassification.from_pretrained(str(win_dst)).cpu().eval()
tok = AutoTokenizer.from_pretrained(str(win_dst))
dummy = tok("Azərbaycan Respublikası vətəndaşı Əli Məmmədov", return_tensors="pt")
tmp_fp32 = Path("/tmp/mdeberta_v5_fp32.onnx")
int8_path = onnx_dir / "model.onnx"
with torch.no_grad():
    torch.onnx.export(
        pt_model,
        (dummy["input_ids"], dummy["attention_mask"]),
        str(tmp_fp32),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}, "logits": {0: "batch", 1: "seq"}},
        opset_version=17,
        dynamo=False,
    )
quantize_dynamic(model_input=str(tmp_fp32), model_output=str(int8_path), weight_type=QuantType.QInt8)
for fname in ("tokenizer.json", "tokenizer_config.json", "spm.model", "label_mapping.json", "config.json"):
    sf = win_dst / fname
    if sf.is_file():
        shutil.copy2(sf, onnx_dir / fname)
tmp_fp32.unlink(missing_ok=True)
tmp_fp32.with_suffix(".onnx.data").unlink(missing_ok=True)
del pt_model
gc.collect()
print(f"ONNX INT8 exported: {int8_path} ({int8_path.stat().st_size / 1e6:.1f} MB)", flush=True)

summary = {
    "elapsed_sec": round(time.time() - t0, 1),
    "best_seed": best_seed,
    "best_threshold": best_th,
    "seed_val_sweeps": seed_evals,
    "onnx_int8_mb": round(int8_path.stat().st_size / 1e6, 2),
}
(WORK / "v5_mdeberta_val_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
print("MDEBERTA_V5_COMPLETE", flush=True)
