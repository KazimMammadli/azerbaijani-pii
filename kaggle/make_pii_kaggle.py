"""Kaggle dataset bundler and single-GPU-per-process round-robin kernel generator for azerbaijani-pii PII training."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLE_DIR = ROOT / "kaggle" / "dataset_az_rag_pii_src"
DEFAULT_KERNELS_DIR = ROOT / "kaggle" / "kernels"
DEFAULT_DATASET_ID = "kazimmammadli/az-rag-pii-src"
ALLOWED_DATA_FILES = ("train_mixed.jsonl", "val.jsonl", "val_clean.jsonl")

TOKEN_JOBS = [
    {
        "run_name": f"xlmr-s{seed}",
        "model_name": "FacebookAI/xlm-roberta-base",
        "seed": seed,
        "lr": 3e-5,
        "epochs": 4,
        "batch_size": 16,
        "grad_accum": 1,
        "fp16": True,
        "homoglyph_fold": True,
    }
    for seed in (42, 43, 44)
] + [
    {
        "run_name": f"l2-s{seed}",
        "model_name": "LocalDoc/private_ner_azerbaijani_v2",
        "seed": seed,
        "lr": 2e-5,
        "epochs": 4,
        "batch_size": 16,
        "grad_accum": 1,
        "fp16": True,
        "homoglyph_fold": True,
    }
    for seed in (42, 43, 44)
]

GLINER_JOBS = [
    {
        "run_name": f"gliner-s{seed}",
        "model_name": "urchade/gliner_multi-v2.1",
        "seed": seed,
        "lr": 1e-5,
        "epochs": 3,
        "batch_size": 8,
        "grad_accum": 2,
        "fp16": False,
        "homoglyph_fold": True,
    }
    for seed in (42, 43, 44)
]

_GEN2_STUB = '''"""Lightweight gen2 stub for Kaggle training."""
GEN2_VERSION = "2.0.0"
'''

_REDACT_STUB = '''"""Lightweight redact stub for Kaggle training (avoids optional OCR/heavy imports)."""
from .base import R0, Redactor, Span, union_intervals, validate_spans
from .homoglyph import fold_homoglyphs

__all__ = ["R0", "Redactor", "Span", "fold_homoglyphs", "union_intervals", "validate_spans"]
'''

_WARM_CODE_TOKEN = '''
import json, sys
from transformers import AutoModelForTokenClassification, AutoTokenizer
for m in json.loads(sys.argv[1]):
    AutoTokenizer.from_pretrained(m)
    AutoModelForTokenClassification.from_pretrained(m, num_labels=39, ignore_mismatched_sizes=True)
print("token cache ok")
'''

_WARM_CODE_GLINER = '''
import json, sys
from gliner import GLiNER
for m in json.loads(sys.argv[1]):
    GLiNER.from_pretrained(m)
print("gliner cache ok")
'''

_CMD_BLOCK_TOKEN = '''    cmd = [
        sys.executable, "-m", "src.pii_train.train_token_cls",
        "--train-jsonl", str(TRAIN_FILE),
        "--val-jsonl", str(VAL_FILE),
        "--model-name", job["model_name"],
        "--out-dir", str(out_dir),
        "--seed", str(job["seed"]),
        "--lr", str(job["lr"]),
        "--epochs", str(job["epochs"]),
        "--batch-size", str(job["batch_size"]),
        "--grad-accum", str(job["grad_accum"]),
    ]
    if job.get("fp16"):
        cmd.append("--fp16")'''

_CMD_BLOCK_GLINER = '''    cmd = [
        sys.executable, "-m", "src.pii_train.train_gliner",
        "--train-jsonl", str(TRAIN_FILE),
        "--val-jsonl", str(VAL_FILE),
        "--model-name", job["model_name"],
        "--out-dir", str(out_dir),
        "--seed", str(job["seed"]),
        "--lr", str(job["lr"]),
        "--epochs", str(job["epochs"]),
        "--batch-size", str(job["batch_size"]),
        "--grad-accum", str(job["grad_accum"]),
    ]'''


def _sha256_bytes(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def pack_dataset(
    out_dir: str | Path = DEFAULT_BUNDLE_DIR,
    *,
    data_dir: str | Path = ROOT / "data" / "gen2",
    dataset_id: str = DEFAULT_DATASET_ID,
    title: str = "az-rag-pii-src",
) -> dict:
    """Bundle minimal training source + allowed gen2 JSONLs + MANIFEST.json + dataset-metadata.json."""
    out = Path(out_dir)
    src_data = Path(data_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Copy minimal Python source tree (zero dependency on weasyprint/easyocr/paddleocr/generator/data_synth)
    src_out = out / "src"
    src_out.mkdir(parents=True, exist_ok=True)
    (src_out / "__init__.py").write_text("", encoding="utf-8")

    pii_out = src_out / "pii_train"
    pii_out.mkdir()
    for py in sorted((ROOT / "src" / "pii_train").glob("*.py")):
        shutil.copy2(py, pii_out / py.name)

    gen2_out = src_out / "gen2"
    gen2_out.mkdir()
    (gen2_out / "__init__.py").write_text(_GEN2_STUB, encoding="utf-8")
    shutil.copy2(ROOT / "src" / "gen2" / "config.py", gen2_out / "config.py")

    redact_out = src_out / "redact"
    redact_out.mkdir()
    (redact_out / "__init__.py").write_text(_REDACT_STUB, encoding="utf-8")
    shutil.copy2(ROOT / "src" / "redact" / "base.py", redact_out / "base.py")
    shutil.copy2(ROOT / "src" / "redact" / "homoglyph.py", redact_out / "homoglyph.py")

    # 2. Copy ONLY train_mixed.jsonl, val.jsonl, val_clean.jsonl (NEVER test.jsonl, synth, or oog)
    data_out = out / "data" / "gen2"
    data_out.mkdir(parents=True, exist_ok=True)
    for fname in ALLOWED_DATA_FILES:
        fp = src_data / fname
        if not fp.is_file():
            raise FileNotFoundError(f"missing required bundle data file: {fp}")
        shutil.copy2(fp, data_out / fname)

    # 3. Compute SHA-256 manifest and verify zero forbidden paths
    files_sha: dict[str, str] = {}
    for p in sorted(out.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(out).as_posix()
        lower_rel = rel.lower()
        if "test.jsonl" in lower_rel or "/synth/" in lower_rel or "/oog/" in lower_rel or "frozen" in lower_rel:
            raise AssertionError(f"forbidden file leaked into Kaggle bundle: {rel}")
        files_sha[rel] = _sha256_bytes(p)

    manifest = {"files": files_sha}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    meta = {
        "id": dataset_id,
        "title": title,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (out / "dataset-metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


_SHARED_PREAMBLE = '''"""Generated by kaggle/make_pii_kaggle.py: do not edit by hand.

One process per GPU (CUDA_VISIBLE_DEVICES set per subprocess, never DataParallel). Jobs are dealt round-robin
over visible GPUs; a failing job does not block other jobs on the same GPU.
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import zipfile
from pathlib import Path

WORK = Path("/kaggle/working")
JOBS = __JOBS__
PIP_PKGS = __PIP_PKGS__
WARM_KIND = __WARM_KIND__
USED_MODELS = sorted({j["model_name"] for j in JOBS})

if PIP_PKGS:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PIP_PKGS], check=True)

subprocess.run(
    [
        sys.executable,
        "-c",
        (
            "import torch, transformers; "
            "print('torch', torch.__version__, 'transformers', transformers.__version__); "
            "print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
        ),
    ],
    check=True,
)

manifests = [p for p in glob.glob("/kaggle/input/**/MANIFEST.json", recursive=True) if (Path(p).parent / "src").is_dir()]
assert len(manifests) == 1, f"expected 1 bundle MANIFEST.json, found {manifests}"
DS = Path(manifests[0]).parent
for rel, sha in json.loads(Path(manifests[0]).read_text(encoding="utf-8"))["files"].items():
    got = hashlib.sha256((DS / rel).read_bytes()).hexdigest()
    assert got == sha, f"{rel}: sha256 mismatch"
print("manifest ok:", DS)

DATA_DIR = DS / "data" / "gen2"
TRAIN_FILE = DATA_DIR / "train_mixed.jsonl"
VAL_FILE = DATA_DIR / "val.jsonl"
VAL_CLEAN_FILE = DATA_DIR / "val_clean.jsonl"
for req in (TRAIN_FILE, VAL_FILE, VAL_CLEAN_FILE):
    assert req.is_file(), f"missing dataset file: {req}"
assert not (DATA_DIR / "test.jsonl").exists(), "test.jsonl must never be present in Kaggle bundle"

shutil.copytree(DS / "src", WORK / "src", dirs_exist_ok=True)
os.chdir(WORK)
(WORK / "logs").mkdir(exist_ok=True)
(WORK / "models").mkdir(exist_ok=True)

WARM_CODE = __WARM_CODE__
subprocess.run([sys.executable, "-c", WARM_CODE, json.dumps(USED_MODELS)], check=True, env={**os.environ, "PYTHONPATH": str(WORK)})


def deal(jobs: list, n_gpu: int) -> list:
    return [jobs[g::n_gpu] for g in range(n_gpu)]


EVAL_CLEAN_CODE = """
import json, sys
from pathlib import Path
from src.pii_train.bio import compute_span_f1
from src.pii_train.train_token_cls import read_jsonl
from src.pii_train.api import load_redactor

model_dir, val_clean_path, out_json, kind, fold = sys.argv[1:6]
records = read_jsonl(val_clean_path)
red = load_redactor(model_dir, kind=kind, homoglyph_fold=(fold == "1"))
preds = red.redact_many([r["text"] for r in records])
metrics = compute_span_f1(preds, records)
Path(out_json).write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"{Path(model_dir).name} val_clean micro_f1={metrics['micro']['f1']:.4f}")
"""


def run_job(job: dict, gpu: int) -> None:
    name = job["run_name"]
    out_dir = WORK / "models" / name
    out_dir.mkdir(parents=True, exist_ok=True)
__CMD_BLOCK__
    if job.get("homoglyph_fold", True):
        cmd.append("--homoglyph-fold")
    else:
        cmd.append("--no-homoglyph-fold")

    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": str(WORK)}
    log = WORK / "logs" / f"{name}.log"
    with open(log, "w", encoding="utf-8") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=WORK).returncode
        if rc == 0:
            eval_cmd = [
                sys.executable, "-c", EVAL_CLEAN_CODE,
                str(out_dir), str(VAL_CLEAN_FILE), str(out_dir / "val_clean_metrics.json"),
                WARM_KIND, "1" if job.get("homoglyph_fold", True) else "0",
            ]
            rc = subprocess.run(eval_cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=WORK).returncode
    shutil.rmtree(out_dir / "checkpoints", ignore_errors=True)
    shutil.rmtree(WORK / "checkpoints" / name, ignore_errors=True)
    print(f"{name} (gpu {gpu}): rc={rc}", flush=True)
    if rc:
        print("".join(log.read_text(errors="replace").splitlines(True)[-40:]), flush=True)
        raise RuntimeError(f"{name} failed")


n_gpu = (
    len([x for x in (os.environ.get("CUDA_VISIBLE_DEVICES") or "").split(",") if x.strip()])
    if os.environ.get("CUDA_VISIBLE_DEVICES")
    else len([l for l in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines() if l.strip()])
)
print("gpus visible:", n_gpu)
assert n_gpu >= 1, "no GPU visible"
queues = list(enumerate(deal(JOBS, n_gpu)))
print("plan:", {g: [j["run_name"] for j in js] for g, js in queues}, flush=True)
failed: list[str] = []


def work(gpu: int, jobs: list) -> None:
    for job in jobs:
        try:
            run_job(job, gpu)
        except Exception as e:
            failed.append(str(e))


threads = [threading.Thread(target=work, args=q) for q in queues]
[t.start() for t in threads]
[t.join() for t in threads]

with zipfile.ZipFile(WORK / "results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted((WORK / "logs").rglob("*")):
        if p.is_file():
            z.write(p, p.relative_to(WORK))
    for mdir in sorted((WORK / "models").iterdir()):
        if not mdir.is_dir():
            continue
        for mname in ("val_metrics.json", "val_clean_metrics.json", "train_meta.json", "label_mapping.json"):
            mp = mdir / mname
            if mp.is_file():
                z.write(mp, mp.relative_to(WORK))
print("results.zip written", "failed=" + str(failed), flush=True)
if failed:
    raise RuntimeError(f"failed jobs: {failed}")
'''


def _render_kernel_script(jobs: list[dict], pip_pkgs: list[str], warm_kind: str) -> str:
    warm_code = _WARM_CODE_TOKEN if warm_kind == "token" else _WARM_CODE_GLINER
    cmd_block = _CMD_BLOCK_TOKEN if warm_kind == "token" else _CMD_BLOCK_GLINER
    code = (
        _SHARED_PREAMBLE.replace("__JOBS__", repr(jobs))
        .replace("__PIP_PKGS__", repr(pip_pkgs))
        .replace("__WARM_KIND__", repr(warm_kind))
        .replace("__WARM_CODE__", repr(warm_code))
        .replace("__CMD_BLOCK__", cmd_block)
    )
    ast.parse(code)
    return code


def write_kernels(
    out_dir: str | Path = DEFAULT_KERNELS_DIR,
    *,
    dataset_id: str = DEFAULT_DATASET_ID,
    user: str = "kazimmammadli",
) -> dict[str, Path]:
    """Generate `az-rag-pii-xlmr-l2` and `az-rag-pii-gliner` Kaggle kernel directories."""
    base = Path(out_dir)
    specs = (
        (
            "az-rag-pii-xlmr-l2",
            TOKEN_JOBS,
            ["transformers==5.16.1", "safetensors", "accelerate", "sentencepiece"],
            "token",
        ),
        (
            "az-rag-pii-gliner",
            GLINER_JOBS,
            ["gliner>=0.2.13"],
            "gliner",
        ),
    )
    written: dict[str, Path] = {}
    for slug, jobs, pkgs, kind in specs:
        kdir = base / slug
        kdir.mkdir(parents=True, exist_ok=True)
        code = _render_kernel_script(jobs, pkgs, kind)
        (kdir / "run.py").write_text(code, encoding="utf-8")
        meta = {
            "id": f"{user}/{slug}",
            "title": slug,
            "code_file": "run.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": True,
            "dataset_sources": [dataset_id],
            "competition_sources": [],
            "kernel_sources": [],
        }
        (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        written[slug] = kdir
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Bundle azerbaijani-pii PII dataset and generate Kaggle kernels.")
    ap.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "gen2")
    ap.add_argument("--kernels-dir", type=Path, default=DEFAULT_KERNELS_DIR)
    ap.add_argument("--dataset-id", default=DEFAULT_DATASET_ID)
    ap.add_argument("--user", default="kazimmammadli")
    ap.add_argument("--kernels-only", action="store_true")
    ap.add_argument("--bundle-only", action="store_true")
    args = ap.parse_args(argv)

    if not args.kernels_only:
        manifest = pack_dataset(out_dir=args.bundle_dir, data_dir=args.data_dir, dataset_id=args.dataset_id)
        print(f"packed {len(manifest['files'])} files -> {args.bundle_dir}")
    if not args.bundle_only:
        written = write_kernels(out_dir=args.kernels_dir, dataset_id=args.dataset_id, user=args.user)
        for slug, kdir in written.items():
            print(f"wrote kernel {slug} -> {kdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
