"""Build gen2 train/val/test JSONL datasets + clean filtered LocalDoc extended training mix."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.gen2.core import rng_for
from src.gen2.namebank import NameBank, az_lower, normalize
from src.gen2.noise import apply_noise
from src.gen2.render import generate_corpus
from src.pii_train.ext_localdoc import load_localdoc_extended

EXT_REPO = "LocalDoc/pii_ner_azerbaijani_extended"
EXT_FILENAME = "data/train-00000-of-00001.parquet"
NOISE_PROFILES = ("light", "medium", "ocr", "homoglyph")
NOISE_WEIGHTS = (0.30, 0.35, 0.20, 0.15)
_TOKEN_RE = re.compile(r"[^\W\d_]+", re.U)
_BENIGN_LOWER_AZ = frozenset({"etibar", "azad"})


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _noise_mixer(sample: dict, seed: int) -> dict:
    rng = rng_for(seed, "mix_profile")
    prof = rng.choices(NOISE_PROFILES, weights=NOISE_WEIGHTS)[0]
    return apply_noise(sample, seed=seed, profile=prof)


def _count_leakage(rows: list[dict], bank: NameBank) -> int:
    hits = 0
    for r in rows:
        leaked = False
        for sp in r.get("spans", ()):
            if sp["label"] in ("GIVENNAME", "SURNAME", "PATRONYMIC", "CITY", "STREET"):
                for tok in _TOKEN_RE.findall(sp.get("text") or r["text"][sp["start"] : sp["end"]]):
                    if normalize(tok) in bank.forbidden or az_lower(tok) in bank.forbidden:
                        leaked = True
                        break
            if leaked:
                break
        if not leaked:
            for tok in _TOKEN_RE.findall(r["text"]):
                ntok = normalize(tok)
                if ntok in _BENIGN_LOWER_AZ and tok.islower():
                    continue
                if ntok in bank.forbidden or az_lower(tok) in bank.forbidden:
                    leaked = True
                    break
        if leaked:
            hits += 1
    return hits


def _summarize_split(rows: list[dict]) -> dict:
    labels: Counter = Counter()
    families: Counter = Counter()
    pii_free = 0
    noisy = 0
    for r in rows:
        families[r.get("family", "unknown")] += 1
        if not r.get("spans"):
            pii_free += 1
        if "noise" in r.get("metadata", {}):
            noisy += 1
        for sp in r.get("spans", ()):
            labels[sp["label"]] += 1
    return {
        "docs": len(rows),
        "pii_free_docs": pii_free,
        "noisy_docs": noisy,
        "total_spans": sum(labels.values()),
        "labels": dict(sorted(labels.items())),
        "families": dict(sorted(families.items())),
    }


def download_localdoc_extended(ext_dir: Path) -> Path:
    """Download/cache `LocalDoc/pii_ner_azerbaijani_extended` parquet into `ext_dir` if missing."""
    from huggingface_hub import hf_hub_download

    target = ext_dir / EXT_FILENAME
    if target.exists():
        return target
    ext_dir.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=EXT_REPO,
        filename=EXT_FILENAME,
        repo_type="dataset",
        local_dir=str(ext_dir),
    )
    return Path(downloaded)


def _apply_split_noise(clean_rows: list[dict], *, seed: int, split: str, noise_frac: float = 0.25) -> list[dict]:
    n = len(clean_rows)
    if n == 0 or noise_frac <= 0:
        return list(clean_rows)
    rng = rng_for(seed, "corpus_noise", split)
    n_noisy = round(n * noise_frac)
    noisy_indices = set(rng.sample(range(n), k=min(n, n_noisy)))
    return [
        _noise_mixer(r, rng_for(seed, "noise", split, idx).randrange(1 << 31)) if idx in noisy_indices else r
        for idx, r in enumerate(clean_rows)
    ]


def build_datasets(
    *,
    out_dir: Path = ROOT / "data" / "gen2",
    ext_dir: Path = ROOT / "data" / "external" / "localdoc_extended",
    n_train: int = 10000,
    n_val: int = 800,
    n_test: int = 800,
    n_ext: int = 15000,
    pii_free_frac: float = 0.20,
    seed: int = 20261209,
    skip_external: bool = False,
    skip_test: bool = False,
) -> dict:
    """Generate gen2 splits, optionally merge clean LocalDoc extended data, and verify zero leakage before writing."""
    bank = NameBank()

    # 1. Generate clean pre-noise corpora and load un-noised external rows first
    train_clean = generate_corpus(seed=seed, bank=bank, split="train", n=n_train, pii_free_frac=pii_free_frac)
    val_clean_rows = generate_corpus(seed=seed + 1, bank=bank, split="val", n=n_val, pii_free_frac=pii_free_frac)
    test_clean = (
        generate_corpus(seed=seed + 2, bank=bank, split="test", n=n_test, pii_free_frac=pii_free_frac)
        if (not skip_test and n_test > 0)
        else []
    )

    ext_rows: list[dict] = []
    ext_stats: dict | None = None
    if not skip_external:
        parquet_path = download_localdoc_extended(ext_dir)
        ext_rows, ext_stats = load_localdoc_extended(parquet_path, bank=bank, max_rows=n_ext, seed=seed)

    # 2. Check leakage on pre-noise clean gen2 docs + un-noised external rows BEFORE writing any disk artifacts
    all_clean = list(train_clean) + list(val_clean_rows) + list(test_clean) + list(ext_rows)
    leak_hits = _count_leakage(all_clean, bank)
    if leak_hits != 0:
        raise AssertionError(f"found {leak_hits} forbidden-name leakage rows!")

    # 3. Apply 25% OCR/text noise after clean leakage verification
    train_rows = _apply_split_noise(train_clean, seed=seed, split="train", noise_frac=0.25)
    val_rows = _apply_split_noise(val_clean_rows, seed=seed + 1, split="val", noise_frac=0.25)
    test_rows = _apply_split_noise(test_clean, seed=seed + 2, split="test", noise_frac=0.25) if test_clean else []

    splits_summary = {
        "train": _summarize_split(train_rows),
        "val_clean": _summarize_split(val_clean_rows),
        "val": _summarize_split(val_rows),
    }

    # 4. Write all verified artifacts to disk atomically after checks pass
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "train.jsonl", train_rows)
    _write_jsonl(out_dir / "val_clean.jsonl", val_clean_rows)
    _write_jsonl(out_dir / "val.jsonl", val_rows)

    if test_rows:
        test_path = out_dir / "test.jsonl"
        _write_jsonl(test_path, test_rows)
        sha = _sha256_file(test_path)
        (out_dir / "FROZEN_GEN2_TEST.sha256").write_text(f"{sha}  test.jsonl\n", encoding="utf-8")
        splits_summary["test"] = _summarize_split(test_rows)

    if not skip_external:
        mixed = list(train_rows) + list(ext_rows)
        random.Random(seed + 99).shuffle(mixed)
        _write_jsonl(out_dir / "train_mixed.jsonl", mixed)
        splits_summary["train_mixed"] = _summarize_split(mixed)

    stats = {
        "seed": seed,
        "pii_free_frac": pii_free_frac,
        "leakage_violations": leak_hits,
        "splits": splits_summary,
        "external": ext_stats,
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build gen2 & mixed Azerbaijani PII datasets.")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "gen2")
    ap.add_argument("--ext-dir", type=Path, default=ROOT / "data" / "external" / "localdoc_extended")
    ap.add_argument("--n-train", type=int, default=10000)
    ap.add_argument("--n-val", type=int, default=800)
    ap.add_argument("--n-test", type=int, default=800)
    ap.add_argument("--n-ext", type=int, default=15000)
    ap.add_argument("--pii-free-frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--skip-external", action="store_true")
    ap.add_argument("--skip-test", action="store_true")
    args = ap.parse_args(argv)

    stats = build_datasets(
        out_dir=args.out_dir,
        ext_dir=args.ext_dir,
        n_train=args.n_train,
        n_val=args.n_val,
        n_test=args.n_test,
        n_ext=args.n_ext,
        pii_free_frac=args.pii_free_frac,
        seed=args.seed,
        skip_external=args.skip_external,
        skip_test=args.skip_test,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
