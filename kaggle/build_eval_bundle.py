"""Build private Kaggle dataset kazimmammadli/az-rag-eval-bundle for GPU dev + final evaluation."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle" / "dataset_az_rag_eval_bundle"


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    shutil.copytree(
        ROOT / "src",
        OUT / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    (OUT / "data" / "gen2").mkdir(parents=True)
    for fn in ("val.jsonl", "val_clean.jsonl", "test.jsonl", "FROZEN_GEN2_TEST.sha256"):
        shutil.copy2(ROOT / "data" / "gen2" / fn, OUT / "data" / "gen2" / fn)

    (OUT / "data" / "eval").mkdir(parents=True)
    shutil.copy2(ROOT / "data" / "eval" / "gliner_v2_label_thresholds.json", OUT / "data" / "eval" / "gliner_v2_label_thresholds.json")

    (OUT / "data" / "oog").mkdir(parents=True)
    shutil.copy2(ROOT / "data" / "oog" / "texts.jsonl", OUT / "data" / "oog" / "texts.jsonl")

    (OUT / "reports").mkdir(parents=True)
    shutil.copy2(ROOT / "reports" / "05_oog_manifest.json", OUT / "reports" / "05_oog_manifest.json")

    shutil.copytree(ROOT / "data" / "synth" / "docs", OUT / "data" / "synth" / "docs")
    shutil.copy2(ROOT / "data" / "synth" / "splits.json", OUT / "data" / "synth" / "splits.json")
    shutil.copy2(ROOT / "data" / "synth" / "FROZEN_TEST.sha256", OUT / "data" / "synth" / "FROZEN_TEST.sha256")

    meta = {
        "title": "az-rag-eval-bundle",
        "id": "kazimmammadli/az-rag-eval-bundle",
        "licenses": [{"name": "other"}],
    }
    (OUT / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Built {OUT}")


if __name__ == "__main__":
    main()
