"""One-shot gated final evaluation on frozen v2-test, v1-test, and OOG (`--final --allow-test` required)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pii_train import eval_utils as EU


def _load_model_at_threshold(model_dir: Path, threshold: float, device: str | None):
    if (model_dir / "gliner_config.json").is_file():
        return EU.load_redactor(model_dir, kind="gliner", threshold=threshold, device=device)
    return EU.load_redactor(model_dir, kind="token", min_prob=threshold, device=device)


def _verify_oog_manifest(oog_jsonl: Path, manifest_path: Path) -> None:
    if not manifest_path.is_file():
        return
    import hashlib

    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = man.get("texts_jsonl_sha256")
    if expected:
        got = hashlib.sha256(oog_jsonl.read_bytes()).hexdigest()
        if got != expected:
            raise SystemExit(f"OOG manifest SHA-256 mismatch: expected {expected}, got {got}")


def evaluate_final(
    *,
    model_dir: str | Path,
    threshold: float = 0.5,
    final: bool = False,
    allow_test: bool = False,
    gen2_test_jsonl: str | Path = ROOT / "data" / "gen2" / "test.jsonl",
    gen2_frozen_sha: str | Path = ROOT / "data" / "gen2" / "FROZEN_GEN2_TEST.sha256",
    oog_jsonl: str | Path = ROOT / "data" / "oog" / "texts.jsonl",
    oog_manifest: str | Path = ROOT / "reports" / "05_oog_manifest.json",
    out_json: str | Path = ROOT / "data" / "eval" / "pii_final_test.json",
    skip_v1: bool = False,
    skip_oog: bool = False,
    include_ocr: bool = False,
    include_baselines: bool = False,
    n_boot: int = EU.BOOT_N,
    seed: int = EU.BOOT_SEED,
    device: str | None = None,
) -> dict:
    """Strictly gated one-shot evaluation on frozen test splits and OOG."""
    if not (final and allow_test):
        raise SystemExit("refusing to run final test evaluation: requires BOTH --final and --allow-test")

    mdir = Path(model_dir)
    gen2_test_path = Path(gen2_test_jsonl)
    gen2_sha_path = Path(gen2_frozen_sha)
    EU.verify_sha256_manifest(gen2_test_path, gen2_sha_path)

    red = _load_model_at_threshold(mdir, threshold, device)
    r1np = EU.make_r1np()
    union_red = EU.build_union_r1np(red, r1np, name=f"{mdir.name}+R1np")

    systems = {"standalone": red, "with_r1np": union_red, "R1np": r1np}
    if include_baselines:
        from src import redact as R

        for bname in ("R_v2", "R3"):
            try:
                systems[bname] = R.build([bname], device=device)[bname]
            except FileNotFoundError:
                pass

    # 1. v2-test
    v2_records = EU.read_jsonl(gen2_test_path)
    v2_texts = [r["text"] for r in v2_records]
    v2_out: dict = {}
    for sname, sred in systems.items():
        preds = sred.redact_many(v2_texts)
        v2_out[sname] = EU.eval_gen2_records(v2_records, preds, n_boot=n_boot, seed=seed)

    # 2. v1-test (gated by pipeline.load_docs("test", final=True, allow_test=True))
    v1_out: dict | None = None
    if not skip_v1:
        from src.leak import pipeline as P

        v1_docs = P.load_docs("test", final=True, allow_test=True)
        v1_conds: list[tuple[str, str]] = [("gt", "C0")]
        if include_ocr:
            v1_conds.extend([("tess_psm6_eng", "C1"), ("easyocr", "C1")])
        v1_out = EU.eval_v1_split(v1_docs, systems, conditions=v1_conds, n_boot=n_boot, seed=seed)

    # 3. OOG
    oog_out: dict | None = None
    oog_path = Path(oog_jsonl)
    if not skip_oog and oog_path.is_file():
        _verify_oog_manifest(oog_path, Path(oog_manifest))
        oog_records = EU.read_jsonl(oog_path)
        oog_texts = [r["text"] for r in oog_records]
        oog_out = {}
        for sname, sred in systems.items():
            preds = sred.redact_many(oog_texts)
            oog_out[sname] = EU.eval_oog_records(oog_records, preds, n_boot=n_boot, seed=seed)

    report = {
        "model_dir": str(mdir),
        "threshold": threshold,
        "boot_seed": seed,
        "n_boot": n_boot,
        "v2_test": v2_out,
        "v1_test": v1_out,
        "oog": oog_out,
    }
    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="One-shot final evaluation on frozen v2-test, v1-test, and OOG.")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--gen2-test-jsonl", type=Path, default=ROOT / "data" / "gen2" / "test.jsonl")
    ap.add_argument("--gen2-frozen-sha", type=Path, default=ROOT / "data" / "gen2" / "FROZEN_GEN2_TEST.sha256")
    ap.add_argument("--oog-jsonl", type=Path, default=ROOT / "data" / "oog" / "texts.jsonl")
    ap.add_argument("--oog-manifest", type=Path, default=ROOT / "reports" / "05_oog_manifest.json")
    ap.add_argument("--out-json", type=Path, default=ROOT / "data" / "eval" / "pii_final_test.json")
    ap.add_argument("--skip-v1", action="store_true")
    ap.add_argument("--skip-oog", action="store_true")
    ap.add_argument("--include-ocr", action="store_true")
    ap.add_argument("--include-baselines", action="store_true")
    ap.add_argument("--n-boot", type=int, default=EU.BOOT_N)
    ap.add_argument("--seed", type=int, default=EU.BOOT_SEED)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    report = evaluate_final(
        model_dir=args.model_dir,
        threshold=args.threshold,
        final=args.final,
        allow_test=args.allow_test,
        gen2_test_jsonl=args.gen2_test_jsonl,
        gen2_frozen_sha=args.gen2_frozen_sha,
        oog_jsonl=args.oog_jsonl,
        oog_manifest=args.oog_manifest,
        out_json=args.out_json,
        skip_v1=args.skip_v1,
        skip_oog=args.skip_oog,
        include_ocr=args.include_ocr,
        include_baselines=args.include_baselines,
        n_boot=args.n_boot,
        seed=args.seed,
        device=args.device,
    )
    print(json.dumps({
        "v2_test_micro_f1": report["v2_test"]["standalone"]["micro"]["f1"],
        "oog_names_leak": report["oog"]["standalone"]["names_leak_rate"] if report["oog"] else None,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
