"""Dev-only PII model selection & threshold tuning across v2-val, v2-val-clean, and v1-dev."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pii_train import eval_utils as EU
from src.redact.base import Redactor

DEFAULT_THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


def _load_at_floor(model_dir: Path, floor: float, device: str | None) -> Redactor:
    if (model_dir / "gliner_config.json").is_file():
        return EU.load_redactor(model_dir, kind="gliner", threshold=floor, device=device)
    return EU.load_redactor(model_dir, kind="token", min_prob=floor, device=device)


def _mean_std(vals: list[float]) -> dict:
    if not vals:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": round(statistics.mean(vals), 4),
        "std": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
        "n": len(vals),
    }


def _selection_score(
    val_m: dict,
    v1_m: dict | None,
    max_neutral_pct: float,
    max_distractor_pct: float,
) -> tuple[bool, float, float]:
    neut = val_m["pii_free"]["neutral_char_pct"]
    if v1_m is not None:
        neut = max(neut, v1_m["neutral_char_pct"])
        dist = v1_m["non_id_distractor_flagged_pct"]
        v1_rec = v1_m["group_recall"].get("names") or 0.0
    else:
        dist = 0.0
        v1_rec = 0.0
    in_budget = (neut <= max_neutral_pct) and (dist <= max_distractor_pct)
    penalty = max(0.0, neut - max_neutral_pct) + max(0.0, dist - max_distractor_pct)
    primary = val_m["micro"]["f1"] + (0.25 * v1_rec if v1_m is not None else 0.0)
    return in_budget, -penalty, primary


def _format_markdown(summary: dict) -> str:
    lines = [
        "# PII Dev Model Selection Summary",
        "",
        f"- **Budget:** neutral chars <= `{summary['budget']['max_neutral_pct']}%`, non-ID distractors <= `{summary['budget']['max_distractor_pct']}%`",
        f"- **Winner:** `{summary['winner']['checkpoint']}` (arm `{summary['winner']['arm']}`, threshold `{summary['winner']['selected_threshold']}`, val micro-F1 `{summary['winner']['val_micro_f1']}`)",
        "",
        "## Arm Summary (mean ± std across seeds)",
        "",
        "| Arm | Variant | Seeds | v2-val F1 | v2-val-clean F1 | v2-val Names Rec | v2-val ID Rec | v2-val Neutral % |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, info in sorted(summary["arm_summary"].items()):
        for var in ("standalone", "with_r1np"):
            d = info[var]
            lines.append(
                f"| {arm} | {var} | {info['n_seeds']} | "
                f"{d['val_micro_f1']['mean']} ± {d['val_micro_f1']['std']} | "
                f"{d['val_clean_micro_f1']['mean']} ± {d['val_clean_micro_f1']['std']} | "
                f"{d['val_names_recall']['mean']} | {d['val_id_recall']['mean']} | "
                f"{d['val_neutral_pct']['mean']} |"
            )
    lines.extend([
        "",
        "## Per-Checkpoint Results",
        "",
        "| Checkpoint | Arm | Thresh | In Budget | v2-val F1 | v2-val-clean F1 | +R1np F1 | Neutral % |",
        "|---|---|---:|:---:|---:|---:|---:|---:|",
    ])
    for c in summary["checkpoints"]:
        lines.append(
            f"| {c['checkpoint']} | {c['arm']} | {c['selected_threshold']} | "
            f"{'yes' if c['in_budget'] else 'no'} | {c['val']['micro']['f1']} | "
            f"{c['val_clean']['micro']['f1']} | {c['with_r1np']['val']['micro']['f1']} | "
            f"{c['val']['pii_free']['neutral_char_pct']} |"
        )
    lines.append("")
    return "\n".join(lines)


def evaluate_dev(
    *,
    models_dir: str | Path,
    val_jsonl: str | Path = ROOT / "data" / "gen2" / "val.jsonl",
    val_clean_jsonl: str | Path = ROOT / "data" / "gen2" / "val_clean.jsonl",
    out_json: str | Path = ROOT / "data" / "eval" / "pii_dev_selection.json",
    out_md: str | Path | None = None,
    thresholds: list[float] | tuple[float, ...] = DEFAULT_THRESHOLDS,
    max_neutral_pct: float = 2.4,
    max_distractor_pct: float = 38.0,
    skip_v1: bool = False,
    include_ocr: bool = False,
    device: str | None = None,
) -> dict:
    """Run dev-only threshold tuning and model ranking across all checkpoints in `models_dir`."""
    ckpt_dirs = EU.discover_checkpoints(models_dir)
    thresh_list = sorted(float(x) for x in thresholds)
    floor = thresh_list[0]

    val_records = EU.read_jsonl(val_jsonl)
    val_clean_records = EU.read_jsonl(val_clean_jsonl)
    val_texts = [r["text"] for r in val_records]
    val_clean_texts = [r["text"] for r in val_clean_records]

    v1_docs = None
    v1_texts: list[str] = []
    v1_conds: list[tuple[str, str]] = [("gt", "C0")]
    if not skip_v1:
        from src.leak import pipeline as P

        v1_docs = P.load_docs("dev")  # strictly dev split only
        if include_ocr:
            v1_conds.extend([("tess_psm6_eng", "C1"), ("easyocr", "C1")])
        seen_t: set[str] = set()
        for eng, cnd in v1_conds:
            if P.available_pages(v1_docs, eng, cnd) != len(P.page_keys(v1_docs)):
                continue
            for txt in P.page_texts(v1_docs, eng, cnd).values():
                if txt not in seen_t:
                    seen_t.add(txt)
                    v1_texts.append(txt)

    r1np = EU.make_r1np()
    ckpt_results: list[dict] = []

    for mdir in ckpt_dirs:
        name = mdir.name
        arm = EU.parse_arm_name(name)
        red = _load_at_floor(mdir, floor, device)
        raw_val = red.redact_many(val_texts)
        raw_val_clean = red.redact_many(val_clean_texts)
        raw_v1 = red.redact_many(v1_texts) if v1_docs is not None else []
        del red
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        sweep: list[dict] = []
        best_choice: tuple[tuple[bool, float, float], dict] | None = None

        for th in thresh_list:
            c_val = EU.CachedSpanRedactor(val_texts, raw_val, min_score=th, name=f"{name}@{th}")
            c_clean = EU.CachedSpanRedactor(val_clean_texts, raw_val_clean, min_score=th, name=f"{name}_clean@{th}")
            u_val = EU.build_union_r1np(c_val, r1np, name=f"{name}+R1np@{th}")
            u_clean = EU.build_union_r1np(c_clean, r1np, name=f"{name}+R1np_clean@{th}")

            val_m = EU.eval_gen2_records(val_records, c_val.redact_many(val_texts))
            clean_m = EU.eval_gen2_records(val_clean_records, c_clean.redact_many(val_clean_texts))
            u_val_m = EU.eval_gen2_records(val_records, u_val.redact_many(val_texts))
            u_clean_m = EU.eval_gen2_records(val_clean_records, u_clean.redact_many(val_clean_texts))

            v1_res = None
            v1_c0_standalone = None
            if v1_docs is not None:
                c_v1 = EU.CachedSpanRedactor(v1_texts, raw_v1, min_score=th, name="standalone")
                u_v1 = EU.build_union_r1np(c_v1, r1np, name="with_r1np")
                v1_res = EU.eval_v1_split(v1_docs, {"standalone": c_v1, "with_r1np": u_v1}, conditions=v1_conds)
                v1_c0_standalone = v1_res["gt__C0"]["standalone"]

            key = _selection_score(val_m, v1_c0_standalone, max_neutral_pct, max_distractor_pct)
            cand = {
                "threshold": th,
                "in_budget": key[0],
                "val": val_m,
                "val_clean": clean_m,
                "v1_dev": v1_res,
                "with_r1np": {
                    "val": u_val_m,
                    "val_clean": u_clean_m,
                },
            }
            sweep.append({
                "threshold": th,
                "in_budget": key[0],
                "val_micro_f1": val_m["micro"]["f1"],
                "val_clean_micro_f1": clean_m["micro"]["f1"],
                "val_neutral_pct": val_m["pii_free"]["neutral_char_pct"],
                "r1np_val_micro_f1": u_val_m["micro"]["f1"],
            })
            if best_choice is None or key > best_choice[0]:
                best_choice = (key, cand)

        assert best_choice is not None
        chosen = best_choice[1]
        ckpt_results.append({
            "checkpoint": name,
            "model_dir": str(mdir),
            "arm": arm,
            "selected_threshold": chosen["threshold"],
            "in_budget": chosen["in_budget"],
            "val": chosen["val"],
            "val_clean": chosen["val_clean"],
            "v1_dev": chosen["v1_dev"],
            "with_r1np": chosen["with_r1np"],
            "threshold_sweep": sweep,
            "_rank_key": best_choice[0],
        })

    ckpt_results.sort(key=lambda c: c["_rank_key"], reverse=True)
    for c in ckpt_results:
        c.pop("_rank_key", None)

    by_arm: dict[str, list[dict]] = {}
    for c in ckpt_results:
        by_arm.setdefault(c["arm"], []).append(c)

    arm_summary: dict[str, dict] = {}
    for arm, items in sorted(by_arm.items()):
        arm_summary[arm] = {
            "n_seeds": len(items),
            "checkpoints": [x["checkpoint"] for x in items],
            "standalone": {
                "val_micro_f1": _mean_std([x["val"]["micro"]["f1"] for x in items]),
                "val_clean_micro_f1": _mean_std([x["val_clean"]["micro"]["f1"] for x in items]),
                "val_names_recall": _mean_std([x["val"]["group_recall"]["names"] or 0.0 for x in items]),
                "val_id_recall": _mean_std([x["val"]["group_recall"]["identifiers"] or 0.0 for x in items]),
                "val_neutral_pct": _mean_std([x["val"]["pii_free"]["neutral_char_pct"] for x in items]),
            },
            "with_r1np": {
                "val_micro_f1": _mean_std([x["with_r1np"]["val"]["micro"]["f1"] for x in items]),
                "val_clean_micro_f1": _mean_std([x["with_r1np"]["val_clean"]["micro"]["f1"] for x in items]),
                "val_names_recall": _mean_std([x["with_r1np"]["val"]["group_recall"]["names"] or 0.0 for x in items]),
                "val_id_recall": _mean_std([x["with_r1np"]["val"]["group_recall"]["identifiers"] or 0.0 for x in items]),
                "val_neutral_pct": _mean_std([x["with_r1np"]["val"]["pii_free"]["neutral_char_pct"] for x in items]),
            },
        }

    top = ckpt_results[0]
    summary = {
        "budget": {
            "max_neutral_pct": max_neutral_pct,
            "max_distractor_pct": max_distractor_pct,
        },
        "thresholds": thresh_list,
        "winner": {
            "checkpoint": top["checkpoint"],
            "model_dir": top["model_dir"],
            "arm": top["arm"],
            "selected_threshold": top["selected_threshold"],
            "in_budget": top["in_budget"],
            "val_micro_f1": top["val"]["micro"]["f1"],
            "val_clean_micro_f1": top["val_clean"]["micro"]["f1"],
        },
        "arm_summary": arm_summary,
        "checkpoints": ckpt_results,
    }

    out_j = Path(out_json)
    out_j.parent.mkdir(parents=True, exist_ok=True)
    out_j.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    out_m = Path(out_md) if out_md is not None else out_j.with_suffix(".md")
    out_m.write_text(_format_markdown(summary), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Dev-only model selection & threshold tuning for az-rag PII models.")
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--val-jsonl", type=Path, default=ROOT / "data" / "gen2" / "val.jsonl")
    ap.add_argument("--val-clean-jsonl", type=Path, default=ROOT / "data" / "gen2" / "val_clean.jsonl")
    ap.add_argument("--out-json", type=Path, default=ROOT / "data" / "eval" / "pii_dev_selection.json")
    ap.add_argument("--out-md", type=Path, default=None)
    ap.add_argument("--thresholds", default="0.3,0.4,0.5,0.6,0.7,0.8")
    ap.add_argument("--max-neutral-pct", type=float, default=2.4)
    ap.add_argument("--max-distractor-pct", type=float, default=38.0)
    ap.add_argument("--skip-v1", action="store_true")
    ap.add_argument("--include-ocr", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    thresh = [float(x.strip()) for x in args.thresholds.split(",") if x.strip()]
    summary = evaluate_dev(
        models_dir=args.models_dir,
        val_jsonl=args.val_jsonl,
        val_clean_jsonl=args.val_clean_jsonl,
        out_json=args.out_json,
        out_md=args.out_md,
        thresholds=thresh,
        max_neutral_pct=args.max_neutral_pct,
        max_distractor_pct=args.max_distractor_pct,
        skip_v1=args.skip_v1,
        include_ocr=args.include_ocr,
        device=args.device,
    )
    print(json.dumps(summary["winner"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
