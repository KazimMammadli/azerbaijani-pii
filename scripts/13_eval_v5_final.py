"""One-time frozen final evaluation of v5 PII systems on OOG, gen2/test.jsonl, and v1-test.

Evaluates three frozen v5 operating profiles (single-model fast + high-recall ensemble):
  1. G5_tuned + PostProc            (single-model GLiNER v5 + structural post-processing)
  2. M5_50 + PostProc               (single-model mDeBERTa v5 + structural post-processing)
  3. G5_tuned + M5_50 + PostProc    (final high-recall union + structural post-processing)

Verifies SHA-256 manifests of `data/oog/texts.jsonl` and `data/gen2/test.jsonl` before scoring.
Writes numeric results only (never dumps frozen test texts) to `outputs/v5_final_eval.json`.

Usage:
  source ~/miniforge3/etc/profile.d/conda.sh && conda activate aiml
  systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python scripts/13_eval_v5_final.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.leak import pipeline as P
from src.pii_train import eval_utils as EU
from src.redact.base import Redactor, Span
from src.redact.compose import Union
from src.redact.postproc import StructuralPostProcessor


class _Precomputed(Redactor):
    def __init__(self, spans_by_text: dict[str, list[Span]], keep_fn, name: str):
        self.map = spans_by_text
        self.keep = keep_fn
        self.name = name

    def redact(self, text: str) -> list[Span]:
        return [s for s in self.map[text] if self.keep(s)]

    def redact_many(self, texts: list[str]) -> list[list[Span]]:
        return [self.redact(t) for t in texts]


def main() -> None:
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    # 1. Verify frozen manifests
    oog_path = ROOT / "data" / "oog" / "texts.jsonl"
    oog_man = json.loads((ROOT / "reports" / "05_oog_manifest.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(oog_path.read_bytes()).hexdigest() == oog_man["texts_jsonl_sha256"], "OOG sha256 mismatch"
    oog_records = EU.read_jsonl(oog_path)
    oog_texts = [r["text"] for r in oog_records]

    gen2_test_path = ROOT / "data" / "gen2" / "test.jsonl"
    EU.verify_sha256_manifest(gen2_test_path, ROOT / "data" / "gen2" / "FROZEN_GEN2_TEST.sha256")
    gen2_test_records = EU.read_jsonl(gen2_test_path)
    gen2_test_texts = [r["text"] for r in gen2_test_records]

    v1_test_docs = P.load_docs("test", final=True, allow_test=True)
    v1_conds: list[tuple[str, str]] = [("gt", "C0")]
    for eng, cnd in [("tess_psm6_aze", "C1"), ("tess_psm6_aze", "C4"), ("easyocr", "C1")]:
        if P.available_pages(v1_test_docs, eng, cnd) == len(P.page_keys(v1_test_docs)):
            v1_conds.append((eng, cnd))
    v1_texts_set: set[str] = set()
    for eng, cnd in v1_conds:
        v1_texts_set.update(P.page_texts(v1_test_docs, eng, cnd).values())
    all_unique_texts = list(dict.fromkeys(oog_texts + gen2_test_texts + sorted(v1_texts_set)))
    print(
        f"Frozen sets verified: OOG={len(oog_records)}, gen2_test={len(gen2_test_records)}, "
        f"v1_test_docs={len(v1_test_docs)} (conds={v1_conds}), total_unique_texts={len(all_unique_texts)}",
        flush=True,
    )

    # 2. Single GPU pass per model over all unique texts
    g5_dir = ROOT / "models/final/az-pii-gliner-v5/models/gliner-v5-s42"
    g5_th = json.loads((ROOT / "models/final/az-pii-gliner-v5/gliner_v5_label_thresholds.json").read_text(encoding="utf-8"))["label_thresholds"]
    m5_dir = ROOT / "models/final/az-pii-mdeberta-v5-out/models/mdeberta-v5-best"

    print(f"Running G5 on {len(all_unique_texts)} unique texts (device={dev})...", flush=True)
    g5_red = EU.load_redactor(g5_dir, kind="gliner", threshold=0.20, device=dev)
    g5_raw = g5_red.redact_many(all_unique_texts)
    del g5_red
    if dev == "cuda":
        torch.cuda.empty_cache()

    print(f"Running M5 on {len(all_unique_texts)} unique texts (device={dev})...", flush=True)
    m5_red = EU.load_redactor(m5_dir, kind="token", min_prob=0.50, device=dev)
    m5_raw = m5_red.redact_many(all_unique_texts)
    del m5_red
    if dev == "cuda":
        torch.cuda.empty_cache()

    g_map = dict(zip(all_unique_texts, g5_raw))
    m_map = dict(zip(all_unique_texts, m5_raw))

    g5_tuned = _Precomputed(g_map, lambda s: s.score >= g5_th.get(s.label, 0.4), "G5_tuned")
    m5_50 = _Precomputed(m_map, lambda s: s.score >= 0.50, "M5_50")

    systems: dict[str, Redactor] = {
        "G5_tuned": g5_tuned,
        "M5_50": m5_50,
        "G5_tuned+PostProc": StructuralPostProcessor(g5_tuned, "G5_tuned+PostProc"),
        "M5_50+PostProc": StructuralPostProcessor(m5_50, "M5_50+PostProc"),
        "G5_tuned+M5_50+PostProc": StructuralPostProcessor(Union([g5_tuned, m5_50], "G5+M5"), "G5_tuned+M5_50+PostProc"),
    }

    results: dict = {
        "elapsed_sec": None,
        "device": dev,
        "v1_conditions": v1_conds,
        "oog": {},
        "gen2_test": {},
        "v1_test": {},
    }

    for name, red in systems.items():
        print(f"Scoring {name}...", flush=True)
        results["oog"][name] = EU.eval_oog_records(oog_records, red.redact_many(oog_texts), n_boot=1000)
        results["gen2_test"][name] = EU.eval_gen2_records(gen2_test_records, red.redact_many(gen2_test_texts), n_boot=1000)

    results["v1_test"] = EU.eval_v1_split(v1_test_docs, systems, conditions=v1_conds, n_boot=1000)
    results["elapsed_sec"] = round(time.time() - t0, 1)

    out_path = ROOT / "outputs" / "v5_final_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n=== FROZEN OOG (36 real texts) ===")
    for name in systems:
        r = results["oog"][name]
        ci = r["bootstrap_ci"]["names_leak_rate_ci"]
        print(
            f"  {name:26s} names_leak={100*r['names_leak_rate']:5.2f}% [{100*ci['lo']:4.1f}%, {100*ci['hi']:4.1f}%] "
            f"({r['names_leaked']}/{r['names_total']}) | pii_free_neutral={r['pii_free_neutral_char_pct']:.2f}% | "
            f"dist={r['distractor_flagged_pct']:.1f}%"
        )

    print("\n=== FROZEN GEN2 TEST (800 docs) ===")
    for name in systems:
        r = results["gen2_test"][name]
        print(
            f"  {name:26s} micro_f1={r['micro']['f1']:.4f} | names={r['group_recall']['names']:.4f} | "
            f"ids={r['group_recall']['identifiers']:.4f} | contact={r['group_recall']['contact']:.4f} | "
            f"quasi={r['group_recall']['quasi']:.4f} | pii_free_neutral={r['pii_free']['neutral_char_pct']:.2f}%"
        )

    print("\n=== FROZEN V1 TEST ===")
    for ck, cdict in results["v1_test"].items():
        print(f"  Condition {ck}:")
        for name in systems:
            e = cdict[name]
            print(
                f"    {name:26s} dc_leak={e['leakage_dc_pct']:5.2f}% | any_leak={e['leakage_any_pct']:5.2f}% | "
                f"neutral={e['neutral_char_pct']:.2f}% | nonid_dist={e['non_id_distractor_flagged_pct']:.1f}%"
            )


if __name__ == "__main__":
    main()
