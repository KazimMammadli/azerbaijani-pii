"""Re-score OOG person-name leakage of the v5 systems under three coverage rules.

`eval_oog_records` (used by `scripts/13_eval_v5_final.py`) counts a name span as masked when >= 50% of its
non-whitespace characters are covered. `oog_dev` selection (`scripts/12_eval_v5_templates_oogdev.py`) required
100% coverage. This audit script reports both, plus "any" (0% covered = leak), for the same five systems.

No model or threshold is selected here; it re-runs the frozen v5 models on `data/oog/texts.jsonl` (SHA-256
checked) and writes `outputs/v5_oog_strict_coverage.json`.

    python scripts/15_oog_strict_coverage.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pii_train import eval_utils as EU
from src.redact.compose import Union
from src.redact.postproc import StructuralPostProcessor

_spec = importlib.util.spec_from_file_location("eval_v5_final", ROOT / "scripts" / "13_eval_v5_final.py")
_f13 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_f13)


def main() -> None:
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    oog_path = ROOT / "data" / "oog" / "texts.jsonl"
    man = json.loads((ROOT / "reports" / "05_oog_manifest.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(oog_path.read_bytes()).hexdigest() == man["texts_jsonl_sha256"], "OOG hash mismatch"
    recs = EU.read_jsonl(oog_path)
    texts = [r["text"] for r in recs]

    g5_th = json.loads(
        (ROOT / "models/final/az-pii-gliner-v5/gliner_v5_label_thresholds.json").read_text(encoding="utf-8")
    )["label_thresholds"]
    g = EU.load_redactor(ROOT / "models/final/az-pii-gliner-v5/models/gliner-v5-s42", kind="gliner",
                         threshold=0.20, device=dev)
    g_map = dict(zip(texts, g.redact_many(texts)))
    del g
    m = EU.load_redactor(ROOT / "models/final/az-pii-mdeberta-v5-out/models/mdeberta-v5-best", kind="token",
                         min_prob=0.50, device=dev)
    m_map = dict(zip(texts, m.redact_many(texts)))
    del m

    G = _f13._Precomputed(g_map, lambda s: s.score >= g5_th.get(s.label, 0.4), "G5_tuned")
    M = _f13._Precomputed(m_map, lambda s: s.score >= 0.50, "M5_50")
    systems = {
        "G5_tuned": G,
        "M5_50": M,
        "G5_tuned+PostProc": StructuralPostProcessor(G, "G5_tuned+PostProc"),
        "M5_50+PostProc": StructuralPostProcessor(M, "M5_50+PostProc"),
        "G5_tuned+M5_50+PostProc": StructuralPostProcessor(Union([G, M], "G5+M5"), "G5_tuned+M5_50+PostProc"),
    }

    out: dict = {"device": dev, "names_labels": sorted(EU.OOG_NAME_LABELS), "systems": {}}
    for name, red in systems.items():
        total = 0
        leaks = {"ge50": 0, "full": 0, "any": 0}
        partial = []
        for rec, pr in zip(recs, red.redact_many(texts)):
            ivs = EU.union_intervals(pr)
            for sp in rec.get("spans", ()):
                if sp["label"] not in EU.OOG_NAME_LABELS:
                    continue
                cov, tot = EU._nonws_covered(rec["text"], ivs, sp["start"], sp["end"])
                frac = cov / tot if tot else 0.0
                total += 1
                leaks["ge50"] += frac < 0.5
                leaks["full"] += frac < 1.0
                leaks["any"] += frac == 0.0
                if 0.0 < frac < 1.0:
                    partial.append(round(frac, 2))
        out["systems"][name] = {
            "names_total": total,
            "leaked_cov_lt_50pct": leaks["ge50"],
            "leaked_cov_lt_100pct": leaks["full"],
            "leaked_cov_0pct": leaks["any"],
            "leak_rate_cov_100pct": round(leaks["full"] / total, 4) if total else 0.0,
            "partial_cover_fracs": partial,
        }
        print(name, out["systems"][name], flush=True)

    out_path = ROOT / "outputs" / "v5_oog_strict_coverage.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
