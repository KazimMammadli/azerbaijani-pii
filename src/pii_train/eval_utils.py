"""Shared evaluation helpers for dev selection (`07_eval_pii_dev.py`) and final test (`08_eval_pii_final.py`)."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..redact.base import Redactor, Span, union_intervals
from ..redact.compose import Union
from ..redact.rules import RuleRedactor
from .api import load_redactor
from .bio import ALL_LABELS, compute_span_f1

GROUPS: dict[str, set[str]] = {
    "names": {"GIVENNAME", "SURNAME", "PATRONYMIC"},
    "identifiers": {"FIN", "IDCARDNUM", "PASSPORTNUM", "TAXNUM", "IBAN", "BANKACCOUNT", "CREDITCARDNUMBER", "VEHICLEPLATE"},
    "contact": {"TELEPHONENUM", "EMAIL"},
    "quasi": {"DATE", "CITY", "STREET", "BUILDINGNUM", "POSTCODE"},
}
V1_ID_DISTRACTORS = frozenset({"FIN", "IDCARDNUM", "PASSPORTNUM", "TAXNUM", "IBAN", "BANKACCOUNT"})
OOG_NAME_LABELS = frozenset({"GIVENNAME", "SURNAME"})
OOG_PII_LABELS = frozenset({
    "GIVENNAME", "SURNAME", "PATRONYMIC", "FIN", "IDCARDNUM", "PASSPORTNUM", "TAXNUM",
    "IBAN", "CREDITCARDNUMBER", "TELEPHONENUM", "EMAIL",
})
BOOT_SEED = 20261204
BOOT_N = 1000


def parse_arm_name(run_name: str) -> str:
    """Infer experiment arm (`X`, `L2`, `G`, `Xa`) from checkpoint directory name."""
    low = run_name.lower()
    if low.startswith("xlmr"):
        return "X"
    if low.startswith("l2"):
        return "L2"
    if low.startswith("gliner"):
        return "G"
    if low.startswith("xa"):
        return "Xa"
    return run_name.split("-s")[0] if "-s" in run_name else run_name


def read_jsonl(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def discover_checkpoints(models_dir: str | Path) -> list[Path]:
    """Return sorted checkpoint subdirectories (or `[models_dir]` if it is a single checkpoint)."""
    p = Path(models_dir)
    if (p / "config.json").is_file() or (p / "gliner_config.json").is_file():
        return [p]
    if not p.is_dir():
        raise FileNotFoundError(f"models directory not found: {p}")
    out = [
        d for d in sorted(p.iterdir())
        if d.is_dir() and ((d / "config.json").is_file() or (d / "gliner_config.json").is_file())
    ]
    if not out:
        raise FileNotFoundError(f"no checkpoints with config.json or gliner_config.json in {p}")
    return out


class CachedSpanRedactor(Redactor):
    """Redactor returning precomputed spans filtered at `min_score` (avoids repeated GPU passes)."""

    def __init__(self, texts: list[str], raw_spans: list[list[Span]], min_score: float = 0.0, name: str = "cached"):
        self.name = name
        self.min_score = float(min_score)
        self._map: dict[str, list[Span]] = {
            t: [sp for sp in sps if sp.score >= self.min_score]
            for t, sps in zip(texts, raw_spans)
        }

    def redact(self, text: str) -> list[Span]:
        return list(self._map.get(text, ()))

    def redact_many(self, texts: list[str]) -> list[list[Span]]:
        return [self.redact(t) for t in texts]


def make_r1np() -> RuleRedactor:
    return RuleRedactor(strict=True, passport=False)


def build_union_r1np(base: Redactor, r1np: RuleRedactor | None = None, name: str = "union_r1np") -> Union:
    return Union([base, r1np or make_r1np()], name=name)


def _nonws_covered(text: str, intervals: list[tuple[int, int]], start: int, end: int) -> tuple[int, int]:
    cov = tot = 0
    for i in range(start, end):
        if text[i].isspace():
            continue
        tot += 1
        for a, b in intervals:
            if a <= i < b:
                cov += 1
                break
    return cov, tot


def _boot_ci_ratio(num: np.ndarray, den: np.ndarray, idx: np.ndarray, scale: float = 1.0) -> dict:
    from ..leak import stats as ST

    pt, lo, hi, total_den = ST.ratio_ci(num, den, idx)
    return {
        "point": None if np.isnan(pt) else round(float(pt * scale), 4),
        "lo": None if np.isnan(lo) else round(float(lo * scale), 4),
        "hi": None if np.isnan(hi) else round(float(hi * scale), 4),
        "n": int(total_den),
    }


def eval_gen2_records(
    records: list[dict],
    preds: list[list[Span]],
    *,
    n_boot: int = 0,
    seed: int = BOOT_SEED,
) -> dict:
    """Evaluate predictions on gen2 JSONL records (strict F1, group recall, pii_free neutral %, hard negatives)."""
    base = compute_span_f1(preds, records)
    n_docs = len(records)

    group_tp: dict[str, np.ndarray] = {g: np.zeros(n_docs) for g in GROUPS}
    group_gold: dict[str, np.ndarray] = {g: np.zeros(n_docs) for g in GROUPS}
    label_tp: dict[str, np.ndarray] = {l: np.zeros(n_docs) for l in ALL_LABELS}
    label_gold: dict[str, np.ndarray] = {l: np.zeros(n_docs) for l in ALL_LABELS}
    doc_tp = np.zeros(n_docs)
    doc_pred = np.zeros(n_docs)
    doc_gold = np.zeros(n_docs)
    free_red_chars = np.zeros(n_docs)
    free_tot_chars = np.zeros(n_docs)
    hn_flagged = 0
    hn_total = 0

    for i, (doc, pr) in enumerate(zip(records, preds, strict=True)):
        text = doc["text"]
        gold_set = {(sp["start"], sp["end"], sp["label"]) for sp in doc.get("spans", ())}
        pred_set = {(sp.start, sp.end, sp.label) for sp in pr}
        hits = gold_set & pred_set

        doc_tp[i] = len(hits)
        doc_pred[i] = len(pred_set)
        doc_gold[i] = len(gold_set)

        for _, _, lab in hits:
            if lab in label_tp:
                label_tp[lab][i] += 1
            for g, glabs in GROUPS.items():
                if lab in glabs:
                    group_tp[g][i] += 1
        for _, _, lab in gold_set:
            if lab in label_gold:
                label_gold[lab][i] += 1
            for g, glabs in GROUPS.items():
                if lab in glabs:
                    group_gold[g][i] += 1

        ivs = union_intervals(pr)
        if doc.get("metadata", {}).get("pii_free") or not gold_set:
            cov, tot = _nonws_covered(text, ivs, 0, len(text))
            free_red_chars[i] = cov
            free_tot_chars[i] = tot

        for hn in doc.get("metadata", {}).get("hard_negatives", ()):
            hn_total += 1
            cov, tot = _nonws_covered(text, ivs, hn["start"], hn["end"])
            if tot > 0 and cov / tot >= 0.5:
                hn_flagged += 1

    group_recall = {
        g: round(float(group_tp[g].sum() / group_gold[g].sum()), 4) if group_gold[g].sum() > 0 else None
        for g in GROUPS
    }
    neutral_pct = (
        round(100.0 * float(free_red_chars.sum() / free_tot_chars.sum()), 4)
        if free_tot_chars.sum() > 0
        else 0.0
    )
    out = {
        "micro": base["micro"],
        "macro_f1": base["macro_f1"],
        "per_label": base["per_label"],
        "group_recall": group_recall,
        "pii_free": {
            **base["pii_free"],
            "neutral_char_pct": neutral_pct,
        },
        "hard_negatives": {
            "total": hn_total,
            "flagged": hn_flagged,
            "flagged_pct": round(100.0 * hn_flagged / hn_total, 4) if hn_total else 0.0,
        },
    }

    if n_boot > 0 and n_docs > 0:
        from ..leak import stats as ST

        idx = ST.boot_indices(n_docs, n_boot=n_boot, seed=seed)
        p_b = ST._ratio(doc_tp, doc_pred, idx)
        r_b = ST._ratio(doc_tp, doc_gold, idx)
        with np.errstate(invalid="ignore", divide="ignore"):
            f1_b = np.where((p_b + r_b) > 0, 2 * p_b * r_b / (p_b + r_b), np.nan)
        f1_pt = base["micro"]["f1"]
        lo_f1, hi_f1 = np.nanpercentile(f1_b, [2.5, 97.5]) if not np.all(np.isnan(f1_b)) else (np.nan, np.nan)
        out["bootstrap_ci"] = {
            "n_boot": n_boot,
            "seed": seed,
            "micro_recall_ci": _boot_ci_ratio(doc_tp, doc_gold, idx),
            "micro_precision_ci": _boot_ci_ratio(doc_tp, doc_pred, idx),
            "micro_f1_ci": {
                "point": round(float(f1_pt), 4),
                "lo": None if np.isnan(lo_f1) else round(float(lo_f1), 4),
                "hi": None if np.isnan(hi_f1) else round(float(hi_f1), 4),
            },
            "group_recall_ci": {
                g: _boot_ci_ratio(group_tp[g], group_gold[g], idx) for g in GROUPS if group_gold[g].sum() > 0
            },
            "per_label_recall_ci": {
                l: _boot_ci_ratio(label_tp[l], label_gold[l], idx) for l in ALL_LABELS if label_gold[l].sum() > 0
            },
            "pii_free_neutral_char_pct_ci": _boot_ci_ratio(free_red_chars, free_tot_chars, idx, scale=100.0),
        }
    return out


def eval_v1_split(
    docs: list[dict],
    redactors: dict[str, Redactor],
    *,
    conditions: list[tuple[str, str]] | None = None,
    ocr_dir: Path | None = None,
    n_boot: int = 0,
    seed: int = BOOT_SEED,
) -> dict:
    """Evaluate `redactors` on v1 `docs` (`dev` or `test`) over `C0` and optional complete OCR caches."""
    from ..leak import pipeline as P
    from ..leak import score as S
    from ..leak import stats as ST
    from ..leak import tables as TB

    ocr_root = ocr_dir or P.OCR_DIR
    cond_list = list(conditions or [("gt", "C0")])
    n_pages_expected = len(P.page_keys(docs))
    doc_ids = sorted(d["doc_id"] for d in docs)
    di = {did: i for i, did in enumerate(doc_ids)}
    n_docs = len(doc_ids)
    idx = ST.boot_indices(n_docs, n_boot=n_boot, seed=seed) if (n_boot > 0 and n_docs > 0) else None

    results: dict = {}
    for engine, cond in cond_list:
        if P.available_pages(docs, engine, cond, ocr_root) != n_pages_expected:
            continue
        cond_key = f"{engine}__{cond}"
        scored, _ = P.run_condition(docs, engine, cond, redactors, T=S.DEFAULT_T, ocr_dir=ocr_root)
        cond_out: dict = {}
        for rname, (mrecs, precs) in scored.items():
            # Page-level leakage (dc and any)
            dc_leak_pages = defaultdict(int)
            dc_tot_pages = defaultdict(int)
            any_leak_pages = defaultdict(int)
            any_tot_pages = defaultdict(int)
            page_dc_state: dict[tuple[str, int], list[bool]] = defaultdict(lambda: [False, False])
            page_any_state: dict[tuple[str, int], list[bool]] = defaultdict(lambda: [False, False])

            grp_red: dict[str, np.ndarray] = {g: np.zeros(n_docs) for g in TB.CLASS_LABELS}
            grp_tot: dict[str, np.ndarray] = {g: np.zeros(n_docs) for g in TB.CLASS_LABELS}
            lab_red: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(n_docs))
            lab_tot: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(n_docs))
            dist_flag = np.zeros(n_docs)
            dist_tot = np.zeros(n_docs)
            nonid_dist_flag = np.zeros(n_docs)
            nonid_dist_tot = np.zeros(n_docs)

            for m in mrecs:
                d_idx = di[m["doc_id"]]
                st = S.status_at(m["sim"], m["cover_frac"], S.DEFAULT_T)
                pk = (m["doc_id"], m["page_no"])
                if m["kind"] == "pii" and st in ("redacted", "leaked"):
                    is_red = st == "redacted"
                    lab_tot[m["label"]][d_idx] += 1
                    if is_red:
                        lab_red[m["label"]][d_idx] += 1
                    for g, glabs in TB.CLASS_LABELS.items():
                        if m["label"] in glabs:
                            grp_tot[g][d_idx] += 1
                            if is_red:
                                grp_red[g][d_idx] += 1
                    if m["group"] in ("direct", "contact"):
                        page_dc_state[pk][0] = True
                        if not is_red:
                            page_dc_state[pk][1] = True
                    page_any_state[pk][0] = True
                    if not is_red:
                        page_any_state[pk][1] = True
                elif m["kind"] == "distractor" and st != "ocr_lost":
                    is_flag = st == "redacted"
                    dist_tot[d_idx] += 1
                    if is_flag:
                        dist_flag[d_idx] += 1
                    if m["label"] not in V1_ID_DISTRACTORS:
                        nonid_dist_tot[d_idx] += 1
                        if is_flag:
                            nonid_dist_flag[d_idx] += 1

            for (did, _), (has_gt, has_leak) in page_dc_state.items():
                if has_gt:
                    d_idx = di[did]
                    dc_tot_pages[d_idx] += 1
                    if has_leak:
                        dc_leak_pages[d_idx] += 1
            for (did, _), (has_gt, has_leak) in page_any_state.items():
                if has_gt:
                    d_idx = di[did]
                    any_tot_pages[d_idx] += 1
                    if has_leak:
                        any_leak_pages[d_idx] += 1

            dc_num = np.array([dc_leak_pages[i] for i in range(n_docs)], float)
            dc_den = np.array([dc_tot_pages[i] for i in range(n_docs)], float)
            any_num = np.array([any_leak_pages[i] for i in range(n_docs)], float)
            any_den = np.array([any_tot_pages[i] for i in range(n_docs)], float)

            neut_num = np.zeros(n_docs)
            neut_den = np.zeros(n_docs)
            for p in precs:
                d_idx = di[p["doc_id"]]
                neut_num[d_idx] += p["red_neutral"]
                neut_den[d_idx] += p["n_nonws"]

            entry = {
                "leakage_dc_pct": round(100.0 * float(dc_num.sum() / dc_den.sum()), 4) if dc_den.sum() else 0.0,
                "leakage_any_pct": round(100.0 * float(any_num.sum() / any_den.sum()), 4) if any_den.sum() else 0.0,
                "group_recall": {
                    g: round(float(grp_red[g].sum() / grp_tot[g].sum()), 4) if grp_tot[g].sum() else None
                    for g in TB.CLASS_LABELS
                },
                "per_label_recall": {
                    lab: round(float(lab_red[lab].sum() / lab_tot[lab].sum()), 4)
                    for lab in sorted(lab_tot)
                    if lab_tot[lab].sum() > 0
                },
                "distractor_flagged_pct": round(100.0 * float(dist_flag.sum() / dist_tot.sum()), 4) if dist_tot.sum() else 0.0,
                "non_id_distractor_flagged_pct": (
                    round(100.0 * float(nonid_dist_flag.sum() / nonid_dist_tot.sum()), 4) if nonid_dist_tot.sum() else 0.0
                ),
                "neutral_char_pct": round(100.0 * float(neut_num.sum() / neut_den.sum()), 4) if neut_den.sum() else 0.0,
            }
            if idx is not None:
                entry["bootstrap_ci"] = {
                    "n_boot": n_boot,
                    "seed": seed,
                    "leakage_dc_pct_ci": _boot_ci_ratio(dc_num, dc_den, idx, scale=100.0),
                    "leakage_any_pct_ci": _boot_ci_ratio(any_num, any_den, idx, scale=100.0),
                    "neutral_char_pct_ci": _boot_ci_ratio(neut_num, neut_den, idx, scale=100.0),
                    "non_id_distractor_flagged_pct_ci": _boot_ci_ratio(nonid_dist_flag, nonid_dist_tot, idx, scale=100.0),
                    "group_recall_ci": {
                        g: _boot_ci_ratio(grp_red[g], grp_tot[g], idx) for g in TB.CLASS_LABELS if grp_tot[g].sum() > 0
                    },
                    "per_label_recall_ci": {
                        lab: _boot_ci_ratio(lab_red[lab], lab_tot[lab], idx) for lab in sorted(lab_tot) if lab_tot[lab].sum() > 0
                    },
                }
            cond_out[rname] = entry
        results[cond_key] = cond_out
    return results


def eval_oog_records(
    records: list[dict],
    preds: list[list[Span]],
    *,
    n_boot: int = BOOT_N,
    seed: int = BOOT_SEED,
) -> dict:
    """Evaluate predictions on OOG (`data/oog/texts.jsonl`) records."""
    n = len(records)
    name_leaked = np.zeros(n)
    name_total = np.zeros(n)
    pii_leaked = np.zeros(n)
    pii_total = np.zeros(n)
    dist_flagged = np.zeros(n)
    dist_total = np.zeros(n)
    free_fp_spans = 0
    free_words = 0
    free_red_chars = np.zeros(n)
    free_tot_chars = np.zeros(n)

    for i, (rec, pr) in enumerate(zip(records, preds, strict=True)):
        text = rec["text"]
        ivs = union_intervals(pr)
        for sp in rec.get("spans", ()):
            lab = sp["label"]
            cov, tot = _nonws_covered(text, ivs, sp["start"], sp["end"])
            is_cov = tot > 0 and (cov / tot) >= 0.5
            if lab in OOG_PII_LABELS:
                pii_total[i] += 1
                if not is_cov:
                    pii_leaked[i] += 1
                if lab in OOG_NAME_LABELS:
                    name_total[i] += 1
                    if not is_cov:
                        name_leaked[i] += 1
            elif lab.startswith("DISTRACTOR_"):
                dist_total[i] += 1
                if is_cov:
                    dist_flagged[i] += 1

        if rec.get("family") in ("pii_free", "hard_negative"):
            free_words += len(text.split())
            free_fp_spans += sum(1 for sp in pr if sp.label in OOG_NAME_LABELS or sp.label == "PATRONYMIC")
            cov, tot = _nonws_covered(text, ivs, 0, len(text))
            free_red_chars[i] = cov
            free_tot_chars[i] = tot

    out = {
        "n_texts": n,
        "names_total": int(name_total.sum()),
        "names_leaked": int(name_leaked.sum()),
        "names_leak_rate": round(float(name_leaked.sum() / name_total.sum()), 4) if name_total.sum() else 0.0,
        "pii_total": int(pii_total.sum()),
        "pii_leaked": int(pii_leaked.sum()),
        "pii_leak_rate": round(float(pii_leaked.sum() / pii_total.sum()), 4) if pii_total.sum() else 0.0,
        "distractor_total": int(dist_total.sum()),
        "distractor_flagged_pct": round(100.0 * float(dist_flagged.sum() / dist_total.sum()), 4) if dist_total.sum() else 0.0,
        "pii_free_words": free_words,
        "pii_free_fp_name_spans": free_fp_spans,
        "pii_free_fp_per_1k_words": round(1000.0 * free_fp_spans / free_words, 4) if free_words else 0.0,
        "pii_free_neutral_char_pct": (
            round(100.0 * float(free_red_chars.sum() / free_tot_chars.sum()), 4) if free_tot_chars.sum() else 0.0
        ),
    }
    if n_boot > 0 and n > 0:
        from ..leak import stats as ST

        idx = ST.boot_indices(n, n_boot=n_boot, seed=seed)
        out["bootstrap_ci"] = {
            "n_boot": n_boot,
            "seed": seed,
            "names_leak_rate_ci": _boot_ci_ratio(name_leaked, name_total, idx),
            "pii_leak_rate_ci": _boot_ci_ratio(pii_leaked, pii_total, idx),
            "pii_free_neutral_char_pct_ci": _boot_ci_ratio(free_red_chars, free_tot_chars, idx, scale=100.0),
        }
    return out


def verify_sha256_manifest(data_path: Path, sha_path: Path) -> None:
    """Verify `data_path` bytes against a `sha256sum`-format file (`<hex>  <filename>`)."""
    if not sha_path.is_file():
        raise SystemExit(f"missing frozen hash file: {sha_path}")
    if not data_path.is_file():
        raise SystemExit(f"missing frozen data file: {data_path}")
    line = sha_path.read_text(encoding="utf-8").strip().splitlines()[0]
    expected = line.split()[0].lower()
    got = hashlib.sha256(data_path.read_bytes()).hexdigest().lower()
    if got != expected:
        raise SystemExit(f"SHA-256 mismatch for {data_path}: expected {expected}, got {got}")
