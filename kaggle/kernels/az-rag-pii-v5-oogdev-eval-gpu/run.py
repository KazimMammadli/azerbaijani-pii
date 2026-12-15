"""Recall-first evaluation of v5 models vs v2/v3/v4 baselines on OOG-dev (real-text validation set).

Frozen test sets (`data/oog/texts.jsonl`, `data/gen2/test.jsonl`) are never accessed.
Pre-registered selection rule:
  feasible : non-PII masked char % (all texts) <= 3.0
  primary  : fewest leaked PII spans on OOG-dev
  tie-break: lower non-PII masked char %, then fewer parts
"""
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

WORK = Path("/kaggle/working")
BUNDLE = Path("/tmp/bundle")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gliner==0.2.30", "rapidfuzz"], check=True)


def _find(name, pred=lambda p: True):
    hits = [p for p in Path("/kaggle/input").rglob(name) if pred(p)]
    assert hits, f"{name} not found under /kaggle/input"
    return hits[0]


DS_EVAL = _find("val.jsonl", lambda p: p.parent.name == "gen2").parent.parent.parent
DS_V5 = _find("train_v5.jsonl").parent.parent.parent
G2_DIR = _find("gliner_config.json", lambda p: p.parent.name == "gliner-v2-s42").parent
X2_DIR = _find("config.json", lambda p: p.parent.name == "xlmr-v2-s42").parent
M3_DIR = _find("config.json", lambda p: p.parent.name == "mdeberta-v3-best").parent
G4_DIR = _find("gliner_config.json", lambda p: p.parent.name == "gliner-v4-s42").parent
G4_TH = json.loads(_find("gliner_v4_label_thresholds.json").read_text())["label_thresholds"]
G5_DIR = _find("gliner_config.json", lambda p: p.parent.name == "gliner-v5-s42").parent
G5_TH = json.loads(_find("gliner_v5_label_thresholds.json").read_text())["label_thresholds"]
M5_DIR = _find("config.json", lambda p: p.parent.name == "mdeberta-v5-best").parent

# Copy v5 val summaries to /kaggle/working for easy download alongside oog_dev results
for sname in ("v5_gliner_val_summary.json", "v5_mdeberta_val_summary.json", "gliner_v5_label_thresholds.json"):
    hits = list(Path("/kaggle/input").rglob(sname))
    if hits:
        shutil.copy2(hits[0], WORK / sname)

DEV_PATH = _find("oog_dev_texts.jsonl")
DEV_MAN = json.loads(_find("06_oog_dev_manifest.json").read_text())
assert hashlib.sha256(DEV_PATH.read_bytes()).hexdigest() == DEV_MAN["texts_jsonl_sha256"], "oog-dev hash mismatch"

if (DS_EVAL / "src").exists():
    shutil.copytree(DS_EVAL / "src", BUNDLE / "src", dirs_exist_ok=True)
shutil.copytree(DS_V5 / "src", BUNDLE / "src", dirs_exist_ok=True)
(BUNDLE / "data" / "eval").mkdir(parents=True, exist_ok=True)
shutil.copy2(DS_EVAL / "data/eval/gliner_v2_label_thresholds.json", BUNDLE / "data/eval/gliner_v2_label_thresholds.json")
os.chdir(BUNDLE)
sys.path.insert(0, str(BUNDLE))
G2_TH = json.loads((BUNDLE / "data/eval/gliner_v2_label_thresholds.json").read_text())["label_thresholds"]

import torch
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(os.cpu_count() or 4)
from src.pii_train import eval_utils as EU
from src.redact.base import Redactor, union_intervals
from src.redact.compose import Memo, Union

PII = set(DEV_MAN["pii_labels"])
PERSON_LABELS = {"GIVENNAME", "SURNAME", "PATRONYMIC"}
docs = [json.loads(l) for l in DEV_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
texts = [d["text"] for d in docs]
t0 = time.time()
print("device", DEV, "texts", len(docs), flush=True)


class Filter(Redactor):
    def __init__(self, inner, keep, name):
        self.inner, self.keep, self.name = inner, keep, name

    def redact(self, text):
        return self.redact_many([text])[0]

    def redact_many(self, ts):
        return [[s for s in sp if self.keep(s)] for sp in self.inner.redact_many(ts)]


def thr(lmap, default=0.4, cap=None):
    return lambda s: s.score >= (min(lmap.get(s.label, default), cap) if cap is not None else lmap.get(s.label, default))


def token_at(base, p, name):
    r = copy.copy(base)
    r.min_prob = p
    r.name = name
    return Memo(r)


g2 = Memo(EU.load_redactor(G2_DIR, kind="gliner", threshold=0.1, device=DEV))
g4 = Memo(EU.load_redactor(G4_DIR, kind="gliner", threshold=0.1, device=DEV))
g5 = Memo(EU.load_redactor(G5_DIR, kind="gliner", threshold=0.1, device=DEV))
m3_base = EU.load_redactor(M3_DIR, kind="token", min_prob=0.8, device=DEV)
m5_base = EU.load_redactor(M5_DIR, kind="token", min_prob=0.8, device=DEV)
x2_base = EU.load_redactor(X2_DIR, kind="token", min_prob=0.7, device=DEV)

S = {
    # Baselines (v2 / v3 / v4)
    "G2_tuned": Filter(g2, thr(G2_TH), "G2_tuned"),
    "G4_tuned": Filter(g4, thr(G4_TH), "G4_tuned"),
    "G4_cap35": Filter(g4, thr(G4_TH, cap=0.35), "G4_cap35"),
    "G4_ge20": Filter(g4, lambda s: s.score >= 0.2, "G4_ge20"),
    "M3_80": token_at(m3_base, 0.8, "M3_80"),
    "M3_50": token_at(m3_base, 0.5, "M3_50"),
    "M3_30": token_at(m3_base, 0.3, "M3_30"),
    "X2_70": token_at(x2_base, 0.7, "X2_70"),
    # New v5 models
    "G5_tuned": Filter(g5, thr(G5_TH), "G5_tuned"),
    "G5_cap35": Filter(g5, thr(G5_TH, cap=0.35), "G5_cap35"),
    "G5_ge25": Filter(g5, lambda s: s.score >= 0.25, "G5_ge25"),
    "G5_ge20": Filter(g5, lambda s: s.score >= 0.20, "G5_ge20"),
    "G5_ge15": Filter(g5, lambda s: s.score >= 0.15, "G5_ge15"),
    "M5_80": token_at(m5_base, 0.8, "M5_80"),
    "M5_70": token_at(m5_base, 0.7, "M5_70"),
    "M5_50": token_at(m5_base, 0.5, "M5_50"),
    "M5_30": token_at(m5_base, 0.3, "M5_30"),
    "M5_15": token_at(m5_base, 0.15, "M5_15"),
}

UNIONS = {
    # Baseline unions
    "G2_tuned+M3_50": ["G2_tuned", "M3_50"],
    "G4_tuned+M3_50": ["G4_tuned", "M3_50"],
    "G4_ge20+M3_30": ["G4_ge20", "M3_30"],
    # v5 unions
    "G5_tuned+M5_70": ["G5_tuned", "M5_70"],
    "G5_tuned+M5_50": ["G5_tuned", "M5_50"],
    "G5_tuned+M5_30": ["G5_tuned", "M5_30"],
    "G5_cap35+M5_50": ["G5_cap35", "M5_50"],
    "G5_cap35+M5_30": ["G5_cap35", "M5_30"],
    "G5_ge25+M5_50": ["G5_ge25", "M5_50"],
    "G5_ge20+M5_50": ["G5_ge20", "M5_50"],
    "G5_ge20+M5_30": ["G5_ge20", "M5_30"],
    "G5_ge20+M5_15": ["G5_ge20", "M5_15"],
    "G5_tuned+G4_tuned+M5_50": ["G5_tuned", "G4_tuned", "M5_50"],
    "G5_cap35+G4_cap35+M5_30": ["G5_cap35", "G4_cap35", "M5_30"],
}
for n, parts in UNIONS.items():
    S[n] = Union([S[p] for p in parts], name=n)
N_PARTS = {n: len(UNIONS.get(n, [n])) for n in S}


def score(preds):
    leaked = total = person_leaked = person_total = 0
    by_fam, by_lab, dump = Counter(), Counter(), []
    np_mask = np_tot = free_mask = free_tot = 0
    dist_tot = dist_hit = 0
    for d, pr in zip(docs, preds):
        t = d["text"]
        ivs = union_intervals(pr)
        covered = [False] * len(t)
        for a, b in ivs:
            for k in range(a, b):
                covered[k] = True
        gold_pii = [False] * len(t)
        for s in d["spans"]:
            if s["label"] in PII:
                for k in range(s["start"], s["end"]):
                    gold_pii[k] = True
                need = [k for k in range(s["start"], s["end"]) if not t[k].isspace()]
                total += 1
                is_person = s["label"] in PERSON_LABELS
                if is_person:
                    person_total += 1
                if not all(covered[k] for k in need):
                    leaked += 1
                    if is_person:
                        person_leaked += 1
                    by_fam[d["family"]] += 1
                    by_lab[s["label"]] += 1
                    dump.append({
                        "id": d["id"],
                        "family": d["family"],
                        "label": s["label"],
                        "surface": t[s["start"]:s["end"]],
                        "partly_masked": any(covered[k] for k in need),
                        "context": t[max(0, s["start"] - 70):s["end"] + 70].replace("\n", " "),
                    })
            elif s["label"].startswith("DISTRACTOR_"):
                need = [k for k in range(s["start"], s["end"]) if not t[k].isspace()]
                dist_tot += 1
                if need and sum(covered[k] for k in need) / len(need) >= 0.5:
                    dist_hit += 1
        for k, ch in enumerate(t):
            if ch.isspace() or gold_pii[k]:
                continue
            np_tot += 1
            np_mask += covered[k]
            if d["family"] in ("pii_free", "hard_negative"):
                free_tot += 1
                free_mask += covered[k]
    fp_spans = []
    for d, pr in zip(docs, preds):
        if d["family"] in ("pii_free", "hard_negative"):
            fp_spans += [{"id": d["id"], "family": d["family"], "pred": s.label, "surface": d["text"][s.start:s.end]} for s in pr]
    words_free = sum(len(d["text"].split()) for d in docs if d["family"] in ("pii_free", "hard_negative"))
    return {
        "leaked": leaked,
        "total": total,
        "leak_rate": round(leaked / max(1, total), 4),
        "person_leaked": person_leaked,
        "person_total": person_total,
        "person_leak_rate": round(person_leaked / max(1, person_total), 4),
        "leaked_by_family": dict(by_fam),
        "leaked_by_label": dict(by_lab),
        "nonpii_masked_char_pct": round(100 * np_mask / max(1, np_tot), 3),
        "piifree_masked_char_pct": round(100 * free_mask / max(1, free_tot), 3),
        "piifree_fp_spans_per_1k_words": round(1000 * len(fp_spans) / max(1, words_free), 2),
        "distractor_flagged_pct": round(100 * dist_hit / max(1, dist_tot), 2),
    }, dump, fp_spans


res, dumps, fps = {}, {}, {}
for n, red in S.items():
    res[n], dumps[n], fps[n] = score(red.redact_many(texts))
    r = res[n]
    print(
        f"{n:26s} leak {r['leaked']:3d}/{r['total']} ({r['leak_rate']:.3f}) "
        f"person {r['person_leaked']:3d}/{r['person_total']} ({r['person_leak_rate']:.3f}) "
        f"nonPII {r['nonpii_masked_char_pct']:.2f}% free {r['piifree_masked_char_pct']:.2f}% "
        f"FP/1k {r['piifree_fp_spans_per_1k_words']:.2f} dist {r['distractor_flagged_pct']:.1f}%",
        flush=True,
    )

ranked = sorted(
    (n for n in S if res[n]["nonpii_masked_char_pct"] <= 3.0),
    key=lambda n: (res[n]["leaked"], res[n]["nonpii_masked_char_pct"], N_PARTS[n]),
)
out = {
    "elapsed_sec": round(time.time() - t0, 1),
    "rule": __doc__,
    "selected": ranked[0] if ranked else None,
    "ranking": ranked,
    "infeasible": [n for n in S if res[n]["nonpii_masked_char_pct"] > 3.0],
    "results": res,
}
(WORK / "oogdev_v5_eval_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
(WORK / "oogdev_v5_leaks.json").write_text(json.dumps(dumps, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
(WORK / "oogdev_v5_fp_spans.json").write_text(json.dumps(fps, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("SELECTED:", out["selected"], "| top5:", ranked[:5], flush=True)
print("OOGDEV_V5_EVAL_COMPLETE", flush=True)
