"""All-labels comparison of every candidate PII detector on the az-rag DEV split: run + report (reports/04_models_dev.md).

Usage (needs the `gliner` package, i.e. the separate venv):
  systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 ~/.venvs/gliner/bin/python scripts/05_models_dev.py
  ~/.venvs/gliner/bin/python scripts/05_models_dev.py --report-only          # rebuild the generated tables from data/leak/models
  ~/.venvs/gliner/bin/python scripts/05_models_dev.py --time-one R_v2        # (internal) one model alone, for speed and peak VRAM

Same pipeline, scorer, alignment, T = 0.7 and document-level bootstrap (1000 resamples, seed 20261204, one shared index matrix)
as scripts/05_azner_dev.py, so R3 / R2 / R4np / R2R1np / R2R4np reproduce those numbers. Only the dev split is loaded
(`pipeline.load_docs("dev")`); the script has no option that loads any other split. Results go to data/leak/models/ (git-ignored).

Systems (single = one model or the rule set, union = model + R1np):
  R3 (v4), R2 (az-ner PER), R_v2, R_v3, R_v3pp, Z1 / Z1d / Z1az (GLiNER, prompt variants 1 / 2 / 3, score 0.5), R1np (rules);
  R4np = R3 + R1np, R2R1np, R2R4np = R2 + R3 + R1np, R_v2R1np, R_v3R1np, Z1R1np.
Sensitivity (not for selection): Z1, Z1d, Z1az at score 0.3 and 0.7 (`<name>_t30`, `<name>_t70`).
"""
import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src import redact as R  # noqa: E402
from src.leak import pipeline as P  # noqa: E402
from src.leak import report as RP  # noqa: E402
from src.leak import score as S  # noqa: E402
from src.leak import stats as ST  # noqa: E402
from src.leak import tables as TB  # noqa: E402
from src.redact import localdoc as LD  # noqa: E402
from src.redact import zeroshot as ZS  # noqa: E402
from src.redact.compose import Memo, Union  # noqa: E402

LEAK_DIR = ROOT / "data" / "leak" / "models"
REPORT = ROOT / "reports" / "04_models_dev.md"
GEN_BEGIN = "<!-- GENERATED:BEGIN (scripts/05_models_dev.py; do not edit by hand) -->"
GEN_END = "<!-- GENERATED:END -->"
DEFAULT_ENGINES = "tess_psm6_eng,easyocr"
DEFAULT_CONDS = "C1"
SINGLE = ["R3", "R2", "R_v2", "R_v3", "R_v3pp", "Z1", "Z1d", "Z1az", "R1np"]
UNIONS = ["R4np", "R2R1np", "R2R4np", "R_v2R1np", "R_v3R1np", "Z1R1np"]
THRESH = [f"{z}_t{t}" for z in ("Z1", "Z1d", "Z1az") for t in (30, 70)]
ORDER = SINGLE + UNIONS + THRESH
BUILD_NAMES = ["R3", "R4np", "R1np", "R2", "R2R1np", "R2R4np", "R_v2", "R_v3", "R_v3pp", "R_v2R1np", "R_v3R1np"]
LABEL_TEXT = {
    "R3": "R3 v4", "R2": "R2 az-ner (PER)", "R_v2": "R_v2 LocalDoc v2", "R_v3": "R_v3 LocalDoc v3", "R_v3pp": "R_v3pp v3 + v4 post-proc.",
    "Z1": "Z1 GLiNER prompt 1", "Z1d": "Z1d GLiNER prompt 2", "Z1az": "Z1az GLiNER prompt 3", "R1np": "R1np rules",
    "R4np": "R4np v4 + rules", "R2R1np": "R2R1np az-ner + rules", "R2R4np": "R2R4np az-ner + v4 + rules",
    "R_v2R1np": "R_v2R1np v2 + rules", "R_v3R1np": "R_v3R1np v3 + rules", "Z1R1np": "Z1R1np GLiNER p1 + rules",
}
for _z, _t in (("Z1", "prompt 1"), ("Z1d", "prompt 2"), ("Z1az", "prompt 3")):
    for _th in (30, 70):
        LABEL_TEXT[f"{_z}_t{_th}"] = f"{_z} {_t}, score {_th / 100:.1f}"
SHORT = {"R3": "R3", "R2": "R2", "R_v2": "R_v2", "R_v3": "R_v3", "R_v3pp": "R_v3pp", "Z1": "Z1", "Z1d": "Z1d", "Z1az": "Z1az", "R1np": "R1np",
         "R4np": "R4np", "R2R1np": "R2R1np", "R2R4np": "R2R4np", "R_v2R1np": "R_v2R1np", "R_v3R1np": "R_v3R1np", "Z1R1np": "Z1R1np"}
TIMED = ["R3", "R2", "R_v2", "R_v3", "R_v3pp", "Z1"]
LABELS = RP.LABELS
MODELS = {            # repo -> (what the report calls it)
    "LocalDoc/private_ner_azerbaijani_v2": "R_v2", "LocalDoc/pii-ner-azerbaijani-v3": "R_v3 / R_v3pp",
    "urchade/gliner_multi-v2.1": "Z1, Z1d, Z1az", "LocalDoc/pii-ner-azerbaijani-v4": "R3 (v4, already cached before this run)",
    "microsoft/mdeberta-v3-base": "GLiNER backbone: config + tokenizer files only, fetched by the gliner package (no weights)",
    "FacebookAI/xlm-roberta-base": "R_v2 tokenizer (cached before this run; its weights are not used by R_v2)",
}


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engines", default=DEFAULT_ENGINES)
    ap.add_argument("--conditions", default=DEFAULT_CONDS)
    ap.add_argument("--T", type=float, default=S.DEFAULT_T)
    ap.add_argument("--device", default=None, help="cuda | cpu (default: cuda if available)")
    ap.add_argument("--azner-model", default=None)
    ap.add_argument("--ocr-dir", default=str(P.OCR_DIR))
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--no-timing", action="store_true")
    ap.add_argument("--no-fpcheck", action="store_true")
    ap.add_argument("--refresh-info", action="store_true", help="recompute provenance and the rule-set timing in run_info.json without re-running the models")
    ap.add_argument("--time-one", default=None, help="internal: time one system alone and print JSON")
    return ap.parse_args(argv)


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------- systems
def gliner_systems(runner):
    out = {}
    for nm, var in (("Z1", "v1"), ("Z1d", "v2"), ("Z1az", "v3")):
        out[nm] = Memo(ZS.GlinerRedactor(runner, var, 0.5, nm))
        for th in (30, 70):
            out[f"{nm}_t{th}"] = Memo(ZS.GlinerRedactor(runner, var, th / 100, f"{nm}_t{th}"))
    return out


def build_systems(a):
    reds = R.build(BUILD_NAMES, device=a.device, azner_model_dir=a.azner_model)
    runner = ZS.GlinerRunner(device=a.device, floor=0.3)
    z = gliner_systems(runner)
    reds.update(z)
    reds["Z1R1np"] = Union([z["Z1"], reds["R1np"]], "Z1R1np")
    for n, r in reds.items():
        r.name = n
    return reds, runner


def build_one(name, a):
    """One system alone (used by the timing subprocess): returns (redactor, the object that carries the torch model)."""
    if name == "Z1":
        r = ZS.GlinerRunner(device=a.device, floor=0.5)
        return ZS.GlinerRedactor(r, "v1", 0.5, "Z1"), r
    red = R.build([name], device=a.device, azner_model_dir=a.azner_model)[name]
    return red, red


def time_one(a):
    """Time one system alone in a fresh process: ms per page (batched, median of 3 runs, memo cleared), weights and peak VRAM."""
    import torch
    docs = P.load_docs("dev")
    texts = [pg["text"] for d in docs for pg in d["pages"]]
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    red, carrier = build_one(a.time_one, a)
    inner = red.inner if isinstance(red, Memo) else red
    weights = torch.cuda.memory_allocated() - base
    clear = (carrier.clear_cache if hasattr(carrier, "clear_cache") else inner.clear_cache)
    inner.redact_many(texts[:4]); clear()                                              # warm-up
    runs, peak = [], 0
    for _ in range(3):
        clear()
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        inner.redact_many(texts)
        torch.cuda.synchronize()
        peak = max(peak, torch.cuda.max_memory_allocated())
        runs.append(time.perf_counter() - t0)
    clear()
    t0 = time.perf_counter()
    for t in texts[:20]:
        inner.redact(t)
    torch.cuda.synchronize()
    single = 1000 * (time.perf_counter() - t0) / 20
    print(json.dumps({"name": a.time_one, "n_pages": len(texts), "gpu": torch.cuda.get_device_name(0), "ms_per_page_batched": 1000 * statistics.median(runs) / len(texts),
                      "runs_s": runs, "ms_per_page_single": single, "weights_mib": weights / 2**20, "peak_vram_mib": (peak - base) / 2**20,
                      "peak_above_weights_mib": (peak - base - weights) / 2**20}))


def run_timing(a):
    out = {}
    for n in TIMED:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--time-one", n] + (["--azner-model", a.azner_model] if a.azner_model else [])
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env={**os.environ, "PYTHONPATH": str(ROOT)})
        line = [x for x in r.stdout.splitlines() if x.startswith("{")]
        if r.returncode or not line:
            out[n] = {"error": (r.stderr or r.stdout)[-500:]}
            print(f"timing {n} failed", flush=True)
        else:
            out[n] = json.loads(line[-1])
            print(f"timing {n}: {out[n]['ms_per_page_batched']:.1f} ms/page", flush=True)
    return out


def fp_check(a, docs):
    """fp16 against fp32 on the 90 GT dev pages: pages whose span lists differ (R_v2, R_v3, Z1)."""
    import gc
    import torch
    texts = [pg["text"] for d in docs for pg in d["pages"]]
    res = {}
    cases = {"R_v2": lambda f: LD.v2_redactor(device=a.device, fp16=f), "R_v3": lambda f: LD.v3_redactor(device=a.device, fp16=f),
             "Z1": lambda f: ZS.GlinerRedactor(ZS.GlinerRunner(device=a.device, fp16=f, floor=0.5), "v1", 0.5, "Z1")}
    for n, mk in cases.items():
        outs = []
        for f in (True, False):
            r = mk(f)
            outs.append([[(s.start, s.end, s.label) for s in sp] for sp in r.redact_many(texts)])
            del r
            gc.collect(); torch.cuda.empty_cache()
        diff = [i for i, (x, y) in enumerate(zip(*outs)) if x != y]
        # character-level: spans only in one of the two
        only = sum(len(set(x) ^ set(y)) for x, y in zip(*outs))
        res[n] = {"n_pages": len(texts), "pages_differing": len(diff), "spans_fp16": sum(map(len, outs[0])), "spans_fp32": sum(map(len, outs[1])),
                  "spans_in_one_only": only}
        print(f"fp16 vs fp32 {n}: {res[n]}", flush=True)
    return res


def time_rules(docs):
    """R1np on the CPU (regex rules): ms per page on the 90 dev GT pages, median of 3 runs."""
    from src.redact.rules import RuleRedactor
    texts = [pg["text"] for d in docs for pg in d["pages"]]
    r = RuleRedactor(strict=True, passport=False)
    runs = []
    for _ in range(3):
        t0 = time.perf_counter()
        r.redact_many(texts)
        runs.append(time.perf_counter() - t0)
    return {"ms_per_page_batched": 1000 * statistics.median(runs) / len(texts), "n_pages": len(texts)}


def provenance_info(a):
    import torch
    import transformers
    import gliner
    info = {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__, "gliner": gliner.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "prompt_sha256": ZS.PROMPT_SHA256, "prompts": ZS.PROMPTS,
            "canon": ZS.CANON, "T": a.T, "script_sha256": sha256_file(Path(__file__)),
            "code_sha256": {n: sha256_file(ROOT / "src" / "redact" / n) for n in ("localdoc.py", "zeroshot.py", "v4.py", "azner.py")}, "models": {}}
    for repo in MODELS:
        try:
            snap = Path(LD.hub_snapshot(repo))
        except FileNotFoundError:
            continue
        files = {}
        for f in sorted(snap.iterdir()):
            if f.is_file() or f.is_symlink():
                tgt = f.resolve()
                files[f.name] = {"bytes": tgt.stat().st_size, "sha256": sha256_file(tgt) if tgt.stat().st_size > 2 ** 20 else None}
        info["models"][repo] = {"snapshot": snap.name, "files": files}
    az = Path(a.azner_model or os.environ.get("AZ_NER_MODEL_DIR") or os.path.expanduser("~/Projects/az-ner/models/final/az-ner-xlmr"))
    info["azner"] = {"dir": str(az), "weights_sha256": sha256_file(az / "model.safetensors"), "bytes": (az / "model.safetensors").stat().st_size}
    return info


# ---------------------------------------------------------------------------------------------------- run
def run(a):
    ocr_dir = Path(a.ocr_dir)
    docs = P.load_docs("dev")
    n_pages = sum(len(d["pages"]) for d in docs)
    print(f"split=dev docs={len(docs)} pages={n_pages} T={a.T}; prompt sha256 {ZS.PROMPT_SHA256[:16]}")
    t0 = time.time()
    reds, runner = build_systems(a)
    print(f"systems built: {list(reds)} ({time.time() - t0:.1f}s)", flush=True)
    engines, conds = a.engines.split(","), a.conditions.split(",")
    todo = [(P.GT_ENGINE, P.GT_COND)] + [(e, c) for e in engines for c in conds]
    LEAK_DIR.mkdir(parents=True, exist_ok=True)
    for eng, cond in todo:
        have = P.available_pages(docs, eng, cond, ocr_dir)
        if have < n_pages:
            print(f"skip {eng}/{cond}: {have}/{n_pages} pages cached"); continue
        t1 = time.time()
        res, _ = P.run_condition(docs, eng, cond, reds, a.T, ocr_dir)
        meta = {"split": "dev", "engine": eng, "condition": cond, "T": a.T, "cover_min": S.COVER_MIN, "n_docs": len(docs), "n_pages": n_pages}
        for name, (m, p) in res.items():
            P.write_results(P.result_path(name, eng, cond, LEAK_DIR), m, p, {**meta, "redactor": name})
        print(f"done {eng}/{cond}: {len(res)} systems in {time.time() - t1:.1f}s", flush=True)
    # windows on the dev GT pages
    texts = [pg["text"] for d in docs for pg in d["pages"]]
    win = {"v4_R3": [reds["R3"].window_count(t) for t in texts], "R_v2": [reds["R_v2"].window_count(t) for t in texts],
           "R_v3": [reds["R_v3"].window_count(t) for t in texts], "Z1": [runner.window_count(t) for t in texts]}
    info = provenance_info(a)
    info["rules_timing"] = time_rules(docs)
    info["windows"] = {k: {"pages": len(v), "pages_over_one_window": sum(x > 1 for x in v), "total_windows": sum(v), "max_windows": max(v)} for k, v in win.items()}
    info["spans_total_gt"] = {n: sum(len(sp) for sp in reds[n].redact_many(texts)) for n in ("R3", "R2", "R_v2", "R_v3", "R_v3pp", "Z1", "Z1d", "Z1az", "R1np")}
    (LEAK_DIR / "run_info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    del reds, runner
    import gc
    import torch
    gc.collect(); torch.cuda.empty_cache()
    if not a.no_fpcheck:
        info["fpcheck"] = fp_check(a, docs)
    if not a.no_timing:
        info["timing"] = run_timing(a)
    (LEAK_DIR / "run_info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    print("run info written")


# ---------------------------------------------------------------------------------------------------- report
def md(header, rows):
    return RP.md_table(header, rows)


def human(n):
    return f"{n / 2**20:.1f} MiB ({n / 1e9:.3f} GB)" if n >= 2 ** 20 else f"{n} B"


class Rep:
    def __init__(self, docs, T):
        self.docs, self.T = docs, T
        self.S = TB.load_all(LEAK_DIR)
        self.ctx = TB.Ctx([d["doc_id"] for d in docs])
        self.info = json.loads((LEAK_DIR / "run_info.json").read_text(encoding="utf-8")) if (LEAK_DIR / "run_info.json").exists() else {}
        found = {k[1] for k in self.S if k[1] != P.GT_ENGINE}
        self.engines = [e for e in DEFAULT_ENGINES.split(",") if e in found]
        self.have = [r for r in ORDER if any(k[0] == r for k in self.S)]

    def get(self, red, eng, cond):
        return self.S.get((red, P.GT_ENGINE if cond == "C0" else eng, cond))

    def combos(self):
        out = [(P.GT_ENGINE, "C0")] if any(k[1] == P.GT_ENGINE for k in self.S) else []
        return out + [(e, c) for e in self.engines for c in sorted({k[2] for k in self.S if k[1] == e}, key=TB.COND_ORDER.index)]

    def recall(self, red, eng, cond, lab=None):
        s = self.get(red, eng, cond)
        sel = (lambda r: True) if lab is None else (lambda r, lab=lab: r["label"] == lab)
        return TB.recall_nd(self.ctx, s, self.T, sel=sel)

    def cell(self, nd):
        return RP.rate_n(self.ctx, nd) if nd[1].sum() else "n/a"

    def point(self, nd):
        p, lo, hi, n = self.ctx.ci(nd)
        return p, lo, hi, n

    def fmt(self, nd):
        p, lo, hi, n = self.point(nd)
        return f"{100 * p:.0f} [{100 * lo:.0f}-{100 * hi:.0f}]"

    def title(self, eng, cond):
        return f"**{eng} / {TB.COND_LABEL[cond]}**"

    # --- tables
    def who_finds_what(self):
        out = []
        for eng, cond in self.combos():
            rows = []
            singles = [r for r in SINGLE if self.get(r, eng, cond)]
            unions = [r for r in UNIONS if self.get(r, eng, cond)]
            for lab in LABELS + [None]:
                nds = {r: self.recall(r, eng, cond, lab) for r in singles + unions}
                n = int(nds[singles[0]][1].sum())
                if n == 0:
                    rows.append([lab or "ALL 14 labels pooled", 0, "n/a", "", ""])
                    continue
                pts = {r: self.point(nds[r])[0] for r in singles}
                best = max(pts.values())
                tied = [r for r in singles if abs(pts[r] - best) < 1e-9]
                rest = sorted((r for r in singles if r not in tied), key=lambda r: -pts[r])
                bu = max((r for r in unions), key=lambda r: self.point(nds[r])[0])
                bu_ties = [r for r in unions if abs(self.point(nds[r])[0] - self.point(nds[bu])[0]) < 1e-9]
                rows.append([lab or "ALL 14 labels pooled", n,
                             " = ".join(f"**{SHORT[r]}**" for r in tied) + f" {self.fmt(nds[tied[0]])}",
                             (f"{SHORT[rest[0]]} {self.fmt(nds[rest[0]])}" + (" (CIs overlap)" if self.point(nds[rest[0]])[2] >= self.point(nds[tied[0]])[1] else "") if rest else "none below"),
                             " = ".join(SHORT[r] for r in bu_ties) + f" {self.fmt(nds[bu])}"])
            out.append(f"{self.title(eng, cond)}: entity recall, % [95% CI], best point estimate among the nine single systems (bold; ties listed), "
                       "the next system below it, and the best union (model + rules, or az-ner + v4 + rules)\n\n"
                       + md(["label", "n readable mentions", "best single system", "next best single system", "best union"], rows))
        return "\n\n".join(out)

    def recall_table(self, reds, note):
        out = []
        for eng, cond in self.combos():
            rs = [r for r in reds if self.get(r, eng, cond)]
            rows = []
            for lab in LABELS + [None]:
                row = [lab or "ALL 14 labels pooled"]
                for r in rs:
                    row.append(self.cell(self.recall(r, eng, cond, lab)))
                rows.append(row)
            out.append(f"{self.title(eng, cond)}: {note}\n\n" + md(["label"] + [SHORT[r] for r in rs], rows))
        return "\n\n".join(out)

    def sens(self):
        out = []
        for eng, cond in self.combos():
            cols = [(z, th) for z in ("Z1", "Z1d", "Z1az") for th in ("_t30", "", "_t70")]
            names = [z + th for z, th in cols]
            if not all(self.get(n, eng, cond) for n in names):
                continue
            hdr = ["label"] + [f"{z} {('0.3' if th == '_t30' else '0.7' if th == '_t70' else '0.5')}" for z, th in cols]
            rows = []
            for lab in LABELS + [None]:
                rows.append([lab or "ALL 14 labels pooled"] + [self.cell(self.recall(n, eng, cond, lab)) for n in names])
            orows = []
            for n in names:
                s = self.get(n, eng, cond)
                tot = int(sum(p["red_chars"] for p in s.pages))
                nonws, neu = np.zeros(self.ctx.n), np.zeros(self.ctx.n)
                for p in s.pages:
                    i = self.ctx.di[p["doc_id"]]
                    nonws[i] += p["n_nonws"]
                    neu[i] += p["red_neutral"]
                orows.append([n, tot, self.cell_rate(TB.distractor_flag_nd(self.ctx, s, self.T)),
                              RP.rate(self.ctx, (neu, nonws), 2), sum(p["n_spans"] for p in s.pages)])
            out.append(f"{self.title(eng, cond)}: per-label entity recall of the three prompt variants at score 0.3 / 0.5 / 0.7 (sensitivity only; "
                       "nothing is selected from this table)\n\n" + md(hdr, rows)
                       + "\n\nOver-redaction of the same nine runs\n\n"
                       + md(["run", "redacted chars", "distractor mentions flagged", "neutral redacted chars as share of all non-blank chars", "spans"], orows))
        return "\n\n".join(out)

    def cell_rate(self, nd):
        return RP.rate_n(self.ctx, nd)

    def overred(self):
        out = []
        for eng, cond in self.combos():
            rows = []
            for red in [r for r in SINGLE + UNIONS if self.get(r, eng, cond)]:
                s = self.get(red, eng, cond)
                tot = int(sum(p["red_chars"] for p in s.pages))
                nonws, neu = np.zeros(self.ctx.n), np.zeros(self.ctx.n)
                for p in s.pages:
                    i = self.ctx.di[p["doc_id"]]
                    nonws[i] += p["n_nonws"]
                    neu[i] += p["red_neutral"]
                dflag = TB.distractor_flag_nd(self.ctx, s, self.T)
                rows.append([LABEL_TEXT[red], tot, RP.rate(self.ctx, self.ctx.char_ratio(s, "red_on_pii")),
                             RP.rate(self.ctx, self.ctx.char_ratio(s, "red_on_distractor")), RP.rate(self.ctx, self.ctx.char_ratio(s, "red_neutral")),
                             RP.rate(self.ctx, (neu, nonws), 2), self.cell_rate(dflag), sum(p["n_neutral_spans"] for p in s.pages)])
            out.append(f"{self.title(eng, cond)}\n\n" + md(
                ["system", "redacted chars", "on PII mentions (share of redacted chars)", "on distractors (G25)", "on neutral text (G25)",
                 "neutral redacted chars as share of all non-blank chars", "distractor mentions flagged", "spans on neutral text"], rows))
        return "\n\n".join(out)

    def correct_label(self):
        """Per GT label: share of present mentions redacted at >= 50% (any label) and the share whose best-overlap label is an accepted one."""
        out = []
        reds = [r for r in ("R3", "R_v2", "R_v3", "R_v3pp", "Z1", "Z1d", "Z1az") if self.get(r, P.GT_ENGINE, "C0")]
        for eng, cond in self.combos():
            if cond not in ("C0", "C1"):
                continue
            rows = []
            for lab in LABELS:
                row = [lab]
                for r in reds:
                    s = self.get(r, eng, cond)
                    ms = [m for m in s.mentions if m["kind"] == "pii" and m["label"] == lab and s.status(m, self.T) != "ocr_lost"]
                    if not ms:
                        row.append("n/a"); continue
                    red = [m for m in ms if s.status(m, self.T) == "redacted"]
                    ok = [m for m in red if m["label_ok"]]
                    row.append(f"{100 * len(red) / len(ms):.0f} / {100 * len(ok) / len(ms):.0f}")
                rows.append(row)
            out.append(f"{self.title(eng, cond)}: share of readable mentions redacted at >= 50% / share redacted AND carrying an accepted label "
                       "(`score.ACCEPT`: names count for names, FIN / ID card / passport are interchangeable, ADDRESS accepts STREET, BUILDINGNUM, CITY, ZIPCODE), %, point estimates, no CI\n\n"
                       + md(["label"] + [SHORT[r] for r in reds], rows))
        return "\n\n".join(out)

    def confusions(self):
        rows = []
        for r in ("R3", "R_v2", "R_v3", "R_v3pp", "Z1", "Z1d", "Z1az"):
            s = self.get(r, P.GT_ENGINE, "C0")
            if not s:
                continue
            for lab in LABELS:
                ms = [m for m in s.mentions if m["kind"] == "pii" and m["label"] == lab and s.status(m, self.T) == "redacted"]
                if not ms:
                    continue
                c = Counter(m["pred_label"] for m in ms)
                wrong = {k: v for k, v in c.items() if k not in S.ACCEPT.get(lab, {lab})}
                if wrong:
                    rows.append([SHORT[r], lab, len(ms), ", ".join(f"{k} {v}" for k, v in sorted(wrong.items(), key=lambda kv: -kv[1])[:4])])
        return ("Clean GT text (C0): for redacted mentions whose best-overlap label is NOT an accepted one, the labels the model gave (count). "
                "Redaction by a wrong label still removes the text; this only shows where the label is misleading.\n\n"
                + md(["system", "GT label", "redacted mentions", "wrong labels given"], rows))

    def runtime(self):
        t = self.info.get("timing")
        if not t:
            return "not measured"
        rows = []
        for n in TIMED:
            x = t.get(n, {})
            if "error" in x or not x:
                rows.append([LABEL_TEXT[n], "failed", "", "", ""]); continue
            rows.append([LABEL_TEXT[n], f"{x['ms_per_page_batched']:.1f}", f"{x['ms_per_page_single']:.1f}", f"{x['weights_mib']:.0f}", f"{x['peak_vram_mib']:.0f}"])
        w = self.info.get("windows", {})
        gpu = next((x.get("gpu") for x in t.values() if x.get("gpu")), None)
        return (f"GPU: {gpu}; {next((x['n_pages'] for x in t.values() if 'n_pages' in x), '?')} clean dev GT pages. Each model was timed ALONE in a fresh process "
                "(median of 3 batched runs, result cache cleared before each run; 'one page per call' = the first 20 pages). Peak VRAM = `torch.cuda.max_memory_allocated` "
                "(weights + activations, without the CUDA context). R3 and R_v3pp run through v4's `pii_ner.py` (bf16 autocast, fp32 weights); R2, R_v2 and R_v3 run in fp16, Z1 (GLiNER) in fp32.\n\n"
                + md(["system", "ms per page, batched", "ms per page, one per call", "weights MiB", "peak VRAM MiB"], rows
                     + ([["R1np rules (CPU, regex)", f"{self.info['rules_timing']['ms_per_page_batched']:.2f}", "not measured", "n/a", "n/a"]] if "rules_timing" in self.info else []))
                + "\n\nThe unions (model + R1np) cost the model plus the rules; the model runs and the rule runs are separate."
                + "\n\nPages that need more than one window on the clean dev GT text: "
                + "; ".join(f"{k}: {v['pages_over_one_window']} of {v['pages']} pages ({v['total_windows']} windows, at most {v['max_windows']} per page)" for k, v in w.items())
                + ". Windows: 510 tokens with 128 overlap for v4, v2 and v3; 256 words with stride 128 for GLiNER.")

    def fpcheck(self):
        f = self.info.get("fpcheck")
        if not f:
            return "not measured"
        rows = [[k, "fp32" if k == "Z1" else "fp16", v["n_pages"], v["pages_differing"], v["spans_fp16"], v["spans_fp32"], v["spans_in_one_only"]] for k, v in f.items()]
        return ("fp16 against fp32 inference of the three newly added models on the 90 clean dev pages. R_v2 and R_v3 are used in fp16 in this report; Z1 is used in fp32 "
                "(the fp16 span list of GLiNER differs on more pages than for the other two, so fp32 is the reference for GLiNER).\n\n"
                + md(["system", "precision used in this report", "pages", "pages with different spans", "spans (fp16)", "spans (fp32)", "spans present in one run only"], rows))

    def licences_and_sizes(self):
        rows = []
        for repo, role in MODELS.items():
            m = self.info.get("models", {}).get(repo)
            if not m:
                rows.append([repo, role, "not in cache", "", "", ""]); continue
            snap = Path(LD.hub_snapshot(repo))
            readme = snap / "README.md"
            meta_lic, body = "no README in the cached snapshot (not read)", []
            if readme.exists():
                txt = readme.read_text(encoding="utf-8")
                mm = re.search(r"^license:\s*(\S+)", txt, re.M)
                meta_lic = mm.group(1) if mm else "no `license:` field"
                for ln in txt.splitlines():
                    if re.search(r"CC BY|CC-BY|\bMIT\b|Apache|licensed under|\| License|License \|", ln) and not ln.startswith("license:") and "creativecommons" not in ln:
                        body.append(ln.strip().replace("|", "/")[:90])
            weights = sum(v["bytes"] for k, v in m["files"].items() if k.endswith((".safetensors", ".bin")))
            total = sum(v["bytes"] for v in m["files"].values())
            rows.append([f"`{repo}`", role, f"`{meta_lic}`", "; ".join(dict.fromkeys(body[:4])) or "no licence sentence in the README body",
                         human(weights), human(total)])
        az = self.info.get("azner", {})
        rows.append(["`az-ner-xlmr` (local checkpoint of the author)", "R2", "no licence field in MODEL_CARD.md", "training data azWikiNER, CC BY-SA 4.0 per the model card", human(az.get("bytes", 0)), human(az.get("bytes", 0))])
        return ("Licence as written on each model page (the `license:` field of the README front matter, and any licence sentence in the README text, read from the downloaded README, "
                "not from memory). Sizes are the actual files in the Hugging Face cache snapshot (weights = `.safetensors` / `.bin` files; total = all files of the snapshot, "
                "the GLiNER `pytorch_model.bin` duplicate (1.16 GB) was NOT downloaded).\n\n"
                + md(["model", "used as", "licence field", "licence text in README body", "weights on disk", "all files of the snapshot"], rows))

    def provenance(self):
        i = self.info
        if not i:
            return "not recorded"
        lines = [f"python {i['python']}, torch {i['torch']}, transformers {i['transformers']}, gliner {i['gliner']}, GPU {i['gpu']}; T = {i['T']}.",
                 f"GLiNER prompts frozen before the first run: sha256 `{i['prompt_sha256']}` (fixed in `src/redact/zeroshot.py`, pinned by `tests/test_redact_zeroshot.py`).",
                 f"`scripts/05_models_dev.py` sha256 `{i['script_sha256']}`."]
        lines += [f"`src/redact/{k}` sha256 `{v}`." for k, v in i["code_sha256"].items()]
        for repo, m in i.get("models", {}).items():
            w = {k: v for k, v in m["files"].items() if v["sha256"]}
            lines.append(f"`{repo}` snapshot `{m['snapshot']}`: " + ", ".join(f"{k} sha256 `{v['sha256']}`" for k, v in w.items()))
        lines.append(f"az-ner checkpoint `{i['azner']['dir']}`: weights sha256 `{i['azner']['weights_sha256']}`.")
        pr = "\n\nGLiNER label strings (position = canonical label):\n\n" + md(["canonical label", "prompt 1", "prompt 2", "prompt 3"],
                                                                         [[c, f"`{i['prompts']['v1'][k]}`", f"`{i['prompts']['v2'][k]}`", f"`{i['prompts']['v3'][k]}`"] for k, c in enumerate(i["canon"])])
        return "\n\n".join(f"* {x}" for x in lines) + pr

    def build(self):
        parts = [
            ("A. Who finds what", "Per label, over the READABLE mentions of the 90 dev pages. 'Best' = highest point estimate; the CI is the document-level bootstrap (60 documents). "
             "A label where several systems tie at the top is listed with all of them. Rules (R1np) are included as a single system; the rule recall on clean text is optimistic (see the preface).",
             self.who_finds_what()),
            ("B. Per-label entity recall, single systems", "", self.recall_table(SINGLE, "entity recall (share of readable mentions redacted, strict 50% rule), % [95% CI] (n)")),
            ("C. Per-label entity recall, unions", "", self.recall_table(UNIONS, "entity recall of the pre-declared unions and of the two older ones (R4np, R2R1np, R2R4np), % [95% CI] (n)")),
            ("D. Over-redaction (same definition as section D of reports/04_azner_dev.md and G25 of the earlier OCR leakage report (not included))", "", self.overred()),
            ("E. GLiNER sensitivity: prompt variant x score threshold", "", self.sens()),
            ("F. Right label or only 'found'", "", self.correct_label()),
            ("G. Wrong labels", "", self.confusions()),
            ("H. Runtime and VRAM", "", self.runtime()),
            ("I. fp16 against fp32", "", self.fpcheck()),
            ("J. Licences and downloaded sizes", "", self.licences_and_sizes()),
            ("K. Provenance", "", self.provenance()),
        ]
        txt = []
        for title, note, body in parts:
            txt.append(f"### {title}\n\n" + (note + "\n\n" if note else "") + body)
        return "\n\n".join(txt)


def write_report(a):
    docs = P.load_docs("dev")
    rep = Rep(docs, a.T)
    block = GEN_BEGIN + "\n\n" + rep.build() + "\n\n" + GEN_END
    if REPORT.exists() and GEN_BEGIN in REPORT.read_text(encoding="utf-8"):
        old = REPORT.read_text(encoding="utf-8")
        head, rest = old.split(GEN_BEGIN, 1)
        tail = rest.split(GEN_END, 1)[1] if GEN_END in rest else ""
        new = head + block + tail
    else:
        new = "# 04 All-labels comparison of the PII detectors, dev split\n\n(preface: to be written)\n\n" + block + "\n"
    REPORT.write_text(new, encoding="utf-8")
    print(f"report: {REPORT}")


def main(argv=None):
    a = parse(argv)
    if a.time_one:
        time_one(a)
        return
    if a.refresh_info:
        docs = P.load_docs("dev")
        f = LEAK_DIR / "run_info.json"
        old = json.loads(f.read_text(encoding="utf-8"))
        new = provenance_info(a)
        for k in ("windows", "spans_total_gt", "fpcheck", "timing"):
            if k in old:
                new[k] = old[k]
        new["rules_timing"] = time_rules(docs)
        f.write_text(json.dumps(new, indent=1, ensure_ascii=False), encoding="utf-8")
    elif not a.report_only:
        run(a)
    write_report(a)


if __name__ == "__main__":
    main()
