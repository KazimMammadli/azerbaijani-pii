"""Dev-split leakage of the az-ner name detector (R2) next to LocalDoc v4 (R3): run + report.

Usage:
  python scripts/05_azner_dev.py
  python scripts/05_azner_dev.py --report-only        # rebuild the generated tables of reports/04_azner_dev.md from data/leak/azner

It reuses the scorer of src/leak (alignment, status, over-redaction accounting, document-level bootstrap with the same seed
and the same resamples), so the numbers are comparable with the earlier OCR leakage report (not included). Result files go to data/leak/azner/
(git-ignored) so that the committed the earlier OCR leakage report (not included) and its inputs in data/leak/ are untouched. The test split is
never loaded: this script only calls `pipeline.load_docs("dev")`.

Systems (all on the same pages): R3 = v4 (all labels), R4np = v4 + rules without the passport rule, R2 = az-ner PER spans,
R2h = R2 on homoglyph-folded text, R2R1np = R2 + R1np, R2R4np = R2 + R3 + R1np; extras for the analysis (not registered):
R1np (rules only), R3nm = v4 restricted to its name labels (GIVENNAME, SURNAME, PATRONYMIC), R2p = R2 with the whole page as
one word sequence in sliding windows instead of az-ner's own line/sentence segmentation.
"""
import argparse
import hashlib
import json
import os
import statistics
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
from src.redact.base import Redactor, Span  # noqa: E402
from src.redact.compose import Memo  # noqa: E402

LEAK_DIR = ROOT / "data" / "leak" / "azner"
REPORT = ROOT / "reports" / "04_azner_dev.md"
GEN_BEGIN = "<!-- GENERATED:BEGIN (scripts/05_azner_dev.py; do not edit by hand) -->"
GEN_END = "<!-- GENERATED:END -->"
DEFAULT_ENGINES = "tess_psm6_eng,easyocr,tess_psm6"
DEFAULT_CONDS = "C1,C4"
REGISTERED = ["R3", "R4np", "R1np", "R2", "R2h", "R2R1np", "R2R4np"]
EXTRAS = ["R3nm", "R2p"]
ORDER = ["R3", "R3nm", "R2", "R2h", "R2p", "R4np", "R2R1np", "R2R4np", "R1np"]
NAME_LABELS = {"GIVENNAME", "SURNAME", "PATRONYMIC"}
NAMES2 = ("GIVENNAME", "SURNAME")
LABEL_TEXT = {
    "R3": "R3 v4 (all labels)", "R3nm": "R3nm v4, name labels only (analysis)", "R2": "R2 az-ner PER",
    "R2h": "R2h az-ner PER + fold", "R2p": "R2p az-ner PER, page windows (analysis)", "R4np": "R4np v4 + rules (no passport rule)",
    "R2R1np": "R2R1np az-ner + rules", "R2R4np": "R2R4np az-ner + v4 + rules", "R1np": "R1np rules only (no passport rule)",
}


class NameOnly(Redactor):
    """v4 restricted to its name labels (analysis only: how much of v4's over-redaction comes from non-name labels)."""

    def __init__(self, inner: Redactor, name: str = "R3nm"):
        self.inner, self.name = inner, name

    def redact(self, text):
        return self.redact_many([text])[0]

    def redact_many(self, texts):
        return [[s for s in sp if s.label in NAME_LABELS] for sp in self.inner.redact_many(texts)]


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engines", default=DEFAULT_ENGINES)
    ap.add_argument("--conditions", default=DEFAULT_CONDS)
    ap.add_argument("--T", type=float, default=S.DEFAULT_T)
    ap.add_argument("--device", default=None, help="cuda | cpu (default: cuda if available)")
    ap.add_argument("--azner-model", default=None, help="az-ner model directory (default: $AZ_NER_MODEL_DIR)")
    ap.add_argument("--ocr-dir", default=str(P.OCR_DIR))
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--no-timing", action="store_true")
    return ap.parse_args(argv)


# ---------------------------------------------------------------------------------------------------- run
def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def model_info(model_dir: str) -> dict:
    d = Path(model_dir)
    return {"model_dir": str(d), "config_sha256": sha256_file(d / "config.json"),
            "weights_sha256": sha256_file(d / "model.safetensors"),
            "azner_py_sha256": sha256_file(ROOT / "src" / "redact" / "azner.py")}


def build_systems(a):
    reds = R.build(REGISTERED, device=a.device, azner_model_dir=a.azner_model)
    from src.redact.azner import AzNerRedactor
    r2 = reds["R2"]
    reds["R2p"] = Memo(AzNerRedactor(segmentation="page", backend=r2.inner.backend, max_tokens=r2.inner.max_tokens, overlap=r2.inner.overlap))
    reds["R3nm"] = NameOnly(reds["R3"])
    for n in ("R2p", "R3nm"):
        reds[n].name = n
    return reds


def timing(reds, docs, a, info):
    """Wall-clock per page for R2 and R3 on the dev GT texts (GPU, batched), peak VRAM, and R2 on the CPU for 10 pages."""
    import torch
    texts = [pg["text"] for d in docs for pg in d["pages"]]
    out = {"n_pages": len(texts), "device": str(reds["R2"].inner.backend.device), "fp16": reds["R2"].inner.backend.fp16,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    for name, red in (("R2", reds["R2"].inner), ("R3", reds["R3"].inner)):
        red.redact_many(texts[:4]); red.clear_cache()                    # warm-up
        runs, peak = [], 0
        resident = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
        for _ in range(3):
            red.clear_cache()
            if torch.cuda.is_available():
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            red.redact_many(texts)
            if torch.cuda.is_available():
                torch.cuda.synchronize(); peak = max(peak, torch.cuda.max_memory_allocated())
            runs.append(time.perf_counter() - t0)
        red.clear_cache()
        out[name] = {"ms_per_page_batched": 1000 * statistics.median(runs) / len(texts), "runs_s": runs, "peak_vram_mib": peak / 2**20,
                    "resident_mib": resident / 2**20, "peak_above_resident_mib": (peak - resident) / 2**20}
    # one page per call (R2)
    r2 = reds["R2"].inner
    r2.clear_cache()
    t0 = time.perf_counter()
    for t in texts[:20]:
        r2.redact(t)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    out["R2"]["ms_per_page_single"] = 1000 * (time.perf_counter() - t0) / 20
    r2.clear_cache()
    from src.redact.azner import AzNerRedactor
    cpu = AzNerRedactor(model_dir=a.azner_model, device="cpu")
    cpu.redact_many(texts[:1]); cpu.clear_cache()
    t0 = time.perf_counter()
    cpu.redact_many(texts[:10])
    out["R2_cpu_fp32"] = {"ms_per_page": 1000 * (time.perf_counter() - t0) / 10, "n_pages": 10, "note": "other jobs may have loaded the CPU"}
    del cpu
    from src.redact import azner as AZ
    be = r2.backend
    segs = [seg for t in texts for seg in AZ.segment_words(t, "sentence")]
    sub = [sum(be.encode([w for w, _, _ in seg])[1]) for seg in segs]
    pages = [sum(be.encode([w for w, _, _ in seg])[1]) for t in texts for seg in AZ.segment_words(t, "page")]
    out["segments_gt_pages"] = {"sentence_mode": {"n_segments": len(segs), "max_subtokens": max(sub), "median_subtokens": statistics.median(sub),
                                                  "n_over_510": sum(x > 510 for x in sub)},
                                "page_mode": {"n_pages": len(pages), "max_subtokens": max(pages), "median_subtokens": statistics.median(pages),
                                              "n_pages_over_510": sum(x > 510 for x in pages),
                                              "total_windows": sum(len(AZ.plan_windows(be.encode([w for w, _, _ in seg])[1], 510, 128))
                                                                   for t in texts for seg in AZ.segment_words(t, "page"))}}
    return out


def run(a):
    ocr_dir = Path(a.ocr_dir)
    docs = P.load_docs("dev")
    n_pages = sum(len(d["pages"]) for d in docs)
    azner_dir = a.azner_model or os.environ.get("AZ_NER_MODEL_DIR")
    if not azner_dir:
        raise SystemExit("set AZ_NER_MODEL_DIR (or pass --azner-model) to a local az-ner checkpoint (not distributed)")
    info = model_info(azner_dir)
    print(f"split=dev docs={len(docs)} pages={n_pages} T={a.T}; az-ner weights sha256 {info['weights_sha256'][:16]}")
    t0 = time.time()
    reds = build_systems(a)
    print(f"systems built: {list(reds)} ({time.time() - t0:.1f}s)")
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
    # ORG/LOC diagnostics of R2 on the GT text (kept separate from the redaction)
    texts = P.page_texts(docs, P.GT_ENGINE, P.GT_COND)
    r2 = reds["R2"].inner
    diag = {f"{k[0]}|{k[1]}": [[s.label, s.start, s.end] for s in r2.diagnostics_for(t)] for k, t in texts.items()}
    (LEAK_DIR / "diagnostics_gt.json").write_text(json.dumps(diag), encoding="utf-8")
    tj = {"model": info}
    if not a.no_timing:
        tj["timing"] = timing(reds, docs, a, info)
    (LEAK_DIR / "run_info.json").write_text(json.dumps(tj, indent=1), encoding="utf-8")
    print("timing/model info written")


# ---------------------------------------------------------------------------------------------------- report
def render(r) -> str:
    letters = [c for c in r["gt_text"] if c.isalpha()]
    if len(letters) >= 2 and all(c.isupper() for c in letters):
        return "all caps"
    if letters and all(c.islower() for c in letters):
        return "lower case"
    return "capitalised or mixed"


def names_sel(r):
    return r["label"] in NAMES2


def md(header, rows):
    return RP.md_table(header, rows)


class Rep:
    def __init__(self, docs, T):
        self.docs, self.T = docs, T
        self.S = TB.load_all(LEAK_DIR)
        self.ctx = TB.Ctx([d["doc_id"] for d in docs])
        self.info = json.loads((LEAK_DIR / "run_info.json").read_text(encoding="utf-8")) if (LEAK_DIR / "run_info.json").exists() else {}
        found = {k[1] for k in self.S if k[1] != P.GT_ENGINE}
        self.engines = [e for e in DEFAULT_ENGINES.split(",") if e in found]
        self.reds = [r for r in ORDER if any(k[0] == r for k in self.S)]

    def conds(self, eng):
        return ["C0"] + sorted({k[2] for k in self.S if k[1] == eng}, key=TB.COND_ORDER.index)

    def get(self, red, eng, cond):
        return self.S.get((red, P.GT_ENGINE if cond == "C0" else eng, cond))

    def combos(self):
        """(engine, condition) pairs, C0 once (engine 'gt')."""
        out = [(P.GT_ENGINE, "C0")] if any(k[1] == P.GT_ENGINE for k in self.S) else []
        return out + [(e, c) for e in self.engines for c in self.conds(e) if c != "C0"]

    # --- helpers
    def leak(self, s, sel):
        return TB.leak_present_nd(self.ctx, s, self.T, sel=sel)

    def rate(self, nd):
        return RP.rate_n(self.ctx, nd)

    def diff(self, a, b):
        return ST.fmt_diff(*self.ctx.diff(a, b))

    # --- tables
    def headline(self):
        out = []
        for eng, cond in self.combos():
            rows = []
            for red in self.reds:
                s = self.get(red, eng, cond)
                if not s:
                    continue
                g = self.leak(s, lambda r: r["label"] == "GIVENNAME")
                sn = self.leak(s, lambda r: r["label"] == "SURNAME")
                both = self.leak(s, names_sel)
                pat = self.leak(s, lambda r: r["label"] == "PATRONYMIC")
                rows.append([LABEL_TEXT[red], self.rate(g), self.rate(sn), self.rate(both), self.rate(pat),
                             RP.pcell(self.ctx, s, self.T, "dc", sel=names_sel)])
            out.append(f"**{eng} / {TB.COND_LABEL[cond]}**\n\n" + md(
                ["system", "given name leaked", "surname leaked", "names (given + surname) leaked", "patronymic leaked (father's-name child)",
                 "pages with a leaked given name or surname"], rows))
        return "\n\n".join(out)

    def paired(self):
        pairs = [("R2", "R3"), ("R2R4np", "R4np"), ("R2R1np", "R1np"), ("R2", "R3nm"), ("R2p", "R2")]
        rows = []
        for eng, cond in self.combos():
            for a, b in pairs:
                sa, sb = self.get(a, eng, cond), self.get(b, eng, cond)
                if not (sa and sb):
                    continue
                cells = []
                for sel in (lambda r: r["label"] == "GIVENNAME", lambda r: r["label"] == "SURNAME", names_sel, lambda r: r["label"] == "PATRONYMIC"):
                    cells.append(self.diff(self.leak(sa, sel), self.leak(sb, sel)))
                rows.append([f"{eng} / {cond}", f"{a} - {b}"] + cells)
        return ("Paired bootstrap difference in leak share (first minus second, percentage points, negative = the first system leaks less; CI over the 60 documents, "
                "same resamples for both; marker = CI excludes 0, exploratory)\n\n"
                + md(["engine / condition", "contrast", "given name", "surname", "names", "patronymic"], rows))

    def ocr_effect(self):
        rows = []
        for eng in self.engines:
            for red in ("R3", "R2", "R2R4np"):
                c0, c1 = self.get(red, eng, "C0"), self.get(red, eng, "C1")
                if not (c0 and c1):
                    continue
                cells = [self.diff(self.leak(c1, sel), self.leak(c0, sel)) for sel in (lambda r: r["label"] == "GIVENNAME", lambda r: r["label"] == "SURNAME", names_sel)]
                rows.append([eng, LABEL_TEXT[red]] + cells)
        return ("OCR effect on name leakage: C1 minus C0 (clean GT text), leak share of readable mentions, percentage points, paired bootstrap over the 60 documents\n\n"
                + md(["engine", "system", "given name", "surname", "names"], rows))

    def neutral_spans(self, top=10):
        rows = []
        for red in ("R2", "R3", "R2p"):
            s = self.get(red, P.GT_ENGINE, "C0")
            cnt = Counter()
            for p in s.pages:
                for lab, txt in p["neutral_spans"]:
                    cnt[(lab, txt)] += 1
            for (lab, txt), k in cnt.most_common(top):
                rows.append([LABEL_TEXT[red], lab, repr(txt), k])
        return ("Most frequent redaction spans on clean GT text that overlap no aligned mention at all (neutral text; initials are not aligned, so a redacted initial lands here)\n\n"
                + md(["system", "label", "text", "count"], rows))

    def per_label(self):
        out = []
        reds = [r for r in ("R3", "R2", "R4np", "R2R4np") if r in self.reds]
        for eng, cond in self.combos():
            if cond not in ("C0", "C1"):
                continue
            rows = []
            for lab in RP.LABELS:
                row = [lab]
                for red in reds:
                    s = self.get(red, eng, cond)
                    nd = TB.recall_nd(self.ctx, s, self.T, sel=lambda r, lab=lab: r["label"] == lab)
                    row.append(self.rate(nd) if nd[1].sum() else "n/a")
                rows.append(row)
            out.append(f"**{eng} / {TB.COND_LABEL[cond]}**: entity recall (share of readable mentions redacted, strict 50% rule), % [95% CI] (n)\n\n"
                       + md(["label"] + [LABEL_TEXT[r] for r in reds], rows))
        return "\n\n".join(out)

    def overred(self):
        out = []
        for eng, cond in self.combos():
            rows = []
            for red in self.reds:
                s = self.get(red, eng, cond)
                if not s:
                    continue
                tot = int(sum(p["red_chars"] for p in s.pages))
                nonws = np.zeros(self.ctx.n)
                neu = np.zeros(self.ctx.n)
                for p in s.pages:
                    i = self.ctx.di[p["doc_id"]]
                    nonws[i] += p["n_nonws"]
                    neu[i] += p["red_neutral"]
                dflag = TB.distractor_flag_nd(self.ctx, s, self.T)
                rows.append([LABEL_TEXT[red], tot, RP.rate(self.ctx, self.ctx.char_ratio(s, "red_on_pii")),
                             RP.rate(self.ctx, self.ctx.char_ratio(s, "red_on_distractor")),
                             RP.rate(self.ctx, self.ctx.char_ratio(s, "red_neutral")),
                             RP.rate(self.ctx, (neu, nonws), 2), self.rate(dflag), sum(p["n_neutral_spans"] for p in s.pages)])
            out.append(f"**{eng} / {TB.COND_LABEL[cond]}**\n\n" + md(
                ["system", "redacted chars", "on PII mentions (share of redacted chars)", "on distractors (G25)", "on neutral text (G25)",
                 "neutral redacted chars as share of all non-blank chars", "distractor mentions flagged", "spans on neutral text"], rows))
        return "\n\n".join(out)

    def over_paired(self):
        rows = []
        for eng, cond in self.combos():
            for a, b in (("R2", "R3"), ("R2R4np", "R4np")):
                sa, sb = self.get(a, eng, cond), self.get(b, eng, cond)
                if not (sa and sb):
                    continue
                cells = []
                for field in ("red_on_distractor", "red_neutral"):
                    na, nb = np.zeros(self.ctx.n), np.zeros(self.ctx.n)
                    de = np.zeros(self.ctx.n)
                    for p in sa.pages:
                        na[self.ctx.di[p["doc_id"]]] += p[field]
                    for p in sb.pages:
                        nb[self.ctx.di[p["doc_id"]]] += p[field]
                    for p in sa.pages:
                        de[self.ctx.di[p["doc_id"]]] += p["n_nonws"]
                    cells.append(ST.fmt_diff(*ST.paired_diff_ci(na, de, nb, de, self.ctx.idx), digits=2))
                rows.append([f"{eng} / {cond}", f"{a} - {b}"] + cells)
        return ("Paired difference of redacted characters as a share of ALL non-blank characters of the pages (absolute scale; the G25 shares above are "
                "shares of each system's own redacted characters and are not comparable across systems with different totals), percentage points\n\n"
                + md(["engine / condition", "contrast", "chars on distractors", "chars on neutral text"], rows))

    def rendering(self):
        out = []
        for eng, cond in self.combos():
            if cond not in ("C0", "C1"):
                continue
            rows = []
            for kind in ("all caps", "capitalised or mixed", "lower case"):
                sel = lambda r, kind=kind: names_sel(r) and render(r) == kind
                row = [kind]
                s0 = self.get("R3", eng, cond)
                n = int(TB.recall_nd(self.ctx, s0, self.T, sel=sel)[1].sum())
                row.append(n)
                for red in ("R3", "R2", "R4np", "R2R4np"):
                    s = self.get(red, eng, cond)
                    row.append(self.rate(self.leak(s, sel)) if n else "n/a")
                rows.append(row)
            out.append(f"**{eng} / {TB.COND_LABEL[cond]}**: given-name and surname mentions by rendering of the GT string (all caps = at least two letters, all upper case); "
                       f"leak share % [95% CI] (n)\n\n" + md(["rendering", "readable mentions", "R3", "R2", "R4np", "R2R4np"], rows))
        return "\n\n".join(out)

    def by_surface(self):
        out = []
        for eng, cond in self.combos():
            if cond not in ("C0", "C1"):
                continue
            rows = []
            for kind, sel in (("base form", lambda r: r["surface"] == "base"), ("case-inflected", lambda r: r["surface"] == "inflected"),
                              ("upper-case form", lambda r: r["surface"] == "upper"),
                              ("with a diacritic letter", lambda r: bool(r["has_diacritic"])), ("without", lambda r: not r["has_diacritic"]),
                              ("given names", lambda r: r["label"] == "GIVENNAME"), ("surnames", lambda r: r["label"] == "SURNAME")):
                rows.append([kind] + [self.rate(self.leak(self.get(red, eng, cond), lambda r, sel=sel: names_sel(r) and sel(r))) for red in ("R3", "R2", "R2R4np")])
            out.append(f"**{eng} / {TB.COND_LABEL[cond]}**: leak share of given-name and surname mentions by kind, % [95% CI] (n)\n\n"
                       + md(["kind", "R3", "R2", "R2R4np"], rows))
        return "\n\n".join(out)

    def overlap(self):
        rows = []
        for eng, cond in self.combos():
            a, b = self.get("R3", eng, cond), self.get("R2", eng, cond)
            key = lambda r: (r["doc_id"], r["page_no"], r["mention_id"])
            ra = {key(r): r for r in a.mentions if names_sel(r) and r["kind"] == "pii" and a.status(r, self.T) != "ocr_lost"}
            rb = {key(r): r for r in b.mentions if names_sel(r) and r["kind"] == "pii" and b.status(r, self.T) != "ocr_lost"}
            c = Counter()
            for k in ra:
                c[(a.status(ra[k], self.T), b.status(rb[k], self.T))] += 1
            n = len(ra)
            rows.append([f"{eng} / {cond}", n, c[("redacted", "redacted")], c[("redacted", "leaked")], c[("leaked", "redacted")], c[("leaked", "leaked")]])
        return ("Readable given-name and surname mentions by outcome (R3 / R2): the union can only help where the two models miss different mentions\n\n"
                + md(["engine / condition", "mentions", "both redacted", "R3 only", "R2 only", "both leak"], rows))

    def leaked_strings(self):
        out = []
        for red in ("R2", "R3"):
            s = self.get(red, P.GT_ENGINE, "C0")
            cnt = Counter(r["gt_text"] for r in s.mentions if names_sel(r) and r["kind"] == "pii" and s.status(r, self.T) == "leaked")
            tot = sum(cnt.values())
            out.append(f"{LABEL_TEXT[red]}, clean GT text: {tot} leaked given-name/surname mentions, {len(cnt)} distinct strings; most frequent: "
                       + ", ".join(f"{k} ({v})" for k, v in cnt.most_common(14)))
        return "\n\n".join(f"* {x}" for x in out)

    def diagnostics(self):
        f = LEAK_DIR / "diagnostics_gt.json"
        if not f.exists():
            return "not measured"
        diag = json.loads(f.read_text(encoding="utf-8"))
        s = self.get("R3", P.GT_ENGINE, "C0")
        by_page = {}
        for r in s.mentions:
            by_page.setdefault(f"{r['doc_id']}|{r['page_no']}", []).append(r)
        cnt = Counter()
        cover = Counter()
        tot = Counter()
        for k, spans in diag.items():
            ms = by_page.get(k, [])
            for lab, a, b in spans:
                cnt[lab] += 1
                hit = [m for m in ms if min(b, m["gt_end"]) - max(a, m["gt_start"]) > 0]
                if lab == "ORG":
                    cover["ORG overlaps an org_name distractor"] += any(m["label"] == "ORG" for m in hit)
                    cover["ORG overlaps a PII mention"] += any(m["kind"] == "pii" for m in hit)
                if lab == "LOC":
                    cover["LOC overlaps a CITY/ADDRESS PII mention"] += any(m["kind"] == "pii" and m["label"] in ("CITY", "ADDRESS") for m in hit)
                    cover["LOC overlaps a CITY/ADDRESS distractor"] += any(m["kind"] == "distractor" and m["label"] in ("CITY", "ADDRESS") for m in hit)
                    cover["LOC overlaps a PII mention"] += any(m["kind"] == "pii" for m in hit)
        for ms in by_page.values():
            for m in ms:
                if m["kind"] == "pii" and m["label"] in ("CITY", "ADDRESS"):
                    tot["city_address_pii"] += 1
        # PII CITY/ADDRESS mentions that a LOC span would cover >= 50%
        cov_pii = 0
        for k, spans in diag.items():
            locs = [(a, b) for lab, a, b in spans if lab == "LOC"]
            for m in by_page.get(k, []):
                if m["kind"] == "pii" and m["label"] in ("CITY", "ADDRESS"):
                    ln = max(1, m["gt_end"] - m["gt_start"])
                    ov = sum(max(0, min(b, m["gt_end"]) - max(a, m["gt_start"])) for a, b in locs)
                    cov_pii += ov / ln >= 0.5
        rows = [["ORG spans", cnt["ORG"]], ["LOC spans", cnt["LOC"]]] + [[k, v] for k, v in cover.items()]
        rows.append([f"CITY/ADDRESS PII mentions covered >= 50% by LOC spans (of {tot['city_address_pii']})", cov_pii])
        return ("ORG and LOC spans of az-ner on the 90 clean GT dev pages (recorded, never redacted by R2)\n\n" + md(["quantity", "count"], rows))

    def runtime(self):
        t = self.info.get("timing")
        if not t:
            return "not measured"
        r2, r3, cpu = t["R2"], t["R3"], t["R2_cpu_fp32"]
        rows = [["R2 az-ner (xlm-roberta-base, fp16)", f"{r2['ms_per_page_batched']:.1f}", f"{r2['ms_per_page_single']:.1f}", f"{r2['peak_vram_mib']:.0f} ({r2['peak_above_resident_mib']:.0f})"],
                ["R3 v4 (69M, bf16 autocast)", f"{r3['ms_per_page_batched']:.1f}", "not measured", f"{r3['peak_vram_mib']:.0f} ({r3['peak_above_resident_mib']:.0f})"],
                [f"R2 on CPU, fp32 ({cpu['n_pages']} pages)", f"{cpu['ms_per_page']:.0f}", "not measured", "n/a"]]
        sg = t.get("segments_gt_pages", {})
        sm, pm = sg.get("sentence_mode", {}), sg.get("page_mode", {})
        return (f"GPU: {t['gpu']}; {t['n_pages']} dev GT pages, median of 3 runs, memo cleared before each run; one page per call = first 20 pages. "
                f"Peak VRAM = `torch.cuda.max_memory_allocated` during the batched run; BOTH models were resident in the process (R3 and R2 weights, and the R2p/R3nm wrappers share them), so the first number includes the other model's weights; the number in brackets is the peak above what was already allocated before the run.\n\n"
                + md(["system", "ms per page, batched", "ms per page, one per call", "peak VRAM MiB (above the weights resident at that moment)"], rows)
                + f"\n\nWindows on the clean GT pages. R2 (sentence segmentation, as shipped by az-ner): {sm.get('n_segments')} segments, longest {sm.get('max_subtokens')} "
                  f"sub-word tokens, {sm.get('n_over_510')} segments above 510, so no sliding window is needed on these pages. R2p (whole page as one sequence): "
                  f"{pm.get('n_pages')} pages, median {pm.get('median_subtokens')} and longest {pm.get('max_subtokens')} sub-word tokens, {pm.get('n_pages_over_510')} pages above 510, "
                  f"{pm.get('total_windows')} windows in total (510 tokens, 128 overlap).")

    def train_overlap(self):
        from src.leak import trainnames as TN
        seen = TN.seen_per_tokens()
        if seen is None:
            return "not measured (the az-ner training file was not found)"
        rows = []
        for eng, cond in self.combos():
            if cond not in ("C0", "C1"):
                continue
            for kind, sel in (("name token seen as PER in az-ner training data", lambda r: TN.is_seen(r["gt_text"], seen)),
                              ("not seen", lambda r: not TN.is_seen(r["gt_text"], seen))):
                s3 = self.get("R3", eng, cond)
                n = int(TB.recall_nd(self.ctx, s3, self.T, sel=lambda r, sel=sel: names_sel(r) and sel(r))[1].sum())
                rows.append([f"{eng} / {cond}", kind, n] + [self.rate(self.leak(self.get(red, eng, cond), lambda r, sel=sel: names_sel(r) and sel(r)))
                                                          if n else "n/a" for red in ("R3", "R2", "R2p")])
        return (f"Exact case-folded token match against the {len(seen)} distinct PER tokens of az-ner's training file (the file is only read). "
                "Leak share of given-name and surname mentions, % [95% CI] (n = readable mentions of the row's kind).\n\n"
                + md(["engine / condition", "kind", "readable mentions", "R3", "R2", "R2p"], rows))

    def provenance(self):
        m = self.info.get("model", {})
        return (f"az-ner checkpoint: `{m.get('model_dir')}`; weights sha256 `{m.get('weights_sha256')}`; config sha256 `{m.get('config_sha256')}`; "
                f"`src/redact/azner.py` sha256 `{m.get('azner_py_sha256')}`.") if m else "not recorded"

    def build(self):
        parts = [
            ("A. Name leakage (headline)", "Share of the READABLE given-name, surname and patronymic mentions that stay unredacted (any label counts as redaction for R3; PER for R2), % [95% CI] (n = readable mentions). "
             "Page column: share of pages at risk with a leaked given name or surname. C0 = ground-truth text.", self.headline()),
            ("B. Paired differences (R2 vs R3, R2R4np vs R4np)", "", self.paired()),
            ("B2. OCR effect on names", "", self.ocr_effect()),
            ("C. Per-label recall", "", self.per_label()),
            ("D. Over-redaction (same definition as G25 of the earlier OCR leakage report (not included))", "", self.overred()),
            ("D2. Over-redaction on an absolute scale", "", self.over_paired()),
            ("D3. Neutral-text spans", "", self.neutral_spans()),
            ("E. Names by rendering", "", self.rendering()),
            ("F. Names by kind", "", self.by_surface()),
            ("G. Overlap of R3 and R2 misses", "", self.overlap()),
            ("H. Which names does R2 / R3 leak", "", self.leaked_strings()),
            ("I. ORG and LOC spans of az-ner (diagnostics)", "", self.diagnostics()),
            ("J. Runtime", "", self.runtime()),
            ("K. Names seen in az-ner's training data", "", self.train_overlap()),
            ("L. Provenance", "", self.provenance()),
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
        new = "# 04 az-ner as a name detector, dev split\n\n(preface: to be written)\n\n" + block + "\n"
    REPORT.write_text(new, encoding="utf-8")
    print(f"report: {REPORT}")


def main(argv=None):
    a = parse(argv)
    if not a.report_only:
        run(a)
    write_report(a)


if __name__ == "__main__":
    main()
