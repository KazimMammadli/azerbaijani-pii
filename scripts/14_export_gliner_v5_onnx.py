"""Export GLiNER v5 (`gliner-v5-s42`) to ONNX (FP32 + INT8) and benchmark CPU latency & OOG-dev accuracy.

Also benchmarks `mdeberta-v5-onnx-int8` directly with `onnxruntime` so all CPU numbers are measured.
Frozen `data/oog/` and `data/gen2/test.jsonl` are not touched.

Usage:
  source ~/miniforge3/etc/profile.d/conda.sh && conda activate aiml
  systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python scripts/14_export_gliner_v5_onnx.py
"""
from __future__ import annotations

import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gliner import GLiNER
import onnxruntime as ort
from transformers import AutoTokenizer

from src.redact.base import Span, union_intervals
from src.redact.postproc import StructuralPostProcessor
from src.gen2 import config as C

SENT_10 = "Prezident İlham Əliyev Bakıda nazir Ceyhun Bayramovla görüşdə çıxış edib."
PARA_89 = (
    "Bu gün Bakı şəhərində keçirilən rəsmi görüşdə Azərbaycan Respublikası Prezidenti İlham Əliyev "
    "və xarici işlər naziri Ceyhun Bayramov regional əməkdaşlıq məsələlərini müzakirə ediblər. "
    "Tədbirdə iştirak edən mütəxəssis Aydın Quliyev bildirib ki, yeni rəqəmsal infrastruktur layihəsi "
    "növbəti rübdə istifadəyə veriləcək. Həmçinin Heydər Əliyev Mərkəzi və Nizami küçəsi ərazisində "
    "keçiriləcək mədəniyyət festivalında Üzeyir Hacıbəyovun \"Koroğlu\" operasından fraqmentlər "
    "səsləndiriləcək. Mətbuat xidmətinin rəhbəri Leyla Həsənova qeyd edib ki, əlavə məlumat almaq "
    "üçün +994 50 512 34 56 nömrəsi və ya info@redaksiya.az elektron ünvanı ilə əlaqə saxlamaq olar. "
    "Konfransın sonunda tərəflər birgə protokol imzalayıblar."
)


def bench(fn, text: str, n_warm: int = 2, n_runs: int = 8) -> tuple[float, float]:
    for _ in range(n_warm):
        fn(text)
    ts = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn(text)
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return round(statistics.median(ts), 1), round(ts[int(0.95 * (len(ts) - 1))], 1)


def main() -> None:
    src_dir = ROOT / "models/final/az-pii-gliner-v5/models/gliner-v5-s42"
    onnx_dir = ROOT / "models/final/az-pii-gliner-v5-onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    fp32_path = onnx_dir / "model.onnx"
    int8_path = onnx_dir / "model_quantized.onnx"

    if not int8_path.is_file():
        print(f"Exporting {src_dir} -> {onnx_dir} (FP32 + INT8)...", flush=True)
        model = GLiNER.from_pretrained(str(src_dir), map_location="cpu")
        paths = model.export_to_onnx(
            save_dir=str(onnx_dir),
            onnx_filename="model.onnx",
            quantized_filename="model_quantized.onnx",
            quantize=True,
            opset=17,
        )
        print("Exported:", paths, flush=True)
        del model
    else:
        print(f"Using existing ONNX export in {onnx_dir}", flush=True)

    fp32_mb = round(fp32_path.stat().st_size / 1e6, 1) if fp32_path.is_file() else None
    int8_mb = round(int8_path.stat().st_size / 1e6, 1) if int8_path.is_file() else None
    print(f"ONNX sizes: FP32={fp32_mb} MB, INT8={int8_mb} MB", flush=True)

    prompts = [C.GLINER_NAMES[k] for k in C.LABELS]
    inv_map = {v: k for k, v in C.GLINER_NAMES.items()}
    g5_th = json.loads((ROOT / "models/final/az-pii-gliner-v5/gliner_v5_label_thresholds.json").read_text(encoding="utf-8"))["label_thresholds"]

    # Benchmark G5 ONNX FP32 CPU
    g_fp32 = GLiNER.from_pretrained(str(onnx_dir), load_onnx_model=True, onnx_model_file="model.onnx", load_tokenizer=True)
    fp32_10 = bench(lambda t: g_fp32.predict_entities(t, prompts, threshold=0.4), SENT_10)
    fp32_89 = bench(lambda t: g_fp32.predict_entities(t, prompts, threshold=0.4), PARA_89, n_warm=1, n_runs=5)
    print(f"G5 ONNX-FP32 CPU: 10w={fp32_10} ms | 89w={fp32_89} ms", flush=True)
    del g_fp32

    # Benchmark G5 ONNX INT8 CPU
    g_int8 = GLiNER.from_pretrained(str(onnx_dir), load_onnx_model=True, onnx_model_file="model_quantized.onnx", load_tokenizer=True)
    int8_10 = bench(lambda t: g_int8.predict_entities(t, prompts, threshold=0.4), SENT_10)
    int8_89 = bench(lambda t: g_int8.predict_entities(t, prompts, threshold=0.4), PARA_89, n_warm=1, n_runs=5)
    print(f"G5 ONNX-INT8 CPU: 10w={int8_10} ms | 89w={int8_89} ms", flush=True)

    # Also benchmark M5 ONNX INT8 CPU directly via onnxruntime
    m5_onnx_dir = ROOT / "models/final/az-pii-mdeberta-v5-out/models/mdeberta-v5-onnx-int8"
    m5_tok = AutoTokenizer.from_pretrained(str(m5_onnx_dir))
    m5_sess = ort.InferenceSession(str(m5_onnx_dir / "model.onnx"), providers=["CPUExecutionProvider"])

    def _run_m5(t: str):
        enc = m5_tok(t, return_tensors="np", truncation=True, max_length=512)
        return m5_sess.run(None, {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]})

    m5_10 = bench(_run_m5, SENT_10)
    m5_89 = bench(_run_m5, PARA_89, n_warm=1, n_runs=5)
    print(f"M5 ONNX-INT8 CPU: 10w={m5_10} ms | 89w={m5_89} ms", flush=True)

    # Verify G5 ONNX-INT8 + PostProc accuracy on oog_dev (143 texts)
    dev_path = ROOT / "data/oog_dev/texts.jsonl"
    dev_man = json.loads((ROOT / "reports/06_oog_dev_manifest.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(dev_path.read_bytes()).hexdigest() == dev_man["texts_jsonl_sha256"]
    docs = [json.loads(l) for l in dev_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    pii_labels = set(dev_man["pii_labels"])

    class _OnnxG5:
        name = "G5_onnx_int8_tuned"
        def redact_many(self, ts: list[str]) -> list[list[Span]]:
            out = []
            for t in ts:
                ents = g_int8.predict_entities(t, prompts, threshold=0.25)
                sps = []
                for e in ents:
                    lab = inv_map.get(e["label"])
                    if lab and float(e["score"]) >= g5_th.get(lab, 0.4):
                        sps.append(Span(int(e["start"]), int(e["end"]), lab, float(e["score"])))
                out.append(sps)
            return out

    pp = StructuralPostProcessor(_OnnxG5(), "G5_onnx_int8+PostProc")
    t_eval = time.time()
    preds = pp.redact_many([d["text"] for d in docs])
    eval_sec = round(time.time() - t_eval, 1)

    person_labels = {"GIVENNAME", "SURNAME", "PATRONYMIC"}
    leaked = total = pleak = ptot = np_mask = np_tot = 0
    for d, pr in zip(docs, preds):
        t = d["text"]
        ivs = union_intervals(pr)
        cov = [False] * len(t)
        for a, b in ivs:
            for k in range(a, b):
                cov[k] = True
        gold_pii = [False] * len(t)
        for s in d["spans"]:
            if s["label"] in pii_labels:
                for k in range(s["start"], s["end"]):
                    gold_pii[k] = True
                need = [k for k in range(s["start"], s["end"]) if not t[k].isspace()]
                total += 1
                if s["label"] in person_labels:
                    ptot += 1
                if not all(cov[k] for k in need):
                    leaked += 1
                    if s["label"] in person_labels:
                        pleak += 1
        for k, ch in enumerate(t):
            if not ch.isspace() and not gold_pii[k]:
                np_tot += 1
                np_mask += cov[k]

    summary = {
        "g5_onnx_fp32_mb": fp32_mb,
        "g5_onnx_int8_mb": int8_mb,
        "latency_ms_cpu": {
            "g5_onnx_fp32_10w": fp32_10,
            "g5_onnx_fp32_89w": fp32_89,
            "g5_onnx_int8_10w": int8_10,
            "g5_onnx_int8_89w": int8_89,
            "m5_onnx_int8_10w": m5_10,
            "m5_onnx_int8_89w": m5_89,
        },
        "oog_dev_g5_onnx_int8_postproc": {
            "eval_sec_143_docs_cpu": eval_sec,
            "total_leaked": leaked,
            "total_pii": total,
            "total_leak_pct": round(100 * leaked / max(1, total), 2),
            "person_leaked": pleak,
            "person_total": ptot,
            "person_leak_pct": round(100 * pleak / max(1, ptot), 2),
            "nonpii_masked_pct": round(100 * np_mask / max(1, np_tot), 2),
        },
    }
    out_p = ROOT / "outputs/v5_onnx_benchmark.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\nONNX SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
