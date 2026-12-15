"""Standalone Kaggle-ready GLiNER trainer (Arm G: `urchade/gliner_multi-v2.1`) using `GLINER_NAMES`."""
from __future__ import annotations

import argparse
import inspect
import json
import os
import random
import time
from pathlib import Path

from ..gen2 import config as C
from .bio import ALL_LABELS, WORD_RE, compute_span_f1, prepare_text, split_word_windows
from .redactor import PiiGlinerRedactor
from .train_token_cls import read_jsonl


def jsonl_to_gliner_examples(
    records: list[dict],
    *,
    window_words: int = 256,
    stride_words: int = 128,
    homoglyph_fold: bool = True,
    include_initials: bool = False,
    full_label_set: bool = True,
) -> list[dict]:
    """Convert JSONL records into GLiNER `{tokenized_text, ner}` examples, chunked into <= `window_words`.

    With `full_label_set`, every example carries `ner_labels` = the full prompt list used at inference.
    Without it GLiNER samples negative types as `len(ner) * ratio`, so a PII-free window gets no real
    label at all (only a blank "" type) and never learns "no given name / FIN / city here"; positive
    windows also see only a few labels while inference always asks for all of them.
    """
    label_keys = list(C.LABELS) + ([C.INITIAL_LABEL] if include_initials else [])
    all_prompts = [C.GLINER_NAMES[k] for k in label_keys]
    examples: list[dict] = []
    for rec in records:
        text = prepare_text(rec["text"], homoglyph_fold=homoglyph_fold)
        raw_spans = list(rec.get("spans", []))
        if include_initials and rec.get("initials"):
            existing = {(sp["start"], sp["end"]) for sp in raw_spans}
            for ini in rec["initials"]:
                if (ini["start"], ini["end"]) not in existing:
                    raw_spans.append(ini)

        wins = split_word_windows(text, window_words=window_words, stride_words=stride_words)
        if not wins:
            continue
        for c0, c1, _, _ in wins:
            win_text = text[c0:c1]
            words = [(m.group(), m.start(), m.end()) for m in WORD_RE.finditer(win_text)]
            if not words:
                continue
            ner: list[list] = []
            for sp in raw_spans:
                lab = sp["label"]
                if not include_initials and lab == C.INITIAL_LABEL:
                    continue
                g_name = C.GLINER_NAMES.get(lab)
                if g_name is None:
                    continue
                ls, le = sp["start"] - c0, sp["end"] - c0
                # Only keep spans fully contained in the window (never truncated partial spans).
                if ls < 0 or le > len(win_text):
                    continue
                w_idxs = [idx for idx, (_, ws, we) in enumerate(words) if max(ws, ls) < min(we, le)]
                if w_idxs:
                    ner.append([w_idxs[0], w_idxs[-1], g_name])
            ex = {"tokenized_text": [w for w, _, _ in words], "ner": ner}
            if full_label_set:
                ex["ner_labels"] = list(all_prompts)
            examples.append(ex)
    return examples


def train_gliner(
    *,
    train_jsonl: str | Path,
    val_jsonl: str | Path,
    model_name: str = "urchade/gliner_multi-v2.1",
    out_dir: str | Path,
    seed: int = 42,
    lr: float = 1e-5,
    epochs: int = 3,
    batch_size: int = 8,
    grad_accum: int = 2,
    fp16: bool = False,
    homoglyph_fold: bool = True,
    include_initials: bool = False,
) -> dict:
    """Fine-tune GLiNER on JSONL records, checkpointing by val span F1 (single-GPU safe on multi-T4)."""
    import numpy as np
    import torch
    from gliner import GLiNER
    try:
        from gliner.data_processing.collator import DataCollator
    except ImportError:
        from gliner.data_processing.collator import SpanDataCollator as DataCollator
    from gliner.training import Trainer, TrainingArguments
    from transformers import TrainerCallback

    # GLiNER's custom dict-based forward fails under torch.nn.DataParallel on multi-GPU Kaggle VMs.
    single_gpu_guard = torch.cuda.is_available() and torch.cuda.device_count() > 1 and "LOCAL_RANK" not in os.environ
    if single_gpu_guard:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    train_records = read_jsonl(train_jsonl)
    val_records = read_jsonl(val_jsonl)
    train_examples = jsonl_to_gliner_examples(
        train_records, homoglyph_fold=homoglyph_fold, include_initials=include_initials
    )
    val_examples = jsonl_to_gliner_examples(
        val_records, homoglyph_fold=homoglyph_fold, include_initials=include_initials
    )

    model = GLiNER.from_pretrained(model_name)
    if single_gpu_guard:
        model.to("cuda:0")
    collator = DataCollator(model.config, data_processor=model.data_processor, prepare_labels=True)
    steps_per_epoch = max(1, len(train_examples) // max(1, batch_size))

    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    ta_kwargs: dict = {
        "output_dir": str(out_path / "checkpoints"),
        "learning_rate": lr,
        "others_lr": lr * 5,
        "weight_decay": 0.01,
        "others_weight_decay": 0.01,
        "lr_scheduler_type": "linear",
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "num_train_epochs": epochs,
        "eval_strategy": "epoch",
        "save_strategy": "no",
        "seed": seed,
        "fp16": bool(fp16) and torch.cuda.is_available(),
        "report_to": "none",
        "logging_steps": max(1, steps_per_epoch // 5),
    }
    if "warmup_ratio" in ta_params:
        ta_kwargs["warmup_ratio"] = 0.1
    elif "warmup_steps" in ta_params:
        ta_kwargs["warmup_steps"] = 0.1
    args = TrainingArguments(**ta_kwargs)
    if single_gpu_guard and hasattr(args, "_n_gpu"):
        args._n_gpu = 1

    best_f1 = -1.0
    best_metrics: dict = {}
    history: list[dict] = []

    class _ValF1Callback(TrainerCallback):
        def on_epoch_end(self, _args, state, control, **kwargs):
            nonlocal best_f1, best_metrics
            was_training = model.training
            model.eval()
            red = PiiGlinerRedactor(
                out_path,
                homoglyph_fold=homoglyph_fold,
                include_initials=include_initials,
                batch_size=batch_size,
                model=model,
            )
            preds = red.redact_many([r["text"] for r in val_records])
            metrics = compute_span_f1(preds, val_records)
            metrics["epoch"] = int(round(state.epoch or len(history) + 1))
            history.append(metrics)
            if metrics["micro"]["f1"] >= best_f1:
                best_f1 = metrics["micro"]["f1"]
                best_metrics = metrics
                model.save_pretrained(str(out_path))
            if was_training:
                model.train()

    tr_params = inspect.signature(Trainer.__init__).parameters
    tr_kwargs: dict = {
        "model": model,
        "args": args,
        "train_dataset": train_examples,
        "eval_dataset": val_examples,
        "data_collator": collator,
        "callbacks": [_ValF1Callback()],
    }
    tok = model.data_processor.transformer_tokenizer
    if "processing_class" in tr_params:
        tr_kwargs["processing_class"] = tok
    else:
        tr_kwargs["tokenizer"] = tok

    trainer = Trainer(**tr_kwargs)
    trainer.train()

    if not best_metrics:
        red = PiiGlinerRedactor(
            out_path,
            homoglyph_fold=homoglyph_fold,
            include_initials=include_initials,
            batch_size=batch_size,
            model=model,
        )
        preds = red.redact_many([r["text"] for r in val_records])
        best_metrics = compute_span_f1(preds, val_records)
        best_f1 = best_metrics["micro"]["f1"]
        model.save_pretrained(str(out_path))

    (out_path / "val_metrics.json").write_text(json.dumps(best_metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    label_meta = {
        "labels": list(ALL_LABELS),
        "gliner_names": dict(C.GLINER_NAMES),
        "homoglyph_fold": homoglyph_fold,
        "include_initials": include_initials,
    }
    (out_path / "label_mapping.json").write_text(json.dumps(label_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    train_meta = {
        "model_name": model_name,
        "train_jsonl": str(train_jsonl),
        "val_jsonl": str(val_jsonl),
        "n_train_docs": len(train_records),
        "n_train_windows": len(train_examples),
        "n_val_docs": len(val_records),
        "seed": seed,
        "lr": lr,
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "fp16": bool(fp16) and torch.cuda.is_available(),
        "homoglyph_fold": homoglyph_fold,
        "include_initials": include_initials,
        "elapsed_sec": round(time.time() - t0, 2),
        "best_micro_f1": best_f1,
        "history": history,
    }
    (out_path / "train_meta.json").write_text(json.dumps(train_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return best_metrics


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fine-tune GLiNER on Azerbaijani PII JSONL.")
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--val-jsonl", required=True)
    ap.add_argument("--model-name", default="urchade/gliner_multi-v2.1")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--fp16", action="store_true", help="Enable fp16 (off by default for mDeBERTa-v3 stability)")
    ap.add_argument("--homoglyph-fold", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--include-initials", action="store_true")
    args = ap.parse_args(argv)

    metrics = train_gliner(
        train_jsonl=args.train_jsonl,
        val_jsonl=args.val_jsonl,
        model_name=args.model_name,
        out_dir=args.out_dir,
        seed=args.seed,
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        fp16=args.fp16,
        homoglyph_fold=args.homoglyph_fold,
        include_initials=args.include_initials,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
