"""Standalone Kaggle-ready & local HF token-classification trainer for Azerbaijani PII (arms X, L2, Xa)."""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np

from .bio import (
    ALL_LABELS,
    BIO_TAGS,
    ID2LABEL,
    LABEL2ID,
    align_spans_to_subwords,
    compute_span_f1,
    prepare_text,
)
from .redactor import PiiTokenRedactor


def read_jsonl(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def encode_dataset(
    records: list[dict],
    tokenizer,
    *,
    max_len: int = 512,
    overlap: int = 128,
    homoglyph_fold: bool = True,
    include_initials: bool = False,
) -> list[dict]:
    """Tokenize JSONL records and window into <= `max_len` subword sequences with exact BIO labels."""
    body_max = max(1, max_len - 2)
    step = max(1, body_max - min(overlap, body_max // 2))
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    has_special = cls_id is not None and sep_id is not None

    examples: list[dict] = []
    for rec in records:
        text = prepare_text(rec["text"], homoglyph_fold=homoglyph_fold)
        enc = tokenizer(text, add_special_tokens=False, truncation=False, return_offsets_mapping=True)
        input_ids = list(enc["input_ids"])
        offsets = [tuple(o) for o in enc["offset_mapping"]]
        if not input_ids:
            continue
        labels = align_spans_to_subwords(
            text,
            rec.get("spans", []),
            offsets,
            include_initials=include_initials,
            initials=rec.get("initials"),
        )

        n = len(input_ids)
        pos = 0
        while True:
            end = min(pos + body_max, n)
            chunk_ids = input_ids[pos:end]
            chunk_labs = labels[pos:end]
            if has_special:
                full_ids = [cls_id] + chunk_ids + [sep_id]
                full_labs = [-100] + chunk_labs + [-100]
            else:
                full_ids = chunk_ids
                full_labs = chunk_labs
            if any(x != -100 for x in full_labs):
                examples.append({"input_ids": full_ids, "labels": full_labs})
            if end >= n:
                break
            pos += step
    return examples


def _collate_batch(batch: list[dict], pad_id: int):
    import torch

    max_l = max(len(x["input_ids"]) for x in batch)
    bsz = len(batch)
    ids = torch.full((bsz, max_l), pad_id, dtype=torch.long)
    att = torch.zeros((bsz, max_l), dtype=torch.long)
    labs = torch.full((bsz, max_l), -100, dtype=torch.long)
    for i, item in enumerate(batch):
        l = len(item["input_ids"])
        ids[i, :l] = torch.tensor(item["input_ids"], dtype=torch.long)
        att[i, :l] = 1
        labs[i, :l] = torch.tensor(item["labels"], dtype=torch.long)
    return {"input_ids": ids, "attention_mask": att, "labels": labs}


class _InMemoryBackend:
    """Thin adapter around an in-memory training model & tokenizer for per-epoch validation."""

    def __init__(self, model, tokenizer, device: str, max_len: int, batch_size: int):
        import torch

        self.torch = torch
        self.model = model
        self.tok = tokenizer
        self.device = device
        self.max_body = max(1, max_len - 2)
        self.batch_size = batch_size
        self.labels = list(BIO_TAGS)
        self.pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        self.cls = tokenizer.cls_token_id
        self.sep = tokenizer.sep_token_id

    def encode(self, text: str):
        enc = self.tok(text, add_special_tokens=False, truncation=False, return_offsets_mapping=True)
        return list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]

    def probs(self, windows: list[list[int]]) -> list[np.ndarray]:
        torch = self.torch
        was_training = self.model.training
        self.model.eval()
        order = sorted(range(len(windows)), key=lambda i: len(windows[i]))
        out: list = [None] * len(windows)
        has_special = self.cls is not None and self.sep is not None
        for b in range(0, len(order), self.batch_size):
            idx = order[b : b + self.batch_size]
            full = [([self.cls] + windows[i] + [self.sep]) if has_special else list(windows[i]) for i in idx]
            max_l = max(len(f) for f in full)
            ids = torch.full((len(idx), max_l), self.pad, dtype=torch.long)
            att = torch.zeros((len(idx), max_l), dtype=torch.long)
            for r, f in enumerate(full):
                ids[r, : len(f)] = torch.tensor(f, dtype=torch.long)
                att[r, : len(f)] = 1
            with torch.no_grad():
                logits = self.model(input_ids=ids.to(self.device), attention_mask=att.to(self.device)).logits.float()
                pr = logits.softmax(-1).cpu().numpy()
            offset_cls = 1 if has_special else 0
            for r, i in enumerate(idx):
                out[i] = pr[r][offset_cls : offset_cls + len(windows[i])]
        if was_training:
            self.model.train()
        return out


def _restore_renamed_embeddings(model, model_name: str) -> None:
    """mdeberta-v3 checkpoints store word embeddings as `...word_embeddings._weight`; transformers 5.x
    reports that key as UNEXPECTED and leaves the embeddings randomly initialised, so the model cannot learn.
    Copy any `<name>._weight` tensor from the checkpoint into the matching `<name>.weight` parameter."""
    import torch
    from transformers.utils import cached_file

    sd = None
    for fname in ("model.safetensors", "pytorch_model.bin"):
        path = None
        local = Path(model_name) / fname
        if local.is_file():
            path = str(local)
        else:
            try:
                path = cached_file(model_name, fname, _raise_exceptions_for_missing_entries=False)
            except Exception:
                try:
                    from huggingface_hub import hf_hub_download
                    path = hf_hub_download(model_name, fname)
                except Exception:
                    path = None
        if not path:
            continue
        if fname.endswith(".safetensors"):
            from safetensors.torch import load_file
            sd = load_file(path)
        else:
            sd = torch.load(path, map_location="cpu", weights_only=True)
        break
    if sd is None:
        print("restored renamed checkpoint tensors: none (checkpoint file not found)", flush=True)
        return
    params = dict(model.named_parameters())
    fixed = []
    for k, v in sd.items():
        if not k.endswith("._weight"):
            continue
        tgt = k[: -len("._weight")] + ".weight"
        if tgt in params and params[tgt].shape == v.shape:
            with torch.no_grad():
                params[tgt].copy_(v.to(params[tgt].dtype))
            fixed.append(tgt)
    print(f"restored renamed checkpoint tensors: {fixed}", flush=True)


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_token_cls(
    *,
    train_jsonl: str | Path,
    val_jsonl: str | Path,
    model_name: str,
    out_dir: str | Path,
    seed: int = 42,
    lr: float = 3e-5,
    epochs: int = 4,
    batch_size: int = 8,
    grad_accum: int = 2,
    max_len: int = 512,
    fp16: bool = False,
    homoglyph_fold: bool = True,
    include_initials: bool = False,
    warmup_ratio: float = 0.1,
    weight_decay: float = 0.01,
    max_docs: int = 0,
) -> dict:
    """Fine-tune a token-classification model on `train_jsonl` and evaluate on `val_jsonl`."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

    set_seed(seed)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_fp16 = bool(fp16) and device == "cuda"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.model_max_length = 10 ** 9
    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(BIO_TAGS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
        torch_dtype=torch.float32 if not use_fp16 else None,
    )
    _restore_renamed_embeddings(model, model_name)
    if not use_fp16:
        model = model.float()
    model.to(device)

    train_records = read_jsonl(train_jsonl)
    if max_docs > 0:
        random.Random(seed).shuffle(train_records)
        train_records = train_records[:max_docs]
    val_records = read_jsonl(val_jsonl)
    train_examples = encode_dataset(
        train_records,
        tokenizer,
        max_len=max_len,
        homoglyph_fold=homoglyph_fold,
        include_initials=include_initials,
    )
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    loader = DataLoader(
        train_examples,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: _collate_batch(b, pad_id),
    )

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    grouped = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(grouped, lr=lr)
    total_steps = max(1, math.ceil(len(loader) / max(1, grad_accum)) * epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(warmup_ratio * total_steps),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    best_f1 = -1.0
    best_metrics: dict = {}
    history: list[dict] = []
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        n_batches = 0
        n_nonfinite = 0
        optimizer.zero_grad()
        for step_idx, batch in enumerate(loader, start=1):
            labs = batch["labels"].to(device)
            if int((labs != -100).sum().item()) == 0:
                continue
            ids = batch["input_ids"].to(device)
            att = batch["attention_mask"].to(device)
            with torch.amp.autocast("cuda", enabled=use_fp16):
                raw_loss = model(input_ids=ids, attention_mask=att, labels=labs).loss
            if not torch.isfinite(raw_loss):
                n_nonfinite += 1
                optimizer.zero_grad()
                if n_batches == 0 and n_nonfinite >= 50:
                    raise RuntimeError("diverged: first 50 batches all gave non-finite loss")
                continue
            loss = raw_loss / grad_accum
            scaler.scale(loss).backward()
            ep_loss += float(raw_loss.item())
            n_batches += 1
            if step_idx % 50 == 0:
                print(f"ep{ep} step{step_idx}/{len(loader)} loss={raw_loss.item():.4f} nonfinite={n_nonfinite}", flush=True)
            if step_idx % grad_accum == 0 or step_idx == len(loader):
                scaler.unscale_(optimizer)
                gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if torch.isfinite(gnorm):
                    scaler.step(optimizer)
                else:
                    n_nonfinite += 1  # NaN/inf gradient: drop this update instead of poisoning the weights
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

        if n_batches == 0:
            raise RuntimeError(f"epoch {ep}: no finite batches, weights are likely NaN; aborting instead of wasting GPU time")
        backend = _InMemoryBackend(model, tokenizer, device, max_len, max(batch_size, 16))
        red = PiiTokenRedactor(
            out_path,
            homoglyph_fold=homoglyph_fold,
            include_initials=include_initials,
            backend=backend,
        )
        preds = [red.redact(r["text"]) for r in val_records]
        metrics = compute_span_f1(preds, val_records)
        metrics["epoch"] = ep
        metrics["train_loss"] = round(ep_loss / max(1, n_batches), 4)
        history.append(metrics)

        cur_f1 = metrics["micro"]["f1"]
        if cur_f1 >= best_f1:
            best_f1 = cur_f1
            best_metrics = metrics
            model.save_pretrained(out_path, safe_serialization=True)
            tokenizer.save_pretrained(out_path)

    label_meta = {
        "labels": list(ALL_LABELS),
        "bio_tags": list(BIO_TAGS),
        "label2id": LABEL2ID,
        "id2label": {str(k): v for k, v in ID2LABEL.items()},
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
        "max_len": max_len,
        "fp16": use_fp16,
        "homoglyph_fold": homoglyph_fold,
        "include_initials": include_initials,
        "elapsed_sec": round(time.time() - t0, 2),
        "best_micro_f1": best_f1,
        "history": history,
    }
    (out_path / "train_meta.json").write_text(json.dumps(train_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_path / "val_metrics.json").write_text(json.dumps(best_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return best_metrics


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train HF token-classification PII model.")
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--val-jsonl", required=True)
    ap.add_argument("--model-name", default="FacebookAI/xlm-roberta-base")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--homoglyph-fold", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--include-initials", action="store_true")
    ap.add_argument("--max-docs", type=int, default=0, help="smoke test: train on a random subset")
    args = ap.parse_args(argv)

    metrics = train_token_cls(
        train_jsonl=args.train_jsonl,
        val_jsonl=args.val_jsonl,
        model_name=args.model_name,
        out_dir=args.out_dir,
        seed=args.seed,
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_len=args.max_len,
        fp16=args.fp16,
        homoglyph_fold=args.homoglyph_fold,
        include_initials=args.include_initials,
        max_docs=args.max_docs,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
