"""Redactor wrappers (`PiiTokenRedactor`, `PiiGlinerRedactor`) implementing `src.redact.base.Redactor`."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..gen2 import config as C
from ..redact.base import Redactor, Span, validate_spans
from .bio import (
    BIO_TAGS,
    decode_bio_to_spans,
    predict_long_text,
    prepare_text,
    repair_bio,
    resolve_overlapping_spans,
    split_word_windows,
)

GLINER_TO_CANON: dict[str, str] = {v: k for k, v in C.GLINER_NAMES.items()}


def _plan_token_windows(n: int, body: int, overlap: int = 128) -> list[tuple[int, int]]:
    if n <= body:
        return [(0, n)]
    step = max(1, body - overlap)
    wins, s = [], 0
    while True:
        wins.append((s, min(s + body, n)))
        if s + body >= n:
            return wins
        s += step


class HFTokenClassificationBackend:
    """Local Hugging Face token-classification backend with batching and offset/word_id tracking."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: str | None = None,
        fp16: bool = False,
        batch_size: int = 16,
        max_len: int = 512,
    ):
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self.torch = torch
        model_path = str(model_dir)
        self.tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.tok.model_max_length = 10 ** 9
        self.model = AutoModelForTokenClassification.from_pretrained(model_path, local_files_only=True)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.fp16 = bool(fp16) and str(self.device).startswith("cuda")
        self.model.to(self.device)
        if self.fp16:
            self.model.half()
        self.model.eval()
        cfg = self.model.config
        self.labels = [cfg.id2label[i] for i in range(len(cfg.id2label))]
        self.batch_size = int(batch_size)
        self.max_body = max(1, int(max_len) - 2)
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        self.cls = self.tok.cls_token_id
        self.sep = self.tok.sep_token_id

    def encode(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        enc = self.tok(text, add_special_tokens=False, truncation=False, return_offsets_mapping=True)
        offsets = [tuple(o) for o in enc["offset_mapping"]]
        return list(enc["input_ids"]), offsets

    def probs(self, windows: list[list[int]]) -> list[np.ndarray]:
        torch = self.torch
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
        return out


class PiiTokenRedactor(Redactor):
    """Token-classification PII redactor with homoglyph folding, BIO repair, and 256-word sliding windows."""

    name = "pii_token"

    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: str | None = None,
        fp16: bool = False,
        batch_size: int = 16,
        min_prob: float = 0.5,
        homoglyph_fold: bool = True,
        include_initials: bool = False,
        window_words: int = 256,
        stride_words: int = 128,
        score_agg: str = "mean",
        pii_thresholds: dict[str, float] | None = None,
        backend=None,
    ):
        self.model_dir = str(model_dir)
        self.backend = backend or HFTokenClassificationBackend(
            model_dir, device=device, fp16=fp16, batch_size=batch_size
        )
        self.labels = list(getattr(self.backend, "labels", BIO_TAGS))
        self.min_prob = float(min_prob)
        # Decide "PII or not" first, on 1 - P(O), and the label second. Without it (models up to v7.3) a token split
        # between two labels, passport 0.4 and ID card 0.4, is left visible.
        # {"default": 0.5, "SURNAME": 0.02, ...}: how sure "this is PII" must be, by the most likely label.
        self.pii_thresholds = pii_thresholds
        self.homoglyph_fold = bool(homoglyph_fold)
        self.include_initials = bool(include_initials)
        self.window_words = int(window_words)
        self.stride_words = int(stride_words)
        self.score_agg = score_agg

        # Load label_mapping.json if present for metadata awareness
        meta_path = Path(self.model_dir) / "label_mapping.json"
        if backend is None and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if "homoglyph_fold" in meta and homoglyph_fold is True:
                self.homoglyph_fold = bool(meta["homoglyph_fold"])

    def _infer_window(self, win_text: str) -> list[Span]:
        if not win_text or not win_text.strip():
            return []
        enc = self.backend.encode(win_text)
        tokens, offsets = enc[0], enc[1]
        if not tokens:
            return []

        max_body = getattr(self.backend, "max_body", 510)
        sub_wins = _plan_token_windows(len(tokens), max_body, overlap=min(128, max_body // 4))
        sub_probs = self.backend.probs([tokens[s:e] for s, e in sub_wins])

        # Average probabilities across overlapping subword windows
        n_tok = len(tokens)
        n_cls = len(self.labels)
        acc = np.zeros((n_tok, n_cls), dtype=np.float64)
        cnt = np.zeros(n_tok, dtype=np.float64)
        for (s, e), pmat in zip(sub_wins, sub_probs):
            acc[s:e] += pmat
            cnt[s:e] += 1.0
        probs = acc / np.maximum(cnt[:, None], 1.0)

        min_score, pii = self.min_prob, None
        if self.pii_thresholds is not None:
            o, th = self.labels.index("O"), self.pii_thresholds
            pii, probs[:, o] = 1.0 - probs[:, o], 0.0
            need = np.array([th.get(tag[2:], th["default"]) for tag in self.labels])[np.argmax(probs, axis=-1)]
            probs[pii < need, o] = 2.0
            min_score = 0.0
        idx_max = np.argmax(probs, axis=-1)
        raw_tags = [self.labels[int(k)] for k in idx_max]
        raw_scores = [float(probs[i, int(k)]) for i, k in enumerate(idx_max)] if pii is None else pii.tolist()

        repaired = repair_bio(raw_tags)
        spans = decode_bio_to_spans(
            repaired,
            offsets,
            raw_scores,
            text=win_text,
            repair=True,
            min_score=min_score,
            score_agg=self.score_agg,
        )
        if not self.include_initials:
            spans = [sp for sp in spans if sp.label != C.INITIAL_LABEL]
        return spans

    def redact(self, text: str) -> list[Span]:
        if not text:
            return []
        prepared = prepare_text(text, homoglyph_fold=self.homoglyph_fold)
        spans = predict_long_text(
            prepared,
            self._infer_window,
            window_words=self.window_words,
            stride_words=self.stride_words,
        )
        validate_spans(text, spans)
        return spans


class PiiGlinerRedactor(Redactor):
    """Fine-tuned GLiNER PII redactor using `GLINER_NAMES` and 256-word sliding windows."""

    name = "pii_gliner"

    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: str | None = None,
        fp16: bool = False,
        threshold: float = 0.5,
        homoglyph_fold: bool = True,
        include_initials: bool = False,
        window_words: int = 256,
        stride_words: int = 128,
        batch_size: int = 8,
        model=None,
    ):
        self.model_dir = str(model_dir)
        self.threshold = float(threshold)
        self.homoglyph_fold = bool(homoglyph_fold)
        self.include_initials = bool(include_initials)
        self.window_words = int(window_words)
        self.stride_words = int(stride_words)
        self.batch_size = int(batch_size)
        if model is None:
            import torch
            from gliner import GLiNER

            model = GLiNER.from_pretrained(self.model_dir, local_files_only=True)
            dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
            model.to(dev)
            if fp16 and str(dev).startswith("cuda"):
                model.half()
            model.eval()
        self.model = model
        meta_path = Path(self.model_dir) / "label_mapping.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if "homoglyph_fold" in meta and homoglyph_fold is True:
                self.homoglyph_fold = bool(meta["homoglyph_fold"])
        names = dict(C.GLINER_NAMES)
        labels_keys = list(C.LABELS)
        if meta_path.exists():
            # The model's own label set (v5 or v6), so a v6 model loads correctly whatever AZPII_LABELSET is.
            names = dict(meta.get("gliner_names", names))
            labels_keys = [k for k in meta.get("labels", labels_keys) if k != C.INITIAL_LABEL]
        if self.include_initials:
            labels_keys.append(C.INITIAL_LABEL)
        self.prompts = [names[k] for k in labels_keys]
        self.to_canon = {v: k for k, v in names.items()}

    def _convert_entities(self, preds: list[dict], win_len: int) -> list[Span]:
        out: list[Span] = []
        for ent in preds:
            canon = getattr(self, "to_canon", GLINER_TO_CANON).get(ent["label"], ent["label"])
            if not self.include_initials and canon == C.INITIAL_LABEL:
                continue
            s, e = int(ent["start"]), int(ent["end"])
            if 0 <= s < e <= win_len:
                out.append(Span(s, e, canon, float(ent.get("score", 1.0))))
        return out

    def _infer_window(self, win_text: str) -> list[Span]:
        if not win_text or not win_text.strip():
            return []
        preds = self.model.predict_entities(
            win_text,
            self.prompts,
            flat_ner=True,
            threshold=self.threshold,
            multi_label=False,
        )
        return self._convert_entities(preds, len(win_text))

    def redact(self, text: str) -> list[Span]:
        if not text:
            return []
        prepared = prepare_text(text, homoglyph_fold=self.homoglyph_fold)
        spans = predict_long_text(
            prepared,
            self._infer_window,
            window_words=self.window_words,
            stride_words=self.stride_words,
        )
        validate_spans(text, spans)
        return spans

    def redact_many(self, texts: list[str]) -> list[list[Span]]:
        if not texts:
            return []
        if not hasattr(self.model, "inference"):
            return [self.redact(t) for t in texts]

        flat: list[str] = []
        plans: list[tuple[int, list[tuple[int, int, int, int]]]] = []
        for t in texts:
            if not t:
                plans.append((len(flat), []))
                continue
            prepared = prepare_text(t, homoglyph_fold=self.homoglyph_fold)
            wins = split_word_windows(prepared, window_words=self.window_words, stride_words=self.stride_words)
            first = len(flat)
            for c0, c1, _, _ in wins:
                flat.append(prepared[c0:c1])
            plans.append((first, wins))

        batch_preds = (
            self.model.inference(
                flat,
                self.prompts,
                flat_ner=True,
                threshold=self.threshold,
                multi_label=False,
                batch_size=self.batch_size,
            )
            if flat
            else []
        )
        results: list[list[Span]] = []
        for t, (first, wins) in zip(texts, plans):
            collected: list[Span] = []
            for wi, (c0, c1, own_lo, own_hi) in enumerate(wins):
                for sp in self._convert_entities(batch_preds[first + wi], c1 - c0):
                    gs, ge = c0 + sp.start, c0 + sp.end
                    if own_lo <= gs < own_hi:
                        collected.append(Span(gs, ge, sp.label, sp.score))
            out = resolve_overlapping_spans(collected)
            validate_spans(t, out)
            results.append(out)
        return results
