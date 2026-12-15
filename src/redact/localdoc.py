"""R_v2, R_v3 and R_v3pp: the other LocalDoc PII models (v4 is `v4.py` / R3).

* `LocalDoc/private_ner_azerbaijani_v2` (xlm-roberta-base, CC-BY-4.0, 16 labels, BIO tags on sub-word tokens). Used as its
  model card documents it: the text is lowercased, tokenized with the `xlm-roberta-base` tokenizer, the argmax tag of every
  sub-word token is read (`B-X` opens an entity, `I-X` of the same type extends it, anything else closes it) and the span is
  the character range of its tokens.
* `LocalDoc/pii-ner-azerbaijani-v3` (mmBERT-small / ModernBERT, MIT in the metadata, 15 labels, trained on lowercased text).
  Same documented procedure with its own tokenizer; the card's decoder additionally strips white space from the span.
* R_v3pp = the v3 weights run through the v4 repository's published `pii_ner.py` (word-level decoding, suffix trimming with
  its dictionary and rules, rule-based filters). The v4 card lists exactly this combination ("v3 + v4 post-processing"), and
  `PiiNer(path, assets=...)` takes the weights and the assets from different directories, so no code is patched.

Deviations from the cards, on purpose:
1. Lowercasing is `str.lower()` except that `İ` becomes `i` (`str.lower` turns it into `i` + U+0307, two characters, which would
   shift every later offset). The spans therefore index the text that was passed in.
2. Long pages. The cards truncate at 512 tokens; a page is tokenized as a whole and cut into windows of 510 tokens (+ the two
   special tokens) with 128 tokens of overlap; the class probabilities of a token that lies in several windows are averaged
   before the argmax (the same scheme v4's `PiiNer` uses). An unwindowed text of <= 510 tokens gives exactly the card's result.
3. Any entity the model returns, whatever its label (TIME and AGE included), is a redaction span (as for R3).

The models are read from the local HF cache only (no download is attempted).
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import numpy as np

from .base import Redactor, Span, validate_spans
from .v4 import V4Redactor, snapshot_path as v4_snapshot_path

V2_REPO = "LocalDoc/private_ner_azerbaijani_v2"
V3_REPO = "LocalDoc/pii-ner-azerbaijani-v3"
TOKENIZER_V2 = "FacebookAI/xlm-roberta-base"      # the v2 card builds its tokenizer from `xlm-roberta-base`


def hub_snapshot(repo: str) -> str:
    """Newest local snapshot directory of `repo` in the Hugging Face hub cache; no download."""
    root = os.environ.get("HF_HUB_CACHE") or os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
    hits = sorted(glob.glob(os.path.join(root, "models--" + repo.replace("/", "--"), "snapshots", "*")), key=os.path.getmtime)
    if not hits:
        raise FileNotFoundError(f"{repo} is not in the local HF cache (no download is attempted)")
    return hits[-1]


def lower_len(text: str) -> str:
    """`str.lower()` that keeps the length (`İ` -> `i`)."""
    out = text.replace("İ", "i").lower()
    if len(out) != len(text):                    # no other character changes its length under lower(); keep a hard check
        out = "".join(c.lower() if len(c.lower()) == 1 else c for c in text)
    assert len(out) == len(text)
    return out


def decode_bio(labels: list[str], offsets: list[tuple[int, int]], scores: list[float]) -> list[tuple[int, int, str, float]]:
    """The card's decoder: `B-X` opens, `I-X` of the open type extends, everything else closes. Returns (start, end, X, mean prob)."""
    out, cur = [], None
    for lab, (s, e), p in zip(labels, offsets, scores):
        if lab.startswith("B-"):
            if cur:
                out.append(cur)
            cur = [s, e, lab[2:], [p]]
        elif lab.startswith("I-") and cur is not None and lab[2:] == cur[2]:
            cur[1] = e
            cur[3].append(p)
        else:
            if cur:
                out.append(cur)
            cur = None
    if cur:
        out.append(cur)
    return [(s, e, t, float(np.mean(c))) for s, e, t, c in out]


def plan_token_windows(n: int, body: int, overlap: int) -> list[tuple[int, int]]:
    """Windows (start, end) over n tokens, `body` tokens each, consecutive windows overlapping by `overlap`; every token is covered."""
    if n <= body:
        return [(0, n)]
    step = body - overlap
    wins, s = [], 0
    while True:
        wins.append((s, min(s + body, n)))
        if s + body >= n:
            return wins
        s += step


class HFTokenBackend:
    """A Hugging Face token-classification model on one device: encode with offsets, class probabilities of windows."""

    def __init__(self, model_dir: str, tokenizer: str, device: str | None, fp16: bool, batch_size: int):
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True)
        self.tok.model_max_length = 10 ** 9              # pages are tokenized whole and cut into windows here; silences the length warning
        self.model = AutoModelForTokenClassification.from_pretrained(model_dir, local_files_only=True)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.fp16 = bool(fp16) and self.device.startswith("cuda")
        self.model.to(self.device)
        if self.fp16:
            self.model.half()
        self.model.eval()
        cfg = self.model.config
        self.labels = [cfg.id2label[i] for i in range(len(cfg.id2label))]
        self.batch_size = batch_size
        self.max_body = 510
        self.pad = self.tok.pad_token_id
        self.cls, self.sep = self.tok.cls_token_id, self.tok.sep_token_id
        probe = self.tok("abc xyz")["input_ids"]                    # the model is fed [CLS] tokens [SEP], as the cards' tokenizer call does
        if probe != [self.cls] + self.tok("abc xyz", add_special_tokens=False)["input_ids"] + [self.sep]:
            raise RuntimeError("unexpected special-token layout of the tokenizer")

    def encode(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        enc = self.tok(text, add_special_tokens=False, truncation=False, return_offsets_mapping=True)
        return list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]

    def probs(self, windows: list[list[int]]) -> list[np.ndarray]:
        torch = self.torch
        order = sorted(range(len(windows)), key=lambda i: len(windows[i]))
        out: list = [None] * len(windows)
        for b in range(0, len(order), self.batch_size):
            idx = order[b:b + self.batch_size]
            full = [[self.cls] + windows[i] + [self.sep] for i in idx]
            L = max(len(f) for f in full)
            ids = torch.full((len(idx), L), self.pad, dtype=torch.long)
            att = torch.zeros((len(idx), L), dtype=torch.long)
            for r, f in enumerate(full):
                ids[r, :len(f)] = torch.tensor(f)
                att[r, :len(f)] = 1
            with torch.no_grad():
                lg = self.model(input_ids=ids.to(self.device), attention_mask=att.to(self.device)).logits.float()
                pr = lg.softmax(-1).cpu().numpy()
            for r, i in enumerate(idx):
                out[i] = pr[r][1:1 + len(windows[i])]
        return out


class TokenNerRedactor(Redactor):
    """Card-documented token-classification decoding of a LocalDoc BIO model (R_v2, R_v3) with windows for long texts."""

    def __init__(self, repo: str, name: str, model_dir: str | None = None, tokenizer: str | None = None, device: str | None = None,
                 fp16: bool = True, batch_size: int = 16, window: int = 510, overlap: int = 128, backend=None):
        self.name = name
        self.repo = repo
        if backend is None:
            model_dir = model_dir or hub_snapshot(repo)
            backend = HFTokenBackend(model_dir, tokenizer or model_dir, device, fp16, batch_size)
            window = min(window, backend.max_body)
        self.backend = backend
        self.window, self.overlap = int(window), int(overlap)
        if not 0 <= self.overlap < self.window:
            raise ValueError("need 0 <= overlap < window")
        self.labels = list(backend.labels)
        self._memo: dict[str, list[Span]] = {}

    def redact(self, text: str) -> list[Span]:
        return self.redact_many([text])[0]

    def redact_many(self, texts: list[str]) -> list[list[Span]]:
        todo = [t for t in dict.fromkeys(texts) if t not in self._memo]
        if todo:
            for t, sp in zip(todo, self._run(todo)):
                validate_spans(t, sp)
                self._memo[t] = sp
        return [list(self._memo[t]) for t in texts]

    def clear_cache(self):
        self._memo.clear()

    def window_count(self, text: str) -> int:
        ids, _ = self.backend.encode(lower_len(text))
        return len(plan_token_windows(len(ids), self.window, self.overlap))

    def _run(self, texts: list[str]) -> list[list[Span]]:
        enc, flat, plans = [], [], []
        for t in texts:
            ids, offs = self.backend.encode(lower_len(t))
            wins = plan_token_windows(len(ids), self.window, self.overlap)
            enc.append((ids, offs))
            plans.append((len(flat), wins))
            flat += [ids[a:b] for a, b in wins if b > a]
        pr = self.backend.probs(flat) if flat else []
        res = []
        k = len(self.labels)
        for t, (ids, offs), (first, wins) in zip(texts, enc, plans):
            n = len(ids)
            if n == 0:
                res.append([])
                continue
            acc, cnt = np.zeros((n, k), dtype=np.float64), np.zeros(n)
            for wi, (a, b) in enumerate(wins):
                acc[a:b] += pr[first + wi]
                cnt[a:b] += 1
            prob = acc / np.maximum(cnt, 1)[:, None]
            tag = prob.argmax(1)
            labs = [self.labels[i] for i in tag]
            sc = [float(prob[i, tag[i]]) for i in range(n)]
            spans = []
            for s, e, typ, conf in decode_bio(labs, offs, sc):
                while s < e and t[s].isspace():
                    s += 1
                while e > s and t[e - 1].isspace():
                    e -= 1
                if s < e:
                    spans.append(Span(s, e, typ, conf))
            res.append(spans)
        return res


def v2_redactor(device: str | None = None, fp16: bool = True) -> TokenNerRedactor:
    """R_v2 (tokenizer = the cached xlm-roberta-base, as in the card's code)."""
    return TokenNerRedactor(V2_REPO, "R_v2", tokenizer=hub_snapshot(TOKENIZER_V2), device=device, fp16=fp16)


def v3_redactor(device: str | None = None, fp16: bool = True) -> TokenNerRedactor:
    """R_v3 as documented in its card (lowercase, own tokenizer, token-level BIO)."""
    return TokenNerRedactor(V3_REPO, "R_v3", device=device, fp16=fp16)


class V3ppRedactor(V4Redactor):
    """R_v3pp: v3 weights + v4's published decoding / trimming / filters (`pii_ner.PiiNer(v3_dir, assets=v4_dir)`)."""

    name = "R_v3pp"

    def __init__(self, device: str | None = None):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        v4 = v4_snapshot_path()
        if v4 not in sys.path:
            sys.path.append(v4)
        from pii_ner import PiiNer  # noqa: WPS433 (module lives in the v4 snapshot)
        self.device = device
        self.ner = PiiNer(Path(hub_snapshot(V3_REPO)), assets=Path(v4), device=device, postprocess=True)
        self._memo = {}
