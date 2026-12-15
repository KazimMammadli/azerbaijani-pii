"""R2: the az-ner token-classification model (xlm-roberta-base, labels O / B-PER / I-PER / B-ORG / I-ORG / B-LOC / I-LOC) as a
name redactor.

Only PER spans are returned as redaction. The checkpoint also tags ORG and LOC, but this project's PII ground truth has no
organisation or place names as PII (organisations and organisation addresses are *distractors*; a person's city and address
are scored through their own labels, which az-ner does not have). Redacting ORG/LOC would only add over-redaction on
distractors and neutral text without being able to remove any measured leakage, so they are recorded in `diagnostics`
(`{text: [Span(label="ORG"|"LOC")]}`, also reachable through `diagnostics_for(text)`) and never returned by `redact`.

PROVENANCE. The text hygiene and decoding logic below is a copy of the minimal parts of the az-ner repo
(`src/text.py`: NFC, zero-width removal, Cyrillic schwa, repair of Cyrillic look-alikes inside mixed-script tokens, the word
tokenizer with raw offsets; `src/infer.py`: sentence/line splitting with abbreviation handling and span boundary trimming;
`src/crf.py`: hard IOB2-constrained Viterbi over word-level logits; `src/audit.extract_spans`). az-ner is NOT imported: the
only runtime dependency on it is the model directory (`model_dir` argument, else the environment variable `AZ_NER_MODEL_DIR`,
else `DEFAULT_MODEL_DIR`, which is read from the same variable). The checkpoint is the plain softmax head (no CRF, no `ner_meta.json`), decoded like az-ner's
`NERPipeline` does it (constrained Viterbi on the raw logits of the first sub-word of every word).

Long pages. A page is cut into segments exactly as az-ner does it (`segmentation="sentence"`: every line, then every
sentence of the line; the model was trained on single sentences) or, for the sensitivity run, treated as one word sequence
(`segmentation="page"`). A segment that needs more than `max_tokens` sub-word tokens (510 by default, so with the two special
tokens at most 512) is cut into overlapping windows of whole words (`overlap` sub-word tokens of overlap). The logits of a
word that lies in several windows are taken from the window in which the word is farthest from a window edge that is not
the segment edge; the IOB2 Viterbi decoding then runs once over the whole segment. Every offset is a character index into
the text that was passed in (raw offsets from the tokenizer, `validate_spans` is applied to the result).

Batching and device: windows of all texts of a call are sorted by length and run in batches; the model runs in fp16 on the
GPU when there is one (`fp16=True`), else in fp32 on the CPU. The model is local (no download).
"""
from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path

import numpy as np

from .base import Redactor, Span, validate_spans

ENV_MODEL_DIR = "AZ_NER_MODEL_DIR"
DEFAULT_MODEL_DIR = os.environ.get(ENV_MODEL_DIR)  # None when unset: the checkpoint is not distributed
FORBIDDEN = -1e4

# ---------------------------------------------------------------- text hygiene (copy of az-ner src/text.py)
_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍­﻿"))
_CYR_SCHWA = {ord("ә"): "ə", ord("Ә"): "Ə"}
_CYR_HOMOGLYPHS = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "к": "k", "і": "i", "ј": "j",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X", "І": "I",
}
_TOKEN = re.compile(r"\d+(?:[.,]\d+)+|\w+(?:-\w+)*|[^\w\s]")


def az_lower(s: str) -> str:
    return s.replace("İ", "i").replace("I", "ı").lower()


def _normalize(s: str) -> str:
    return unicodedata.normalize("NFC", s).translate(_ZERO_WIDTH).translate(_CYR_SCHWA)


def _normalize_mixed_token(token: str) -> str:
    """Repair Cyrillic look-alikes only in a token that also contains Latin letters."""
    t = _normalize(token)
    has_latin = any("LATIN" in unicodedata.name(c, "") for c in t if c.isalpha())
    if has_latin and any(c in _CYR_HOMOGLYPHS for c in t):
        return "".join(_CYR_HOMOGLYPHS.get(c, c) for c in t)
    return t


def _clean_with_offsets(text: str):
    """Normalised text with the raw (start, end) of every normalised character."""
    chars, starts, ends = [], [], []
    i, n = 0, len(text)
    while i < n:
        if ord(text[i]) in _ZERO_WIDTH:
            i += 1
            continue
        j = i + 1
        while j < n and ord(text[j]) not in _ZERO_WIDTH and unicodedata.combining(text[j]) != 0:
            j += 1
        raw = text[i:j]
        nfc = unicodedata.normalize("NFC", raw).translate(_CYR_SCHWA)
        if len(nfc) == len(raw):
            for k, ch in enumerate(nfc):
                chars.append(ch)
                starts.append(i + k)
                ends.append(i + k + 1)
        else:
            for ch in nfc:
                chars.append(ch)
                starts.append(i)
                ends.append(j)
        i = j
    return "".join(chars), starts, ends


def tokenize_with_offsets(text: str) -> list[tuple[str, int, int]]:
    """Words (normalised) with raw character offsets into `text`."""
    cleaned, s0, e0 = _clean_with_offsets(text)
    return [(_normalize_mixed_token(m.group()), s0[m.start()], e0[m.end() - 1]) for m in _TOKEN.finditer(cleaned)]


# ---------------------------------------------------------------- segmentation (copy of az-ner src/infer.py)
_ABBREVS = ("prof.", "dr.", "akad.", "dos.", "doç.", "mln.", "mlrd.", "min.", "b.e.", "e.ə.", "və s.", "və b.", "ş.", "r.",
            "küç.", "pr.", "m.", "resp.", "azərb.")
_ABBREV_RE = re.compile(r"(?:^|(?<!\w))(?:" + "|".join(re.escape(a) for a in _ABBREVS) + r")$")
_INITIAL_RE = re.compile(r"(?:^|(?<!\w))[A-ZƏÖÜÇŞĞİa-zəöüçşğı]\.$")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_STRIP_BOUNDARY_CHARS = set("\"'«»“”()[]")


def _trim_span(text: str, start: int, end: int):
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def _suppress_split(line: str, split_start: int, split_end: int) -> bool:
    if line[split_start - 1] != ".":
        return False
    before, after = line[:split_start], line[split_end:]
    if _ABBREV_RE.search(az_lower(before)):
        return True
    return bool(_INITIAL_RE.search(before) and after and after[0].isupper())


def split_sentences_with_offsets(text: str) -> list[tuple[str, int, int]]:
    """(sentence, start, end) per sentence of every line; initials and common abbreviations do not end a sentence."""
    if not text or not text.strip():
        return []
    out = []
    for lm in re.finditer(r"[^\n]+", text):
        ls, le = lm.start(), lm.end()
        line = text[ls:le]
        cur = 0
        for m in _SENT_SPLIT_RE.finditer(line):
            if _suppress_split(line, m.start(), m.end()):
                continue
            t = _trim_span(text, ls + cur, ls + m.start())
            if t:
                out.append((text[t[0]:t[1]], t[0], t[1]))
            cur = m.end()
        t = _trim_span(text, ls + cur, le)
        if t:
            out.append((text[t[0]:t[1]], t[0], t[1]))
    return out


def segment_words(text: str, segmentation: str = "sentence") -> list[list[tuple[str, int, int]]]:
    """Segments of (word, raw_start, raw_end) with offsets into `text`. 'sentence' = az-ner's own splitting, 'page' = one segment."""
    if segmentation == "page":
        w = tokenize_with_offsets(text)
        return [w] if w else []
    segs = []
    for sent, s0, _ in split_sentences_with_offsets(text):
        w = [(t, s0 + a, s0 + b) for t, a, b in tokenize_with_offsets(sent)]
        if w:
            segs.append(w)
    return segs


# ---------------------------------------------------------------- windows and decoding
def plan_windows(sub_counts: list[int], max_body: int, overlap: int) -> list[tuple[int, int]]:
    """Overlapping windows (word_start, word_end) of whole words with at most `max_body` sub-word tokens each (a single
    longer word gets a window of its own and is truncated by the backend). Consecutive windows overlap by at most `overlap`
    sub-word tokens; every word is in at least one window."""
    n = len(sub_counts)
    cum = [0]
    for c in sub_counts:
        cum.append(cum[-1] + c)
    wins, s = [], 0
    while True:
        e = s + 1
        while e < n and cum[e + 1] - cum[s] <= max_body:
            e += 1
        wins.append((s, e))
        if e >= n:
            return wins
        s2 = e
        while s2 - 1 > s and cum[e] - cum[s2 - 1] <= overlap:
            s2 -= 1
        s = s2


def constrained_viterbi(em: np.ndarray, labels: list[str]) -> list[int]:
    """Best tag path over word-level logits `em` (n_words, n_labels) with hard IOB2 constraints (az-ner `viterbi_iob2_constrained`)."""
    n, k = em.shape
    if n == 0:
        return []
    start = np.array([0.0 if (lb == "O" or lb.startswith("B-")) else FORBIDDEN for lb in labels], dtype=np.float32)
    trans = np.full((k, k), FORBIDDEN, dtype=np.float32)
    for j, lj in enumerate(labels):
        if lj == "O" or lj.startswith("B-"):
            trans[:, j] = 0.0
        elif lj.startswith("I-"):
            for i, li in enumerate(labels):
                if li in ("B-" + lj[2:], lj):
                    trans[i, j] = 0.0
    em = em.astype(np.float32)
    score = start + em[0]
    back = np.zeros((n, k), dtype=np.int64)
    for t in range(1, n):
        cand = score[:, None] + trans
        back[t] = cand.argmax(0)
        score = cand.max(0) + em[t]
    tag = int(score.argmax())
    path = [tag]
    for t in range(n - 1, 0, -1):
        tag = int(back[t, tag])
        path.append(tag)
    return path[::-1]


def _entities(labels: list[str]) -> list[tuple[str, int, int]]:
    """(type, first_word, last_word_exclusive) of the IOB2 chunks (az-ner `audit.extract_spans`)."""
    out, start, typ = [], None, None
    for i, lb in enumerate(labels + ["O"]):
        tag, _, t = lb.partition("-")
        if typ is not None and (tag != "I" or t != typ):
            out.append((typ, start, i))
            typ = None
        if tag == "B" or (tag == "I" and typ is None):
            start, typ = i, t
    return out


# ---------------------------------------------------------------- backends
class HFBackend:
    """The Hugging Face model: encodes words to sub-word ids and returns per-position logits of windows."""

    def __init__(self, model_dir: str, device: str | None, fp16: bool, batch_size: int):
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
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
        self.max_body = 510            # 512 positions (514 position embeddings minus the padding offset) minus <s> and </s>
        self.cls, self.sep, self.pad = self.tok.cls_token_id, self.tok.sep_token_id, self.tok.pad_token_id

    def encode(self, words: list[str]) -> tuple[list[int], list[int]]:
        enc = self.tok(words, is_split_into_words=True, add_special_tokens=False, truncation=False)
        ids = enc["input_ids"]
        counts = [0] * len(words)
        for w in enc.word_ids(0):
            if w is not None:
                counts[w] += 1
        return ids, counts

    def logits(self, windows: list[list[int]]) -> list[np.ndarray]:
        torch = self.torch
        order = sorted(range(len(windows)), key=lambda i: len(windows[i]))
        out: list = [None] * len(windows)
        for b in range(0, len(order), self.batch_size):
            idx = order[b:b + self.batch_size]
            L = max(len(windows[i]) for i in idx) + 2
            ids = torch.full((len(idx), L), self.pad, dtype=torch.long)
            att = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx):
                w = [self.cls] + windows[i] + [self.sep]
                ids[r, :len(w)] = torch.tensor(w)
                att[r, :len(w)] = 1
            with torch.no_grad():
                lg = self.model(input_ids=ids.to(self.device), attention_mask=att.to(self.device)).logits.float().cpu().numpy()
            for r, i in enumerate(idx):
                out[i] = lg[r, 1:1 + len(windows[i])]
        return out


# ---------------------------------------------------------------- the redactor
class AzNerRedactor(Redactor):
    name = "R2"

    def __init__(self, model_dir: str | os.PathLike | None = None, device: str | None = None, fp16: bool = True,
                 segmentation: str = "sentence", max_tokens: int = 510, overlap: int = 128, batch_size: int = 16,
                 backend=None):
        if segmentation not in ("sentence", "page"):
            raise ValueError("segmentation must be 'sentence' or 'page'")
        if backend is None:
            path = model_dir or os.environ.get(ENV_MODEL_DIR) or DEFAULT_MODEL_DIR
            if not path:
                raise ValueError("set AZ_NER_MODEL_DIR to a local az-ner checkpoint (not distributed), or pass model_dir")
            path = str(path)
            if not Path(path, "config.json").exists():
                raise FileNotFoundError(f"az-ner model directory not found: {path} (set AZ_NER_MODEL_DIR or pass model_dir)")
            backend = HFBackend(path, device, fp16, batch_size)
            max_tokens = min(max_tokens, backend.max_body)
        self.backend = backend
        self.labels = list(backend.labels)
        self.segmentation, self.max_tokens, self.overlap = segmentation, int(max_tokens), int(overlap)
        if not 0 <= self.overlap < self.max_tokens:
            raise ValueError("need 0 <= overlap < max_tokens")
        self._memo: dict[str, list[Span]] = {}
        self.diagnostics: dict[str, list[Span]] = {}       # text -> ORG/LOC spans (never returned as redaction)

    # -- public
    def redact(self, text: str) -> list[Span]:
        return self.redact_many([text])[0]

    def redact_many(self, texts: list[str]) -> list[list[Span]]:
        todo = [t for t in dict.fromkeys(texts) if t not in self._memo]
        if todo:
            for t, (per, other) in zip(todo, self._run(todo)):
                validate_spans(t, per)
                validate_spans(t, other)
                self._memo[t] = per
                self.diagnostics[t] = other
        return [list(self._memo[t]) for t in texts]

    def diagnostics_for(self, text: str) -> list[Span]:
        self.redact_many([text])
        return list(self.diagnostics[text])

    def clear_cache(self):
        self._memo.clear()
        self.diagnostics.clear()

    def window_count(self, text: str) -> int:
        """Number of model windows needed for `text` (one per segment that fits, more for long segments)."""
        total = 0
        for seg in segment_words(text, self.segmentation):
            _, counts = self.backend.encode([w for w, _, _ in seg])
            total += len(plan_windows(counts, self.max_tokens, self.overlap))
        return total

    # -- internals
    def _run(self, texts: list[str]):
        # 1) segments and windows of every text
        plans = []          # per text: list of (segment_words, counts, windows, first_window_id)
        flat: list[list[int]] = []
        for t in texts:
            tp = []
            for seg in segment_words(t, self.segmentation):
                ids, counts = self.backend.encode([w for w, _, _ in seg])
                cum = np.concatenate([[0], np.cumsum(counts)])
                wins = plan_windows(counts, self.max_tokens, self.overlap)
                first = len(flat)
                for ws, we in wins:
                    flat.append(ids[int(cum[ws]):int(min(cum[we], cum[ws] + self.max_tokens))])
                tp.append((seg, counts, cum, wins, first))
            plans.append(tp)
        # 2) one batched model pass over all windows
        logits = self.backend.logits(flat) if flat else []
        # 3) per-segment word logits, constrained decoding, spans
        k = len(self.labels)
        o_idx = self.labels.index("O")
        results = []
        for t, tp in zip(texts, plans):
            per, other = [], []
            for seg, counts, cum, wins, first in tp:
                n = len(seg)
                em = np.zeros((n, k), dtype=np.float32)
                em[:, o_idx] = 1.0                                      # words without any sub-word token stay "O"
                best = np.full(n, -1.0)
                for wi, (ws, we) in enumerate(wins):
                    lg = logits[first + wi]
                    length = int(cum[we] - cum[ws])
                    for w in range(ws, we):
                        if counts[w] == 0:
                            continue
                        off = int(cum[w] - cum[ws])
                        if off >= len(lg):
                            continue
                        left = float("inf") if ws == 0 else off
                        right = float("inf") if we == n else length - off
                        c = min(left, right)
                        if c > best[w]:
                            best[w] = c
                            em[w] = lg[off]
                path = constrained_viterbi(em, self.labels)
                labs = [self.labels[i] for i in path]
                prob = _softmax(em)
                for typ, a, b in _entities(labs):
                    s, e = seg[a][1], seg[b - 1][2]
                    while s < e and (t[s] in _STRIP_BOUNDARY_CHARS or t[s].isspace()):
                        s += 1
                    while e > s and (t[e - 1] in _STRIP_BOUNDARY_CHARS or t[e - 1].isspace()):
                        e -= 1
                    if s >= e:
                        continue
                    sc = float(np.mean([prob[w, path[w]] for w in range(a, b)]))
                    (per if typ == "PER" else other).append(Span(s, e, typ, sc))
            per.sort(key=lambda x: (x.start, x.end))
            other.sort(key=lambda x: (x.start, x.end))
            results.append((per, other))
        return results


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)
