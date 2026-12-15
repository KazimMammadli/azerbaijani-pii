"""Z1: `urchade/gliner_multi-v2.1` as a zero-shot PII redactor (no training, no tuning).

The label strings below were written and frozen before the model was run on any evaluation page (3 prompt variants, 16 labels each,
the same 16 concepts in the same order; `PROMPT_SHA256` is printed by the dev script and stored in its run info). Nothing about
them was chosen by dev results. The predicted label of a span is mapped back to the canonical project label by position
(`CANON`), so the per-label confusion is comparable across the variants.

Long pages. GLiNER truncates at `max_len` = 384 words, so a page is cut into windows of `window_words` words (256) with a stride
of `stride_words` (128), the words being those of GLiNER's own splitter (`\\w+(?:[-_]\\w+)*|\\S`). Window i *owns* the span starts in
[start_i + margin, end_i - margin) (margin = (window - stride) / 2 = 64 words; the first window also owns the beginning and the
last window the end of the page); a span is kept only by the window that owns its first word, so no span is cut by a window
edge (an entity is at most 12 words, `max_width` in the model config) and no span is reported twice. Offsets are exact character
indices of the text passed in.

Precision. fp32 by default: in fp16 the scores of spans near the threshold move enough to change the span list on about a
quarter of the dev pages (measured by `scripts/05_models_dev.py`, section I of the report), so fp32 is the reference here.

Threshold. The model runs once with a floor threshold (default 0.5; the dev script uses 0.3) and keeps every span with its
score; a `GlinerRedactor` with `threshold >= floor` filters the spans by score. With flat NER the greedy selection takes spans in
order of score, so the spans above a higher threshold are exactly those a run at that higher threshold would return (checked by a
slow test). Any entity, whatever its label, counts as redaction.
"""
from __future__ import annotations

import hashlib
import json
import os
import re

from .base import Redactor, Span, validate_spans

REPO = "urchade/gliner_multi-v2.1"
CANON = ["GIVENNAME", "SURNAME", "PATRONYMIC", "FIN", "IDCARDNUM", "PASSPORTNUM", "TAXNUM", "IBAN", "CREDITCARDNUMBER",
         "TELEPHONENUM", "EMAIL", "DATE", "ADDRESS", "CITY", "STREET", "BUILDINGNUM"]
PROMPTS = {
    # variant 1: plain English (as pre-declared by the task)
    "v1": ["first name", "surname", "patronymic", "FIN code", "ID card number", "passport number", "tax number", "IBAN",
           "credit card number", "phone number", "email", "date", "address", "city", "street", "building number"],
    # variant 2: descriptive English
    "v2": ["person's given name", "person's family name", "father's name (patronymic, e.g. 'Rəşid oğlu')",
           "Azerbaijani personal identification code FIN (7 characters)", "identity card number of an Azerbaijani ID card",
           "passport number (series and digits)", "taxpayer identification number (VÖEN)",
           "bank account number in IBAN format (starts with AZ)", "bank card number (16 digits)",
           "telephone number, including mobile numbers", "email address", "calendar date, for example a birth date",
           "postal address of a person", "name of the city where a person lives", "street name in an address",
           "house or apartment number in an address"],
    # variant 3: Azerbaijani words
    "v3": ["ad", "soyad", "ata adı", "FİN kodu", "şəxsiyyət vəsiqəsinin nömrəsi", "pasport nömrəsi", "vergi ödəyicisinin nömrəsi",
           "IBAN", "bank kartının nömrəsi", "telefon nömrəsi", "elektron poçt ünvanı", "tarix", "ünvan", "şəhər", "küçə", "bina nömrəsi"],
}
PROMPT_SHA256 = hashlib.sha256(json.dumps(PROMPTS, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
WORD_RE = re.compile(r"\w+(?:[-_]\w+)*|\S")      # GLiNER's WhitespaceTokenSplitter


def plan_word_windows(n_words: int, window: int, stride: int) -> list[tuple[int, int, int, int]]:
    """(win_start, win_end, own_start, own_end) in words. Own regions tile [0, n_words) without gaps or overlaps."""
    if window <= stride or (window - stride) % 2:
        raise ValueError("need window > stride and an even window - stride")
    if n_words <= window:
        return [(0, n_words, 0, n_words)]
    margin = (window - stride) // 2
    wins, s = [], 0
    while True:
        e = min(s + window, n_words)
        last = e >= n_words
        own_s = 0 if s == 0 else s + margin
        own_e = n_words if last else e - margin
        wins.append((s, e, own_s, own_e))
        if last:
            return wins
        s += stride


class GlinerRunner:
    """The model, the windowing and a per-(text, variant) cache of scored spans (shared by all `GlinerRedactor`s)."""

    def __init__(self, model_dir: str | None = None, device: str | None = None, fp16: bool = False, floor: float = 0.5,
                 window_words: int = 256, stride_words: int = 128, batch_size: int = 8, model=None):
        if model is None:
            import torch
            from gliner import GLiNER
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            if model_dir is None:
                from .localdoc import hub_snapshot
                model_dir = hub_snapshot(REPO)
            model = GLiNER.from_pretrained(model_dir, local_files_only=True)
            dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
            model.to(dev)
            if fp16 and dev.startswith("cuda"):
                model.half()
            model.eval()
            self.device, self.fp16 = dev, bool(fp16 and dev.startswith("cuda"))
        else:
            self.device, self.fp16 = "fake", False
        self.model = model
        self.floor = float(floor)
        self.window_words, self.stride_words, self.batch_size = int(window_words), int(stride_words), int(batch_size)
        plan_word_windows(10 ** 6, self.window_words, self.stride_words)           # validates the sizes
        self._memo: dict[tuple[str, str], list[Span]] = {}

    def clear_cache(self):
        self._memo.clear()

    def window_count(self, text: str) -> int:
        return len(plan_word_windows(len(WORD_RE.findall(text)), self.window_words, self.stride_words))

    def spans(self, texts: list[str], variant: str) -> list[list[Span]]:
        todo = [t for t in dict.fromkeys(texts) if (t, variant) not in self._memo]
        if todo:
            for t, sp in zip(todo, self._run(todo, variant)):
                validate_spans(t, sp)
                self._memo[(t, variant)] = sp
        return [list(self._memo[(t, variant)]) for t in texts]

    def _run(self, texts: list[str], variant: str) -> list[list[Span]]:
        labels = PROMPTS[variant]
        to_canon = dict(zip(labels, CANON))
        flat, plans = [], []                 # window texts, per text (first_window_id, [(char_offset, own_lo, own_hi)])
        for t in texts:
            words = [(m.start(), m.end()) for m in WORD_RE.finditer(t)]
            wins = plan_word_windows(len(words), self.window_words, self.stride_words)
            info = []
            for ws, we, os_, oe in wins:
                if we <= ws:
                    continue
                c0, c1 = words[ws][0], words[we - 1][1]
                flat.append(t[c0:c1])
                # ownership is by the first word of a span: convert the own word range to a character range
                own_lo = 0 if os_ == 0 else words[os_][0]
                own_hi = len(t) + 1 if oe >= len(words) else words[oe][0]
                info.append((c0, own_lo, own_hi))
            plans.append((len(flat) - len(info), info))
        out = self.model.inference(flat, labels, flat_ner=True, threshold=self.floor, multi_label=False,
                                   batch_size=self.batch_size) if flat else []
        res = []
        for t, (first, info) in zip(texts, plans):
            sp = []
            for wi, (c0, own_lo, own_hi) in enumerate(info):
                for e in out[first + wi]:
                    s, en = c0 + int(e["start"]), c0 + int(e["end"])
                    if own_lo <= s < own_hi and en > s:
                        sp.append(Span(s, en, to_canon[e["label"]], float(e["score"])))
            sp.sort(key=lambda x: (x.start, x.end))
            res.append(sp)
        return res


class GlinerRedactor(Redactor):
    """Z1 (variant v1), Z1d (v2), Z1az (v3) at a score threshold >= the runner's floor."""

    def __init__(self, runner: GlinerRunner, variant: str = "v1", threshold: float = 0.5, name: str = "Z1"):
        if variant not in PROMPTS:
            raise ValueError(f"unknown prompt variant {variant!r}; known: {sorted(PROMPTS)}")
        if threshold < runner.floor - 1e-9:
            raise ValueError(f"threshold {threshold} is below the runner's floor {runner.floor}")
        self.runner, self.variant, self.threshold, self.name = runner, variant, float(threshold), name

    def redact(self, text: str) -> list[Span]:
        return self.redact_many([text])[0]

    def redact_many(self, texts: list[str]) -> list[list[Span]]:
        return [[s for s in sp if s.score >= self.threshold - 1e-12] for sp in self.runner.spans(texts, self.variant)]

    def clear_cache(self):
        self.runner.clear_cache()
