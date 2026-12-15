"""Piece flattener, sample renderer, corpus generator, and template n-gram disjointness checks."""
from __future__ import annotations

import re
from typing import Callable

from . import config as C
from .core import Ctx, Piece, TemplateError, rng_for
from .namebank import NameBank, az_lower
from .template import Template, eval_template

_TAG_RE = re.compile(r"\[\[[^\]]+\]\]")
_SLOT_RE = re.compile(r"\{[^}]+\}")


def flatten_pieces(
    pieces: list[Piece],
    *,
    doc_id: str,
    family: str,
    split: str,
    label_initials: bool = False,
    metadata: dict | None = None,
) -> dict:
    """Flatten a list of `Piece`s into a verified JSONL-ready record with exact char offsets."""
    chunks: list[str] = []
    spans: list[dict] = []
    initials: list[dict] = []
    hard_negatives: list[dict] = []
    containers: list[dict] = []
    open_marks: list[tuple[str, int]] = []
    pos = 0

    for p in pieces:
        if p.mark:
            if p.mark.startswith("open:"):
                open_marks.append((p.mark[5:], pos))
            elif p.mark.startswith("close:"):
                label_m = p.mark[6:]
                if not open_marks or open_marks[-1][0] != label_m:
                    raise TemplateError(f"mismatched container mark {p.mark!r}")
                _, start_m = open_marks.pop()
                containers.append({"start": start_m, "end": pos, "label": label_m, "text": ""})
        t = p.text
        if not t:
            continue
        end = pos + len(t)
        chunks.append(t)
        if p.label == C.INITIAL_LABEL:
            initials.append({"start": pos, "end": end, "label": C.INITIAL_LABEL, "text": t})
            if label_initials:
                spans.append({"start": pos, "end": end, "label": p.label, "text": t, "neg": p.neg, "mark": p.mark})
        elif p.label is not None:
            if p.label not in C.LABELS:
                raise TemplateError(f"unknown span label {p.label!r}")
            spans.append({"start": pos, "end": end, "label": p.label, "text": t, "neg": p.neg, "mark": p.mark})
        elif p.neg is not None:
            hard_negatives.append({"start": pos, "end": end, "neg": p.neg, "text": t})
        pos = end

    if open_marks:
        raise TemplateError(f"unclosed container mark(s): {open_marks}")

    text = "".join(chunks)
    for ctr in containers:
        ctr["text"] = text[ctr["start"]:ctr["end"]]

    verify_sample_offsets(text, spans, initials, hard_negatives, containers)

    meta = dict(metadata or {})
    meta["hard_negatives"] = hard_negatives
    meta["containers"] = containers
    return {
        "doc_id": doc_id,
        "family": family,
        "split": split,
        "text": text,
        "spans": spans,
        "initials": initials,
        "metadata": meta,
    }


def verify_sample_offsets(
    text: str,
    spans: list[dict],
    initials: list[dict] | None = None,
    hard_negatives: list[dict] | None = None,
    containers: list[dict] | None = None,
) -> None:
    """Assert `text[s:e] == item['text']` and non-overlapping ordered flat spans."""
    n = len(text)
    prev_end = 0
    for sp in spans:
        s, e = sp["start"], sp["end"]
        if not (0 <= s < e <= n):
            raise AssertionError(f"span out of bounds: {sp} (len={n})")
        if s < prev_end:
            raise AssertionError(f"overlapping or unsorted spans: prev_end={prev_end}, span={sp}")
        if text[s:e] != sp["text"]:
            raise AssertionError(f"span text mismatch: {text[s:e]!r} != {sp['text']!r}")
        prev_end = e
    for lst in (initials or ()), (hard_negatives or ()), (containers or ()):
        for item in lst:
            s, e = item["start"], item["end"]
            if not (0 <= s <= e <= n) or text[s:e] != item["text"]:
                raise AssertionError(f"aux span mismatch: {item} vs {text[s:e]!r}")


def render_template(
    tmpl: Template,
    *,
    seed: int,
    bank: NameBank,
    split: str | None = None,
    doc_id: str | None = None,
    label_initials: bool = False,
    org_address_pii: bool | None = None,
    vars: dict | None = None,
) -> dict:
    """Render one `Template` into a verified sample record."""
    use_split = split or tmpl.split
    ctx = Ctx(seed=seed, bank=bank, split=use_split, family={"style": tmpl.style})
    if org_address_pii is not None:
        ctx.org_address_pii = org_address_pii
    if vars:
        ctx.vars.update(vars)
    pieces = eval_template(tmpl, ctx)
    did = doc_id or f"gen2_{use_split}_{tmpl.family}_{seed}"
    meta = {
        "seed": seed,
        "template_id": tmpl.id,
        "layout": tmpl.layout,
        "pii_free": tmpl.pii_free,
        "label_initials": label_initials,
        "org_address_pii": ctx.org_address_pii,
    }
    return flatten_pieces(
        pieces,
        doc_id=did,
        family=tmpl.family,
        split=use_split,
        label_initials=label_initials,
        metadata=meta,
    )


def render_sample(
    family: str,
    *,
    seed: int,
    bank: NameBank,
    split: str = "train",
    template_id: str | None = None,
    label_initials: bool = False,
    org_address_pii: bool | None = None,
    doc_id: str | None = None,
) -> dict:
    """Pick a template from `family`/`split` deterministically and render it."""
    from .families import get_templates

    tmpls = get_templates(family, split)
    if not tmpls:
        raise TemplateError(f"no templates for family={family!r}, split={split!r}")
    if template_id is not None:
        matches = [t for t in tmpls if t.id == template_id]
        if not matches:
            raise TemplateError(f"template_id {template_id!r} not found in {family}/{split}")
        tmpl = matches[0]
    else:
        tmpl = rng_for(seed, "pick_tmpl", family, split).choice(tmpls)
    return render_template(
        tmpl,
        seed=seed,
        bank=bank,
        split=split,
        doc_id=doc_id,
        label_initials=label_initials,
        org_address_pii=org_address_pii,
    )


def generate_corpus(
    *,
    seed: int,
    bank: NameBank,
    split: str = "train",
    n: int = 100,
    pii_free_frac: float = 0.20,
    label_initials: bool = False,
    org_address_pii: bool | None = None,
    noise_fn: Callable[[dict, int], dict] | None = None,
    noise_frac: float = 0.0,
) -> list[dict]:
    """Generate a balanced deterministic corpus of `n` documents with ~`pii_free_frac` PII-free pages."""
    from .families import CORE_FAMILIES

    rng = rng_for(seed, "corpus", split)
    n_free = round(n * pii_free_frac)
    n_pii = n - n_free
    plan = ["pii_free"] * n_free + [CORE_FAMILIES[i % len(CORE_FAMILIES)] for i in range(n_pii)]
    rng.shuffle(plan)

    noisy_indices: set[int] = set()
    if noise_fn is not None and noise_frac > 0:
        n_noisy = round(n * noise_frac)
        noisy_indices = set(rng.sample(range(n), k=min(n, n_noisy)))

    docs: list[dict] = []
    for idx, fam in enumerate(plan):
        doc_seed = rng_for(seed, "doc", split, idx).randrange(1 << 31)
        did = f"gen2_{split}_{idx:05d}"
        sample = render_sample(
            fam,
            seed=doc_seed,
            bank=bank,
            split=split,
            label_initials=label_initials,
            org_address_pii=org_address_pii,
            doc_id=did,
        )
        if idx in noisy_indices and noise_fn is not None:
            sample = noise_fn(sample, rng_for(seed, "noise", split, idx).randrange(1 << 31))
        docs.append(sample)
    return docs


# --------------------------------------------------------------------------- template n-gram disjointness
def template_ngrams(text: str, n: int = 8, strip_slots: bool = False) -> set[tuple[str, ...]]:
    """Extract word n-grams from a template string (directives removed; slots stripped or kept as token)."""
    clean = _TAG_RE.sub(" ", text)
    if strip_slots:
        clean = _SLOT_RE.sub(" ", clean)
    else:
        clean = _SLOT_RE.sub(" SLOT ", clean)
    toks = re.findall(r"[^\W_]+", az_lower(clean), re.U)
    if len(toks) < n:
        return set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def max_template_jaccard(
    train_tmpls: list[Template],
    test_tmpls: list[Template],
    n: int = 8,
    strip_slots: bool = False,
) -> tuple[float, tuple[str, str] | None]:
    """Maximum pairwise n-gram Jaccard between any train and any test template."""
    tr_grams = [(t.id, template_ngrams(t.text, n=n, strip_slots=strip_slots)) for t in train_tmpls]
    te_grams = [(t.id, template_ngrams(t.text, n=n, strip_slots=strip_slots)) for t in test_tmpls]
    best = 0.0
    pair: tuple[str, str] | None = None
    for tid_a, ga in tr_grams:
        for tid_b, gb in te_grams:
            j = _jaccard(ga, gb)
            if j > best:
                best = j
                pair = (tid_a, tid_b)
    return best, pair


def pooled_template_jaccard(
    train_tmpls: list[Template],
    test_tmpls: list[Template],
    n: int = 8,
    strip_slots: bool = False,
) -> float:
    """Pooled n-gram Jaccard between the union of train n-grams and union of test n-grams."""
    ga: set[tuple[str, ...]] = set()
    gb: set[tuple[str, ...]] = set()
    for t in train_tmpls:
        ga |= template_ngrams(t.text, n=n, strip_slots=strip_slots)
    for t in test_tmpls:
        gb |= template_ngrams(t.text, n=n, strip_slots=strip_slots)
    return _jaccard(ga, gb)
