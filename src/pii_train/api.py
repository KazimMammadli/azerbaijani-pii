"""Masking API and CLI: `load_v8`, `load_redactor`, `load_primary`, `mask_spans`, `mask`.

The current system is `load_v8(model_dir)`: one mDeBERTa token classifier with the thresholds of
`configs/pii_system_v8.json`, wrapped by the rule layer. `load_primary(model_dir, thresholds)` is the earlier GLiNER
system. `rules_only()` runs the rule layer's identifier and contact rules without any model.
This API runs the PyTorch checkpoint; the ONNX Runtime export and its benchmark are in
`scripts/14_export_onnx.py`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..redact.base import R0, Redactor, Span, extend_to_word_end, validate_spans
from ..redact.postproc import R1NoDateRedactor, StructuralPostProcessor
from .redactor import PiiGlinerRedactor, PiiTokenRedactor


def load_redactor(model_dir: str | Path, *, kind: str = "auto", **kwargs) -> Redactor:
    """Load a `PiiTokenRedactor` or `PiiGlinerRedactor` from a saved checkpoint directory."""
    p = Path(model_dir)
    if kind == "auto":
        if (p / "gliner_config.json").exists():
            kind = "gliner"
        else:
            kind = "token"
    if kind == "gliner":
        return PiiGlinerRedactor(p, **kwargs)
    if kind == "token":
        return PiiTokenRedactor(p, **kwargs)
    raise ValueError(f"unknown redactor kind {kind!r}")


class ThresholdedRedactor(Redactor):
    """Keep the spans of `inner` whose score reaches the threshold of their label (`default` for other labels)."""

    def __init__(self, inner: Redactor, label_thresholds: dict[str, float], default: float = 0.4):
        self.inner = inner
        self.th = dict(label_thresholds)
        self.default = default
        self.name = f"{getattr(inner, 'name', 'model')}_tuned"

    def _keep(self, spans: list[Span]) -> list[Span]:
        return [s for s in spans if s.score >= self.th.get(s.label, self.default)]

    def redact(self, text: str) -> list[Span]:
        return self._keep(self.inner.redact(text))

    def redact_many(self, texts: list[str]) -> list[list[Span]]:
        return [self._keep(sp) for sp in self.inner.redact_many(texts)]


def read_thresholds(path: str | Path) -> tuple[dict[str, float], float]:
    """Read a per-label threshold file (`{"default": x, "label_thresholds": {LABEL: x}}`)."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: float(v) for k, v in d["label_thresholds"].items()}, float(d.get("default", 0.4))


def load_primary(model_dir: str | Path, thresholds: str | Path | None = None, *, postproc: bool = True,
                 base_threshold: float = 0.20, **kwargs) -> Redactor:
    """The full system (model + rule layer): GLiNER (`model_dir`) with per-label thresholds and the rule layer.

    The model runs at `base_threshold` (0.20, as in the v5 evaluation), then each label is filtered at its own
    threshold."""
    red: Redactor
    if thresholds is not None:
        th, default = read_thresholds(thresholds)
        base = min([base_threshold, default, *th.values()])
        red = ThresholdedRedactor(load_redactor(model_dir, kind="gliner", threshold=base, **kwargs), th, default)
    else:
        red = load_redactor(model_dir, kind="gliner", **kwargs)
    return StructuralPostProcessor(red, "primary") if postproc else red


V8_CONFIG = Path(__file__).resolve().parents[2] / "configs/pii_system_v8.json"


def load_v8(model_dir: str | Path, config: str | Path = V8_CONFIG, **kwargs) -> Redactor:
    """The current system: one token classifier (`model_dir`) and the rule layer, set up by `config`."""
    cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    model = load_redactor(model_dir, kind="token", pii_thresholds=cfg["pii_thresholds"], **kwargs)
    return StructuralPostProcessor(model, "v8", gate_ids=True, use_streets=True, use_cities=True)


def rules_only() -> Redactor:
    """Identifier and contact rules of the rule layer (e-mail, IBAN, card, phone, ID, tax number, FIN), no model.

    Person names, addresses and dates need the model; this is a weight-free demonstration of the rule layer."""
    return StructuralPostProcessor(R0(), "rules_only")


def mask_spans(
    text: str,
    spans: list[Span],
    *,
    style: str = "tag",
    mask_char: str = "*",
    whole_words: bool = True,
) -> str:
    """Replace detected spans in `text` using `style='tag'` (`[LABEL]`) or `style='redact'` (`***`).

    With `whole_words=True` name and place spans are stretched over a trailing case suffix before masking.
    Overlapping spans are masked as their union, so nothing a lower-scoring span covers stays visible; the merged
    region takes the label of its highest-scoring span.
    """
    if style not in ("tag", "redact"):
        raise ValueError(f"unknown mask style {style!r}")
    if not spans:
        return text
    validate_spans(text, spans)
    if whole_words:
        spans = extend_to_word_end(text, spans)
    clean: list[Span] = []
    for sp in sorted(spans, key=lambda s: (s.start, -s.end)):
        if clean and sp.start < clean[-1].end:
            top = max(clean[-1], sp, key=lambda s: s.score)
            clean[-1] = Span(clean[-1].start, max(clean[-1].end, sp.end), top.label, top.score)
        else:
            clean.append(sp)
    parts: list[str] = []
    cur = 0
    for sp in clean:
        parts.append(text[cur : sp.start])
        if style == "tag":
            parts.append(f"[{sp.label}]")
        else:
            parts.append(mask_char * (sp.end - sp.start))
        cur = sp.end
    parts.append(text[cur:])
    return "".join(parts)


def mask(
    text: str,
    redactor: Redactor | None = None,
    *,
    model_dir: str | Path | None = None,
    style: str = "tag",
    mask_char: str = "*",
    return_spans: bool = False,
    **kwargs,
):
    """Detect and mask PII in `text`. Returns `masked_text`, or `(masked_text, spans)` if `return_spans=True`."""
    if redactor is None:
        if model_dir is None:
            raise ValueError("either `redactor` or `model_dir` must be provided")
        redactor = load_redactor(model_dir, **kwargs)
    spans = redactor.redact(text)
    masked = mask_spans(text, spans, style=style, mask_char=mask_char)
    return (masked, spans) if return_spans else masked


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Mask Azerbaijani PII in text.")
    ap.add_argument("--model", default=None, help="Path to a trained model directory (omit with --rules-only)")
    ap.add_argument("--v8", action="store_true", help="The current system: token classifier + rule layer with configs/pii_system_v8.json")
    ap.add_argument("--thresholds", default=None, help="Per-label threshold JSON (GLiNER); enables the full system (model + rule layer)")
    ap.add_argument("--postproc", action="store_true", help="Wrap the model with the rule layer")
    ap.add_argument("--rules-only", action="store_true", help="No model: identifier and contact rules only")
    ap.add_argument("--kind", default="auto", choices=("auto", "token", "gliner"),
                    help="Model type: token (token-classification checkpoint), gliner, or auto (gliner if the directory has gliner_config.json, else token)")
    ap.add_argument("--text", default=None, help="Input text (reads stdin if omitted)")
    ap.add_argument("--style", default="tag", choices=("tag", "redact"),
                    help="Masking style: tag replaces a span with [LABEL], redact replaces it with asterisks")
    ap.add_argument("--min-prob", type=float, default=0.5,
                    help="Minimum model score for a span to be kept (GLiNER threshold or token-model probability; default 0.5)")
    ap.add_argument("--include-initials", action="store_true",
                    help="Also mask initials (single-letter name abbreviations), which are skipped by default")
    ap.add_argument("--no-homoglyph-fold", action="store_true",
                    help="Do not fold look-alike characters (e.g. Cyrillic letters inside Latin words) before running the model")
    ap.add_argument("--json", action="store_true", help="Print JSON with spans")
    args = ap.parse_args(argv)

    text = args.text if args.text is not None else sys.stdin.read()
    kw = {
        "include_initials": args.include_initials,
        "homoglyph_fold": not args.no_homoglyph_fold,
    }
    if args.thresholds is not None or args.kind == "gliner" or (
        args.kind == "auto" and args.model is not None and (Path(args.model) / "gliner_config.json").exists()
    ):
        kw["threshold"] = args.min_prob
    else:
        kw["min_prob"] = args.min_prob

    if args.rules_only:
        red = rules_only()
    elif args.model is None:
        ap.error("--model is required unless --rules-only is given")
    elif args.v8:
        red = load_v8(args.model, homoglyph_fold=not args.no_homoglyph_fold)
    elif args.thresholds is not None:
        kw.pop("threshold", None)
        red = load_primary(args.model, args.thresholds, postproc=args.postproc, **kw)
    else:
        red = load_redactor(args.model, kind=args.kind, **kw)
        if args.postproc:
            red = StructuralPostProcessor(red, "postproc")
    masked, spans = mask(text, redactor=red, style=args.style, return_spans=True)
    if args.json:
        payload = {
            "text": text,
            "masked_text": masked,
            "spans": [
                {"start": s.start, "end": s.end, "label": s.label, "score": round(s.score, 4), "text": text[s.start:s.end]}
                for s in spans
            ],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(masked)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
