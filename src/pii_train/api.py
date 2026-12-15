"""Production masking API and CLI: `load_redactor`, `mask_spans`, `mask`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..redact.base import Redactor, Span, validate_spans
from .bio import resolve_overlapping_spans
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


def mask_spans(
    text: str,
    spans: list[Span],
    *,
    style: str = "tag",
    mask_char: str = "*",
) -> str:
    """Replace detected spans in `text` using `style='tag'` (`[LABEL]`) or `style='redact'` (`***`)."""
    if style not in ("tag", "redact"):
        raise ValueError(f"unknown mask style {style!r}")
    if not spans:
        return text
    validate_spans(text, spans)
    clean = resolve_overlapping_spans(list(spans))
    parts: list[str] = []
    cur = 0
    for sp in clean:
        if sp.start < cur:
            continue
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
    ap = argparse.ArgumentParser(description="Mask Azerbaijani PII in text using a trained az-rag model.")
    ap.add_argument("--model", required=True, help="Path to trained model directory")
    ap.add_argument("--kind", default="auto", choices=("auto", "token", "gliner"))
    ap.add_argument("--text", default=None, help="Input text (reads stdin if omitted)")
    ap.add_argument("--style", default="tag", choices=("tag", "redact"))
    ap.add_argument("--min-prob", type=float, default=0.5)
    ap.add_argument("--include-initials", action="store_true")
    ap.add_argument("--no-homoglyph-fold", action="store_true")
    ap.add_argument("--json", action="store_true", help="Print JSON with spans")
    args = ap.parse_args(argv)

    text = args.text if args.text is not None else sys.stdin.read()
    kw = {
        "include_initials": args.include_initials,
        "homoglyph_fold": not args.no_homoglyph_fold,
    }
    if args.kind == "gliner" or (args.kind == "auto" and (Path(args.model) / "gliner_config.json").exists()):
        kw["threshold"] = args.min_prob
    else:
        kw["min_prob"] = args.min_prob

    red = load_redactor(args.model, kind=args.kind, **kw)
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
