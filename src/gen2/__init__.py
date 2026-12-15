"""gen2: text-level synthetic generator for Azerbaijani PII tagging (no rendering, no images).

Everything is deterministic from one integer seed. See docs/gen2_format.md for the template format.
"""
from .families import CORE_FAMILIES, FAMILIES
from .namebank import NameBank
from .noise import apply_noise
from .render import generate_corpus, render_sample, render_template
from .template import Template

GEN2_VERSION = "2.0.0"

__all__ = [
    "CORE_FAMILIES",
    "FAMILIES",
    "GEN2_VERSION",
    "NameBank",
    "Template",
    "apply_noise",
    "generate_corpus",
    "render_sample",
    "render_template",
]
