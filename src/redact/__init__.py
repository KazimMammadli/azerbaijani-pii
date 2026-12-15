"""Redactors (Addim 4). `build(names)` returns {name: Redactor}; R3/R4 need the v4 weights (GPU if available)."""
from __future__ import annotations

from .base import R0, Redactor, Span, union_intervals, validate_spans
from .compose import Homoglyph, Memo, Union
from .homoglyph import fold_homoglyphs
from .oracle import OracleRedactor
from .rules import RuleRedactor

ALL_NAMES = ["R0", "R1", "R1h", "R1l", "R1np", "R1hnp", "R3", "R3h", "R4", "R4h", "R4np", "R4hnp", "R_oracle",
             "R2", "R2h", "R2R1np", "R2R4np",
             "R_v2", "R_v3", "R_v3pp", "R_v2R1np", "R_v3R1np", "Z1", "Z1d", "Z1az", "Z1R1np"]
AZNER_NAMES = ("R2", "R2h", "R2R1np", "R2R4np")      # need the az-ner checkpoint (AZ_NER_MODEL_DIR or `azner_model_dir`)
LOCALDOC_NAMES = ("R_v2", "R_v3", "R_v3pp", "R_v2R1np", "R_v3R1np")   # need the cached LocalDoc v2 / v3 weights (v3pp also v4's code)
ZEROSHOT_NAMES = ("Z1", "Z1d", "Z1az", "Z1R1np")     # need the `gliner` package and the cached urchade/gliner_multi-v2.1


def build(names, device: str | None = None, azner_model_dir: str | None = None) -> dict[str, Redactor]:
    """Instantiate the requested redactors, sharing the model and memoising the model runs between R3/R4 variants.

    R2 = az-ner PER spans only; R2h = the same on homoglyph-folded text; R2R1np = R2 + R1np; R2R4np = R2 + R3 + R1np.
    R_v2 / R_v3 = LocalDoc v2 / v3 as their cards document them; R_v3pp = v3 weights with v4's post-processing;
    Z1 / Z1d / Z1az = GLiNER zero-shot with prompt variant 1 / 2 / 3 at score 0.5; R_v2R1np, R_v3R1np, Z1R1np = model + R1np."""
    names = list(names)
    unknown = [n for n in names if n not in ALL_NAMES]
    if unknown:
        raise ValueError(f"unknown redactors {unknown}; known: {ALL_NAMES}")
    need_v4 = any(n in names for n in ("R3", "R3h", "R4", "R4h", "R4np", "R4hnp", "R2R4np"))
    need_azner = any(n in names for n in AZNER_NAMES)
    need_ld = any(n in names for n in LOCALDOC_NAMES)
    need_z = any(n in names for n in ZEROSHOT_NAMES)
    r1 = Memo(RuleRedactor(strict=True))
    r1h = Memo(Homoglyph(r1, "R1h"))
    r1np = Memo(RuleRedactor(strict=True, passport=False))      # no passport rule (that rule is a spec oracle)
    r1hnp = Memo(Homoglyph(r1np, "R1hnp"))
    r3 = r3h = None
    if need_v4:
        from .v4 import V4Redactor
        r3 = Memo(V4Redactor(device))
        r3h = Memo(Homoglyph(r3, "R3h"))
    r2 = r2h = None
    if need_azner:
        from .azner import AzNerRedactor
        r2 = Memo(AzNerRedactor(model_dir=azner_model_dir, device=device))
        r2h = Memo(Homoglyph(r2, "R2h"))
    ld: dict[str, Redactor] = {}
    if need_ld:
        from . import localdoc
        if any(n in names for n in ("R_v2", "R_v2R1np")):
            ld["R_v2"] = Memo(localdoc.v2_redactor(device=device))
        if any(n in names for n in ("R_v3", "R_v3R1np")):
            ld["R_v3"] = Memo(localdoc.v3_redactor(device=device))
        if "R_v3pp" in names:
            ld["R_v3pp"] = Memo(localdoc.V3ppRedactor(device=device))
    zs: dict[str, Redactor] = {}
    if need_z:
        from . import zeroshot
        runner = zeroshot.GlinerRunner(device=device)
        for nm, var in (("Z1", "v1"), ("Z1d", "v2"), ("Z1az", "v3")):
            if nm in names or (nm == "Z1" and "Z1R1np" in names):
                zs[nm] = Memo(zeroshot.GlinerRedactor(runner, var, 0.5, nm))
    table: dict[str, Redactor] = {
        "R0": R0(), "R1": r1, "R1h": r1h, "R1l": Memo(RuleRedactor(strict=False)), "R1np": r1np, "R1hnp": r1hnp,
        "R_oracle": OracleRedactor(),
    }
    if need_v4:
        table.update({"R3": r3, "R3h": r3h, "R4": Union([r3, r1], "R4"), "R4h": Union([r3h, r1h], "R4h"),
                      "R4np": Union([r3, r1np], "R4np"), "R4hnp": Union([r3h, r1hnp], "R4hnp")})
    if need_azner:
        table.update({"R2": r2, "R2h": r2h, "R2R1np": Union([r2, r1np], "R2R1np")})
        if need_v4:
            table["R2R4np"] = Union([r2, r3, r1np], "R2R4np")
    table.update(ld)
    table.update(zs)
    for union, part in (("R_v2R1np", "R_v2"), ("R_v3R1np", "R_v3"), ("Z1R1np", "Z1")):
        if union in names:
            table[union] = Union([table[part], r1np], union)
    out = {}
    for n in names:
        r = table[n]
        r.name = n
        out[n] = r
    return out
