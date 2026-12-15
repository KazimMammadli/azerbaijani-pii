"""Document-level bootstrap for ratio metrics.

Every headline rate is a ratio of two counts summed over documents (e.g. pages with a leak / pages at risk). One bootstrap
resample draws the same number of documents with replacement from the evaluated documents and recomputes the ratio from
the per-document counts. The 1000 resamples use one fixed seed, and ONE index matrix is shared by every system, condition
and metric of a run, so two systems evaluated on the same documents are resampled identically: the paired difference
is the difference of the two ratios inside each resample (a paired bootstrap), reported with its percentile CI.
"""
from __future__ import annotations

import numpy as np

N_BOOT = 1000
SEED = 20261204
ALPHA = 0.05


def boot_indices(n_docs: int, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n_docs, size=(n_boot, n_docs))


def _ratio(num: np.ndarray, den: np.ndarray, idx: np.ndarray | None = None):
    if idx is None:
        d = den.sum()
        return float("nan") if d == 0 else num.sum() / d
    n, d = num[idx].sum(1).astype(float), den[idx].sum(1).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(d > 0, n / d, np.nan)


def ratio_ci(num, den, idx):
    """(point, lo, hi, denominator) of sum(num)/sum(den) with a percentile bootstrap CI over documents."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    p = _ratio(num, den)
    b = _ratio(num, den, idx)
    if np.all(np.isnan(b)):
        return p, float("nan"), float("nan"), int(den.sum())
    lo, hi = np.nanpercentile(b, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    return p, float(lo), float(hi), int(den.sum())


def paired_diff_ci(num1, den1, num2, den2, idx):
    """(difference r1 - r2, lo, hi) with a paired bootstrap over documents (same resamples for both)."""
    n1, d1, n2, d2 = (np.asarray(x, float) for x in (num1, den1, num2, den2))
    diff = _ratio(n1, d1) - _ratio(n2, d2)
    b = _ratio(n1, d1, idx) - _ratio(n2, d2, idx)
    if np.all(np.isnan(b)):
        return diff, float("nan"), float("nan")
    lo, hi = np.nanpercentile(b, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    return float(diff), float(lo), float(hi)


def fmt_rate(p, lo, hi, digits: int = 1) -> str:
    if p != p:
        return "n/a"
    return f"{100 * p:.{digits}f}% [{100 * lo:.{digits}f}, {100 * hi:.{digits}f}]"


def fmt_diff(d, lo, hi, digits: int = 1, mark: str = "\u2020") -> str:
    """mark = the symbol appended when the CI excludes 0 (empty string: never mark)."""
    if d != d:
        return "n/a"
    sig = mark if (mark and (lo > 0 or hi < 0)) else ""
    return f"{100 * d:+.{digits}f} pp [{100 * lo:+.{digits}f}, {100 * hi:+.{digits}f}]{sig}"


def n_dropped(num, den, idx) -> int:
    """Number of bootstrap resamples in which the ratio is undefined (zero denominator); ratio_ci ignores them."""
    d = np.asarray(den, float)[idx].sum(1)
    return int((d <= 0).sum())


def linear_ci(terms, idx):
    """Paired bootstrap of sum(sign * ratio_i): terms = [(sign, num, den)]. Returns (value, lo, hi); resamples in which any ratio is
    undefined are ignored (nanpercentile), as in ratio_ci."""
    pt = sum(sg * _ratio(np.asarray(n, float), np.asarray(d, float)) for sg, n, d in terms)
    b = sum(sg * _ratio(np.asarray(n, float), np.asarray(d, float), idx) for sg, n, d in terms)
    if np.all(np.isnan(b)):
        return float(pt), float("nan"), float("nan")
    lo, hi = np.nanpercentile(b, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    return float(pt), float(lo), float(hi)
