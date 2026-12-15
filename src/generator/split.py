"""Deterministic seeding, stratified document split and template assignment."""
from __future__ import annotations

import hashlib
import random


def derive_seed(seed: int, *key) -> int:
    h = hashlib.sha256((str(seed) + ":" + ":".join(map(str, key))).encode()).digest()
    return int.from_bytes(h[:8], "big")


def rng_for(seed: int, *key) -> random.Random:
    return random.Random(derive_seed(seed, *key))


def assign_splits(ids_by_type: dict[str, list[str]], seed: int, dev_frac: float = 0.3) -> dict[str, str]:
    """Per doc_type: shuffle ids with a seeded rng, first round(dev_frac*n) become dev, the rest test."""
    out = {}
    for dt in sorted(ids_by_type):
        ids = sorted(ids_by_type[dt])
        rng_for(seed, "split", dt).shuffle(ids)
        n_dev = round(dev_frac * len(ids))
        if len(ids) >= 2:
            n_dev = min(max(n_dev, 1), len(ids) - 1)
        for i, d in enumerate(ids):
            out[d] = "dev" if i < n_dev else "test"
    return out


def assign_templates(ids_by_type: dict[str, list[str]], splits: dict[str, str], seed: int, template_ids) -> dict[str, str]:
    """Round-robin over a shuffled order inside each (doc_type, split) so that every split sees every template."""
    out = {}
    for dt in sorted(ids_by_type):
        tids = template_ids(dt)
        for sp in ("dev", "test"):
            ids = sorted(d for d in ids_by_type[dt] if splits[d] == sp)
            rng_for(seed, "tmpl", dt, sp).shuffle(ids)
            for i, d in enumerate(ids):
                out[d] = tids[i % len(tids)]
    return out
