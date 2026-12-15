"""Build v2 leakage-free Azerbaijani PII training datasets (`train_v2.jsonl` & `train_gliner_v2.jsonl`).

Leaves frozen `data/gen2/{val,val_clean,test}.jsonl` untouched while fixing:
1. Rare-label starvation (`BANKACCOUNT`, `CREDITCARDNUMBER`, `TAXNUM`, `PASSPORTNUM`, `VEHICLEPLATE`, `DATE`).
2. `AZ`+8-digit legacy `PASSPORTNUM` coverage (train-only augmentation).
3. Case robustness (lowercase/ALL-CAPS 1:1 casing augmentation).
4. Real Azerbaijani `pii_free` hard negatives (empty wiki & `ORG`-only WikiANN prose, strictly NameBank-clean).
"""
from __future__ import annotations
import os

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.gen2.core import rng_for
from src.gen2.namebank import NameBank, az_lower, az_upper, normalize
from src.gen2.noise import apply_noise
from src.gen2.render import generate_corpus, render_sample, verify_sample_offsets
from src.pii_train.ext_localdoc import load_localdoc_extended

NOISE_PROFILES = ("light", "medium", "ocr", "homoglyph")
NOISE_WEIGHTS = (0.30, 0.35, 0.20, 0.15)
_TOKEN_RE = re.compile(r"[^\W\d_]+", re.U)
_BENIGN_LOWER_AZ = frozenset({"etibar", "azad"})
_PII_SIGNAL_RE = re.compile(r"[@]|(?:\+994)|\b(?:AZ\d{2}|AZE\d{6,}|FIN|FİN|VÖEN|IBAN)\b", re.U)
_BIRTH_RE = re.compile(r"(doğum|təvəllüd|anadan|birth|dob)", re.I | re.U)

RARE_GEN2_FAMILIES: list[tuple[str, int]] = [
    ("account_statement", 1200),
    ("filled_form", 700),
    ("insurance_policy", 500),
    ("invoice", 400),
    ("payment_order", 400),
    ("power_of_attorney", 400),
]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _noise_mixer(sample: dict, seed: int) -> dict:
    rng = rng_for(seed, "mix_profile_v2")
    prof = rng.choices(NOISE_PROFILES, weights=NOISE_WEIGHTS)[0]
    return apply_noise(sample, seed=seed, profile=prof)


def _count_leakage(rows: list[dict], bank: NameBank) -> int:
    hits = 0
    for r in rows:
        leaked = False
        for sp in r.get("spans", ()):
            if sp["label"] in ("GIVENNAME", "SURNAME", "PATRONYMIC", "CITY", "STREET"):
                for tok in _TOKEN_RE.findall(sp.get("text") or r["text"][sp["start"] : sp["end"]]):
                    if normalize(tok) in bank.forbidden or az_lower(tok) in bank.forbidden:
                        leaked = True
                        break
            if leaked:
                break
        if not leaked:
            for tok in _TOKEN_RE.findall(r["text"]):
                ntok = normalize(tok)
                if ntok in _BENIGN_LOWER_AZ and tok.islower():
                    continue
                if ntok in bank.forbidden or az_lower(tok) in bank.forbidden:
                    leaked = True
                    break
        if leaked:
            hits += 1
    return hits


def _summarize(rows: list[dict]) -> dict:
    labels: Counter = Counter()
    families: Counter = Counter()
    pii_free = 0
    noisy = 0
    for r in rows:
        families[r.get("family", "unknown")] += 1
        if not r.get("spans"):
            pii_free += 1
        if "noise" in r.get("metadata", {}):
            noisy += 1
        for sp in r.get("spans", ()):
            labels[sp["label"]] += 1
    return {
        "docs": len(rows),
        "pii_free_docs": pii_free,
        "noisy_docs": noisy,
        "total_spans": sum(labels.values()),
        "labels": dict(sorted(labels.items())),
        "families": dict(sorted(families.items())),
    }


def _recompute_case_record(rec: dict, *, upper: bool, new_id: str) -> dict | None:
    text = rec["text"]
    conv = az_upper(text) if upper else az_lower(text)
    if len(conv) != len(text):
        return None
    spans = [
        {**sp, "text": conv[sp["start"] : sp["end"]]}
        for sp in rec.get("spans", ())
    ]
    initials = [
        {**ini, "text": conv[ini["start"] : ini["end"]]}
        for ini in rec.get("initials", ())
    ]
    meta = dict(rec.get("metadata", {}))
    meta["case_aug"] = "upper" if upper else "lower"
    meta["hard_negatives"] = [
        {**hn, "text": conv[hn["start"] : hn["end"]]}
        for hn in meta.get("hard_negatives", ())
    ]
    meta["containers"] = [
        {**ct, "text": conv[ct["start"] : ct["end"]]}
        for ct in meta.get("containers", ())
    ]
    verify_sample_offsets(conv, spans, initials, meta["hard_negatives"], meta["containers"])
    return {
        "doc_id": new_id,
        "family": f"{rec.get('family', 'gen2')}_caseaug",
        "split": "train",
        "text": conv,
        "spans": spans,
        "initials": initials,
        "metadata": meta,
    }


def _rewrite_az_passport(rec: dict, rng: random.Random) -> dict:
    """Replace first `PASSPORTNUM` span with `AZ` + 8 digits (or lowercase/spaced) shifting subsequent offsets."""
    spans = list(rec.get("spans", ()))
    target_idx = next((i for i, sp in enumerate(spans) if sp["label"] == "PASSPORTNUM"), None)
    if target_idx is None:
        return rec
    sp = spans[target_idx]
    digits8 = "".join(rng.choice("0123456789") for _ in range(8))
    new_val = ("AZ " + digits8) if rng.random() < 0.2 else ("AZ" + digits8)
    s, e = sp["start"], sp["end"]
    delta = len(new_val) - (e - s)
    text = rec["text"][:s] + new_val + rec["text"][e:]

    def _shift_list(items: list[dict], update_target: bool = False) -> list[dict]:
        out = []
        for idx, it in enumerate(items):
            is_, ie_ = it["start"], it["end"]
            if update_target and idx == target_idx:
                out.append({**it, "end": s + len(new_val), "text": new_val})
            elif is_ >= e:
                ns, ne = is_ + delta, ie_ + delta
                out.append({**it, "start": ns, "end": ne, "text": text[ns:ne]})
            elif ie_ <= s:
                out.append(dict(it))
            else:
                ns = is_
                ne = max(ns, ie_ + delta)
                out.append({**it, "start": ns, "end": ne, "text": text[ns:ne]})
        return out

    new_spans = _shift_list(spans, update_target=True)
    new_inits = _shift_list(list(rec.get("initials", ())))
    meta = dict(rec.get("metadata", {}))
    meta["passport_az_aug"] = True
    meta["hard_negatives"] = _shift_list(list(meta.get("hard_negatives", ())))
    meta["containers"] = _shift_list(list(meta.get("containers", ())))
    verify_sample_offsets(text, new_spans, new_inits, meta["hard_negatives"], meta["containers"])
    return {**rec, "text": text, "spans": new_spans, "initials": new_inits, "metadata": meta}


def _select_targeted_localdoc(
    ext_all: list[dict],
    *,
    max_total: int,
    seed: int,
) -> list[dict]:
    """Select clean LocalDoc rows prioritizing weak/rare labels (`TAXNUM`, `CREDITCARDNUMBER`, `PASSPORTNUM`, `DATE`)."""
    rng = random.Random(seed)
    chosen_ids: set[str] = set()
    chosen: list[dict] = []

    def _take_where(pred, cap: int) -> None:
        pool = [r for r in ext_all if r["doc_id"] not in chosen_ids and pred(r)]
        rng.shuffle(pool)
        take = pool[:cap]
        chosen.extend(take)
        chosen_ids.update(r["doc_id"] for r in take)

    _take_where(lambda r: any(sp["label"] == "DATE" for sp in r["spans"]), 600)
    _take_where(lambda r: any(sp["label"] == "TAXNUM" for sp in r["spans"]), 3500)
    _take_where(lambda r: any(sp["label"] == "CREDITCARDNUMBER" for sp in r["spans"]), 3000)
    _take_where(lambda r: any(sp["label"] == "PASSPORTNUM" for sp in r["spans"]), 3000)
    _take_where(lambda r: len(r["spans"]) == 0, 2000)

    rem_need = max(0, max_total - len(chosen))
    if rem_need > 0:
        by_src: dict[str, list[dict]] = {}
        for r in ext_all:
            if r["doc_id"] in chosen_ids:
                continue
            by_src.setdefault(r["metadata"]["source"], []).append(r)
        srcs = sorted(by_src)
        per_src = max(1, rem_need // max(1, len(srcs)))
        leftover: list[dict] = []
        for s in srcs:
            grp = by_src[s]
            rng.shuffle(grp)
            chosen.extend(grp[:per_src])
            chosen_ids.update(r["doc_id"] for r in grp[:per_src])
            leftover.extend(grp[per_src:])
        still = max(0, max_total - len(chosen))
        if still > 0 and leftover:
            rng.shuffle(leftover)
            chosen.extend(leftover[:still])

    return chosen[:max_total]


def _clean_wiki_spacing(text: str) -> str:
    t = re.sub(r"''+|``+", '"', text)
    t = re.sub(r"\s+([,.;:!?%)\]])", r"\1", t)
    t = re.sub(r"([(\[])\s+", r"\1", t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    return t


def _load_real_az_negatives(
    *,
    bank: NameBank,
    forbidden_texts: set[str],
    neg_pool_path: Path,
    wikiann_path: Path,
    max_neg_pool: int = 2000,
    max_wikiann_org: int = 800,
    seed: int = 2027,
) -> list[dict]:
    rng = random.Random(seed)
    out: list[dict] = []
    seen: set[str] = set(forbidden_texts)

    def _is_clean(t: str) -> bool:
        if len(t) < 25 or t in seen:
            return False
        if _PII_SIGNAL_RE.search(t) or _BIRTH_RE.search(t):
            return False
        for tok in _TOKEN_RE.findall(t):
            nt = normalize(tok)
            if nt in _BENIGN_LOWER_AZ and tok.islower():
                continue
            if nt in bank.forbidden or az_lower(tok) in bank.forbidden:
                return False
        return True

    if neg_pool_path.is_file():
        cands: list[dict] = []
        for idx, row in enumerate(_read_jsonl(neg_pool_path)):
            if len(row.get("tokens", ())) < 8:
                continue
            txt = _clean_wiki_spacing(" ".join(row["tokens"]))
            if _is_clean(txt):
                seen.add(txt)
                cands.append(
                    {
                        "doc_id": f"real_neg_{idx:05d}",
                        "family": "real_az_pii_free",
                        "split": "train",
                        "text": txt,
                        "spans": [],
                        "initials": [],
                        "metadata": {"source": "az_negatives_pool", "pii_free": True},
                    }
                )
        rng.shuffle(cands)
        out.extend(cands[:max_neg_pool])

    if wikiann_path.is_file():
        org_cands: list[dict] = []
        for idx, row in enumerate(_read_jsonl(wikiann_path)):
            tags = row.get("tags", ())
            labs = {t.split("-")[-1] for t in tags if t != "O"}
            if labs != {"ORG"} or len(row.get("tokens", ())) < 8:
                continue
            txt = _clean_wiki_spacing(" ".join(row["tokens"]))
            if re.search(r"\b\d{4}\b", txt):
                continue
            if _is_clean(txt):
                seen.add(txt)
                org_cands.append(
                    {
                        "doc_id": f"real_org_neg_{idx:05d}",
                        "family": "real_az_org_pii_free",
                        "split": "train",
                        "text": txt,
                        "spans": [],
                        "initials": [],
                        "metadata": {"source": "wikiann_org_only", "pii_free": True},
                    }
                )
        rng.shuffle(org_cands)
        out.extend(org_cands[:max_wikiann_org])

    return out


def build_v2_datasets(
    *,
    out_dir: Path = ROOT / "data" / "gen2_v2",
    gen2_dir: Path = ROOT / "data" / "gen2",
    ext_parquet: Path = ROOT / "data" / "external" / "localdoc_extended" / "data" / "train-00000-of-00001.parquet",
    neg_pool_path: Path | None = None,
    wikiann_path: Path | None = None,
    seed: int = 20271210,
) -> dict:
    neg_pool_path = neg_pool_path or (Path(os.environ["AZ_NEGATIVES_POOL"]) if os.environ.get("AZ_NEGATIVES_POOL") else None)
    wikiann_path = wikiann_path or (Path(os.environ["AZ_WIKIANN_TRAIN"]) if os.environ.get("AZ_WIKIANN_TRAIN") else None)
    if neg_pool_path is None or wikiann_path is None:
        raise SystemExit("set AZ_NEGATIVES_POOL and AZ_WIKIANN_TRAIN (or pass --neg-pool / --wikiann) to the local "
                         "negatives pool and WikiANN-az train JSONL files (not distributed)")
    bank = NameBank()
    rng = random.Random(seed)

    # 1. Base clean gen2 train corpus (exact v1 pool-B 85% train atoms, pre-noise)
    base_clean = generate_corpus(seed=20261209, bank=bank, split="train", n=10000, pii_free_frac=0.20)

    # 2. Targeted rare-label synthetic docs (+3,600) with train-only AZ passport augmentation
    rare_clean: list[dict] = []
    idx_counter = 0
    for fam, cnt in RARE_GEN2_FAMILIES:
        for k in range(cnt):
            s = 202700000 + idx_counter * 17 + k
            rec = render_sample(
                fam,
                seed=s,
                bank=bank,
                split="train",
                doc_id=f"gen2v2_rare_{fam}_{idx_counter:05d}",
            )
            if fam in ("filled_form", "insurance_policy", "power_of_attorney") and rng.random() < 0.35:
                rec = _rewrite_az_passport(rec, rng)
            rare_clean.append(rec)
            idx_counter += 1

    # 3. Length-preserving casing augmentation (+2,400 from clean base_clean)
    case_clean: list[dict] = []
    case_src = rng.sample(base_clean, k=min(len(base_clean), 2400))
    for i, rec in enumerate(case_src):
        if not rec["spans"]:
            continue
        crec = _recompute_case_record(rec, upper=(i % 5 >= 3), new_id=f"gen2v2_case_{i:05d}")
        if crec is not None:
            case_clean.append(crec)

    # Combine & verify 100% zero leakage BEFORE applying character noise
    val_texts = {r["text"] for r in _read_jsonl(gen2_dir / "val_clean.jsonl")}
    val_texts |= {r["text"] for r in _read_jsonl(gen2_dir / "val.jsonl")}

    real_negs = _load_real_az_negatives(
        bank=bank,
        forbidden_texts=val_texts,
        neg_pool_path=neg_pool_path,
        wikiann_path=wikiann_path,
        max_neg_pool=2000,
        max_wikiann_org=800,
        seed=seed + 1,
    )

    ext_all, _ = load_localdoc_extended(ext_parquet, bank=bank, max_rows=0, seed=seed)
    ext_20k = _select_targeted_localdoc(ext_all, max_total=20000, seed=seed + 2)
    ext_5k = _select_targeted_localdoc(ext_all, max_total=5000, seed=seed + 3)

    pre_noise_all = base_clean + rare_clean + case_clean + ext_20k + real_negs
    leak_hits = _count_leakage(pre_noise_all, bank)
    assert leak_hits == 0, f"Leakage violations detected pre-noise: {leak_hits}"

    # Apply seeded noise to 25% of synthetic gen2 docs (leave ext & real_negs un-noised cleanly)
    def _apply_25pct_noise(docs: list[dict], tag: str) -> list[dict]:
        n_noisy = round(len(docs) * 0.25)
        nrng = rng_for(seed, "noise_v2", tag)
        noisy_idx = set(nrng.sample(range(len(docs)), k=min(len(docs), n_noisy)))
        return [
            _noise_mixer(d, rng_for(seed, "noise_doc_v2", tag, i).randrange(1 << 31)) if i in noisy_idx else d
            for i, d in enumerate(docs)
        ]

    base_train = _read_jsonl(gen2_dir / "train.jsonl")  # exact canonical gen2 train split
    rare_noisy = _apply_25pct_noise(rare_clean, "rare")
    case_noisy = _apply_25pct_noise(case_clean, "case")

    train_v2 = base_train + rare_noisy + case_noisy + ext_20k + real_negs
    random.Random(seed + 10).shuffle(train_v2)

    # Focused GLiNER v2 mix (~18.5k docs, high rare-label + high real-negative density -> ~55 min T4 fine-tune)
    base_sub = random.Random(seed + 11).sample(base_train, k=7000)
    case_sub = random.Random(seed + 12).sample(case_noisy, k=min(1200, len(case_noisy)))
    train_gliner_v2 = base_sub + rare_noisy + case_sub + ext_5k + real_negs
    random.Random(seed + 13).shuffle(train_gliner_v2)

    # Keep exact val files side-by-side for packaging convenience
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "train_v2.jsonl", train_v2)
    _write_jsonl(out_dir / "train_gliner_v2.jsonl", train_gliner_v2)

    stats = {
        "seed": seed,
        "leakage_violations_pre_noise": leak_hits,
        "real_negatives_count": len(real_negs),
        "train_v2": _summarize(train_v2),
        "train_gliner_v2": _summarize(train_gliner_v2),
    }
    (out_dir / "dataset_v2_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "gen2_v2"))
    ap.add_argument("--neg-pool", default=None, help="negatives pool JSONL (default: $AZ_NEGATIVES_POOL)")
    ap.add_argument("--wikiann", default=None, help="WikiANN-az train JSONL (default: $AZ_WIKIANN_TRAIN)")
    args = ap.parse_args()
    stats = build_v2_datasets(out_dir=Path(args.out_dir),
                              neg_pool_path=Path(args.neg_pool) if args.neg_pool else None,
                              wikiann_path=Path(args.wikiann) if args.wikiann else None)
    print("train_v2:", stats["train_v2"]["docs"], "docs,", stats["train_v2"]["total_spans"], "spans, pii_free:", stats["train_v2"]["pii_free_docs"])
    print("train_v2 labels:", json.dumps(stats["train_v2"]["labels"]))
    print("train_gliner_v2:", stats["train_gliner_v2"]["docs"], "docs,", stats["train_gliner_v2"]["total_spans"], "spans, pii_free:", stats["train_gliner_v2"]["pii_free_docs"])
    print("train_gliner_v2 labels:", json.dumps(stats["train_gliner_v2"]["labels"]))
    print("leakage_violations_pre_noise:", stats["leakage_violations_pre_noise"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
