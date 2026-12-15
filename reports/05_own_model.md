# 05 Full-Label Azerbaijani PII Model Report (`az-pii-gliner` & `az-pii-xlmr`)

> **Historical report (second training round).** Its licence and release plans are superseded: the code is under PolyForm Noncommercial 1.0.0 (see [`LICENSE.md`](../LICENSE.md) and [`NOTICE`](../NOTICE)) and no model weights are released.

Date: `2026-12-09`  
Status: Final one-shot evaluation complete (`v2-test`, `v1-test gt__C0`, `OOG`).  
Artifacts:
- Primary model: `models/final/az-pii-gliner` (`gliner-s42`, Arm `G`, `th=0.4`)
- Pure-MIT companion: `models/final/az-pii-xlmr` (`xlmr-s42`, Arm `X`, `th=0.8`)
- Dataset & statistics: [`data/gen2/dataset_stats.json`](../data/gen2/dataset_stats.json), [`data/gen2/FROZEN_GEN2_TEST.sha256`](../data/gen2/FROZEN_GEN2_TEST.sha256)
- Verified evaluation JSONs: [`data/eval/pii_dev_gliner.json`](../data/eval/pii_dev_gliner.json), [`data/eval/pii_dev_xlmr_l2.json`](../data/eval/pii_dev_xlmr_l2.json), [`data/eval/pii_final_test_gliner.json`](../data/eval/pii_final_test_gliner.json), [`data/eval/pii_final_test_xlmr.json`](../data/eval/pii_final_test_xlmr.json)

---

## 1. Executive Summary & Locked Dev Selection Verdict

We trained and evaluated full-label Azerbaijani text PII redactors covering 18 active entity types (plus optional `GIVENNAME_INITIAL` disabled by default) across three model arms (`X`: `FacebookAI/xlm-roberta-base`, `L2`: `LocalDoc/private_ner_azerbaijani_v2`, `G`: `urchade/gliner_multi-v2.1`) × 3 random seeds (`42, 43, 44`) on a leakage-verified `25,000`-document training mix (`train_mixed.jsonl`: `10,000` `gen2` synthetic documents + `15,000` filtered rows from `LocalDoc/pii_ner_azerbaijani_extended`).

### Locked Dev Verdict (`scripts/07_eval_pii_dev.py`)

Selection was locked strictly on `v2-val`, `v2-val-clean`, and `v1-dev` under the pre-registered over-redaction budget (`neutral_char_pct <= 2.4%`, `v1-dev` `non_id_distractor_flagged_pct <= 38.0%`):

| Role | Checkpoint | Arm | Base Model | Licence | Locked Threshold | `v2-val` Micro-F1 | `v2-val-clean` Micro-F1 | `v2-val` Neutral % | `v1-dev C0` DC Leak |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| **Primary winner** (`models/final/az-pii-gliner`) | `gliner-s42` | `G` | `urchade/gliner_multi-v2.1` (`mdeberta-v3-base` backbone) | Apache-2.0 (backbone MIT; data CC-BY-4.0) | `0.4` | **0.9865** | **0.9873** | 0.1606% | **1.11%** |
| **Pure-MIT companion** (`models/final/az-pii-xlmr`) | `xlmr-s42` | `X` | `FacebookAI/xlm-roberta-base` | MIT (data CC-BY-4.0) | `0.8` | 0.9758 | 0.9764 | **0.0000%** | 4.44% |
| **CC-BY-4.0 dev finalist** (not exported to `models/final/`) | `l2-s43` | `L2` | `LocalDoc/private_ner_azerbaijani_v2` | CC-BY-4.0 (base XLM-R MIT) | `0.8` | 0.9775 | 0.9787 | 0.0161% | 2.22% |

Why these two models were promoted to final evaluation:
1. **`gliner-s42` (`az-pii-gliner`)** ranked #1 overall on dev: highest `v2-val` micro-F1 (`0.9865`, mean across 3 seeds `0.9860 ± 0.0010`), lowest `v1-dev C0` and `tess_psm6_eng C1` document-level leakage (`1.11%`), and Apache-2.0 model weights.
2. **`xlmr-s42` (`az-pii-xlmr`)** was selected as the pure-MIT token-classification companion over `l2-s43` because `FacebookAI/xlm-roberta-base` carries a clean MIT base licence without CC-BY-4.0 weight obligations (`LocalDoc/private_ner_azerbaijani_v2`), achieved `0.0000%` false-positive neutral redaction on `v2-val` and `v2-val-clean`, and trailed `l2-s43` by only `0.0017` micro-F1 on `v2-val` (`0.9758` vs `0.9775`).
3. **Standalone vs `+R1np`:** Unioning any trained model with `R1np` (`RuleRedactor(strict=True, passport=False)`) was **rejected** on dev: every `+R1np` variant failed the `<= 2.4%` neutral-char budget on `v2-val` (`2.7733%`–`3.1517%`) and raised `v1-dev C0` non-ID distractor flagging from `11.61%`–`15.45%` to `35.41%`–`39.16%`, dropping `v2-val` micro-F1 by ~5.5 pp (driven by `R1np` flagging non-birth dates as `DATE`).

### Headline One-Shot Final Test & OOG Summary

| System | `v2-test` Micro-F1 [95% CI] | `v2-test` Neutral % | `v1-test C0` DC Leak [95% CI] | `OOG` Names Leak [95% CI] | `OOG` PII Leak [95% CI] | `OOG` Neutral % [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| **`az-pii-gliner` (`th=0.4`)** | 0.9547 [0.9489, 0.9602] | 2.8109% | **2.87%** [0.95%, 5.42%] | **6.94%** [1.80%, 11.71%] | **8.57%** [4.29%, 13.13%] | 4.5410% [0.8160%, 11.7694%] |
| **`az-pii-xlmr` (`th=0.8`)** | **0.9619** [0.9575, 0.9661] | **0.0000%** | 7.18% [3.84%, 10.76%] | 9.72% [2.96%, 20.62%] | 8.98% [2.90%, 18.92%] | **0.4478%** [0.0248%, 0.9649%] |
| `R1np` (strict rules, no passport) | 0.4940 [0.4835, 0.5043] | 3.3283% | 100.00% [100.00%, 100.00%] | 100.00% [100.00%, 100.00%] | 90.20% [83.00%, 95.70%] | 0.3045% [0.0000%, 0.8759%] |
| `R_v2` (`LocalDoc/private_ner_v2`) | 0.3616 [0.3499, 0.3728] | 7.5149% | 74.16% [68.50%, 79.40%] | 18.06% [7.77%, 29.11%] | 23.27% [14.46%, 32.92%] | 1.1285% [0.2002%, 2.4212%] |
| `R3` (`LocalDoc/pii-ner-v4`, NC) | 0.4177 [0.4066, 0.4296] | 7.1257% | 89.95% [85.92%, 93.78%] | 23.61% [11.56%, 36.74%] | 26.53% [16.14%, 37.36%] | 1.2002% [0.4578%, 2.3517%] |

### Pre-Registered Gate Scorecard (`reports/05b_full_label_prereg.md` §D)

| Criterion | Target | `az-pii-gliner` | `az-pii-xlmr` | Verdict |
|---|---|---|---|---|
| `OOG` names leak (n=216) | `<= 5%`, upper CI `<= 8%` | `6.94%` [1.80%, 11.71%] | `9.72%` [2.96%, 20.62%] | **Miss** (yet -11.1 to -16.7 pp below `R_v2`/`R3`) |
| `v2-test` identifiers (8 labels) | Each label recall `>= 97%`, lower CI `>= 93%` | 5/8 >= 97%; misses: `TAXNUM` `82.51%`, `BANKACCOUNT` `89.49%`, `VEHICLEPLATE` `95.60%` | 4/8 >= 97%; misses: `BANKACCOUNT` `55.07%`, `CREDITCARDNUMBER` `96.20%`, `VEHICLEPLATE` `96.70%`, `TAXNUM` lower CI `96.00%` | **Miss** (group recall `95.62%` / `94.34%`) |
| `v2-test` contact (2 labels) | Each label recall `>= 95%` | `TELEPHONENUM` `100.00%`, `EMAIL` `100.00%` | `TELEPHONENUM` `95.62%`, `EMAIL` `100.00%` | **Pass** |
| `v2-test` quasi (5 labels) | Each label recall `>= 90%` | All 5 >= `95.41%` | All 5 >= `94.72%` | **Pass** |
| `v2-test` `pii_free` neutral chars | `<= 2.4%` | `2.8109%` [2.2212%, 3.4143%] | **`0.0000%`** [0.0000%, 0.0000%] | **XLM-R Pass / GLiNER Over** |

---

## 2. Data Construction & Leakage Hygiene

All training, validation, and frozen `v2-test` corpora were built deterministically with [`scripts/06_build_pii_datasets.py`](../scripts/06_build_pii_datasets.py) (`seed = 20261209`, `pii_free_frac = 0.20`). Exact counts from [`data/gen2/dataset_stats.json`](../data/gen2/dataset_stats.json):

### 2.1 `gen2` Corpus & Mixed Training Set (`train_mixed.jsonl`)

| Split | Docs | `pii_free` Docs | Noisy Docs (25%) | Total Spans | Notes |
|---|---:|---:|---:|---:|---|
| `gen2` `train` | 10,000 | 2,000 | 2,500 | 139,537 | 12 PII families (666–667 docs each) + 2,000 `pii_free` |
| `gen2` `val_clean` | 800 | 160 | 0 | 10,448 | Pre-noise validation split (Pool B held-out 15% atoms) |
| `gen2` `val` | 800 | 160 | 200 | 10,448 | Primary dev selection split (`val_clean` + 25% seeded noise) |
| `gen2` `test` (`v2-test`) | 800 | 160 | 200 | 8,319 | Independent clean-room templates (`src/gen2/families/test_independent.py`) |
| External selected (`ext`) | 15,000 | 8,629 | 0 | 13,777 | Source-balanced from `LocalDoc/pii_ner_azerbaijani_extended` |
| **`train_mixed.jsonl`** | **25,000** | **10,629** | **2,500** | **153,314** | Shuffled `gen2` `train` + filtered `ext` (`seed + 99`) |

Noise augmentation (`_noise_mixer` in [`scripts/06_build_pii_datasets.py`](../scripts/06_build_pii_datasets.py)) applies `src/gen2/noise.py` profiles at weights `light` (0.30), `medium` (0.35), `ocr` (0.20), and `homoglyph` (0.15) to 25% of documents after clean leakage checks pass.

### 2.2 External Filtering (`LocalDoc/pii_ner_azerbaijani_extended`, CC-BY-4.0)

[`src/pii_train/ext_localdoc.py`](../src/pii_train/ext_localdoc.py) filters, normalizes (`ZIPCODE` -> `POSTCODE`, drops `TIME`/`AGE` spans), and expands inflected Azerbaijani stem spans (`expand_stem_span` for `GIVENNAME`, `SURNAME`, `CITY`, `STREET`):

- **Total raw rows:** `530,913` (`uid`, `translated_text`, `privacy_mask`, `source`)
- **Dropped rows (`249,748` total):**
  - `forbidden_name`: **`195,655`** rows containing any token matching Pool A or held-out CC0 names
  - `non_birth_date`: **`46,142`** rows containing `DATE` spans without birth-date context
  - `driver_license`: **`7,951`** rows containing `DRIVERLICENSENUM` (not in target schema)
- **Kept before sampling:** `281,165` rows across 14 source categories
- **Selected (`max_rows = 15,000`):** source-balanced (`1,011`–`1,093` rows per stratum: `original` 1,084, `translit_standard` 1,080, `translit_minimal` 1,088, `translit_no_digraph` 1,093, `llm_pii` 1,076, `llm_mixed` 1,071, and 8 `llm_hard_neg_*` strata at 1,011–1,071 each). Note that hard-negative strata contribute `8,509` of the `8,629` external `pii_free` rows.

### 2.3 Per-Label Span Counts (`dataset_stats.json`)

| Label | `train` | `train_mixed` | `val` / `val_clean` | `test` (`v2-test`) |
|---|---:|---:|---:|---:|
| `SURNAME` | 21,807 | 23,625 | 1,950 | 1,146 |
| `GIVENNAME` | 14,218 | 19,240 | 1,065 | 950 |
| `TELEPHONENUM` | 12,452 | 13,706 | 852 | 594 |
| `CITY` | 10,527 | 11,735 | 745 | 588 |
| `FIN` | 9,339 | 9,339 | 692 | 613 |
| `TAXNUM` | 9,088 | 9,508 | 589 | 463 |
| `IBAN` | 8,756 | 8,756 | 620 | 569 |
| `STREET` | 7,854 | 8,345 | 585 | 436 |
| `BUILDINGNUM` | 7,854 | 8,337 | 585 | 436 |
| `DATE` | 7,175 | 7,210 | 479 | 359 |
| `IDCARDNUM` | 6,881 | 7,629 | 479 | 284 |
| `PATRONYMIC` | 6,690 | 6,690 | 479 | 478 |
| `EMAIL` | 5,562 | 6,425 | 480 | 405 |
| `POSTCODE` | 4,782 | 5,298 | 316 | 187 |
| `VEHICLEPLATE` | 2,006 | 2,006 | 159 | 182 |
| `PASSPORTNUM` | 1,985 | 2,502 | 212 | 195 |
| `CREDITCARDNUMBER` | 1,980 | 2,382 | 107 | 158 |
| `BANKACCOUNT` | 581 | 581 | 54 | 276 |
| **Total** | **139,537** | **153,314** | **10,448** | **8,319** |

### 2.4 Leakage & Disjointness Verification

- **`leakage_violations: 0`** verified by `_count_leakage` across all pre-noise `gen2` splits (`train`, `val_clean`, `test`) and filtered external rows before writing disk artifacts.
- **Name disjointness:** `NameBank` (`src/gen2/namebank.py`) samples only Pool B (`train2`), splits atoms 85%/15% (`train` vs `val`/`test`) with disjoint normalized inflected forms, and drops any atom colliding with Pool A (`docs`) or held-out CC0 (`data/names/az_names_cc0.csv`).
- **Template disjointness:** `v2-test` templates (`src/gen2/families/test_independent.py`) are clean-room authored from specification with word 8-gram Jaccard `<= 0.05` against `train`/`val` templates (`tests/test_gen2.py`).
- **Frozen hashes:**
  - `v2-test` ([`data/gen2/FROZEN_GEN2_TEST.sha256`](../data/gen2/FROZEN_GEN2_TEST.sha256)): `73effef9ebd173ff909099efdb9eef5683e0a8f8b46ffca68ff40cf41408be13  test.jsonl`
  - `OOG` (`reports/05_oog_manifest.json`): `6234d42df7708d13d6f08032ed7416fa33ac50c0d2ecb7fc0d401a3fedf2546b`

---

## 3. Training Configuration & Checkpoints

All 9 models (`3 arms × 3 seeds: 42, 43, 44`) were trained on Kaggle T4 GPUs on `train_mixed.jsonl` (`25,000` docs) with `val.jsonl` (`800` docs) checkpointing by strict validation micro-F1, `homoglyph_fold=True`, and `include_initials=False`:

| Arm | Base Model | `lr` | Epochs | Batch × Accum | Max Len / Windows | Precision | Avg Train Time / Seed | Exported Variant |
|---|---|---:|---:|---:|---|---|---:|---|
| `X` (`xlmr-s42..44`) | `FacebookAI/xlm-roberta-base` | `3e-5` | 4 | `16 × 1` | `512` subwords (`25,000` train windows) | `fp16` | ~2,223 s (~37 min) | `xlmr-s42` -> `models/final/az-pii-xlmr` (1.127 GB) |
| `L2` (`l2-s42..44`) | `LocalDoc/private_ner_azerbaijani_v2` | `2e-5` | 4 | `16 × 1` | `512` subwords (`25,000` train windows) | `fp16` | ~2,237 s (~37 min) | — (CC-BY-4.0 weights) |
| `G` (`gliner-s42..44`) | `urchade/gliner_multi-v2.1` | `1e-5` | 3 | `8 × 2` | `256`-word windows (`26,113` train windows, `max_len=384`, `max_width=12`) | `fp32` | ~11,195 s (~3.1 hr) | `gliner-s42` -> `models/final/az-pii-gliner` (1.172 GB) |

---

## 4. Dev-Only 3-Arm × 3-Seed Selection (`v2-val`, `v2-val-clean`, `v1-dev`)

Threshold sweeps ran over `{0.3, 0.4, 0.5, 0.6, 0.7, 0.8}` in [`scripts/07_eval_pii_dev.py`](../scripts/07_eval_pii_dev.py), constrained by the over-redaction budget (`neutral_char_pct <= 2.4%`, `v1-dev C0 non_id_distractor_flagged_pct <= 38.0%`).

### 4.1 Arm Summary (Mean ± Std across 3 Seeds)

| Arm | Variant | `v2-val` Micro-F1 | `v2-val-clean` Micro-F1 | `v2-val` Names Rec | `v2-val` ID Rec | `v2-val` Neutral % | Budget Compliance |
|---|---|---:|---:|---:|---:|---:|---|
| `G` | `standalone` | **0.9860 ± 0.0010** | **0.9870 ± 0.0004** | **0.9943 ± 0.0043** | **0.9773 ± 0.0063** | 0.2730 ± 0.1090% | **3/3 in budget** |
| `L2` | `standalone` | 0.9755 ± 0.0018 | 0.9769 ± 0.0017 | 0.9830 ± 0.0026 | 0.9732 ± 0.0148 | 0.0054 ± 0.0093% | **3/3 in budget** |
| `X` | `standalone` | 0.9733 ± 0.0029 | 0.9745 ± 0.0023 | 0.9811 ± 0.0047 | 0.9709 ± 0.0034 | **0.0000 ± 0.0000%** | **3/3 in budget** |
| `G` | `+R1np` | 0.9295 ± 0.0012 | 0.9309 ± 0.0009 | 0.9943 ± 0.0043 | 0.9964 ± 0.0016 | 3.0464 ± 0.1091% | **Over budget** (>2.4%) |
| `L2` | `+R1np` | 0.9217 ± 0.0022 | 0.9234 ± 0.0023 | 0.9831 ± 0.0025 | 0.9899 ± 0.0077 | 2.7787 ± 0.0093% | **Over budget** (>2.4%) |
| `X` | `+R1np` | 0.9204 ± 0.0022 | 0.9221 ± 0.0016 | 0.9811 ± 0.0047 | 0.9921 ± 0.0010 | 2.7733 ± 0.0000% | **Over budget** (>2.4%) |

### 4.2 All 9 Checkpoints on `v2-val` & `v2-val-clean`

| Checkpoint | Arm | Selected `th` | In Budget | `v2-val` F1 (P / R) | `v2-val` Macro-F1 | `v2-val-clean` F1 | `v2-val` Neutral % | `+R1np` `v2-val` F1 (Neutral %) |
|---|---|---:|:---:|---:|---:|---:|---:|---:|
| **`gliner-s42`** | `G` | `0.4` | Yes | **0.9865** (0.9805 / 0.9926) | **0.9809** | **0.9873** | 0.1606% | 0.9290 (2.9339%) |
| `gliner-s44` | `G` | `0.4` | Yes | 0.9867 (0.9863 / 0.9870) | 0.9647 | 0.9872 | 0.3783% | 0.9308 (3.1517%) |
| `gliner-s43` | `G` | `0.8` | Yes | 0.9849 (0.9777 / 0.9922) | 0.9739 | 0.9865 | 0.2802% | 0.9286 (3.0535%) |
| `l2-s43` | `L2` | `0.8` | Yes | 0.9775 (0.9779 / 0.9771) | 0.9782 | 0.9787 | 0.0161% | 0.9235 (2.7894%) |
| `l2-s44` | `L2` | `0.8` | Yes | 0.9750 (0.9763 / 0.9737) | 0.9540 | 0.9767 | 0.0000% | 0.9222 (2.7733%) |
| `l2-s42` | `L2` | `0.7` | Yes | 0.9740 (0.9713 / 0.9766) | 0.9763 | 0.9753 | 0.0000% | 0.9193 (2.7733%) |
| **`xlmr-s42`** | `X` | `0.8` | Yes | 0.9758 (0.9783 / 0.9733) | 0.9790 | 0.9764 | **0.0000%** | 0.9226 (2.7733%) |
| `xlmr-s43` | `X` | `0.8` | Yes | 0.9741 (0.9809 / 0.9675) | 0.9673 | 0.9751 | 0.0000% | 0.9204 (2.7733%) |
| `xlmr-s44` | `X` | `0.8` | Yes | 0.9701 (0.9681 / 0.9721) | 0.9641 | 0.9720 | 0.0000% | 0.9182 (2.7733%) |

### 4.3 All 9 Checkpoints on `v1-dev` (`gt__C0`, `tess_psm6_eng__C1`, `easyocr__C1`)

`v1-dev` measures page-level document-control leakage (`leakage_dc_pct`: any leaked PII except `DATE`/`ADDRESS`) across 60 synthetic documents (90 pages), plus non-ID distractor flagging (budget `<= 38.0%`) and neutral char % (budget `<= 2.4%`):

| Checkpoint | `gt__C0` DC Leak (Names Rec / Non-ID Dist / Neut %) | `tess_psm6_eng__C1` DC Leak (Names Rec / Non-ID Dist / Neut %) | `easyocr__C1` DC Leak (Names Rec / Non-ID Dist / Neut %) | `+R1np` `gt__C0` DC Leak (Non-ID Dist) |
|---|---|---|---|---|
| **`gliner-s42`** | **1.11%** (0.9977 / 11.90% / 0.0087%) | **1.11%** (0.9977 / 11.47% / 0.0829%) | 4.44% (0.9907 / 12.43% / 0.0774%) | 1.11% (35.70%) |
| `gliner-s44` | 12.22% (0.9884 / 12.38% / 0.0173%) | 12.22% (0.9838 / 11.86% / 0.1930%) | 18.89% (0.9814 / 13.58% / 0.0723%) | 3.33% (36.18%) |
| `gliner-s43` | 3.33% (0.9930 / 11.61% / 0.0000%) | 4.44% (0.9907 / 11.27% / 0.1719%) | 6.67% (0.9837 / 11.46% / 0.0914%) | 3.33% (35.41%) |
| `l2-s43` | 2.22% (0.9954 / 14.20% / 0.0198%) | 3.33% (0.9930 / 13.92% / 0.1843%) | **3.33%** (0.9930 / 14.35% / 0.1256%) | 2.22% (38.00%) |
| `l2-s44` | 2.22% (0.9954 / 13.53% / 0.0260%) | 2.22% (0.9977 / 12.55% / 0.1423%) | 7.78% (0.9907 / 13.01% / 0.1142%) | 2.22% (37.33%) |
| `l2-s42` | 6.67% (0.9977 / 15.45% / 0.0421%) | 3.33% (0.9977 / 14.51% / 0.2202%) | 5.56% (0.9977 / 15.32% / 0.1370%) | 6.67% (39.16%) |
| **`xlmr-s42`** | 4.44% (0.9977 / 12.48% / 0.0458%) | 5.56% (0.9930 / 12.06% / 0.2016%) | 7.78% (0.9977 / 13.01% / 0.1243%) | 4.44% (36.18%) |
| `xlmr-s43` | 5.56% (0.9930 / 12.86% / 0.0235%) | 5.56% (0.9884 / 12.84% / 0.2103%) | 5.56% (0.9884 / 12.81% / 0.1256%) | 3.33% (36.66%) |
| `xlmr-s44` | 4.44% (0.9977 / 13.05% / 0.0656%) | 7.78% (0.9861 / 11.86% / 0.3018%) | 6.67% (0.9930 / 12.33% / 0.1751%) | 4.44% (36.85%) |

Notice `gliner-s44` had higher `v1-dev` identifier leakage (`12.22%`–`18.89%`) despite `0.9867` `v2-val` F1, whereas `gliner-s42` achieved the best `v1-dev` leakage (`1.11%` on `C0` and `tess_psm6_eng C1`), confirming the joint dev selection score in `scripts/07_eval_pii_dev.py`.

---

## 5. One-Shot Frozen Test & `OOG` Results

All test results were computed in a single gated pass via [`scripts/08_eval_pii_final.py`](../scripts/08_eval_pii_final.py) (`boot_seed = 20261204`, `n_boot = 1000` document-level resamples) into [`data/eval/pii_final_test_gliner.json`](../data/eval/pii_final_test_gliner.json) and [`data/eval/pii_final_test_xlmr.json`](../data/eval/pii_final_test_xlmr.json). Baselines `R1np`, `R_v2` (`LocalDoc/private_ner_azerbaijani_v2`), and `R3` (`LocalDoc/pii-ner-azerbaijani-v4`) were evaluated identically.

### 5.1 `v2-test` Overall Metrics (800 Docs, 8,319 Gold Spans, 160 `pii_free` Docs, 7,355 Hard Negatives)

| System | Precision [95% CI] | Recall [95% CI] | Micro-F1 [95% CI] | Macro-F1 | `pii_free` FP Docs / Spans | `pii_free` Neutral Char % [95% CI] | Hard Negs Flagged |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`az-pii-gliner` (`standalone`)** | 0.9366 [0.9269, 0.9447] | **0.9736** [0.9694, 0.9775] | 0.9547 [0.9489, 0.9602] | 0.9448 | 74 / 273 (46.25%) | 2.8109% [2.2212%, 3.4143%] | 335 (4.55%) |
| `az-pii-gliner + R1np` | 0.8220 [0.8109, 0.8328] | 0.9829 [0.9803, 0.9855] | 0.8953 [0.8881, 0.9023] | 0.9130 | 159 / 532 (99.38%) | 6.1393% [5.4629%, 6.8771%] | 1,466 (19.93%) |
| **`az-pii-xlmr` (`standalone`)** | **0.9639** [0.9594, 0.9684] | 0.9599 [0.9553, 0.9643] | **0.9619** [0.9575, 0.9661] | **0.9497** | **0 / 0 (0.00%)** | **0.0000%** [0.0000%, 0.0000%] | **31 (0.42%)** |
| `az-pii-xlmr + R1np` | 0.8408 [0.8327, 0.8485] | 0.9650 [0.9607, 0.9691] | 0.8986 [0.8929, 0.9043] | 0.9156 | 159 / 259 (99.38%) | 3.3283% [3.0962%, 3.5727%] | 1,162 (15.80%) |
| `R1np` | 0.7190 [0.7079, 0.7301] | 0.3762 [0.3659, 0.3874] | 0.4940 [0.4835, 0.5043] | 0.3838 | 159 / 259 (99.38%) | 3.3283% [3.0962%, 3.5727%] | 1,131 (15.38%) |
| `R_v2` | 0.3210 [0.3096, 0.3324] | 0.4140 [0.4014, 0.4274] | 0.3616 [0.3499, 0.3728] | 0.2774 | 160 / 1,181 (100.00%) | 7.5149% [7.1172%, 7.8876%] | 2,156 (29.31%) |
| `R3` | 0.4346 [0.4210, 0.4487] | 0.4021 [0.3898, 0.4138] | 0.4177 [0.4066, 0.4296] | 0.3470 | 160 / 839 (100.00%) | 7.1257% [6.7161%, 7.5880%] | 2,001 (27.21%) |

#### `v2-test` Group Recall [95% CI]

| System | Names (`n=2,574`) | Identifiers (`n=2,740`) | Contact (`n=999`) | Quasi (`n=2,006`) |
|---|---:|---:|---:|---:|
| **`az-pii-gliner` (`standalone`)** | **0.9782** [0.9716, 0.9840] | **0.9562** [0.9448, 0.9671] | **1.0000** [1.0000, 1.0000] | **0.9781** [0.9714, 0.9839] |
| `az-pii-gliner + R1np` | 0.9782 [0.9716, 0.9840] | 0.9847 [0.9800, 0.9890] | 1.0000 [1.0000, 1.0000] | 0.9781 [0.9714, 0.9839] |
| **`az-pii-xlmr` (`standalone`)** | 0.9689 [0.9609, 0.9756] | 0.9434 [0.9358, 0.9506] | 0.9740 [0.9635, 0.9837] | 0.9636 [0.9543, 0.9719] |
| `az-pii-xlmr + R1np` | 0.9689 [0.9609, 0.9756] | 0.9504 [0.9434, 0.9574] | 0.9960 [0.9918, 0.9990] | 0.9646 [0.9557, 0.9727] |
| `R1np` | 0.1053 [0.0943, 0.1164] | 0.6120 [0.5950, 0.6272] | 0.8909 [0.8669, 0.9143] | 0.1456 [0.1339, 0.1574] |
| `R_v2` | 0.5715 [0.5474, 0.5958] | 0.1807 [0.1692, 0.1923] | 0.6797 [0.6499, 0.7108] | 0.3983 [0.3748, 0.4248] |
| `R3` | 0.3986 [0.3747, 0.4229] | 0.1047 [0.0950, 0.1145] | 0.8629 [0.8418, 0.8842] | 0.5833 [0.5610, 0.6074] |

### 5.2 `v2-test` Per-Label F1 & Recall [95% CI]

| Label (`n` test spans) | `az-pii-gliner` F1 (Recall [CI]) | `az-pii-xlmr` F1 (Recall [CI]) | `R1np` F1 | `R_v2` F1 | `R3` F1 |
|---|---:|---:|---:|---:|---:|
| `GIVENNAME` (950) | 0.9547 (0.9758 [0.9655, 0.9860]) | **0.9683** (0.9811 [0.9691, 0.9906]) | 0.0000 | 0.5323 | 0.4947 |
| `SURNAME` (1,146) | 0.9815 (0.9965 [0.9929, 0.9991]) | **0.9956** (0.9956 [0.9913, 0.9991]) | 0.0000 | 0.6949 | 0.5873 |
| `PATRONYMIC` (478) | **0.9533** (0.9393 [0.9154, 0.9604]) | 0.9294 (0.8808 [0.8502, 0.9085]) | 0.7227 | 0.0000 | 0.0000 |
| `FIN` (613) | **0.9992** (1.0000 [1.0000, 1.0000]) | 0.9902 (0.9935 [0.9862, 0.9984]) | 0.9455 | 0.0000 | 0.0000 |
| `IDCARDNUM` (284) | **0.9947** (1.0000 [1.0000, 1.0000]) | 0.9877 (0.9859 [0.9703, 0.9966]) | 0.2523 | 0.0025 | 0.0092 |
| `PASSPORTNUM` (195) | **1.0000** (1.0000 [1.0000, 1.0000]) | **1.0000** (1.0000 [1.0000, 1.0000]) | 0.0000 | 0.0093 | 0.2144 |
| `TAXNUM` (463) | 0.9041 (0.8251 [0.7678, 0.8822]) | **0.9794** (0.9762 [0.9600, 0.9883]) | 0.9694 | 0.7207 | 0.3207 |
| `IBAN` (569) | **0.9991** (0.9982 [0.9945, 1.0000]) | 0.9421 (1.0000 [1.0000, 1.0000]) | 0.9120 | 0.0000 | 0.0000 |
| `BANKACCOUNT` (276) | **0.9392** (0.8949 [0.8554, 0.9321]) | 0.7053 (0.5507 [0.4889, 0.6117]) | 0.0000 | 0.0000 | 0.0000 |
| `CREDITCARDNUMBER` (158) | 0.7696 (0.9937 [0.9799, 1.0000]) | 0.8261 (0.9620 [0.9290, 0.9877]) | **0.9474** | 0.3208 | 0.9274 |
| `TELEPHONENUM` (594) | **1.0000** (1.0000 [1.0000, 1.0000]) | 0.9538 (0.9562 [0.9386, 0.9724]) | 0.9577 | 0.6615 | 0.8265 |
| `EMAIL` (405) | 0.9574 (1.0000 [1.0000, 1.0000]) | **0.9902** (1.0000 [1.0000, 1.0000]) | 0.8770 | 0.7033 | 0.9801 |
| `DATE` (359) | 0.9693 (0.9666 [0.9467, 0.9835]) | **0.9722** (0.9749 [0.9586, 0.9892]) | 0.3237 | 0.3944 | 0.3995 |
| `STREET` (436) | 0.9315 (0.9977 [0.9929, 1.0000]) | **0.9920** (0.9908 [0.9811, 0.9978]) | 0.0000 | 0.4583 | 0.4530 |
| `BUILDINGNUM` (436) | 0.9183 (0.9931 [0.9842, 1.0000]) | **0.9683** (0.9472 [0.9258, 0.9667]) | 0.0000 | 0.1708 | 0.5751 |
| `CITY` (588) | 0.9144 (0.9541 [0.9372, 0.9697]) | **0.9465** (0.9473 [0.9286, 0.9642]) | 0.0000 | 0.3248 | 0.4573 |
| `POSTCODE` (187) | 0.8474 (0.9947 [0.9830, 1.0000]) | **0.9679** (0.9679 [0.9412, 0.9894]) | 0.0000 | 0.0000 | 0.0000 |
| `VEHICLEPLATE` (182) | 0.9721 (0.9560 [0.9249, 0.9835]) | **0.9805** (0.9670 [0.9415, 0.9891]) | 0.0000 | 0.0000 | 0.0000 |

### 5.3 `v1-test` (`gt__C0`, 209 Pages)

Note: Only `gt__C0` (ground-truth text) was evaluated in [`data/eval/pii_final_test_gliner.json`](../data/eval/pii_final_test_gliner.json) and [`data/eval/pii_final_test_xlmr.json`](../data/eval/pii_final_test_xlmr.json); `v1-test` OCR conditions were not run in this pass.

| System | Page DC Leak % [95% CI] | Page Any Leak % [95% CI] | Names Rec (`n=1,006`) | ID Rec (`n=513`) | Contact Rec (`n=227`) | Patronymic Rec (`n=212`) | Quasi Rec (`n=374`) | Non-ID Dist % [95% CI] | Neutral Char % [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`az-pii-gliner` (`standalone`)** | **2.87%** [0.95%, 5.42%] | 23.44% [17.84%, 29.41%] | 0.9940 | **1.0000** | **1.0000** | **1.0000** | 0.8743 | **12.68%** [10.75%, 14.89%] | 0.0457% [0.0238%, 0.0689%] |
| `az-pii-gliner + R1np` | 2.87% [0.95%, 5.42%] | **9.57%** [6.04%, 13.79%] | 0.9940 | 1.0000 | 1.0000 | 1.0000 | **0.9626** | 36.17% [35.33%, 37.20%] | 0.0457% [0.0238%, 0.0689%] |
| **`az-pii-xlmr` (`standalone`)** | 7.18% [3.84%, 10.76%] | 13.88% [9.35%, 18.46%] | **0.9960** | 0.9786 | **1.0000** | **1.0000** | 0.9572 | 13.32% [11.51%, 15.56%] | 0.0713% [0.0512%, 0.0945%] |
| `az-pii-xlmr + R1np` | 7.18% [3.84%, 10.76%] | 13.88% [9.35%, 18.46%] | 0.9960 | 0.9786 | 1.0000 | 1.0000 | 0.9572 | 36.64% [35.72%, 37.75%] | 0.0713% [0.0512%, 0.0945%] |
| `R1np` | 100.00% [100.00%, 100.00%] | 100.00% [100.00%, 100.00%] | 0.0000 | 0.9025 | 1.0000 | 1.0000 | 0.3930 | 31.83% [31.53%, 32.14%] | **0.0000%** [0.0000%, 0.0000%] |
| `R_v2` | 74.16% [68.50%, 79.40%] | 79.43% [74.62%, 84.27%] | 0.9374 | 0.6881 | 0.8899 | 0.7028 | 0.7326 | 26.21% [22.85%, 29.98%] | 0.2691% [0.2169%, 0.3244%] |
| `R3` | 89.95% [85.92%, 93.78%] | 89.95% [85.92%, 93.78%] | 0.6819 | 0.4756 | 0.8326 | 0.4811 | 0.7460 | 32.85% [31.90%, 33.72%] | 0.1644% [0.1183%, 0.2144%] |

On `v1-test gt__C0`, `az-pii-xlmr` missed 11/50 `PASSPORTNUM` spans (`0.7800` [0.6596, 0.8929]) — an artefact of `v1`'s invented `AZ+8 digits` format, whereas `az-pii-gliner` achieved `1.0000` on every `v1-test` identifier label. Conversely, `az-pii-gliner` standalone missed 33/147 `DATE` spans (`0.7755`), explaining its higher `leakage_any_pct` (`23.44%` vs `13.88%`) while still keeping `leakage_dc_pct` at `2.87%` (only 6/209 pages, driven by `GIVENNAME` `0.9840` and `ADDRESS` `0.9021`).

### 5.4 `OOG` Real Azerbaijani Texts (36 Texts, 216 Given+Surname Spans, 245 Scored PII Spans, 1,574 `pii_free` Words)

| System | Names Leaked | Names Leak Rate [95% CI] | PII Leaked (`n=245`) | Overall PII Leak Rate [95% CI] | Distractors Flagged (`n=54`) | `pii_free` FP Name Spans / 1k Words | `pii_free` Neutral Char % [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`az-pii-gliner` (`standalone`)** | **15 / 216** | **6.94%** [1.80%, 11.71%] | 21 / 245 | 8.57% [4.29%, 13.13%] | 14.81% | 10 (6.35 / 1k) | 4.5410% [0.8160%, 11.7694%] |
| `az-pii-gliner + R1np` | 15 / 216 | 6.94% [1.80%, 11.71%] | **18 / 245** | **7.35%** [2.80%, 12.06%] | 14.81% | 10 (6.35 / 1k) | 4.8455% [0.9201%, 11.9681%] |
| **`az-pii-xlmr` (`standalone`)** | 21 / 216 | 9.72% [2.96%, 20.62%] | 22 / 245 | 8.98% [2.90%, 18.92%] | 14.81% | **3 (1.91 / 1k)** | **0.4478%** [0.0248%, 0.9649%] |
| `az-pii-xlmr + R1np` | 21 / 216 | 9.72% [2.96%, 20.62%] | 22 / 245 | 8.98% [2.90%, 18.92%] | 14.81% | 3 (1.91 / 1k) | 0.7524% [0.2368%, 1.4072%] |
| `R1np` | 216 / 216 | 100.00% [100.00%, 100.00%] | 221 / 245 | 90.20% [83.00%, 95.70%] | **3.70%** | 0 (0.00 / 1k) | 0.3045% [0.0000%, 0.8759%] |
| `R_v2` | 39 / 216 | 18.06% [7.77%, 29.11%] | 57 / 245 | 23.27% [14.46%, 32.92%] | 44.44% | 10 (6.35 / 1k) | 1.1285% [0.2002%, 2.4212%] |
| `R3` | 51 / 216 | 23.61% [11.56%, 36.74%] | 65 / 245 | 26.53% [16.14%, 37.36%] | 48.15% | 13 (8.26 / 1k) | 1.2002% [0.4578%, 2.3517%] |

---

## 6. Honest Trade-Offs & Limitations

### 6.1 `az-pii-gliner` vs `az-pii-xlmr`

| Dimension | `az-pii-gliner` (`gliner-s42`, `th=0.4`) | `az-pii-xlmr` (`xlmr-s42`, `th=0.8`) |
|---|---|---|
| **Strengths** | Lowest `v1-test` DC leakage (`2.87%` vs `7.18%`), lowest `OOG` name leak (`6.94%` vs `9.72%`), `100%` recall on `FIN`/`IDCARDNUM`/`PASSPORTNUM`/`TELEPHONENUM`/`EMAIL`, strong `BANKACCOUNT` recall (`89.49%` vs `55.07%`), Apache-2.0 model licence, supports natural-language prompt labels (`GLINER_NAMES`). | Higher `v2-test` strict micro-F1 (`0.9619` vs `0.9547`) and macro-F1 (`0.9497` vs `0.9448`), **zero `pii_free` FPs on unseen `v2-test`** (`0.0000%` vs `2.8109%`), **10× lower `OOG` neutral-char FP** (`0.4478%` vs `4.5410%`; `1.91` vs `6.35` FP name spans/1k words), pure MIT base encoder, single-pass `XLMRobertaForTokenClassification` architecture (3.0× faster Kaggle training; avoids GLiNER span-enumeration overhead at inference). |
| **Weaknesses** | Over-redacts unseen `pii_free` text (`46.25%` of `v2-test` `pii_free` docs had >=1 FP span, `2.81%` neutral chars; `4.54%` neutral chars on `OOG`), lower `TAXNUM` recall on `v2-test` (`82.51%`), lower `CREDITCARDNUMBER` precision (`0.6280`), larger inference runtime overhead (and requires the `gliner` package). | Higher `OOG` name leakage (`9.72%`, CI upper bound `20.62%`), weaker `BANKACCOUNT` (`55.07%` recall on `v2-test`) and `PATRONYMIC` (`88.08%`), higher `v1-test` DC leakage (`7.18%` due to `v1` `AZ`-prefixed `PASSPORTNUM`). |

### 6.2 Scope & Methodological Limitations

1. **No real-document identifier recall measurement:** `OOG` (`36` real Azerbaijani texts) contains `0` `FIN`, `PASSPORTNUM`, `TAXNUM`, `IBAN`, `BANKACCOUNT`, or `CREDITCARDNUMBER` spans (and only `4` uncertain placeholder `IDCARDNUM`, `1` `TELEPHONENUM`, `2` `EMAIL`). All identifier recall claims rest on synthetic `v2-test` (`test_independent.py`) and `v1-test`.
2. **Unverified synthetic formats:** As pre-registered in `reports/05b_full_label_prereg.md` and `DATA_CARD.md`, some identifier formats (`FIN` letter alphabet, `IDCARDNUM` layout, `PASSPORTNUM` prefix, `BANKACCOUNT`, `VEHICLEPLATE`) are plausible, unverified specifications.
3. **`v1-test` OCR & `C5s` not evaluated:** Final test evaluation in `pii_final_test_*.json` covered `v2-test` (which embeds 25% text-level noise), `v1-test gt__C0`, and `OOG`; `v1-test` OCR outputs (`C1`–`C4`) and `C5s` simulated camera photos were not evaluated here.
4. **Initials disabled by default:** `include_initials=False` was used during training and evaluation; `GIVENNAME_INITIAL` requires `--include-initials` / `include_initials=True` and was not benchmarked as an active target.
5. **OOG single-model annotation:** Per [`reports/05_oog_set.md`](05_oog_set.md), `OOG` spans were annotated by one model and still await an independent second human/model pass.
6. **CPU inference latency not benchmarked:** Only Kaggle T4 training wall-clock time (`~37 min` for XLM-R `fp16` vs `~3.1 hr` for GLiNER `fp32`) and earlier RTX 3060 per-page timings for comparable architectures (`reports/04_models_dev.md`: XLM-R-sized `R_v2` 4.6 ms/page vs zero-shot GLiNER 78.2 ms/page) were measured.

---

## 7. Python API & CLI Quickstart

API module: [`src/pii_train/api.py`](../src/pii_train/api.py) (`load_redactor`, `mask_spans`, `mask`, and CLI entrypoint).

### Python API

```python
from src.pii_train.api import load_redactor, mask

# Primary model (requires `gliner` environment)
redactor = load_redactor("models/final/az-pii-gliner", threshold=0.4)
masked_text, spans = mask(
    "Vətəndaş Rəşad Məmmədov (FİN: 7ABC123, tel: +994 50 123 45 67) Bakı şəhəri, Nizami küçəsi 12 ünvanında yaşayır.",
    redactor=redactor,
    style="tag",          # "tag" -> [LABEL], or "redact" -> ***
    return_spans=True,
)
```

For the pure-MIT companion (`aiml` / `transformers` environment):

```python
redactor = load_redactor("models/final/az-pii-xlmr", min_prob=0.8)
masked_text = mask(text, redactor=redactor, style="tag")
```

### CLI Quickstart & Verified Smoke-Test Output

Executed on CPU (`CUDA_VISIBLE_DEVICES=""`) against the exported final models:

**1. `az-pii-gliner` (`python`):**

```bash
python -m src.pii_train.api \
  --model models/final/az-pii-gliner \
  --min-prob 0.4 \
  --text "Vətəndaş Rəşad Məmmədov (FİN: 7ABC123, tel: +994 50 123 45 67) Bakı şəhəri, Nizami küçəsi 12 ünvanında yaşayır." \
  --json
```

Verified output:

```json
{
  "text": "Vətəndaş Rəşad Məmmədov (FİN: 7ABC123, tel: +994 50 123 45 67) Bakı şəhəri, Nizami küçəsi 12 ünvanında yaşayır.",
  "masked_text": "Vətəndaş [GIVENNAME] [SURNAME] (FİN: [FIN], tel: [TELEPHONENUM]) [CITY] şəhəri, [STREET] [BUILDINGNUM] ünvanında yaşayır.",
  "spans": [
    {"start": 9, "end": 14, "label": "GIVENNAME", "score": 1.0, "text": "Rəşad"},
    {"start": 15, "end": 23, "label": "SURNAME", "score": 1.0, "text": "Məmmədov"},
    {"start": 30, "end": 37, "label": "FIN", "score": 1.0, "text": "7ABC123"},
    {"start": 44, "end": 61, "label": "TELEPHONENUM", "score": 1.0, "text": "+994 50 123 45 67"},
    {"start": 63, "end": 67, "label": "CITY", "score": 1.0, "text": "Bakı"},
    {"start": 76, "end": 89, "label": "STREET", "score": 1.0, "text": "Nizami küçəsi"},
    {"start": 90, "end": 92, "label": "BUILDINGNUM", "score": 1.0, "text": "12"}
  ]
}
```

**2. `az-pii-xlmr` (`aiml` environment):**

```bash
python -m src.pii_train.api \
  --model models/final/az-pii-xlmr \
  --min-prob 0.8 \
  --text "Vətəndaş Rəşad Məmmədov (FİN: 7ABC123, tel: +994 50 123 45 67) Bakı şəhəri, Nizami küçəsi 12 ünvanında yaşayır." \
  --json
```

Verified output:

```json
{
  "text": "Vətəndaş Rəşad Məmmədov (FİN: 7ABC123, tel: +994 50 123 45 67) Bakı şəhəri, Nizami küçəsi 12 ünvanında yaşayır.",
  "masked_text": "Vətəndaş [GIVENNAME] [SURNAME] (FİN: [FIN], tel: [TELEPHONENUM]) [CITY] şəhəri, [STREET] [BUILDINGNUM] ünvanında yaşayır.",
  "spans": [
    {"start": 9, "end": 14, "label": "GIVENNAME", "score": 0.9997, "text": "Rəşad"},
    {"start": 15, "end": 23, "label": "SURNAME", "score": 0.9992, "text": "Məmmədov"},
    {"start": 30, "end": 37, "label": "FIN", "score": 0.9998, "text": "7ABC123"},
    {"start": 44, "end": 61, "label": "TELEPHONENUM", "score": 0.9999, "text": "+994 50 123 45 67"},
    {"start": 63, "end": 67, "label": "CITY", "score": 0.9997, "text": "Bakı"},
    {"start": 76, "end": 89, "label": "STREET", "score": 0.9997, "text": "Nizami küçəsi"},
    {"start": 90, "end": 92, "label": "BUILDINGNUM", "score": 0.9998, "text": "12"}
  ]
}
```

---

## 8. Licensing & Attribution

See [`reports/05_licences.md`](05_licences.md) (public Hub reading, not legal advice):

- **Repository code (`az-rag`):** Apache License 2.0 (`LICENSE`).
- **`az-pii-gliner`:** Fine-tuned derivative of `urchade/gliner_multi-v2.1` (Apache-2.0; backbone `microsoft/mdeberta-v3-base`, MIT, Copyright (c) Microsoft Corporation; Reference: Zaratiana et al., arXiv:2311.08526). Released under Apache-2.0 with CC-BY-4.0 training-data attribution below. *Caveat:* `urchade/pile-mistral-v0.1` carries `apache-2.0` Hub metadata, while underlying Pile source passage rights are undocumented on the dataset card.
- **`az-pii-xlmr`:** Fine-tuned derivative of `FacebookAI/xlm-roberta-base` (MIT, Copyright (c) Facebook, Inc. and its affiliates; Reference: Conneau et al., arXiv:1911.02116). Released under Apache-2.0 (MIT notice preserved) with CC-BY-4.0 training-data attribution below.
- **Training data attribution (`LocalDoc/pii_ner_azerbaijani_extended`):** Contains `15,000` filtered, source-balanced rows derived from [`LocalDoc/pii_ner_azerbaijani_extended`](https://huggingface.co/datasets/LocalDoc/pii_ner_azerbaijani_extended) (licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), Licensor: LocalDoc; includes GPT-4-generated rows per the upstream dataset card). Changes made: filtered out rows colliding with Pool A/CC0 names, non-birth `DATE` rows, and `DRIVERLICENSENUM` rows, dropped `TIME`/`AGE`, mapped `ZIPCODE` to `POSTCODE`, and expanded stem spans to full Azerbaijani inflected words.
- **Arm `L2` dev companion (`LocalDoc/private_ner_azerbaijani_v2`):** Audited on dev only; fine-tuned from `LocalDoc/private_ner_azerbaijani_v2` (CC BY 4.0, base `FacebookAI/xlm-roberta-base` MIT).
- **Non-commercial baseline (`R3` / `LocalDoc/pii-ner-azerbaijani-v4`):** `CC-BY-NC-4.0`; used strictly as a held-out evaluation baseline, never for training data, pseudo-labels, or initialization.
