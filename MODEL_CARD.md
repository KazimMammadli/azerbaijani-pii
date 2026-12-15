---
language:
  - az
license: other
license_name: not-released
tags:
  - pii
  - ner
  - azerbaijani
  - gliner
---

# Model card: Azerbaijani PII redactor v5 (`G5_tuned + PostProc`)

**The model weights are not released.** There is no download, demo or API. This card documents the system and its
measured behaviour so the reported numbers can be judged. Code is under PolyForm Noncommercial 1.0.0 (see
[`LICENSE.md`](LICENSE.md)); commercial use needs a separate licence from the author. Third-party attributions are in
[`NOTICE`](NOTICE).

## Model details

| | |
|---|---|
| Task | Detect and mask personal data in Azerbaijani text (18 labels: names, identifiers, contact, quasi-identifiers) |
| Primary system | `G5_tuned + PostProc` |
| `G5_tuned` | `urchade/gliner_multi-v2.1` (mdeberta-v3-base backbone) fine-tuned on v5 data, full 18-label prompt per window, per-label thresholds tuned on `gen2/val` |
| `PostProc` | Deterministic structural post-processor, `src/redact/postproc.py`; no hard-coded person-name lists |
| Comparison: `M5_50` | `microsoft/mdeberta-v3-base` token classifier, FP32, seed 43, minimum probability 0.50 |
| Comparison: ensemble | `G5_tuned + M5_50 + PostProc`, union of both models. An upper bound, not deployed |
| Deployment runtime | Python + ONNX Runtime, FP32 (`G5` ONNX file 1157.1 MB) |
| Training data | v5, 74,789 rows, see [`DATA_CARD.md`](DATA_CARD.md) and [`reports/11_v5_data.md`](reports/11_v5_data.md) |

Labels: `GIVENNAME`, `SURNAME`, `PATRONYMIC`; `FIN`, `IDCARDNUM`, `PASSPORTNUM`, `TAXNUM`, `IBAN`, `BANKACCOUNT`,
`CREDITCARDNUMBER`, `VEHICLEPLATE`; `TELEPHONENUM`, `EMAIL`; `DATE` (birth dates), `CITY`, `STREET`, `BUILDINGNUM`,
`POSTCODE`. The post-processor also emits `GIVENNAME_INITIAL`.

`PostProc` rules: identifier and contact rules (e-mail, IBAN mod-97, card Luhn, phone, ID card, tax number, FIN,
`<Name> oğlu/qızı` patronymic; context-blind DATE excluded), single-letter given-name initial next to a detected
surname (Latin and Cyrillic), Arabic nasab (`ibn/bin/binti <Name>`), `<Surname> qardaşları` and
`<Given> xan/şah/paşa/xatun`, genitive author before a quoted work, and within-document propagation of person spans
with score >= 0.55 (excluding eponym headwords). Rules were selected on development data (`oog_dev`, `gen2/val`).

## Intended use

- Pre-processing step that masks personal data in Azerbaijani text before storage, search or analysis, with a human
  check for sensitive material.
- Research on Azerbaijani PII detection and on measuring leakage.

Out of scope:

- Anything that relies on masking as proof of anonymisation or legal compliance. Residual leakage is non-zero and
  quasi-identifiers can still identify a person.
- Languages other than Azerbaijani.
- Images and scans: tested only on clean typed text, not on text extracted from scanned documents (OCR).

## Training data summary

74,789 rows (seed `20261214`): 42,289 rows carried over unchanged from v3 and 32,500 new v5 rows. The v5 rows add
news, public figures, biographies, historical figures, foreign names, and hard negatives (eponyms, titles,
common-word names, person-free prose). v5 uses all name pools of the project, so `gen2/test` is not an unseen-name
test. Full breakdown, licensing and rebuild steps are in [`DATA_CARD.md`](DATA_CARD.md).

## Evaluation

Source: [`reports/12_v5_final_eval.md`](reports/12_v5_final_eval.md), produced by `scripts/13_eval_v5_final.py` and
`scripts/15_oog_strict_coverage.py`. Bootstrap: 1000 document resamples, seed 20261204.

### Real texts: OOG (36 texts, 216 person-name spans)

| System | Leak, >= 50% coverage | 95% CI | Leak, strict 100% coverage |
|---|---:|---|---:|
| `G5_tuned` | 4.17% (9/216) | [0.5%, 8.8%] | 4.63% (10/216) |
| `M5_50` | 3.70% (8/216) | [0.0%, 8.0%] | 4.17% (9/216) |
| **`G5_tuned + PostProc`** | **1.39% (3/216)** | [0.0%, 3.8%] | **1.85% (4/216)** |
| `M5_50 + PostProc` | 1.85% (4/216) | [0.0%, 4.5%] | 2.31% (5/216) |
| `G5_tuned + M5_50 + PostProc` | 0.00% (0/216) | Clopper-Pearson upper bound 1.69% | 0.46% (1/216) |

PII-free neutral characters masked: 1.44% for `G5` systems (gate <= 2.4%), 0.11% for `M5` systems. Person-like
distractors flagged: 11.1% (`G5` systems), 13.0% (`M5` and ensemble).

Disclosures:

- OOG is a **reused, semi-development benchmark**: evaluated 5+ times across v2 to v5, and v3 added OOG-style
  families after v2 missed its gate (6.94%). It is not held-out.
- 180/216 (83%) OOG name spans appear as labelled names in v5 training data: unseen texts, familiar names.
- Single-model annotation; the second independent annotation is pending.
- OOG has no structured identifiers: there is no real-document identifier recall. Text extracted from scanned documents (OCR): not tested.

### Synthetic held-out: `gen2/test` (800 documents, 160 PII-free)

| System | Micro P / R / F1 | Names | Identifiers | Contact | Quasi | PII-free docs with a false span |
|---|---|---:|---:|---:|---:|---:|
| `G5_tuned + PostProc` | 0.9233 / 0.9740 / 0.9480 | 0.9596 | 0.9719 | 1.0000 | 0.9826 | 53/160 (33.1%) |
| `M5_50 + PostProc` | 0.9403 / 0.9746 / 0.9571 | 0.9779 | 0.9927 | 0.9970 | 0.9347 | 2/160 (1.25%) |
| `G5_tuned + M5_50 + PostProc` | 0.9066 / 0.9898 / 0.9464 | 0.9798 | 0.9993 | 1.0000 | 0.9845 | 54/160 (33.8%) |

Pre-registered per-label gates: identifiers >= 97% recall (lower CI >= 93%), contact >= 95%, quasi >= 90%.

- Only the ensemble passes every per-label gate.
- `G5_tuned + PostProc` fails `BANKACCOUNT` (79.35%, lower CI 74.14%, n=276) and `VEHICLEPLATE` (91.76%, n=182).
- `M5_50 + PostProc` fails `VEHICLEPLATE` (93.41%) and `BUILDINGNUM` (89.45%).
- `G5` raises a false span in 33.1% of PII-free documents (188 spans, 1.70% of neutral characters).
- `PostProc` adds 278 counted false positives on `gen2/test` (`G5`: 395 to 673). 202 of them are `GIVENNAME_INITIAL`
  spans, a label `gen2/test` does not annotate. The other 76 (`FIN` +25, `EMAIL` +24, `TELEPHONENUM` +10, `TAXNUM` +8,
  `SURNAME` +6, `CREDITCARDNUMBER` +2, `PATRONYMIC` +1) were not checked for whether they are distractor matches
  or boundary mismatches.
- `gen2/test` shares name pools with v5 training by design.

### `v1_test`, ground-truth text (`gt__C0`, 140 documents)

| System | Direct + contact page leak | Any-PII page leak | Neutral chars masked | Non-ID distractors flagged |
|---|---:|---:|---:|---:|
| `G5_tuned` | 3.35% | 13.88% | 0.11% | 12.7% |
| `G5_tuned + PostProc` | 1.44% | 11.96% | 0.67% | 12.7% |
| `M5_50 + PostProc` | 1.44% | 17.22% | 0.17% | 15.7% |
| `G5_tuned + M5_50 + PostProc` | 0.96% | 10.05% | 0.76% | 15.7% |

Only the ground-truth text of these pages was used; text extracted from the page images (OCR) was not tested.

### Hand-written smoke cases

30 original cases in `tests/test_v5_smoke.py` (the file has 32 with 2 public-figure probes). `G5_tuned + PostProc` left 3 of 96 must-mask strings unmasked and over-masked
0 of 20 keep strings. The two known misses are marked `xfail`:

- nominative public-figure news sentence (`Prezident İlham Əliyev Bakıda ... görüşüb`): the name gets a score near 0;
- common-word name `Ümidin` inside a longer text.

The cases are author-written and few; this is a regression check, not a benchmark.

### Latency (RTX 3060 Laptop GPU, Ryzen 9 5980HX CPU; p50 / p95)

| Component | Runtime | 10 words | 89 words |
|---|---|---:|---:|
| `G5` | PyTorch GPU | 42.3 / 43.6 ms | 106.5 / 107.6 ms |
| `G5` | PyTorch CPU | 170.3 / 170.7 ms | 499.9 / 499.9 ms |
| `G5` | ONNX Runtime FP32 CPU | 56.7 / 73.4 ms | 403.7 / 418.8 ms |
| `PostProc` | Python CPU | 0.1 / 0.1 ms | 0.5 / 0.6 ms |
| `M5` | PyTorch GPU | 27.8 / 28.0 ms | 63.9 / 68.3 ms |
| `M5` | ONNX Runtime INT8 CPU (337.77 MB) | 29.4 / 35.4 ms | 181.6 / 196.5 ms |

`rust_redactor/` benchmarks `G5` through `gline-rs` + `ort` (FP32 CPU, one threshold, no post-processor): 80.4 / 82.4 ms
(10 words) and 353.3 / 362.6 ms (89 words). It is a latency measurement only, not a redactor.

## Limitations

- Weights are not released.
- Quality on real documents is measured only for person names (OOG) and only on a reused benchmark with familiar
  names. Identifier and quasi-identifier recall on real documents is not measured.
- The single-model system fails two per-label gates on synthetic data, and `G5` raises false spans on a third of
  PII-free synthetic documents.
- Public-figure names in a nominative news pattern and names that are also common words can be missed.
- INT8 dynamic quantisation breaks GLiNER (94.69% leak on `oog_dev`), so the 1157.1 MB FP32 model is required on CPU.
- Synthetic training and test data: identifier formats are plausible, not verified against real documents.
- Tested only on clean typed text, not on text extracted from scanned documents (OCR), and only on Azerbaijani.
- Masking reduces exposure; it does not anonymise.

## Weights and licence

The weights are not released. Code: PolyForm Noncommercial 1.0.0. Reports and
documentation: CC BY 4.0. Commercial use needs a separate licence from the author.
