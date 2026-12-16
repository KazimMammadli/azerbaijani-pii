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

# Model card: Azerbaijani PII redactor (GLiNER + mDeBERTa + rule layer)

**The model weights are not released.** There is no model download and no hosted service; a recorded walkthrough is
linked from the [README](README.md#demo). This card documents the system and its measured behaviour so the reported
numbers can be judged. Code is under PolyForm Noncommercial 1.0.0 (see [`LICENSE.md`](LICENSE.md)); commercial use
needs a separate licence from the author. Third-party attributions are in [`NOTICE`](NOTICE).

## Model details

| | |
|---|---|
| Task | Detect and mask personal data in Azerbaijani text (18 labels: names, identifiers, contact, quasi-identifiers) |
| Best configuration (ensemble) | The fine-tuned GLiNER model (per-label thresholds) and the mDeBERTa model, union of both, plus the rule layer. All results below are for this configuration |
| Command-line tool | Runs GLiNER + rule layer (`src/pii_train/api.py`) |
| The model | `urchade/gliner_multi-v2.1` (mdeberta-v3-base backbone) fine-tuned on the current training set, full 18-label prompt per window, per-label thresholds tuned on `gen2/val` (the synthetic validation documents) |
| The rule layer | Deterministic structural rules, `src/redact/postproc.py`; no hard-coded person-name lists |
| The mDeBERTa model | `microsoft/mdeberta-v3-base` token classifier trained on the same data, FP32, seed 43, minimum probability 0.50 |
| Runtime | Python + PyTorch |
| Training data | The current training set, 74,789 rows, see [`DATA_CARD.md`](DATA_CARD.md) and [`reports/11_training_data.md`](reports/11_training_data.md) |

Labels: `GIVENNAME`, `SURNAME`, `PATRONYMIC`; `FIN`, `IDCARDNUM`, `PASSPORTNUM`, `TAXNUM`, `IBAN`, `BANKACCOUNT`,
`CREDITCARDNUMBER`, `VEHICLEPLATE`; `TELEPHONENUM`, `EMAIL`; `DATE` (birth dates), `CITY`, `STREET`, `BUILDINGNUM`,
`POSTCODE`. The rule layer also emits `GIVENNAME_INITIAL`.

Rule layer: identifier and contact rules (e-mail, IBAN mod-97, card Luhn, phone, ID card, tax number, FIN,
`<Name> oğlu/qızı` patronymic; context-blind DATE excluded), single-letter given-name initial next to a detected
surname (Latin and Cyrillic), Arabic nasab (`ibn/bin/binti <Name>`), `<Surname> qardaşları` and
`<Given> xan/şah/paşa/xatun`, genitive author before a quoted work, and within-document propagation of person spans
with score >= 0.55 (excluding eponym headwords). Rules were selected on development data: `oog_dev` (a real-text
development set, separate from the test set) and `gen2/val`.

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

74,789 rows (seed `20261214`): 42,289 rows carried over unchanged from an earlier training set and 32,500 new rows.
The new rows add news, public figures, biographies, historical figures, foreign names, and hard negatives (eponyms,
titles, common-word names, person-free prose). The current set uses all name pools of the project, so `gen2/test` (the
held-out synthetic test documents) is not an unseen-name test. Full breakdown, licensing and rebuild steps are in
[`DATA_CARD.md`](DATA_CARD.md).

## Evaluation

Source: [`reports/12_final_evaluation.md`](reports/12_final_evaluation.md), produced by `scripts/13_eval_final.py` and
`scripts/15_oog_strict_coverage.py`. Bootstrap: 1000 document resamples, seed 20261204. OOG-test2 results: [`reports/16_oog_test2.md`](reports/16_oog_test2.md); latency: `scripts/17_bench_ensemble_latency.py` in the development repository.

### Real texts: OOG-test2 (126 texts, 664 person-name spans)

A fresh real-text test set used once: news and Wikipedia texts, annotated independently twice and adjudicated, with
no overlap with training or development data. 134 of the 664 names are not in the training name lists. Details:
[`reports/16_oog_test2.md`](reports/16_oog_test2.md).

| System | Leak, >= 50% coverage | 95% CI (Wilson) | Leak, strict 100% coverage | Unseen names leaked | Non-PII chars masked |
|---|---:|---|---:|---:|---:|
| **Ensemble (model + mDeBERTa + rule layer)** | **1.66% (11/664)** | [0.9%, 2.9%] | 1.66% (11/664) | 0/134 | 0.79% |

The set has no structured identifiers (FIN, IBAN, phone); identifier recall is measured on `gen2/test` below.

### Synthetic held-out: `gen2/test` (800 documents, 160 PII-free)

| System | Micro P / R / F1 | Names | Identifiers | Contact | Quasi | PII-free docs with a false span |
|---|---|---:|---:|---:|---:|---:|
| Ensemble (model + mDeBERTa baseline + rule layer) | 0.9066 / 0.9898 / 0.9464 | 0.9798 | 0.9993 | 1.0000 | 0.9845 | 54/160 (33.8%) |

Pre-registered per-label gates: identifiers >= 97% recall (lower CI >= 93%), contact >= 95%, quasi >= 90%.

- The ensemble passes every per-label gate.
- `gen2/test` shares name pools with the current training set by design.

### First-generation test pages (`v1_test`), ground-truth text (140 documents)

`v1_test` is the 140 test documents of the first-generation synthetic corpus, rendered as pages.

| System | Direct + contact page leak | Any-PII page leak | Neutral chars masked | Non-ID distractors flagged |
|---|---:|---:|---:|---:|
| Ensemble (model + mDeBERTa baseline + rule layer) | 0.96% | 10.05% | 0.76% | 15.7% |

Only the ground-truth text of these pages was used; text extracted from the page images (OCR) was not tested.

### Hand-written smoke cases

`tests/test_smoke.py` has 32 cases: 30 original cases and 2 public-figure probes. The result below refers to the 30
original cases only. On them GLiNER + rule layer left 3 of 96 must-mask strings unmasked and over-masked 0 of 20 keep
strings. The two known misses are marked `xfail`:

- nominative public-figure news sentence (`Prezident İlham Əliyev Bakıda ... görüşüb`): the name gets a score near 0;
- common-word name `Ümidin` inside a longer text.

The cases are author-written and few; this is a regression check, not a benchmark.

### Latency (measured 2026-12-16; RTX 3060 Laptop GPU, Ryzen 9 5980HX CPU; p50 / p95)

| System | Runtime | 10 words | 89 words |
|---|---|---:|---:|
| Ensemble, end to end | PyTorch GPU | 25.3 / 25.6 ms | 43.6 / 43.9 ms |
| Ensemble, end to end | PyTorch CPU | 196.8 / 199.8 ms | 488.7 / 495.3 ms |

## Limitations

- Weights are not released: there is no model download and no hosted service.
- Quality on real documents is measured only for person names (OOG-test2). Identifier and quasi-identifier recall is
  measured on synthetic documents only.
- The ensemble raises a false span in 33.8% of PII-free synthetic documents.
- Public-figure names in a nominative news pattern and names that are also common words can be missed.
- Synthetic training and test data: identifier formats are plausible, not verified against real documents.
- Tested only on clean typed text, not on text extracted from scanned documents (OCR), and only on Azerbaijani.
- Masking reduces exposure; it does not anonymise.

## Weights and licence

The weights are not released. Code: PolyForm Noncommercial 1.0.0. Reports and
documentation: CC BY 4.0. Commercial use needs a separate licence from the author.
