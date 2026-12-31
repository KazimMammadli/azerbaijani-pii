---
language:
  - az
license: cc-by-4.0
base_model: microsoft/mdeberta-v3-base
pipeline_tag: token-classification
tags:
  - pii
  - ner
  - azerbaijani
---

# Model card: Azerbaijani PII redactor (mDeBERTa + rule layer, v8)

The weights are on [Hugging Face](https://huggingface.co/kazimammad/azerbaijani-pii-v8) (CC BY 4.0), and the system can be tried in a [live demo](https://huggingface.co/spaces/kazimammad/azerbaijani-pii).
This card documents the system and its measured behaviour so the reported numbers can be judged. Code is under Apache 2.0
(see [`LICENSE`](LICENSE)). Third-party attributions are in [`NOTICE`](NOTICE).

## Model details

| | |
|---|---|
| Task | Detect and mask personal data in Azerbaijani text |
| System | One token classifier plus the rule layer: `load_v8` in `src/pii_train/api.py`, set up by `configs/pii_system_v8.json` |
| Model | `microsoft/mdeberta-v3-base` fine-tuned in successive rounds; last round: one epoch on 280,499 rows, learning rate 1e-5, seed 42 |
| Decision | A token is PII when 1 − P(O) reaches the threshold of its most likely label: 0.02 for names, 0.1 for city, street, building number and postcode, 0.5 for the rest |
| Rule layer | `src/redact/postproc.py` with street, building-number and city rules; no person-name lists. The city rule uses a place list built from GeoNames |
| Selection | Learning rate, thresholds and rules were chosen on development data only |
| Runtime | Python + PyTorch |

Labels: `GIVENNAME`, `SURNAME`, `PATRONYMIC`, `GIVENNAME_INITIAL`, `AGE`; `CITY`, `STREET`, `BUILDINGNUM`, `POSTCODE`;
`TELEPHONENUM`, `EMAIL`; `FIN`, `IDCARDNUM`, `PASSPORTNUM`, `TAXNUM`; `CREDITCARDNUMBER`, `BANKACCOUNT`, `IBAN`; `DATE`
(any calendar date), `TIME`, `VEHICLEPLATE`. Driving-licence numbers have no label of their own and are treated as
`PASSPORTNUM`; how well they are caught was not measured.

## Intended use

- Pre-processing step that masks personal data in Azerbaijani text before storage, search or analysis, with a human
  check for sensitive material.
- Research on Azerbaijani PII detection and on measuring leakage.

Out of scope:

- Anything that relies on masking as proof of anonymisation or legal compliance. Residual leakage is non-zero and
  quasi-identifiers can still identify a person.
- Languages other than Azerbaijani.
- Images and scans: tested only on typed text, not on text extracted from scanned documents (OCR).

## Training

About 62% of the last-stage rows come from LocalDoc's openly licensed PII dataset, with labels corrected. The rest are
documents from this repository's generator, LLM-written texts and real web and Wikipedia paragraphs. See [`DATA_CARD.md`](DATA_CARD.md); sources and licences are in [`NOTICE`](NOTICE).

Three stages, 11 h 43 min in total on one Tesla T4 (Kaggle). Stages, settings and checks:
[`docs/TRAINING.md`](docs/TRAINING.md). Carbon emissions were not measured.

## Evaluation

OOG-test5: 1,044 texts, 6,009 PII items, 392 texts without PII, scored once after everything was fixed.

| Metric | Result | 95% interval |
|---|---:|---|
| Leak (less than half of the item masked) | 1.95% (117/6,009) | 1.50–2.43% |
| Any character visible | 2.28% | 1.82–2.78% |
| Clean texts with a false mask | 7.1% (28/392) | 4.8–9.8% |
| Non-PII characters masked | 0.39% | 0.31–0.48% |
| F1, strict span and label, 15 labels | 0.933 | 0.925–0.940 |

Most of the texts are LLM-written, the labels come from LLM annotators, and no human checked them. Construction,
results per label and per text type: [`reports/17_oog_test5.md`](reports/17_oog_test5.md).

Against seven other open PII models on the same set, v8 leaked least: [`reports/18_model_comparison.md`](reports/18_model_comparison.md).

Smoke cases: `tests/test_smoke.py` has 32 author-written cases. 31 pass; the known error masks part of a metro
station's name as a city. This is a regression check, not a benchmark.

Latency, end to end, PyTorch, 60 runs after warm-up (2026-12-28; RTX 3060 Laptop GPU, Ryzen 9 5980HX CPU; p50 / p95):

| Device | 12 words | 89 words |
|---|---:|---:|
| GPU | 28.7 / 29.6 ms | 65.9 / 66.2 ms |
| CPU | 91.8 / 101.9 ms | 213.1 / 218.8 ms |

## Limitations

- Building numbers (36 of 410), postcodes (18 of 119), cities (22 of 472), initials (15 of 359) and clock times
  (12 of 348) leak most. Short chat messages leak more (4.9%) than documents (0.9%).
- Text fully in lower case leaks more: 9.5% against 1.7% for the same development texts as written, mostly streets and
  cities. Fully in capitals, 22.9% of clean texts get a false mask instead of 7.9%
  ([table](README.md#unusual-spelling)).
- Codes that look like PII are the main source of false masks: an order or product number can be taken for a FIN or a
  tax number. Text full of such codes is masked by mistake more often than the 7.1% above.
- Organisation names have no label.
- Identifier formats in the training data are plausible, not verified against real documents.
- Tested only on typed text and only on Azerbaijani.
- Masking reduces exposure; it does not anonymise.

## Earlier system: GLiNER + rule layer (2026-12-16)

Kept as a record; these numbers come from other test sets and cannot be compared with the ones above. Its labels were
18 and `DATE` meant birth dates only. "Ensemble" is the union of the GLiNER model and an earlier mDeBERTa model.
Source: [`reports/12_final_evaluation.md`](reports/12_final_evaluation.md) and
[`reports/16_oog_test2.md`](reports/16_oog_test2.md).

### Real texts: OOG-test2 (126 texts, 664 person-name spans)

A real-text test set, first used for these numbers: news and Wikipedia texts, annotated independently twice and adjudicated, with
no overlap with training or development data. 134 of the 664 names are not in the training name lists. Details:
[`reports/16_oog_test2.md`](reports/16_oog_test2.md).

| System | Leak, >= 50% coverage | 95% CI (Wilson) | Leak, strict 100% coverage | Unseen names leaked | Non-PII chars masked |
|---|---:|---|---:|---:|---:|
| **GLiNER + rule layer** | **4.67% (31/664)** | [3.3%, 6.6%] | 4.67% (31/664) | 1/134 | 0.51% |
| GLiNER alone | 5.27% (35/664) | [3.8%, 7.2%] | 5.27% (35/664) | 1/134 | 0.37% |
| Ensemble (GLiNER + mDeBERTa + rule layer) | 1.66% (11/664) | [0.9%, 2.9%] | 1.66% (11/664) | 0/134 | 0.79% |

The set has no structured identifiers (FIN, IBAN, phone); identifier recall is measured on `gen2/test` below.

### Synthetic held-out: `gen2/test` (800 documents, 160 PII-free)

| System | Micro P / R / F1 | Names | Identifiers | Contact | Quasi | PII-free docs with a false span |
|---|---|---:|---:|---:|---:|---:|
| GLiNER + rule layer | 0.9233 / 0.9740 / 0.9480 | 0.9596 | 0.9719 | 1.0000 | 0.9826 | 53/160 (33.1%) |
| Ensemble (model + mDeBERTa baseline + rule layer) | 0.9066 / 0.9898 / 0.9464 | 0.9798 | 0.9993 | 1.0000 | 0.9845 | 54/160 (33.8%) |

Pre-registered per-label gates: identifiers >= 97% recall (lower CI >= 93%), contact >= 95%, quasi >= 90%.

- Only the ensemble passes every per-label gate. GLiNER + rule layer fails `BANKACCOUNT` (79.35%, lower CI 74.14%, n=276)
  and `VEHICLEPLATE` (91.76%, n=182).
- `gen2/test` shares name pools with the current training set by design.

### First-generation test pages (`v1_test`), ground-truth text (140 documents)

`v1_test` is the 140 test documents of the first-generation synthetic corpus, rendered as pages.

| System | Direct + contact page leak | Any-PII page leak | Neutral chars masked | Non-ID distractors flagged |
|---|---:|---:|---:|---:|
| GLiNER + rule layer | 1.44% | 11.96% | 0.67% | 12.7% |
| Ensemble (model + mDeBERTa baseline + rule layer) | 0.96% | 10.05% | 0.76% | 15.7% |

Only the ground-truth text of these pages was used; text extracted from the page images (OCR) was not tested.

### Latency (measured 2026-12-16; RTX 3060 Laptop GPU, Ryzen 9 5980HX CPU; p50 / p95)

| System | Runtime | 10 words | 89 words |
|---|---|---:|---:|
| GLiNER + rule layer, end to end | PyTorch GPU | 24.9 / 26.2 ms | 38.6 / 39.6 ms |
| GLiNER + rule layer, end to end | PyTorch CPU | 166.5 / 172.8 ms | 339.7 / 353.0 ms |
| Ensemble, end to end | PyTorch GPU | 43.8 / 44.8 ms | 64.7 / 66.0 ms |
| Ensemble, end to end | PyTorch CPU | 241.4 / 245.5 ms | 601.2 / 607.4 ms |

## Weights and licence

Weights of v8: CC BY 4.0, on [Hugging Face](https://huggingface.co/kazimammad/azerbaijani-pii-v8). Weights of earlier systems are not released. Code: Apache 2.0. Reports, documentation and the sample texts in `data/sample/`: CC BY 4.0.
