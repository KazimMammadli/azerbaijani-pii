# azerbaijani-pii

[![tests](https://github.com/KazimMammadli/azerbaijani-pii/actions/workflows/tests.yml/badge.svg)](https://github.com/KazimMammadli/azerbaijani-pii/actions/workflows/tests.yml)
[![licence: Apache 2.0](https://img.shields.io/badge/licence-Apache%202.0-blue)](LICENSE)
![python 3.11](https://img.shields.io/badge/python-3.11-blue)
[![live demo](https://img.shields.io/badge/live%20demo-Hugging%20Face-blue)](https://huggingface.co/spaces/kazimammad/azerbaijani-pii)

Detection and masking of personal data (PII) in Azerbaijani text: names, ID and bank numbers, contact details and
addresses. The repository holds the synthetic-data generator, training code, a rule layer and an
evaluation harness that measures how much personal data is still visible after masking.

[![Personal data in a form, a chat message and inflected names being masked](docs/demo/azerbaijani-pii-preview.webp)](#demo)

> **[Try the live demo](https://huggingface.co/spaces/kazimammad/azerbaijani-pii)** (invented data only) or
> **[download the model](https://huggingface.co/kazimammad/azerbaijani-pii-v8)** and run it on your own machine. Datasets and evaluation texts
> are not released.

## Results at a glance

The current system (v8) is one fine-tuned mDeBERTa model with a rule layer. It was scored once on a new test set of
1,044 texts with 6,009 PII items, after the model, thresholds and rules were fixed.

| Metric | Result | 95% interval |
|---|---:|---|
| **PII left visible (leak)** | **1.95%** (117/6,009) | 1.50–2.43% |
| Names left visible | 17 of 2,485 | |
| PII-free texts with a false mask | 7.1% (28/392) | 4.8–9.8% |
| Non-PII characters masked | 0.39% | 0.31–0.48% |
| **F1**, strict span and label, 15 labels | **0.933** | 0.925–0.940 |

An item counts as visible when less than half of it is masked. 794 of the texts were written by LLMs and 250 are real
web and Wikipedia paragraphs; the labels were made by LLM annotators and not checked by a human. How the set was
built, results per label and text type: [`reports/17_oog_test5.md`](reports/17_oog_test5.md).

Median time end to end (PyTorch, RTX 3060 laptop GPU / Ryzen 9 5980HX CPU, 2026-12-28): 29 ms / 92 ms for 12 words,
66 ms / 213 ms for 89 words.

## Comparison with other open models

On the same test set, each model is scored only on the label types it is meant to find, and v8 on the same items.

| Model | Its leak | v8 leak, same items | Names leaked (v8: 0.09%) | Clean texts with a false mask (v8: 7.1%) |
|---|---:|---:|---:|---:|
| newmean-ai/pii-large | 10.1% | **1.8%** | 8.3% | 16.1% |
| LocalDoc v4.1 | 12.1% | **1.9%** | 10.3% | 7.4% |
| pii_mbert_az | 18.7% | **0.9%** | 18.8% | 27.8% |
| gliner_multi_pii-v1 | 23.5% | **1.8%** | 5.4% | 32.9% |
| LocalDoc v3 | 29.1% | **1.9%** | 21.4% | 49.2% |
| OpenMed privacy-filter v2 | 34.6% | **1.9%** | 32.8% | 74.7% |
| openai/privacy-filter | 41.7% | **2.0%** | 40.3% | 15.3% |

The test set and its label rules are ours, and the GLiNER, OpenMed and OpenAI models do not list Azerbaijani. On
LocalDoc's own benchmark v8 leaks less than LocalDoc v4.1 (1.57% against 8.20%) but masks more clean messages (17.3%
against 11.4%). Method, intervals and settings: [`reports/18_model_comparison.md`](reports/18_model_comparison.md).

## Unusual spelling

Chat messages are often typed without capitals or without Azerbaijani letters. To test this, the same development texts were
rewritten in five ways and masked again.

| Spelling | v8 leak | LocalDoc v4.1 leak | Clean texts with a false mask, v8 |
|---|---:|---:|---:|
| As written | **1.7%** | 26.0% | 7.9% |
| ASCII letters (ə → e, ş → s) | **3.1%** | 27.2% | 9.8% |
| Look-alike Cyrillic letters | **3.2%** | 34.4% | 7.5% |
| Swapped letters | **3.3%** | 27.8% | 9.9% |
| All upper case | **3.7%** | 38.8% | 22.9% |
| All lower case | **9.5%** | 26.0% | 6.2% |

v8 leaks more when a text is fully in lower case, mostly street and city names, and masks more clean texts when it is fully in
capitals. These are 1,622 development texts (3,953 items of the 17 types LocalDoc covers), not the hidden test. Some of v8's
settings were chosen on them, so the gap between the two models is smaller on the hidden test: 1.9% against 12.1%.

## Demo

[Live demo on Hugging Face](https://huggingface.co/spaces/kazimammad/azerbaijani-pii): type a text and see it masked by the current system.

Video, one minute, with sound:

https://github.com/user-attachments/assets/c7000eaf-efc9-4eca-a853-273901ff053d

[Download the MP4](https://github.com/KazimMammadli/azerbaijani-pii/raw/main/docs/demo/azerbaijani-pii-demo.mp4) ·
[subtitles](docs/demo/azerbaijani-pii-demo.en.srt). Every mask is real output of the current system; the people are
invented.

## Quick start

Python 3.11.

```bash
git clone https://github.com/KazimMammadli/azerbaijani-pii && cd azerbaijani-pii
pip install -r requirements.txt
```

Without a model, the rule layer masks identifiers and contact data, but not names:

```bash
python -m src.pii_train.api --rules-only --text "FİN: 5ZK8L2P, tel. +994 50 123 45 67, e-poçt test@example.com"
# FİN: [FIN], tel. [TELEPHONENUM], e-poçt [EMAIL]
```

With the [released model](https://huggingface.co/kazimammad/azerbaijani-pii-v8) (1.1 GB):

```bash
hf download kazimammad/azerbaijani-pii-v8 --local-dir model
python -m src.pii_train.api --v8 --model model --text "..."
python scripts/evaluate.py --model model --data gold.jsonl   # leak, false masks and F1 on your labelled texts
```

To train your own, see [`docs/TRAINING.md`](docs/TRAINING.md).

## Examples

Outputs of the current system (persons and numbers invented, except the public figures in case 5).

| # | Input | Output |
|---|---|---|
| 1 | `Salam, men Ramil Huseynov. Telefonum +994553217788, emailim ramil.huseynov91@gmail.com. Zeng edin.` | `Salam, men [GIVENNAME] [SURNAME]. Telefonum [TELEPHONENUM], emailim [EMAIL]. Zeng edin.` |
| 2 | `Müqaviləni Мамедов Эльчин Рафикович imzalayıb, şahid isə Səmədova Lalə olub.` | `Müqaviləni [SURNAME] [GIVENNAME] [PATRONYMIC] imzalayıb, şahid isə [SURNAME] [GIVENNAME] olub.` |
| 3 | `Kamranın qardaşı Vüsalla danışdım. Nigara de ki, Fəridədən məktub gəlib, Toğrula da xəbər ver.` | `[GIVENNAME] qardaşı [GIVENNAME] danışdım. [GIVENNAME] de ki, [GIVENNAME] məktub gəlib, [GIVENNAME] da xəbər ver.` |
| 4 | `Şəxsiyyət vəsiqəsi: AZE 12345678, FİN: 5ZK8L2P. Pasport: C01234567.` | `Şəxsiyyət vəsiqəsi: [IDCARDNUM], FİN: [FIN]. Pasport: [PASSPORTNUM].` |
| 5 | `Prezident İlham Əliyev Bakıda Fransa səfiri ilə görüşüb. Görüşdə xarici işlər naziri Ceyhun Bayramov da iştirak edib.` | `Prezident [GIVENNAME] [SURNAME] [CITY] Fransa səfiri ilə görüşüb. Görüşdə xarici işlər naziri [GIVENNAME] [SURNAME] da iştirak edib.` |
| 6 | `Sabah saat 15:30-da Gəncə şəhəri, Atatürk prospekti 45, mənzil 12 ünvanında görüşək. Sifariş kodu TR-48213907.` | `Sabah saat [TIME]-da [CITY] şəhəri, [STREET] [BUILDINGNUM], mənzil [BUILDINGNUM] ünvanında görüşək. Sifariş kodu TR-48213907.` |

Thirty more texts with labels and full output, mistakes included: [`data/sample/`](data/sample/README.md).

Names of public figures are masked like any other name. The order code in case 6 is not personal data and stays visible.

## How it works

```mermaid
flowchart LR
    T["Text"] --> M["Fine-tuned mDeBERTa<br/>21 labels"]
    M --> R["Rule layer"]
    R --> O["Masked text"]
```

1. **Training data:** documents from this repository's generator (`src/gen2/`: contracts, forms, statements, chat, with
   valid-checksum identifiers, all six grammatical cases and spelling noise), real paragraphs, and openly licensed rows from LocalDoc,
   which are about 62% of the last stage. See [`DATA_CARD.md`](DATA_CARD.md); sources and licences are in [`NOTICE`](NOTICE).
2. **Model** (`src/pii_train/`): `microsoft/mdeberta-v3-base` fine-tuned as a token classifier. It decides first
   whether a token is PII and only then which label it has, so a token split between two labels is still masked.
   Thresholds are low for names and addresses ([`configs/pii_system_v8.json`](configs/pii_system_v8.json)).
3. **Rule layer** (`src/redact/`): identifiers, contact data, dates, initials, patronymics, streets, building numbers
   and cities, plus context checks that keep order and tracking codes visible. No person-name lists.
4. **Leakage metric** (`src/leak/`): share of personal data left visible, plus the share of neutral text masked by
   mistake.

Labels: given name, surname, patronymic, initial, age; city, street, building number, postcode; phone, e-mail; FIN, ID
card, passport, tax number; card number, bank account, IBAN; date, time, vehicle plate.

## Training and checks

The final model took 11 h 43 min of training on one Tesla T4, in three stages (last stage: 280,499 rows). Settings,
the choices made and how the numbers were checked: [`docs/TRAINING.md`](docs/TRAINING.md).

## Scope

For typed Azerbaijani text; scanned documents (OCR) were not tested. About 2% of PII items stay visible, so sensitive
material still needs a human check, and masking alone is not anonymisation. Details by label and text type are in the
[`MODEL_CARD.md`](MODEL_CARD.md#limitations).

## Why Azerbaijani is hard

- **Case suffixes.** Names arrive inflected (`Əliyevə`, `Rəşadın`, `Fəridədən`), so dictionary matching misses most forms.
- **Eponyms.** `Heydər Əliyev Mərkəzi` contains a person name but is a place and should stay visible.
- **Names that are common words.** `Azad`, `Gül`, `Ümid`.
- **Mixed spelling.** Azerbaijani Latin, ASCII-only (`Aliyev`), Cyrillic and look-alike Cyrillic letters inside Latin words.
- **Chat text** without capitalisation.

## Documentation

| | |
|---|---|
| [`MODEL_CARD.md`](MODEL_CARD.md) | Intended use, results, limitations |
| [`DATA_CARD.md`](DATA_CARD.md) | Training and evaluation data |
| [`docs/TRAINING.md`](docs/TRAINING.md) | Training runs, compute, choices, checks |
| [`docs/LABELLING.md`](docs/LABELLING.md) | What counts as personal data and how it is marked |
| [`data/sample/`](data/sample/README.md) | 30 labelled texts with the system's output |
| [`reports/17_oog_test5.md`](reports/17_oog_test5.md) | Final test, results per label and text type |
| [`reports/18_model_comparison.md`](reports/18_model_comparison.md) | Comparison with seven open PII models |
| [`reports/README.md`](reports/README.md) | Index of all reports, including earlier rounds |
| [`CHANGELOG.md`](CHANGELOG.md) | Versions |

## Repository map

| Path | Content |
|---|---|
| `src/pii_train/` | Training, inference and the command line |
| `src/redact/` | Rule layer |
| `src/gen2/`, `src/generator/` | Synthetic document generators |
| `src/leak/` | Leakage metric of the earlier reports |
| `configs/` | Thresholds of the current system |
| `scripts/` | `evaluate.py`, and the numbered steps of the earlier GLiNER system |
| `kaggle/` | Training and evaluation kernels of the earlier system |
| `data/` | Evaluation summaries, build statistics and checksums; no datasets |
| `tests/` | Unit and regression tests: `pytest -m "not slow"` |

Tests that need the unreleased data or earlier models are skipped.

## Background

The project started as retrieval over scanned Azerbaijani documents (internal codename `az-rag`, still visible in
Kaggle kernel and dataset names). An early study of PII leakage through OCR showed that existing Azerbaijani PII
detectors miss many names, and the focus moved to building the PII tagger itself. That OCR study is not part of this
repository.

## Citation

See [`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository" button for it).

Contact: open a GitHub issue.

## Licence

- Code: [Apache 2.0](LICENSE).
- Model weights ([Hugging Face](https://huggingface.co/kazimammad/azerbaijani-pii-v8)): CC BY 4.0.
- Reports, documentation and the [sample texts](data/sample/README.md): CC BY 4.0.
- Third-party works keep their own licences, see [`NOTICE`](NOTICE).
