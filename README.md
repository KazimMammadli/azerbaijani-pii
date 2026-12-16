# azerbaijani-pii

[![tests](https://github.com/KazimMammadli/azerbaijani-pii/actions/workflows/tests.yml/badge.svg)](https://github.com/KazimMammadli/azerbaijani-pii/actions/workflows/tests.yml)
[![licence: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/licence-PolyForm%20Noncommercial%201.0.0-blue)](LICENSE.md)
![python 3.11](https://img.shields.io/badge/python-3.11-blue)

Detection and masking of personal data (PII) in Azerbaijani text: names, ID and bank numbers, contact details and
addresses. The repository holds the synthetic-data generator, training code, a rule layer and an
evaluation harness that measures how much personal data is still visible after masking.

> **Model weights, datasets and evaluation texts are not released.** There is no model download and no hosted
> service. This is code and documentation of the method and its measured results.

## Demo

https://github.com/user-attachments/assets/a4a121a8-99d8-4916-bbc1-56497a3ef8fd

A 2:39 walkthrough with English narration and burned-in subtitles (also as a
[file](docs/demo/azerbaijani-pii-demo.mp4) and [SRT subtitles](docs/demo/azerbaijani-pii-demo.en.srt)). Every masked
output in it is a real run of the full system on a laptop GPU; the input sentences and the people in them are
invented.

## Results at a glance

Person names left visible after masking, on 36 real Azerbaijani texts with 216 names. A name counts as hidden when at
least half of it is masked; the strict column needs the whole name masked. F1 is span-level micro F1 over 18 labels on
800 held-out synthetic documents.

| System | Names visible | Names visible, strict | F1, synthetic |
|---|---:|---:|---:|
| Earlier GLiNER model alone | 6.94% (15/216) | – | – |
| Fine-tuned model alone | 4.17% (9/216) | 4.63% | – |
| **Full system: model + rule layer** | **1.39% (3/216)** | **1.85% (4/216)** | **0.948** |
| Ensemble with an mDeBERTa model (not deployed) | 0.00% (0/216) | 0.46% | 0.946 |

For the full system the 95% confidence interval of the first figure is 0.0–3.8%, and it masks 1.44% of PII-free
neutral characters by mistake. A 10-word sentence takes 42 ms on a laptop GPU
(RTX 3060, PyTorch) and 57 ms on CPU (ONNX Runtime, FP32), median.

Read these numbers with their caveats: the real-text set has been reused across development rounds, most of its
names also appear in training data, and it contains no identifiers.

### Fresh test set (OOG-test2)

Because of those caveats, a new real-text test set was built and used once: 126 news and Wikipedia texts with 664
person names, annotated independently twice and adjudicated, none overlapping earlier sets; 134 of the names are not
in the training name lists. On this set the leak rates are higher:

| System | Names visible | Strict | Unseen names visible | Non-PII chars masked |
|---|---:|---:|---:|---:|
| Fine-tuned model alone | 5.27% (35/664) | 35 | 0.75% (1/134) | 0.37% |
| **Full system: model + rule layer** | **4.67% (31/664)**, CI 3.3–6.6% | 31 | 0.75% (1/134) | 0.51% |
| Ensemble with mDeBERTa + rule layer | 1.66% (11/664), CI 0.9–2.9% | 11 | 0.00% (0/134) | 0.79% |

CIs are 95% Wilson intervals. Leaks come mostly from names the model has seen, so context, not name novelty, is the
main failure. No system reaches zero leaks. Details: [`reports/16_oog_test2.md`](reports/16_oog_test2.md). Full tables and disclosures are in
[`MODEL_CARD.md`](MODEL_CARD.md) and [`reports/12_final_evaluation.md`](reports/12_final_evaluation.md).

## Examples

Outputs of the full system (persons and numbers invented, except the public figures in case 6).

| # | Input | Output |
|---|---|---|
| 1 | `Salam, men Ramil Huseynov. Telefonum +994553217788, emailim ramil.huseynov91@gmail.com. Zeng edin.` | `Salam, men [GIVENNAME] [SURNAME]. Telefonum [TELEPHONENUM], emailim [EMAIL]. Zeng edin.` |
| 2 | `Müqaviləni Мамедов Эльчин Рафикович imzalayıb, şahid isə Səmədova Lalə olub.` | `Müqaviləni [SURNAME] [GIVENNAME] [SURNAME] imzalayıb, şahid isə [SURNAME] [GIVENNAME] olub.` |
| 3 | `Kamranın qardaşı Vüsalla danışdım. Nigara de ki, Fəridədən məktub gəlib, Toğrula da xəbər ver.` | `[GIVENNAME] qardaşı [GIVENNAME] danışdım. [GIVENNAME] de ki, [GIVENNAME] məktub gəlib, [GIVENNAME] da xəbər ver.` |
| 4 | `Nəriman Nərimanov metrosundan çıxıb Heydər Əliyev Mərkəzinə getdik, sonra Kapital Bank-ın filialına baxdıq.` | unchanged (eponyms and organisation kept visible) |
| 5 | `Şəxsiyyət vəsiqəsi: AZE 12345678, FİN: 5ZK8L2P. Pasport: C01234567.` | `Şəxsiyyət vəsiqəsi: [IDCARDNUM], FİN: [FIN]. Pasport: [PASSPORTNUM].` |
| 6 (failure) | `Prezident İlham Əliyev Bakıda Fransa səfiri ilə görüşüb. Görüşdə xarici işlər naziri Ceyhun Bayramov da iştirak edib.` | `Prezident İlham Əliyev Bakıda Fransa səfiri ilə görüşüb. Görüşdə xarici işlər naziri [GIVENNAME] [SURNAME] da iştirak edib.` |

Case 6 is a known miss: in a nominative news sentence the first public figure stays visible. It is kept as an
`xfail` regression case in `tests/test_smoke.py`.

## Why Azerbaijani is hard

- **Case suffixes.** Names arrive inflected (`Əliyevə`, `Rəşadın`, `Fəridədən`), so dictionary matching misses most forms.
- **Eponyms.** `Heydər Əliyev Mərkəzi` contains a person name but is a place and should stay visible.
- **Names that are common words.** `Azad`, `Gül`, `Ümid`.
- **Mixed spelling.** Azerbaijani Latin, ASCII-only (`Aliyev`), Cyrillic and look-alike Cyrillic letters inside Latin words.
- **Chat text** without capitalisation.

## How it works

```mermaid
flowchart LR
    G[("Synthetic data<br/>74,789 rows")] --> M["Fine-tuned GLiNER<br/>18 labels"]
    M --> R["Rule layer"]
    R --> O["Masked text"]
```

1. **Synthetic data** (`src/gen2/`): template-driven contracts, forms, statements, news, biographies and chat, with
   valid-checksum identifiers (IBAN mod-97, card Luhn), all six grammatical cases and spelling noise
   ([`DATA_CARD.md`](DATA_CARD.md)).
2. **Model** (`src/pii_train/`, `kaggle/kernels/`): `urchade/gliner_multi-v2.1` fine-tuned on 74,789 rows with an
   18-label prompt and per-label thresholds.
3. **Rule layer** (`src/redact/postproc.py`): deterministic rules for identifiers, contact data, initials,
   patronymics and within-document propagation, with no hard-coded person-name lists.
4. **Leakage metric** (`src/leak/`): per-span share of personal data left visible, with document bootstrap CIs,
   plus the share of neutral text masked by mistake.

Deployment target: Python + ONNX Runtime, FP32. Dynamic INT8 quantisation broke the GLiNER model (it leaked 94.69% of
names on `oog_dev`); the mDeBERTa baseline works in INT8. An `mDeBERTa` token classifier
and a two-model ensemble were evaluated for comparison; the ensemble is the only system that passes every
pre-registered per-label gate on synthetic data, but it is not deployed.

## Limitations

- Real-document quality is measured only for person names, on a reused set with familiar names and one annotator.
- The full system misses the pre-registered recall gate for `BANKACCOUNT` (79%) and `VEHICLEPLATE` (92%)
  on synthetic data, and flags a false span in 33% of PII-free synthetic documents.
- Tested only on clean typed text, not on text extracted from scanned documents (OCR), where letter errors are
  common. Azerbaijani only.
- Masking is not anonymisation: context and quasi-identifiers can still identify a person.

More in [`MODEL_CARD.md`](MODEL_CARD.md#limitations).

## Roadmap

- Distil the ensemble into one GLiNER model using pseudo-labelled real text.
- Raise `BANKACCOUNT` and `VEHICLEPLATE` recall; cut false positives on PII-free text.
- A second independent annotation of the real-text set and a new, untouched real-text test set.
- Keep fully Cyrillic words intact in look-alike-letter folding; fix the nominative public-figure miss.

## Repository map

| Path | Content |
|---|---|
| `src/gen2/` | Synthetic document generator |
| `src/pii_train/` | Training and inference wrappers, span metrics, `mask` CLI |
| `src/redact/` | Rule layer, rule redactors, look-alike letter folding |
| `src/leak/` | Leakage metric and report tables |
| `src/generator/` | First-generation document generator (morphology helpers reused by `src/gen2/`) |
| `scripts/` | Stages numbered in the order of the work; the final method uses `11` (training data), `13` (evaluation), `14` (ONNX export) and `15` (strict re-score). Full list in [`reports/README.md`](reports/README.md) |
| `kaggle/` | Kaggle bundling code and the training and evaluation kernels |
| `reports/` | Numbered study reports, see [`reports/README.md`](reports/README.md) |
| `data/eval/`, `data/gen2*/` | Evaluation summaries, build statistics and checksums (no dataset files) |
| `tests/` | Unit and regression tests |

## Running the code

The code is tested on Python 3.11.

```bash
pip install -r requirements.txt
pytest -m "not slow"
```

Without weights, the rule layer alone still runs. It masks identifiers and contact data (FIN, IBAN, card,
phone, e-mail, ID numbers, patronymic markers), but not names:

```bash
python -m src.pii_train.api --rules-only --text "FİN: 5ZK8L2P, tel. +994 50 123 45 67, e-poçt test@example.com"
# FİN: [FIN], tel. [TELEPHONENUM], e-poçt [EMAIL]
```

With a trained GLiNER model directory of your own, the full system is
`--model <dir> --thresholds data/eval/final/label_thresholds.json --postproc`.

Tests that need the unreleased datasets (`needs_data`) or weights (`slow`, including the smoke cases) skip.
Rebuilding the training data and models needs those inputs plus private Kaggle datasets; the chain is documented in
[`DATA_CARD.md`](DATA_CARD.md#6-rebuilding-the-training-data) for transparency.

## Background

The project started as retrieval over scanned Azerbaijani documents (internal codename `az-rag`, still visible in
Kaggle kernel and dataset names). An early study of PII leakage through OCR showed that existing Azerbaijani PII
detectors miss many names, and the focus moved to building the PII tagger itself. That OCR study is not part of this
repository.

## Citation

See [`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository" button for it).

Contact: open a GitHub issue.

## Licence

- Code: [PolyForm Noncommercial 1.0.0](LICENSE.md). Commercial use needs a separate licence from the author.
- Reports and documentation: CC BY 4.0.
- Third-party works keep their own licences, see [`NOTICE`](NOTICE).
