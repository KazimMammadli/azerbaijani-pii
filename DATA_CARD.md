---
language:
  - az
license: cc-by-4.0
task_categories:
  - token-classification
tags:
  - pii
  - ner
  - azerbaijani
  - synthetic
source_datasets:
  - LocalDoc/pii_ner_azerbaijani_extended
---

# Data card: Azerbaijani PII data

This card describes how the training and evaluation data of the current PII redactor are produced. **The JSONL training
datasets are not distributed, and neither are the name lists, the first-generation synthetic corpus or the source
lists of the real-text evaluation sets.** What is in this repository: the generator code, build statistics and
checksums. The v8 model weights are on [Hugging Face](https://huggingface.co/kazimammad/azerbaijani-pii-v8). See [`MODEL_CARD.md`](MODEL_CARD.md). The CC BY 4.0 licence in the
front matter applies to the text of this card and to the 30 labelled sample texts in [`data/sample/`](data/sample/README.md), the only
labelled data released here.

## Training data of the current system (v8)

280,499 rows. Sections 1 to 7 describe the earlier 74,789-row set in detail; v8 was trained on a larger one:

- documents from the generators in this repository, chat and form texts, and LLM-written texts;
- rows from the openly licensed external dataset of section 3.4 (LocalDoc): 172,808 rows, about 62%, a much larger share than
  in the earlier set;
- 28,500 real paragraphs from the Azerbaijani Wikipedia and the Azerbaijani part of FineWeb-2;
- hard negatives: order, tracking and product codes, ordinary words that are also names, organisations.

Labels were cleaned under one written policy. For the real paragraphs they come from an LLM annotator or from the two
previous models; places the policy leaves open are ignored in training. Real paragraphs that share an 8-word sequence
with a test or development set existing at the time were dropped. `DATE` covers any calendar date, `TIME` and `AGE` are
labels, and spans stop before the case suffix (masking extends them to the end of the word). Sources and licences:
[`NOTICE`](NOTICE).

## 1. Why the datasets are not distributed

The training files contain rows derived from
[`LocalDoc/pii_ner_azerbaijani_extended`](https://huggingface.co/datasets/LocalDoc/pii_ner_azerbaijani_extended)
(CC BY 4.0, licensor LocalDoc; about 49K of its rows are GPT-4-generated according to its dataset card). Those rows
were filtered and modified (below). The datasets are rebuilt locally from code and the upstream source instead of
being redistributed.

## 2. Synthetic generator

Two generators live in `src/`:

- `src/gen2/` (main): document families with slot-filled values. Families include account statement, application,
  employment contract, filled form, HR order, insurance policy, invoice, loan agreement, payment order, power of
  attorney, reference letter, rental agreement and PII-free documents. Layouts: formal, form, table, prose, e-mail,
  chat, OCR-like. All six Azerbaijani cases are produced (`nom`, `dat`, `gen`, `acc`, `loc`, `abl`), plus upper-case,
  lower-case and transliterated variants. Identifiers carry valid checksums (IBAN mod-97, card Luhn). Seeded text noise
  (light, medium, OCR-style, homoglyph) is applied to a share of documents. Record format: `docs/gen2_format.md`.
- `src/generator/`: first-generation documents rendered as pages, used for the first-generation test set `v1_test`; its morphology helpers are reused by `src/gen2/`.
  Its corpus (200 documents, five document types, 40 each, 299 pages; 140 of them are the `v1_test` documents) is not distributed.

Annotation policy (`src/gen2/config.py`): `DATE` covers birth dates only; identifiers and contact values are
redacted regardless of owner; names, birth dates and address parts are redacted only for natural persons; spans
include case suffixes (`Əliyevə`, `Bakıda`); single-letter initials are not annotated in `gen2` data (label
`GIVENNAME_INITIAL` exists only as rule-layer output). Synthetic identifier formats are plausible but not
checked against real documents.

## 3. Earlier training set (GLiNER system)

Source: [`reports/11_training_data.md`](reports/11_training_data.md).

74,789 rows = 42,289 rows preserved unchanged from the earlier training set + 32,500 new rows, shuffled with seed
`20261214`. SHA-256 of `train_v5.jsonl`: `d52777b2bab40d651c6d92bc838121c5bd0eecce8bce68720b593e7521a6637f`
(`train_gliner_v5.jsonl` is identical).

### 3.1 New rows by family

Family names carry a `v5_` prefix that marks rows added in the current training set.

| Family | Rows | Content |
|---|---:|---|
| `v5_news_public` | 6,000 | Officials and public figures with titles, heavy case suffixes, optional press-office contacts |
| `v5_news_people` | 5,000 | Athletes, artists, teachers, doctors, scientists, business people, bylines, quotes, initials, capitalised common-word given names |
| `v5_bio` | 4,000 | Encyclopedic biographies; full birth dates are `DATE`, bare years and death dates are not |
| `v5_historical` | 3,000 | Rulers with ordinals outside spans, honorifics, Arabic nasab, single-name figures, religious and mythological figures |
| `v5_foreign` | 3,000 | Foreign persons in Azerbaijani press spelling, European particles outside `SURNAME`, East Asian order, Russian patronymics |
| `v5_hardneg_eponym` | 4,000 | Person-free text with eponyms (streets, metro stations, organisations, works, awards) as hard negatives |
| `v5_mixed_person_eponym` | 3,000 | Person mentions and eponyms in the same text |
| `v5_commonword` | 1,500 | Lower-case common words that are also given names, used as ordinary words, no spans |
| `v5_pii_free` | 3,000 | Prose without person mentions (weather, economy, geography, science, sport tables) |
| **New total** | **32,500** | |
| Rows preserved from the earlier training set | 42,289 | See 3.3 |

### 3.2 Label counts (spans)

| Label | New rows | Full current set |
|---|---:|---:|
| `SURNAME` | 49,497 | 91,526 |
| `GIVENNAME` | 39,086 | 74,263 |
| `TELEPHONENUM` | 1,022 | 25,585 |
| `TAXNUM` | 0 | 21,702 |
| `CITY` | 0 | 20,559 |
| `IBAN` | 0 | 18,635 |
| `FIN` | 0 | 16,851 |
| `STREET` | 0 | 14,785 |
| `DATE` | 1,375 | 13,828 |
| `BUILDINGNUM` | 0 | 13,293 |
| `PATRONYMIC` | 1,147 | 13,288 |
| `EMAIL` | 1,011 | 12,613 |
| `IDCARDNUM` | 0 | 12,498 |
| `POSTCODE` | 0 | 8,791 |
| `PASSPORTNUM` | 0 | 7,891 |
| `CREDITCARDNUMBER` | 0 | 7,827 |
| `VEHICLEPLATE` | 0 | 4,156 |
| `BANKACCOUNT` | 0 | 1,868 |

Rare labels (`BANKACCOUNT`, `VEHICLEPLATE`) have the fewest examples. They are the two labels where the full system
(model + rule layer) fails its per-label gate (see the model card); the data may be a cause, which has not been tested.

Name statistics of the new rows (`scripts/11_check_dataset.py`): 89,730 name spans; 4,104 distinct base given names
(5,256 surface forms); 5,432 distinct base surnames (19,955 surface forms); 41.5% inflected; 34.3% foreign;
23.7% public figures; 0.2% unmatched; most frequent single name string 0.16%. Case distribution: original 86.0%,
upper 7.9%, lower 6.2%.

### 3.3 Rows preserved from the earlier training set (42,289)

| Part | Rows | Notes |
|---|---:|---|
| Base training rows | 38,339 | `gen2` documents (12 PII-bearing families plus PII-free) with case augmentation, real PII-free text, and the filtered LocalDoc rows |
| OOG-style prose families | 3,500 | `customer_chat`, `email_thread`, `news_mention`, `medical_note`, `freeform_complaint`, 700 each |
| Capitalised PII-free hard negatives | 450 | |

These rows come from two earlier rounds: the base rows (first table row) and a later addition (the next two rows). The
OOG-style families were added in the later round, after the model trained on the base rows missed the OOG gate. OOG is
the set of 36 real Azerbaijani texts (216 person-name spans) used as the real-text test set. This is one reason OOG is
treated as a reused benchmark and not a held-out test (see section 5).

### 3.4 External rows: `LocalDoc/pii_ner_azerbaijani_extended`

Filtering code: `src/pii_train/ext_localdoc.py`. From the 530,913-row upstream file: dropped 195,655 rows whose text
contains held-out name tokens, 46,142 rows with a non-birth `DATE`, and 7,951 rows with `DRIVERLICENSENUM`; 281,165 rows
were left before sampling (numbers from `reports/05_own_model.md`). The first model (trained on `train_mixed`) drew 15,000 rows
balanced over the 14 upstream source strata (1,011 to 1,093 rows each). In later rounds (`scripts/09_build_pii_v2_dataset.py`,
carried into the current set), 20,000 rows are drawn with priority for weak or rare labels (`TAXNUM`, `CREDITCARDNUMBER`,
`PASSPORTNUM`, `DATE`); `train_v5.jsonl` holds 20,000 rows of `ext_*` families. Changes made: `ZIPCODE` mapped to `POSTCODE`; `TIME` and `AGE` spans dropped; stem spans expanded to full inflected
words. This notice does not imply endorsement by the licensor.

## 4. Name resources (not distributed)

Built by `scripts/11_fetch_names.py` from Wikidata (CC0) and hand-written lists. The resulting files are not in this
repository; their sizes were:

| File | Rows | Sources |
|---|---:|---|
| `az_given.csv` | 1,624 | Hand-written lists, earlier repository pools, Wikidata Azerbaijani humans (CC0) |
| `az_surnames.csv` | 1,750 | Same, plus morphological surname derivations (`-ov/-ev`, `-li/-lı/-lu/-lü`, `-zadə`) |
| `foreign_given.csv` | 7,690 | Hand-written international names in Azerbaijani press spelling, Wikidata (CC0) |
| `foreign_surnames.csv` | 4,024 | Same, surnames |
| `public_figures.csv` | 8,763 | Hand-written lists; Wikidata humans with an `az.wikipedia.org` article (labels and structured facts only, CC0) |
| `eponyms.csv` | 793 | Hand-written Azerbaijani and international eponyms (toponyms, organisations, works, awards) |

Refetching from Wikidata can change the lists.

Because the current training set includes all project name pools, `gen2/test` (the held-out synthetic test documents,
see section 5) is no longer an unseen-name test, and 83% of OOG person-name spans (180 of 216) appear as labelled names
in the current training data.

## 5. Evaluation sets

| Set | Size | Distribution |
|---|---|---|
| `gen2/test` | 800 documents (160 PII-free) | Held-out synthetic test documents. Not distributed. Rebuilt by the `gen2` scripts; checksum in `data/gen2/FROZEN_GEN2_TEST.sha256` |
| `v1_test` | 140 documents | Not distributed. The 140 test documents of the 200-document first-generation corpus; ground-truth text only, no OCR |
| OOG | 36 real texts, 216 person-name spans | **Not distributed**, nor its source list. Description in `reports/05_oog_set.md` |
| OOG-test5 | 1,044 texts, 6,009 PII items | The **test set** of the current system, scored once. **Not distributed**; `reports/17_oog_test5.md` |
| OOG-test2 | 126 real texts, 664 person-name spans | The real-text test set of the earlier system. Double annotation, adjudicated. **Not distributed**; manifest without text in `reports/16_oog_test2_manifest.json`, description in `reports/16_oog_test2.md` |
| OOG-dev | 143 documents | Development counterpart of OOG. **Not distributed**, nor its source list. Annotation process in `reports/06_oog_dev_adjudication.md` (double annotation, adjudicated) |

OOG is no longer used as a test set: single-model annotation; evaluated 5+ times across successive model rounds, so it is a
reused semi-development benchmark; contains no structured identifiers. OOG-dev was used for rule-layer selection.
Training data has zero text, URL and 8-gram overlap with OOG (checked by `scripts/11_check_dataset.py`).

## 6. Rebuilding the training data

This covers the earlier training set. The v8 build scripts are not in this repository.

The build is deterministic given its inputs and seeds (`20261214` for the current stage). Several inputs are not in this
repository (name lists, first-generation corpus and name pools, the LocalDoc parquet), so the chain is documented for
transparency rather than as a one-command rebuild. In order:

1. `python scripts/11_fetch_names.py` (names; needs network because the raw cache is not shipped).
2. `python scripts/06_build_pii_datasets.py` (`gen2` splits and the filtered LocalDoc rows; needs the upstream
   parquet from Hugging Face).
3. `python scripts/09_build_pii_v2_dataset.py`, then `python scripts/10_build_pii_v3_oog_dataset.py`.
4. `python scripts/11_build_pii_dataset.py` (writes `data/gen2_v5/train_v5.jsonl` and `train_gliner_v5.jsonl`).
5. `python scripts/11_check_dataset.py` (acceptance checks: counts, name coverage, contamination against the frozen
   sets; `--quick` skips the contamination scan).

Compare the result with the SHA-256 in section 3. The chain was not re-run for this card, and a different upstream
snapshot or refetched Wikidata lists may give a different digest.

## 7. Known issues

- Mostly template-generated text: wording is less varied than real documents.
- Identifier formats (`FIN`, `IDCARDNUM`, `PASSPORTNUM`, `BANKACCOUNT`, `VEHICLEPLATE`) are plausible, not verified
  against real documents; IBAN and card numbers pass checksums and could coincide with real numbers by chance.
- About 49K rows of the upstream LocalDoc set are model-generated; the 20,000 used rows inherit that.
- Label counts for several labels come only from the carried-over rows (0 new rows).
- `GIVENNAME_INITIAL` is not annotated in `gen2` data, so rule-layer output for it cannot be scored there.

## 8. Licences

- Reports, the text of this card and the sample texts in `data/sample/`: CC BY 4.0. No other dataset is released.
- Code: Apache 2.0 ([`LICENSE`](LICENSE)).
- Any dataset rebuilt from the LocalDoc rows is a CC BY 4.0 derivative and needs attribution to LocalDoc.
- Wikipedia text is CC BY-SA, FineWeb-2 is ODC-BY, GeoNames is CC BY 4.0. Wikidata content: CC0. Other third-party notices: [`NOTICE`](NOTICE).
