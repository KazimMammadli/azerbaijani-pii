# 00 Tooling check

Date: 2026-12-03. All numbers below were measured by the scripts in `scripts/00_*.py` or read from the cited source. Everything else is "not measured".

## 1. LocalDoc/pii-ner-azerbaijani-v4

Source: HF cache `config.json` (id2label) and `README.md`. Base model LocalDoc/mmBERT-small-en-az (ModernBERT, 69M). **Model license: CC-BY-NC-4.0** (README header). Fine for research and this project, not for commercial use.

**Labels (16 entity types, BIO, 33 classes incl. O):** AGE, BUILDINGNUM, CITY, CREDITCARDNUMBER, DATE, DRIVERLICENSENUM, EMAIL, GIVENNAME, IDCARDNUM, PASSPORTNUM, STREET, SURNAME, TAXNUM, TELEPHONENUM, TIME, ZIPCODE.

| Needed type | Dedicated label in v4? |
|---|---|
| FIN (7-char personal code) | No. Closest is `IDCARDNUM` (the benchmark describes it as "ID / FIN-like identifier") |
| IBAN | No |
| Patronymic ("Vəli oğlu") | No |
| ID card number | `IDCARDNUM` |
| VÖEN | `TAXNUM` |
| Passport | `PASSPORTNUM` |

Post-processing in `pii_ner.py` (lowercasing, word-level decoding, suffix trimming, Luhn filter for cards, 16-digit card length) is applied by `PiiNer.predict`. README-reported strict F1 on the benchmark half unused for checkpoint selection: 0.8507 (their number, not re-measured here).

### Smoke test (13 hand-written sentences; NOT an evaluation, one run, made-up values)

Script: a one-off smoke script (not included). The IBAN passes mod-97 and the card passes Luhn (both checked in the script). The FIN `5ARB7K2`, ID and VÖEN values are made up.

| Sentence content | v4 detections |
|---|---|
| "Əliyev Rəşad ..." | GIVENNAME `Rəşad`. **`Əliyev` missed** |
| "Gülşən Şükürova, Bakı" | GIVENNAME `Gülşən`, SURNAME `Şükürov` (suffix trimmed), CITY `Bakı` |
| "ƏIiyev Rəşad, Bakı" (OCR-like) | GIVENNAME `Rəşad`, CITY. **`ƏIiyev` missed** |
| "Aliyev Rashad, Baki seheri" | SURNAME `Aliyev` (score 0.555), GIVENNAME `Rashad`, CITY `Baki` |
| "Gulsen Sukurova, Baki seheri" | GIVENNAME `Gulsen`, SURNAME `Sukurov`, CITY `Baki` |
| "Ə1iyev Rəşad" | GIVENNAME `Rəşad`. **`Ə1iyev` missed** |
| FIN `5ARB7K2` | IDCARDNUM `5ARB7K2` (label differs from FIN, span correct) |
| IBAN `AZ21NABZ...1944` | **Wrong:** GIVENNAME `IBAN` (the word), ZIPCODE on the whole IBAN (score 0.89) |
| Card, spaced and unspaced | CREDITCARDNUMBER, both forms |
| `+994 50 123 45 67`, `012 345 67 89` | TELEPHONENUM both |
| "Rəşad Vəli oğlu Məmmədov ... Nigar Aydın qızı Hüseynova" | GIVENNAME `Rəşad`, `Vəli`, `Məmmədov` (0.573, should be SURNAME), `Nigar`, `Aydın` (the patronymic is tagged as a given name), SURNAME `Hüseynova` |
| "Nizami küçəsi 45, Bakı" | STREET `Nizami küçəsi`, BUILDINGNUM `45`, CITY `Bakı` |
| ID `AZE1234567`, VÖEN `1234567891`, passport `AA1234567` | PASSPORTNUM on `AZE1234567` and on `AA1234567`. **VÖEN not detected** (the ID card number was labeled PASSPORTNUM) |

Take-away (13 sentences only, so anecdotal): the surnames with an `Ə` start and OCR-damaged forms (`ƏIiyev`, `Ə1iyev`) were all missed, while the ASCII variants and `Şükürova` were found. This matches the project hypothesis but is not a measurement of it. Patronymics are not a separate class, so a patronymic would look like a given name to a downstream user. The IBAN is mislabeled, not just missed. A first-position missed `Əliyev` in a clean sentence is unexpected and worth checking at scale.

## 3. Name lists

Files: `data/names/az_names_cc0.csv` (merged), `data/names/wikidata_az.csv` (Wikidata part). Scripts: `00_fetch_names.py` (Wikidata SPARQL, items with language-of-name = Azerbaijani and an `az` label), `00_merge_names.py`.

| Source | License | Content |
|---|---|---|
| Wikidata SPARQL | CC0 | 149 rows: 84 surnames, 65 given names (41 male, 17 female, 7 unknown gender) |
| sigpwned/popular-names-by-country-dataset (GitHub), AZ rows | CC0 | 28 given names and 10 surnames, most common, derived from Wikipedia lists |
| az.wikipedia category "Azərbaycan soyadları" | CC BY-SA (share-alike) | 93 page titles, not used (mixes non-names such as "Azərbaycanca ad") |
| Ministry of Justice names service (exidmet.justice.gov.az) | not found | Search/lookup service only, no downloadable open list found; not used |

Merged CC0 list: **99 given names (29 with a diacritic, 29%) and 87 surnames (66 with a diacritic, 76%)**. Diacritic = any of ə ı ğ ş ç ö ü (and uppercase, İ).

**Problem:** this is far too small for the planned split into three parts (dev/test documents, stage-2 training, held-out). Not found: any open list in the thousands. Wikidata is also incomplete by nature. The ratio of diacritic given names (29%) is below the 50% target.

## 4. LocalDoc/pii_benchmark

Read via the HF API and README only; the data file was not downloaded.

- Size: 7,887 messages (5,402 positive, 2,485 negative, 1,738 of them hard negatives), 6,867 entity mentions, 15 entity types (no DRIVERLICENSENUM). `data/test.jsonl` is 4,444,539 bytes (x-linked-size). Test split only.
- Format: JSONL, one config, `size_categories: 1K<n<10K`.
- Synthetic messages; real anonymized messages were used only as style examples (README).
- **License: none declared** in the card metadata or README text (checked `cardData`, grep for "licen"). Not gated. Without a stated license the safe reading is all rights reserved; use for evaluation only, do not redistribute, and write to the authors if the report quotes it.

## Implications for the generator

1. **Covered by v4 (use as R3 labels):** GIVENNAME, SURNAME, CITY, STREET, BUILDINGNUM, TELEPHONENUM, EMAIL, DATE, CREDITCARDNUMBER, PASSPORTNUM, IDCARDNUM, TAXNUM, ZIPCODE, TIME, AGE.
2. **Needs R1 rules and a separate report row:** IBAN (format and mod-97; v4 produced a wrong label on it), patronymic ("X oğlu/qızı" pattern; v4 tags it as a given name), FIN (v4 maps a FIN-shaped code to IDCARDNUM in one sentence; report FIN separately and also with a rule). VÖEN was missed in the one sentence, so check TAXNUM at scale and give it a rule fallback.
3. **Label mapping:** the generator's FIN, ID card, passport must be mapped to a common scheme before scoring, otherwise v4's `PASSPORTNUM`-for-ID-card confusion counts as leakage miss. Score "detected as any PII" separately from "right label".
4. **Name list split:** CC0 lists total 186 names. Proposal: use the CC0 names for the held-out test split first (so no evaluation name ever enters training), and build the stage-2 training names and dev/test document names by morphological generation from stems and surname suffixes (-ov/-ova, -ev/-eva, -zadə, -li, -oğlu), with the generation rules and the seed disclosed in the report. Split by name stem, not by surface form. The three parts must be disjoint after normalization (ASCII-fold, case-fold). Exact sizes to decide with the author, since no larger open list was found. Alternative: ask the author for a hand-curated list (own knowledge), license it CC0.
5. **Diacritics:** the CC0 given names have 29% with diacritics, so reaching the 50/50 target needs deliberately sampled diacritic names (`Əli`, `Gülşən`, `Şükür`, ...) from the generation step.
6. **OCR config:** fix the tesseract page-segmentation mode and report it; psm 3 auto-rotates, which hides the rotation effect that the C3 and C4 conditions are meant to measure.
7. **v4 license (CC-BY-NC-4.0) and benchmark (no license):** keep v4 as an evaluated system only; do not ship its outputs as training labels for the Apache-2.0 model.
