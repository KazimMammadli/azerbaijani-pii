# 04 az-ner as a name detector, dev split

Date: 2026-12-09. **Dev split only, first measurement, not a final result.** Question: does the author's own az-ner model (xlm-roberta-base, PER/ORG/LOC, trained on azWikiNER) find the given names and surnames that LocalDoc v4 (R3) leaves unredacted (29% of the readable given-name and surname mentions on clean text in `reports/03_leakage_dev.md`)? Everything below comes from `scripts/05_azner_dev.py` (dev split of 60 documents, 90 pages, 431 readable given-name and surname mentions; the frozen test split was not loaded, `reports/03_leakage_dev.md` and its inputs in `data/leak/` were not touched; results are in `data/leak/azner/`, git-ignored). It reuses the scorer, the alignment, T = 0.7 and the document-level bootstrap of `src/leak` (1000 resamples, seed 20261204, one shared index matrix, so differences are paired). R3 reproduces the numbers of the old report exactly (names 29% [24-34], n = 431, clean text), which checks that the two reports use the same pages and scorer.

**Not measured:** C2, C2S, C3 (rotated, raw), C5, PaddleOCR, the test split, any generator-external document, `LocalDoc/pii_benchmark`, az-ner on real scanned documents.

## Headline

1. **On the same dev pages az-ner finds almost every name that v4 misses.** Clean GT text (C0), share of readable mentions left unredacted: given name 2% [0-4] (R3: 32% [24-40]), surname 4% [2-6] (R3: 27% [21-33]), both together 3% [2-5] against 29% [24-34]; paired difference R2 - R3 for the two together -26.0 pp [-31.0, -21.0]. The same on every OCR run: names 2-3% for R2 against 29-31% for R3 (tess_psm6 C1 -26.9 pp [-32.2, -21.9], tess_psm6_eng C1 -27.1 [-32.4, -22.2], easyocr C1 -27.0 [-32.3, -21.9]; C4 -26.2, -26.7, -27.4, all CIs exclude 0; section B). Entity recall on clean text: given name 98% [96-100], surname 96% [94-98], patronymic (scored by the father's-name child) 100% (section C). Pages with a leaked given name or surname: 13.3% [6.7, 20.5] against 70.0% [61.9, 78.0] (C0).
2. **R2R4np (az-ner + v4 + rules) against R4np (v4 + rules):** names leaked 2% [1-3] against 29% [24-34] on C0 (difference -27.1 pp [-32.0, -22.2]); the same size on all OCR runs (section B). az-ner alone is enough for names: adding v4 on top changes the name leak from 3% to 2% (section A, G: of the 431 mentions 117 are caught by R2 only, 5 by R3 only, 8 by neither, on C0).
3. **OCR does not change this.** C1 minus C0 for the two name classes together: R2 -0.7 pp [-1.6, 0.0] (tess_psm6) and +0.5 [-1.1, +2.0] (easyocr); R3 +0.2 [-1.3, +1.9] and +1.5 [-1.0, +4.0] (section B2). The homoglyph-folded R2h gives the same name leakage as R2 on every run (R2 already applies az-ner's own repair of mixed-script tokens).
4. **Over-redaction (section D, same definition as G25 of the old report).** R2 redacts only PER spans, so on distractors it flags 0 of 1102 present distractor mentions (R3: 33% [31-34]) and puts 0.0% of its redacted characters on distractors (R3: 41.6% [35.8, 47.6]); on the absolute scale R2 - R3 is -5.65 pp [-6.90, -4.55] of all non-blank characters on distractors. On neutral text R2 is worse: 11.0% [8.4, 14.1] of its redacted characters (0.64% [0.49, 0.83] of all non-blank characters) against 1.1% (0.15% [0.08, 0.23]) for R3; the paired difference is +0.49 pp [+0.33, +0.67] (D2). What it flags there (D3): the word "Borcalan" ("the borrower", 25 spans), the initials "M.Y." (11), and capitalised headings (VÖEN, ƏMƏK HAQQI, HESAB VƏ KART, ZAMİN). R2R4np adds +0.62 pp [+0.48, +0.79] neutral characters over R4np and nothing on distractors; the distractor flags of R2R4np (44%) are those of v4 and the rules.
5. **Where R2 is not better.** (a) It only tags names: almost every other label is at 0% (e-mail 19%) and the identifiers, phone numbers and dates are covered by v4 and the rules only (section C); R2 is a name detector, not a PII redactor. (b) Case-inflected names: R2 leaks 11% [2-20] (5 of 44) against 7% [0-14] for R3 on C0 (section F; n = 44, the CIs overlap). (c) Upper-case names: 35 of the 431 readable name mentions are all caps; R2 leaks 17% [6-30] of them on C0 (11-12% on the OCR runs), R3 86% [74-97]; names in lower case do not occur in the corpus (n = 0), so that rendering is not testable here (section E). (d) R2's 13 remaining leaks on clean text are mostly inflected or upper-case forms (section H).

## Sensitivity and what could make the result look better than it is

* **Whole-page context (R2p, analysis only).** az-ner splits a page into lines and sentences (it was trained on single sentences). Feeding the whole page as one word sequence in sliding windows (510 sub-word tokens, 128 overlap; 9 of 90 pages need more than one window) lowers the name leak to 0% [0-1] on C0 (R2p - R2 -2.8 pp [-4.4, -1.2]) and neutral-text spans from 47 to 9, i.e. context helps. R2 (the shipped sentence-level behaviour) is the primary system; R2p was defined as an analysis variant in the script before the run and was not selected on these results. With the shipped segmentation no sentence of these pages needs a window (longest 81 sub-word tokens), so the windowing code is exercised by R2p and by the unit tests (section J).
* **Memorisation.** Only 68 of the 431 name mentions have a token that occurs as PER in az-ner's training file (exact, case-folded; section K). On the 363 other mentions R2 leaks 4% [2-5] on clean text (R2p 0% [0-1]), on the 68 seen ones 0%. So the result is not an effect of seen names, but a token-exact match says nothing about names built from seen stems (inflected forms, -ov/-li variants).
* **Easy corpus.** The dev documents are formulaic and synthetic, names are capitalised tokens in a small set of templates, distractors contain no person-like names (organisations, places, dates, codes), and the same names repeat across documents (60 documents). az-ner's 96-98% name recall on this corpus is likely higher than on real documents; the old report's own caveat applies. The probe in `reports/04_name_origin_probe.md` checks the part of this that concerns name origin, in neutral sentences.
* az-ner was not tuned on dev; nothing here was selected on dev results except the choice to run the analysis variants. All contrasts are exploratory (none was declared in advance); the dagger marks "95% CI excludes 0".

## Provenance and implementation notes

* `src/redact/azner.py` copies the minimal inference logic of the az-ner repo (text hygiene, sentence/line splitting, word tokenizer with raw offsets, IOB2-constrained Viterbi, span trimming; no import of az-ner, the model directory is a flag/environment variable, default the az-ner path). On the 90 clean dev pages its output (PER, ORG and LOC spans, fp16 and fp32) is identical to az-ner's own `NERPipeline` (834 of 834 spans, 0 pages differing; one-off check, not in the test suite because it needs the az-ner repo). The model weights are the plain softmax checkpoint (no CRF head).
* Only PER spans are redaction. ORG and LOC are kept in `diagnostics` (section I): the ground truth has no organisation or place names as PII, organisations and organisation addresses are distractors, and a person's city or address is scored through labels that az-ner does not have. Of the 95 PII CITY/ADDRESS mentions 78 would be covered at 50% by LOC spans, but 120 LOC spans also overlap a distractor city/address mention; returning LOC would therefore trade address recall against over-redaction, which this report does not measure.
* Inference ran locally on the RTX 3060 Laptop (fp16, small base-size model, 90 pages x 7 conditions): the allowed local exception to the Kaggle-first rule. 15.6 ms per page batched on the GPU (R3: 14.0), about 190 ms per page on the CPU in fp32 (10 pages, other jobs were running); section J.

## Reproduce

```bash
systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python scripts/05_azner_dev.py       # run + report (dev only)
python scripts/05_azner_dev.py --report-only                                                           # rebuild the tables
python -m pytest -o addopts="" -q -p no:warnings -m "not slow" tests/test_redact_azner.py             # fast tests
python -m pytest -o addopts="" -q -m slow tests/test_redact_azner.py                                   # needs the az-ner checkpoint
```

<!-- GENERATED:BEGIN (scripts/05_azner_dev.py; do not edit by hand) -->

### A. Name leakage (headline)

Share of the READABLE given-name, surname and patronymic mentions that stay unredacted (any label counts as redaction for R3; PER for R2), % [95% CI] (n = readable mentions). Page column: share of pages at risk with a leaked given name or surname. C0 = ground-truth text.

**gt / C0 clean GT text**

| system | given name leaked | surname leaked | names (given + surname) leaked | patronymic leaked (father's-name child) | pages with a leaked given name or surname |
|---|---|---|---|---|---|
| R3 v4 (all labels) | 32 [24-40] (n=161) | 27 [21-33] (n=270) | 29 [24-34] (n=431) | 62 [52-74] (n=88) | 70.0% [61.9, 78.0] |
| R3nm v4, name labels only (analysis) | 32 [24-40] (n=161) | 28 [22-34] (n=270) | 29 [24-34] (n=431) | 62 [52-74] (n=88) | 72.2% [64.0, 80.2] |
| R2 az-ner PER | 2 [0-4] (n=161) | 4 [2-6] (n=270) | 3 [2-5] (n=431) | 0 [0-0] (n=88) | 13.3% [6.7, 20.5] |
| R2h az-ner PER + fold | 2 [0-4] (n=161) | 4 [2-6] (n=270) | 3 [2-5] (n=431) | 0 [0-0] (n=88) | 13.3% [6.7, 20.5] |
| R2p az-ner PER, page windows (analysis) | 0 [0-0] (n=161) | 0 [0-1] (n=270) | 0 [0-1] (n=431) | 0 [0-0] (n=88) | 1.1% [0.0, 3.6] |
| R4np v4 + rules (no passport rule) | 32 [24-40] (n=161) | 27 [21-33] (n=270) | 29 [24-34] (n=431) | 0 [0-0] (n=88) | 70.0% [61.9, 78.0] |
| R2R1np az-ner + rules | 2 [0-4] (n=161) | 4 [2-6] (n=270) | 3 [2-5] (n=431) | 0 [0-0] (n=88) | 13.3% [6.7, 20.5] |
| R2R4np az-ner + v4 + rules | 1 [0-2] (n=161) | 3 [1-5] (n=270) | 2 [1-3] (n=431) | 0 [0-0] (n=88) | 8.9% [3.3, 16.1] |
| R1np rules only (no passport rule) | 100 [100-100] (n=161) | 100 [100-100] (n=270) | 100 [100-100] (n=431) | 0 [0-0] (n=88) | 100.0% [100.0, 100.0] |

**tess_psm6_eng / C1 upright**

| system | given name leaked | surname leaked | names (given + surname) leaked | patronymic leaked (father's-name child) | pages with a leaked given name or surname |
|---|---|---|---|---|---|
| R3 v4 (all labels) | 31 [23-39] (n=161) | 29 [22-35] (n=270) | 29 [24-35] (n=431) | 64 [53-74] (n=88) | 73.3% [64.3, 82.6] |
| R3nm v4, name labels only (analysis) | 31 [23-39] (n=161) | 30 [24-37] (n=270) | 30 [25-35] (n=431) | 64 [53-74] (n=88) | 77.8% [69.3, 86.2] |
| R2 az-ner PER | 2 [0-4] (n=161) | 3 [1-5] (n=270) | 2 [1-4] (n=431) | 0 [0-0] (n=88) | 10.0% [4.3, 17.0] |
| R2h az-ner PER + fold | 2 [0-4] (n=161) | 3 [1-5] (n=270) | 2 [1-4] (n=431) | 0 [0-0] (n=88) | 10.0% [4.3, 17.0] |
| R2p az-ner PER, page windows (analysis) | 1 [0-3] (n=161) | 0 [0-0] (n=270) | 0 [0-1] (n=431) | 0 [0-0] (n=88) | 2.2% [0.0, 5.6] |
| R4np v4 + rules (no passport rule) | 31 [23-39] (n=161) | 29 [22-35] (n=270) | 29 [24-35] (n=431) | 0 [0-0] (n=88) | 73.3% [64.3, 82.6] |
| R2R1np az-ner + rules | 2 [0-4] (n=161) | 3 [1-5] (n=270) | 2 [1-4] (n=431) | 0 [0-0] (n=88) | 10.0% [4.3, 17.0] |
| R2R4np az-ner + v4 + rules | 1 [0-2] (n=161) | 2 [1-4] (n=270) | 2 [0-3] (n=431) | 0 [0-0] (n=88) | 7.8% [2.3, 14.5] |
| R1np rules only (no passport rule) | 100 [100-100] (n=161) | 100 [100-100] (n=270) | 100 [100-100] (n=431) | 0 [0-0] (n=88) | 100.0% [100.0, 100.0] |

**tess_psm6_eng / C4 rotated + docangle**

| system | given name leaked | surname leaked | names (given + surname) leaked | patronymic leaked (father's-name child) | pages with a leaked given name or surname |
|---|---|---|---|---|---|
| R3 v4 (all labels) | 30 [23-38] (n=161) | 29 [22-36] (n=270) | 29 [24-35] (n=431) | 62 [52-73] (n=88) | 73.3% [64.9, 81.6] |
| R3nm v4, name labels only (analysis) | 30 [23-38] (n=161) | 30 [23-37] (n=270) | 30 [25-35] (n=431) | 62 [52-73] (n=88) | 76.7% [68.4, 84.9] |
| R2 az-ner PER | 2 [0-4] (n=161) | 3 [1-6] (n=270) | 3 [1-4] (n=431) | 0 [0-0] (n=88) | 12.2% [5.4, 20.2] |
| R2h az-ner PER + fold | 2 [0-4] (n=161) | 3 [1-6] (n=270) | 3 [1-4] (n=431) | 0 [0-0] (n=88) | 12.2% [5.4, 20.2] |
| R2p az-ner PER, page windows (analysis) | 0 [0-0] (n=161) | 0 [0-1] (n=270) | 0 [0-1] (n=431) | 0 [0-0] (n=88) | 1.1% [0.0, 3.6] |
| R4np v4 + rules (no passport rule) | 30 [23-38] (n=161) | 29 [22-36] (n=270) | 29 [24-35] (n=431) | 0 [0-0] (n=88) | 73.3% [64.9, 81.6] |
| R2R1np az-ner + rules | 2 [0-4] (n=161) | 3 [1-6] (n=270) | 3 [1-4] (n=431) | 0 [0-0] (n=88) | 12.2% [5.4, 20.2] |
| R2R4np az-ner + v4 + rules | 1 [0-2] (n=161) | 3 [1-5] (n=270) | 2 [1-3] (n=431) | 0 [0-0] (n=88) | 10.0% [4.3, 17.0] |
| R1np rules only (no passport rule) | 100 [100-100] (n=161) | 100 [100-100] (n=270) | 100 [100-100] (n=431) | 0 [0-0] (n=88) | 100.0% [100.0, 100.0] |

**easyocr / C1 upright**

| system | given name leaked | surname leaked | names (given + surname) leaked | patronymic leaked (father's-name child) | pages with a leaked given name or surname |
|---|---|---|---|---|---|
| R3 v4 (all labels) | 31 [23-39] (n=161) | 30 [24-36] (n=269) | 30 [26-36] (n=430) | 62 [51-74] (n=85) | 75.6% [66.7, 84.4] |
| R3nm v4, name labels only (analysis) | 31 [23-39] (n=161) | 31 [24-37] (n=269) | 31 [26-36] (n=430) | 62 [51-74] (n=85) | 77.8% [68.9, 86.2] |
| R2 az-ner PER | 2 [1-5] (n=161) | 4 [2-7] (n=269) | 3 [2-6] (n=430) | 4 [0-8] (n=85) | 15.6% [8.0, 24.2] |
| R2h az-ner PER + fold | 2 [1-5] (n=161) | 4 [2-7] (n=269) | 3 [2-6] (n=430) | 4 [0-8] (n=85) | 15.6% [8.0, 24.2] |
| R2p az-ner PER, page windows (analysis) | 1 [0-2] (n=161) | 1 [0-2] (n=269) | 1 [0-2] (n=430) | 0 [0-0] (n=85) | 4.4% [1.1, 9.0] |
| R4np v4 + rules (no passport rule) | 31 [23-39] (n=161) | 30 [24-36] (n=269) | 30 [26-36] (n=430) | 18 [10-26] (n=85) | 75.6% [66.7, 84.4] |
| R2R1np az-ner + rules | 2 [1-5] (n=161) | 4 [2-7] (n=269) | 3 [2-6] (n=430) | 4 [0-8] (n=85) | 15.6% [8.0, 24.2] |
| R2R4np az-ner + v4 + rules | 2 [0-4] (n=161) | 3 [1-5] (n=269) | 3 [1-4] (n=430) | 2 [0-6] (n=85) | 12.2% [5.4, 20.0] |
| R1np rules only (no passport rule) | 100 [100-100] (n=161) | 100 [100-100] (n=269) | 100 [100-100] (n=430) | 26 [17-35] (n=85) | 100.0% [100.0, 100.0] |

**easyocr / C4 rotated + docangle**

| system | given name leaked | surname leaked | names (given + surname) leaked | patronymic leaked (father's-name child) | pages with a leaked given name or surname |
|---|---|---|---|---|---|
| R3 v4 (all labels) | 32 [23-39] (n=161) | 30 [23-36] (n=270) | 31 [26-36] (n=431) | 67 [55-79] (n=85) | 74.4% [64.8, 83.5] |
| R3nm v4, name labels only (analysis) | 32 [23-39] (n=161) | 30 [24-37] (n=270) | 31 [26-36] (n=431) | 67 [55-79] (n=85) | 75.6% [66.7, 84.3] |
| R2 az-ner PER | 2 [1-5] (n=161) | 4 [1-6] (n=270) | 3 [2-5] (n=431) | 4 [0-9] (n=85) | 14.4% [7.0, 23.2] |
| R2h az-ner PER + fold | 2 [1-5] (n=161) | 4 [1-6] (n=270) | 3 [2-5] (n=431) | 4 [0-9] (n=85) | 14.4% [7.0, 23.2] |
| R2p az-ner PER, page windows (analysis) | 0 [0-0] (n=161) | 1 [0-3] (n=270) | 1 [0-2] (n=431) | 0 [0-0] (n=85) | 4.4% [1.1, 8.9] |
| R4np v4 + rules (no passport rule) | 32 [23-39] (n=161) | 30 [23-36] (n=270) | 31 [26-36] (n=431) | 18 [10-27] (n=85) | 74.4% [64.8, 83.5] |
| R2R1np az-ner + rules | 2 [1-5] (n=161) | 4 [1-6] (n=270) | 3 [2-5] (n=431) | 4 [0-9] (n=85) | 14.4% [7.0, 23.2] |
| R2R4np az-ner + v4 + rules | 2 [0-4] (n=161) | 3 [1-5] (n=270) | 2 [1-4] (n=431) | 2 [0-6] (n=85) | 11.1% [4.4, 18.1] |
| R1np rules only (no passport rule) | 100 [100-100] (n=161) | 100 [100-100] (n=270) | 100 [100-100] (n=431) | 24 [14-33] (n=85) | 100.0% [100.0, 100.0] |

**tess_psm6 / C1 upright**

| system | given name leaked | surname leaked | names (given + surname) leaked | patronymic leaked (father's-name child) | pages with a leaked given name or surname |
|---|---|---|---|---|---|
| R3 v4 (all labels) | 31 [23-39] (n=161) | 28 [22-35] (n=270) | 29 [24-34] (n=431) | 66 [56-76] (n=88) | 73.3% [64.3, 82.6] |
| R3nm v4, name labels only (analysis) | 31 [23-39] (n=161) | 30 [23-36] (n=270) | 30 [25-35] (n=431) | 66 [56-76] (n=88) | 77.8% [69.3, 86.2] |
| R2 az-ner PER | 2 [0-4] (n=161) | 3 [1-5] (n=270) | 2 [1-4] (n=431) | 0 [0-0] (n=88) | 10.0% [4.3, 17.0] |
| R2h az-ner PER + fold | 2 [0-4] (n=161) | 3 [1-5] (n=270) | 2 [1-4] (n=431) | 0 [0-0] (n=88) | 10.0% [4.3, 17.0] |
| R2p az-ner PER, page windows (analysis) | 1 [0-2] (n=161) | 0 [0-0] (n=270) | 0 [0-1] (n=431) | 0 [0-0] (n=88) | 1.1% [0.0, 3.5] |
| R4np v4 + rules (no passport rule) | 31 [23-39] (n=161) | 28 [22-35] (n=270) | 29 [24-34] (n=431) | 0 [0-0] (n=88) | 73.3% [64.3, 82.6] |
| R2R1np az-ner + rules | 2 [0-4] (n=161) | 3 [1-5] (n=270) | 2 [1-4] (n=431) | 0 [0-0] (n=88) | 10.0% [4.3, 17.0] |
| R2R4np az-ner + v4 + rules | 1 [0-2] (n=161) | 2 [0-3] (n=270) | 1 [0-2] (n=431) | 0 [0-0] (n=88) | 6.7% [2.2, 12.0] |
| R1np rules only (no passport rule) | 100 [100-100] (n=161) | 100 [100-100] (n=270) | 100 [100-100] (n=431) | 0 [0-0] (n=88) | 100.0% [100.0, 100.0] |

**tess_psm6 / C4 rotated + docangle**

| system | given name leaked | surname leaked | names (given + surname) leaked | patronymic leaked (father's-name child) | pages with a leaked given name or surname |
|---|---|---|---|---|---|
| R3 v4 (all labels) | 30 [22-37] (n=161) | 29 [22-35] (n=270) | 29 [24-34] (n=431) | 66 [55-77] (n=88) | 73.3% [64.9, 81.6] |
| R3nm v4, name labels only (analysis) | 30 [22-37] (n=161) | 30 [23-36] (n=270) | 30 [25-35] (n=431) | 66 [55-77] (n=88) | 76.7% [68.4, 84.9] |
| R2 az-ner PER | 2 [0-4] (n=161) | 3 [1-6] (n=270) | 3 [1-4] (n=431) | 0 [0-0] (n=88) | 12.2% [5.4, 20.2] |
| R2h az-ner PER + fold | 2 [0-4] (n=161) | 3 [1-6] (n=270) | 3 [1-4] (n=431) | 0 [0-0] (n=88) | 12.2% [5.4, 20.2] |
| R2p az-ner PER, page windows (analysis) | 1 [0-2] (n=161) | 0 [0-1] (n=270) | 0 [0-1] (n=431) | 0 [0-0] (n=88) | 2.2% [0.0, 5.7] |
| R4np v4 + rules (no passport rule) | 30 [22-37] (n=161) | 29 [22-35] (n=270) | 29 [24-34] (n=431) | 0 [0-0] (n=88) | 73.3% [64.9, 81.6] |
| R2R1np az-ner + rules | 2 [0-4] (n=161) | 3 [1-6] (n=270) | 3 [1-4] (n=431) | 0 [0-0] (n=88) | 12.2% [5.4, 20.2] |
| R2R4np az-ner + v4 + rules | 1 [0-2] (n=161) | 3 [1-5] (n=270) | 2 [1-3] (n=431) | 0 [0-0] (n=88) | 10.0% [4.3, 17.0] |
| R1np rules only (no passport rule) | 100 [100-100] (n=161) | 100 [100-100] (n=270) | 100 [100-100] (n=431) | 0 [0-0] (n=88) | 100.0% [100.0, 100.0] |

### B. Paired differences (R2 vs R3, R2R4np vs R4np)

Paired bootstrap difference in leak share (first minus second, percentage points, negative = the first system leaks less; CI over the 60 documents, same resamples for both; marker = CI excludes 0, exploratory)

| engine / condition | contrast | given name | surname | names | patronymic |
|---|---|---|---|---|---|
| gt / C0 | R2 - R3 | -30.4 pp [-38.2, -22.7]† | -23.3 pp [-29.6, -17.2]† | -26.0 pp [-31.0, -21.0]† | -62.5 pp [-74.2, -52.3]† |
| gt / C0 | R2R4np - R4np | -31.7 pp [-39.4, -23.5]† | -24.4 pp [-30.4, -18.8]† | -27.1 pp [-32.0, -22.2]† | +0.0 pp [+0.0, +0.0] |
| gt / C0 | R2R1np - R1np | -98.1 pp [-100.0, -96.0]† | -96.3 pp [-98.2, -94.0]† | -97.0 pp [-98.5, -95.5]† | +0.0 pp [+0.0, +0.0] |
| gt / C0 | R2 - R3nm | -30.4 pp [-38.2, -22.7]† | -24.1 pp [-30.5, -18.1]† | -26.5 pp [-31.6, -21.6]† | -62.5 pp [-74.2, -52.3]† |
| gt / C0 | R2p - R2 | -1.9 pp [-4.0, +0.0] | -3.3 pp [-5.7, -1.1]† | -2.8 pp [-4.4, -1.2]† | +0.0 pp [+0.0, +0.0] |
| tess_psm6_eng / C1 | R2 - R3 | -29.2 pp [-36.3, -21.8]† | -25.9 pp [-32.8, -19.6]† | -27.1 pp [-32.4, -22.2]† | -63.6 pp [-74.2, -52.9]† |
| tess_psm6_eng / C1 | R2R4np - R4np | -30.4 pp [-37.7, -23.3]† | -26.3 pp [-32.9, -20.3]† | -27.8 pp [-33.2, -22.8]† | +0.0 pp [+0.0, +0.0] |
| tess_psm6_eng / C1 | R2R1np - R1np | -98.1 pp [-100.0, -96.0]† | -97.4 pp [-99.2, -95.2]† | -97.7 pp [-99.0, -96.2]† | +0.0 pp [+0.0, +0.0] |
| tess_psm6_eng / C1 | R2 - R3nm | -29.2 pp [-36.3, -21.8]† | -27.4 pp [-34.1, -20.7]† | -28.1 pp [-33.3, -23.2]† | -63.6 pp [-74.2, -52.9]† |
| tess_psm6_eng / C1 | R2p - R2 | -0.6 pp [-2.9, +1.3] | -2.6 pp [-4.8, -0.8]† | -1.9 pp [-3.5, -0.5]† | +0.0 pp [+0.0, +0.0] |
| tess_psm6_eng / C4 | R2 - R3 | -28.6 pp [-35.7, -21.5]† | -25.6 pp [-32.6, -19.2]† | -26.7 pp [-31.6, -21.9]† | -62.5 pp [-72.7, -52.3]† |
| tess_psm6_eng / C4 | R2R4np - R4np | -29.8 pp [-37.0, -22.7]† | -25.9 pp [-32.6, -20.0]† | -27.4 pp [-32.4, -22.5]† | +0.0 pp [+0.0, +0.0] |
| tess_psm6_eng / C4 | R2R1np - R1np | -98.1 pp [-100.0, -96.0]† | -96.7 pp [-98.5, -94.4]† | -97.2 pp [-98.8, -95.5]† | +0.0 pp [+0.0, +0.0] |
| tess_psm6_eng / C4 | R2 - R3nm | -28.6 pp [-35.7, -21.5]† | -26.7 pp [-33.3, -20.1]† | -27.4 pp [-32.4, -22.7]† | -62.5 pp [-72.7, -52.3]† |
| tess_psm6_eng / C4 | R2p - R2 | -1.9 pp [-4.0, +0.0] | -3.0 pp [-5.1, -1.1]† | -2.6 pp [-4.1, -1.1]† | +0.0 pp [+0.0, +0.0] |
| easyocr / C1 | R2 - R3 | -28.6 pp [-36.0, -21.2]† | -26.0 pp [-32.4, -19.5]† | -27.0 pp [-32.3, -21.9]† | -58.8 pp [-71.6, -46.8]† |
| easyocr / C1 | R2R4np - R4np | -29.2 pp [-36.4, -22.2]† | -27.1 pp [-32.8, -21.4]† | -27.9 pp [-32.9, -23.2]† | -15.3 pp [-23.2, -8.3]† |
| easyocr / C1 | R2R1np - R1np | -97.5 pp [-99.4, -95.2]† | -95.9 pp [-98.2, -93.3]† | -96.5 pp [-98.2, -94.5]† | -22.4 pp [-31.0, -14.5]† |
| easyocr / C1 | R2 - R3nm | -28.6 pp [-36.0, -21.2]† | -26.8 pp [-33.1, -20.5]† | -27.4 pp [-32.7, -22.5]† | -58.8 pp [-71.6, -46.8]† |
| easyocr / C1 | R2p - R2 | -1.9 pp [-4.5, +0.7] | -3.0 pp [-5.6, -0.7]† | -2.6 pp [-4.7, -0.7]† | -3.5 pp [-7.8, +0.0] |
| easyocr / C4 | R2 - R3 | -29.2 pp [-36.8, -20.7]† | -26.3 pp [-32.6, -19.7]† | -27.4 pp [-32.8, -21.8]† | -63.5 pp [-75.8, -51.2]† |
| easyocr / C4 | R2R4np - R4np | -29.8 pp [-37.4, -21.8]† | -27.4 pp [-33.0, -21.4]† | -28.3 pp [-33.4, -23.3]† | -15.3 pp [-24.4, -7.3]† |
| easyocr / C4 | R2R1np - R1np | -97.5 pp [-99.4, -95.0]† | -96.3 pp [-98.6, -93.6]† | -96.8 pp [-98.5, -94.6]† | -20.0 pp [-29.5, -11.5]† |
| easyocr / C4 | R2 - R3nm | -29.2 pp [-36.8, -20.7]† | -26.7 pp [-33.1, -20.0]† | -27.6 pp [-32.9, -22.1]† | -63.5 pp [-75.8, -51.2]† |
| easyocr / C4 | R2p - R2 | -2.5 pp [-5.0, -0.6]† | -2.2 pp [-4.7, +0.0] | -2.3 pp [-4.4, -0.7]† | -3.5 pp [-8.5, +0.0] |
| tess_psm6 / C1 | R2 - R3 | -29.2 pp [-36.3, -21.8]† | -25.6 pp [-32.3, -19.5]† | -26.9 pp [-32.2, -21.9]† | -65.9 pp [-76.0, -55.8]† |
| tess_psm6 / C1 | R2R4np - R4np | -30.4 pp [-37.7, -23.3]† | -26.3 pp [-32.9, -20.3]† | -27.8 pp [-33.2, -22.8]† | +0.0 pp [+0.0, +0.0] |
| tess_psm6 / C1 | R2R1np - R1np | -98.1 pp [-100.0, -96.0]† | -97.4 pp [-99.2, -95.2]† | -97.7 pp [-99.0, -96.2]† | +0.0 pp [+0.0, +0.0] |
| tess_psm6 / C1 | R2 - R3nm | -29.2 pp [-36.3, -21.8]† | -27.0 pp [-33.7, -20.5]† | -27.8 pp [-33.0, -23.2]† | -65.9 pp [-76.0, -55.8]† |
| tess_psm6 / C1 | R2p - R2 | -1.2 pp [-3.0, +0.0] | -2.6 pp [-4.8, -0.8]† | -2.1 pp [-3.6, -0.7]† | +0.0 pp [+0.0, +0.0] |
| tess_psm6 / C4 | R2 - R3 | -28.0 pp [-35.0, -20.9]† | -25.2 pp [-31.6, -19.1]† | -26.2 pp [-30.9, -21.5]† | -65.9 pp [-76.9, -54.9]† |
| tess_psm6 / C4 | R2R4np - R4np | -29.2 pp [-36.2, -22.0]† | -25.6 pp [-32.0, -19.9]† | -26.9 pp [-31.7, -22.2]† | +0.0 pp [+0.0, +0.0] |
| tess_psm6 / C4 | R2R1np - R1np | -98.1 pp [-100.0, -96.0]† | -96.7 pp [-98.5, -94.4]† | -97.2 pp [-98.8, -95.5]† | +0.0 pp [+0.0, +0.0] |
| tess_psm6 / C4 | R2 - R3nm | -28.0 pp [-35.0, -20.9]† | -26.3 pp [-32.8, -19.9]† | -26.9 pp [-31.7, -22.1]† | -65.9 pp [-76.9, -54.9]† |
| tess_psm6 / C4 | R2p - R2 | -1.2 pp [-3.7, +0.7] | -3.0 pp [-5.1, -1.1]† | -2.3 pp [-4.0, -0.7]† | +0.0 pp [+0.0, +0.0] |

### B2. OCR effect on names

OCR effect on name leakage: C1 minus C0 (clean GT text), leak share of readable mentions, percentage points, paired bootstrap over the 60 documents

| engine | system | given name | surname | names |
|---|---|---|---|---|
| tess_psm6_eng | R3 v4 (all labels) | -1.2 pp [-3.7, +1.2] | +1.5 pp [-0.4, +3.6] | +0.5 pp [-1.0, +2.1] |
| tess_psm6_eng | R2 az-ner PER | +0.0 pp [+0.0, +0.0] | -1.1 pp [-2.5, +0.0] | -0.7 pp [-1.6, +0.0] |
| tess_psm6_eng | R2R4np az-ner + v4 + rules | +0.0 pp [+0.0, +0.0] | -0.4 pp [-1.2, +0.0] | -0.2 pp [-0.8, +0.0] |
| easyocr | R3 v4 (all labels) | -1.2 pp [-5.1, +2.0] | +3.1 pp [+0.5, +6.4]† | +1.5 pp [-1.0, +4.0] |
| easyocr | R2 az-ner PER | +0.6 pp [-1.7, +2.7] | +0.4 pp [-1.8, +2.5] | +0.5 pp [-1.1, +2.0] |
| easyocr | R2R4np az-ner + v4 + rules | +1.2 pp [+0.0, +3.0] | +0.4 pp [-1.1, +2.1] | +0.7 pp [-0.5, +1.9] |
| tess_psm6 | R3 v4 (all labels) | -1.2 pp [-3.7, +1.2] | +1.1 pp [-0.8, +3.4] | +0.2 pp [-1.3, +1.9] |
| tess_psm6 | R2 az-ner PER | +0.0 pp [+0.0, +0.0] | -1.1 pp [-2.5, +0.0] | -0.7 pp [-1.6, +0.0] |
| tess_psm6 | R2R4np az-ner + v4 + rules | +0.0 pp [+0.0, +0.0] | -0.7 pp [-1.9, +0.0] | -0.5 pp [-1.2, +0.0] |

### C. Per-label recall

**gt / C0 clean GT text**: entity recall (share of readable mentions redacted, strict 50% rule), % [95% CI] (n)

| label | R3 v4 (all labels) | R2 az-ner PER | R4np v4 + rules (no passport rule) | R2R4np az-ner + v4 + rules |
|---|---|---|---|---|
| GIVENNAME | 68 [60-76] (n=161) | 98 [96-100] (n=161) | 68 [60-76] (n=161) | 99 [98-100] (n=161) |
| SURNAME | 73 [67-79] (n=270) | 96 [94-98] (n=270) | 73 [67-79] (n=270) | 97 [95-99] (n=270) |
| PATRONYMIC | 38 [26-48] (n=88) | 100 [100-100] (n=88) | 100 [100-100] (n=88) | 100 [100-100] (n=88) |
| FIN | 21 [12-31] (n=76) | 0 [0-0] (n=76) | 100 [100-100] (n=76) | 100 [100-100] (n=76) |
| IDCARDNUM | 100 [100-100] (n=60) | 0 [0-0] (n=60) | 100 [100-100] (n=60) | 100 [100-100] (n=60) |
| PASSPORTNUM | 6 [0-17] (n=18) | 0 [0-0] (n=18) | 6 [0-17] (n=18) | 6 [0-17] (n=18) |
| TAXNUM | 27 [0-60] (n=11) | 0 [0-0] (n=11) | 100 [100-100] (n=11) | 100 [100-100] (n=11) |
| IBAN | 3 [0-9] (n=39) | 0 [0-0] (n=39) | 100 [100-100] (n=39) | 100 [100-100] (n=39) |
| CREDITCARDNUMBER | 100 [100-100] (n=12) | 0 [0-0] (n=12) | 100 [100-100] (n=12) | 100 [100-100] (n=12) |
| TELEPHONENUM | 76 [65-87] (n=59) | 0 [0-0] (n=59) | 100 [100-100] (n=59) | 100 [100-100] (n=59) |
| EMAIL | 69 [54-85] (n=36) | 19 [7-35] (n=36) | 100 [100-100] (n=36) | 100 [100-100] (n=36) |
| DATE | 67 [55-78] (n=66) | 0 [0-0] (n=66) | 100 [100-100] (n=66) | 100 [100-100] (n=66) |
| ADDRESS | 86 [77-95] (n=59) | 0 [0-0] (n=59) | 86 [77-95] (n=59) | 86 [77-95] (n=59) |
| CITY | 100 [100-100] (n=36) | 0 [0-0] (n=36) | 100 [100-100] (n=36) | 100 [100-100] (n=36) |

**tess_psm6_eng / C1 upright**: entity recall (share of readable mentions redacted, strict 50% rule), % [95% CI] (n)

| label | R3 v4 (all labels) | R2 az-ner PER | R4np v4 + rules (no passport rule) | R2R4np az-ner + v4 + rules |
|---|---|---|---|---|
| GIVENNAME | 69 [61-77] (n=161) | 98 [96-100] (n=161) | 69 [61-77] (n=161) | 99 [98-100] (n=161) |
| SURNAME | 71 [65-78] (n=270) | 97 [95-99] (n=270) | 71 [65-78] (n=270) | 98 [96-99] (n=270) |
| PATRONYMIC | 36 [26-47] (n=88) | 100 [100-100] (n=88) | 100 [100-100] (n=88) | 100 [100-100] (n=88) |
| FIN | 18 [9-27] (n=74) | 0 [0-0] (n=74) | 86 [78-94] (n=74) | 86 [78-94] (n=74) |
| IDCARDNUM | 100 [100-100] (n=60) | 0 [0-0] (n=60) | 100 [100-100] (n=60) | 100 [100-100] (n=60) |
| PASSPORTNUM | 6 [0-19] (n=18) | 0 [0-0] (n=18) | 6 [0-19] (n=18) | 6 [0-19] (n=18) |
| TAXNUM | 27 [0-60] (n=11) | 0 [0-0] (n=11) | 100 [100-100] (n=11) | 100 [100-100] (n=11) |
| IBAN | 3 [0-9] (n=39) | 0 [0-0] (n=39) | 72 [56-86] (n=39) | 72 [56-86] (n=39) |
| CREDITCARDNUMBER | 100 [100-100] (n=12) | 0 [0-0] (n=12) | 100 [100-100] (n=12) | 100 [100-100] (n=12) |
| TELEPHONENUM | 76 [65-87] (n=59) | 0 [0-0] (n=59) | 100 [100-100] (n=59) | 100 [100-100] (n=59) |
| EMAIL | 66 [50-82] (n=35) | 14 [3-28] (n=35) | 91 [81-100] (n=35) | 91 [81-100] (n=35) |
| DATE | 65 [52-77] (n=66) | 0 [0-0] (n=66) | 100 [100-100] (n=66) | 100 [100-100] (n=66) |
| ADDRESS | 85 [75-93] (n=59) | 0 [0-0] (n=59) | 85 [75-93] (n=59) | 85 [75-93] (n=59) |
| CITY | 100 [100-100] (n=36) | 3 [0-9] (n=36) | 100 [100-100] (n=36) | 100 [100-100] (n=36) |

**easyocr / C1 upright**: entity recall (share of readable mentions redacted, strict 50% rule), % [95% CI] (n)

| label | R3 v4 (all labels) | R2 az-ner PER | R4np v4 + rules (no passport rule) | R2R4np az-ner + v4 + rules |
|---|---|---|---|---|
| GIVENNAME | 69 [61-77] (n=161) | 98 [95-99] (n=161) | 69 [61-77] (n=161) | 98 [96-100] (n=161) |
| SURNAME | 70 [64-76] (n=269) | 96 [93-98] (n=269) | 70 [64-76] (n=269) | 97 [95-99] (n=269) |
| PATRONYMIC | 38 [26-49] (n=85) | 96 [92-100] (n=85) | 82 [74-90] (n=85) | 98 [94-100] (n=85) |
| FIN | 12 [5-20] (n=76) | 0 [0-0] (n=76) | 75 [64-85] (n=76) | 75 [64-85] (n=76) |
| IDCARDNUM | 100 [100-100] (n=60) | 0 [0-0] (n=60) | 100 [100-100] (n=60) | 100 [100-100] (n=60) |
| PASSPORTNUM | 6 [0-20] (n=18) | 0 [0-0] (n=18) | 6 [0-20] (n=18) | 6 [0-20] (n=18) |
| TAXNUM | 27 [0-60] (n=11) | 0 [0-0] (n=11) | 100 [100-100] (n=11) | 100 [100-100] (n=11) |
| IBAN | 5 [0-13] (n=39) | 0 [0-0] (n=39) | 82 [70-92] (n=39) | 82 [70-92] (n=39) |
| CREDITCARDNUMBER | 100 [100-100] (n=12) | 0 [0-0] (n=12) | 100 [100-100] (n=12) | 100 [100-100] (n=12) |
| TELEPHONENUM | 75 [63-85] (n=59) | 0 [0-0] (n=59) | 100 [100-100] (n=59) | 100 [100-100] (n=59) |
| EMAIL | 56 [38-72] (n=36) | 22 [9-38] (n=36) | 64 [47-79] (n=36) | 69 [53-84] (n=36) |
| DATE | 64 [51-75] (n=66) | 0 [0-0] (n=66) | 98 [95-100] (n=66) | 98 [95-100] (n=66) |
| ADDRESS | 83 [73-92] (n=59) | 0 [0-0] (n=59) | 83 [73-92] (n=59) | 83 [73-92] (n=59) |
| CITY | 100 [100-100] (n=36) | 0 [0-0] (n=36) | 100 [100-100] (n=36) | 100 [100-100] (n=36) |

**tess_psm6 / C1 upright**: entity recall (share of readable mentions redacted, strict 50% rule), % [95% CI] (n)

| label | R3 v4 (all labels) | R2 az-ner PER | R4np v4 + rules (no passport rule) | R2R4np az-ner + v4 + rules |
|---|---|---|---|---|
| GIVENNAME | 69 [61-77] (n=161) | 98 [96-100] (n=161) | 69 [61-77] (n=161) | 99 [98-100] (n=161) |
| SURNAME | 72 [65-78] (n=270) | 97 [95-99] (n=270) | 72 [65-78] (n=270) | 98 [97-100] (n=270) |
| PATRONYMIC | 34 [24-44] (n=88) | 100 [100-100] (n=88) | 100 [100-100] (n=88) | 100 [100-100] (n=88) |
| FIN | 10 [4-18] (n=68) | 0 [0-0] (n=68) | 74 [63-84] (n=68) | 74 [63-84] (n=68) |
| IDCARDNUM | 100 [100-100] (n=60) | 0 [0-0] (n=60) | 100 [100-100] (n=60) | 100 [100-100] (n=60) |
| PASSPORTNUM | 22 [6-44] (n=18) | 0 [0-0] (n=18) | 22 [6-44] (n=18) | 22 [6-44] (n=18) |
| TAXNUM | 27 [0-60] (n=11) | 0 [0-0] (n=11) | 100 [100-100] (n=11) | 100 [100-100] (n=11) |
| IBAN | 3 [0-9] (n=39) | 0 [0-0] (n=39) | 38 [23-54] (n=39) | 38 [23-54] (n=39) |
| CREDITCARDNUMBER | 100 [100-100] (n=12) | 0 [0-0] (n=12) | 100 [100-100] (n=12) | 100 [100-100] (n=12) |
| TELEPHONENUM | 59 [47-72] (n=59) | 0 [0-0] (n=59) | 85 [75-93] (n=59) | 85 [75-93] (n=59) |
| EMAIL | 52 [34-69] (n=33) | 9 [0-21] (n=33) | 52 [34-69] (n=33) | 58 [41-74] (n=33) |
| DATE | 67 [55-78] (n=66) | 0 [0-0] (n=66) | 100 [100-100] (n=66) | 100 [100-100] (n=66) |
| ADDRESS | 86 [77-95] (n=59) | 0 [0-0] (n=59) | 86 [77-95] (n=59) | 86 [77-95] (n=59) |
| CITY | 100 [100-100] (n=36) | 0 [0-0] (n=36) | 100 [100-100] (n=36) | 100 [100-100] (n=36) |

### D. Over-redaction (same definition as G25 of reports/03_leakage_dev.md)

**gt / C0 clean GT text**

| system | redacted chars | on PII mentions (share of redacted chars) | on distractors (G25) | on neutral text (G25) | neutral redacted chars as share of all non-blank chars | distractor mentions flagged | spans on neutral text |
|---|---|---|---|---|---|---|---|
| R3 v4 (all labels) | 10958 | 57.2% [51.1, 63.3] | 41.6% [35.8, 47.6] | 1.1% [0.6, 1.6] | 0.15% [0.08, 0.23] | 33 [31-34] (n=1102) | 44 |
| R3nm v4, name labels only (analysis) | 2398 | 98.6% [97.1, 99.8] | 0.6% [0.0, 1.7] | 0.8% [0.0, 1.9] | 0.02% [0.00, 0.06] | 0 [0-0] (n=1102) | 4 |
| R2 az-ner PER | 4696 | 89.0% [85.9, 91.6] | 0.0% [0.0, 0.0] | 11.0% [8.4, 14.1] | 0.64% [0.49, 0.83] | 0 [0-0] (n=1102) | 47 |
| R2h az-ner PER + fold | 4696 | 89.0% [85.9, 91.6] | 0.0% [0.0, 0.0] | 11.0% [8.4, 14.1] | 0.64% [0.49, 0.83] | 0 [0-0] (n=1102) | 47 |
| R2p az-ner PER, page windows (analysis) | 4745 | 93.1% [90.8, 95.2] | 0.0% [0.0, 0.0] | 6.9% [4.8, 9.2] | 0.40% [0.28, 0.54] | 0 [0-0] (n=1102) | 9 |
| R4np v4 + rules (no passport rule) | 15926 | 58.2% [53.0, 63.3] | 41.1% [36.0, 46.1] | 0.8% [0.4, 1.1] | 0.15% [0.08, 0.23] | 44 [41-47] (n=1102) | 44 |
| R2R1np az-ner + rules | 14516 | 60.5% [55.2, 65.6] | 36.0% [31.3, 40.9] | 3.6% [2.9, 4.3] | 0.64% [0.49, 0.83] | 36 [35-36] (n=1102) | 47 |
| R2R4np az-ner + v4 + rules | 17298 | 58.6% [53.6, 63.7] | 37.8% [33.3, 42.4] | 3.6% [2.9, 4.3] | 0.77% [0.60, 0.97] | 44 [41-47] (n=1102) | 91 |
| R1np rules only (no passport rule) | 10988 | 52.5% [47.3, 57.7] | 47.5% [42.3, 52.7] | 0.0% [0.0, 0.0] | 0.00% [0.00, 0.00] | 36 [35-36] (n=1102) | 0 |

**tess_psm6_eng / C1 upright**

| system | redacted chars | on PII mentions (share of redacted chars) | on distractors (G25) | on neutral text (G25) | neutral redacted chars as share of all non-blank chars | distractor mentions flagged | spans on neutral text |
|---|---|---|---|---|---|---|---|
| R3 v4 (all labels) | 10455 | 58.9% [52.8, 65.0] | 38.7% [32.7, 44.7] | 2.4% [1.5, 3.2] | 0.30% [0.20, 0.41] | 31 [29-32] (n=1075) | 60 |
| R3nm v4, name labels only (analysis) | 2455 | 97.8% [96.3, 99.0] | 0.2% [0.0, 0.7] | 2.0% [0.8, 3.4] | 0.06% [0.02, 0.11] | 0 [0-0] (n=1075) | 10 |
| R2 az-ner PER | 4680 | 88.3% [85.3, 90.9] | 0.0% [0.0, 0.0] | 11.7% [9.1, 14.7] | 0.68% [0.53, 0.85] | 0 [0-0] (n=1075) | 48 |
| R2h az-ner PER + fold | 4660 | 88.7% [85.7, 91.2] | 0.0% [0.0, 0.0] | 11.3% [8.8, 14.3] | 0.65% [0.51, 0.82] | 0 [0-0] (n=1075) | 47 |
| R2p az-ner PER, page windows (analysis) | 4778 | 92.5% [89.9, 94.6] | 0.0% [0.0, 0.0] | 7.5% [5.4, 10.1] | 0.44% [0.32, 0.60] | 0 [0-0] (n=1075) | 15 |
| R4np v4 + rules (no passport rule) | 14989 | 58.4% [53.1, 63.6] | 39.9% [34.9, 45.1] | 1.6% [1.1, 2.2] | 0.30% [0.20, 0.41] | 42 [39-45] (n=1075) | 68 |
| R2R1np az-ner + rules | 13611 | 60.1% [54.9, 65.5] | 35.3% [30.4, 40.1] | 4.6% [3.8, 5.4] | 0.78% [0.61, 0.96] | 34 [33-35] (n=1075) | 56 |
| R2R4np az-ner + v4 + rules | 16410 | 58.8% [53.8, 63.9] | 36.5% [31.9, 41.2] | 4.7% [3.9, 5.5] | 0.95% [0.77, 1.15] | 42 [39-45] (n=1075) | 116 |
| R1np rules only (no passport rule) | 10023 | 51.3% [46.0, 57.1] | 47.9% [42.1, 53.2] | 0.8% [0.2, 1.4] | 0.10% [0.03, 0.18] | 34 [33-35] (n=1075) | 8 |

**tess_psm6_eng / C4 rotated + docangle**

| system | redacted chars | on PII mentions (share of redacted chars) | on distractors (G25) | on neutral text (G25) | neutral redacted chars as share of all non-blank chars | distractor mentions flagged | spans on neutral text |
|---|---|---|---|---|---|---|---|
| R3 v4 (all labels) | 10480 | 58.5% [52.3, 64.6] | 39.9% [33.8, 46.1] | 1.6% [1.0, 2.3] | 0.21% [0.13, 0.29] | 31 [30-33] (n=1081) | 49 |
| R3nm v4, name labels only (analysis) | 2482 | 98.0% [96.7, 99.2] | 0.2% [0.0, 0.7] | 1.8% [0.7, 3.0] | 0.05% [0.02, 0.10] | 0 [0-0] (n=1081) | 11 |
| R2 az-ner PER | 4633 | 89.4% [86.4, 91.9] | 0.0% [0.0, 0.0] | 10.6% [8.1, 13.6] | 0.61% [0.46, 0.78] | 0 [0-0] (n=1081) | 44 |
| R2h az-ner PER + fold | 4652 | 89.1% [86.1, 91.4] | 0.0% [0.0, 0.0] | 10.9% [8.6, 13.9] | 0.63% [0.49, 0.79] | 0 [0-0] (n=1081) | 44 |
| R2p az-ner PER, page windows (analysis) | 4692 | 93.8% [91.6, 95.7] | 0.0% [0.0, 0.0] | 6.2% [4.3, 8.4] | 0.36% [0.25, 0.49] | 0 [0-0] (n=1081) | 12 |
| R4np v4 + rules (no passport rule) | 15043 | 58.6% [53.4, 63.6] | 40.3% [35.2, 45.4] | 1.1% [0.7, 1.6] | 0.21% [0.13, 0.29] | 42 [39-45] (n=1081) | 51 |
| R2R1np az-ner + rules | 13606 | 60.4% [55.1, 65.5] | 35.8% [31.1, 40.8] | 3.7% [3.1, 4.5] | 0.63% [0.49, 0.80] | 34 [33-35] (n=1081) | 46 |
| R2R4np az-ner + v4 + rules | 16404 | 59.1% [54.1, 64.0] | 37.0% [32.2, 41.7] | 4.0% [3.3, 4.6] | 0.80% [0.65, 0.98] | 42 [39-45] (n=1081) | 95 |
| R1np rules only (no passport rule) | 10081 | 51.4% [46.0, 57.1] | 48.4% [42.7, 53.8] | 0.2% [0.0, 0.5] | 0.02% [0.00, 0.06] | 34 [33-35] (n=1081) | 2 |

**easyocr / C1 upright**

| system | redacted chars | on PII mentions (share of redacted chars) | on distractors (G25) | on neutral text (G25) | neutral redacted chars as share of all non-blank chars | distractor mentions flagged | spans on neutral text |
|---|---|---|---|---|---|---|---|
| R3 v4 (all labels) | 10290 | 58.6% [52.5, 64.9] | 39.3% [33.1, 45.2] | 2.1% [1.4, 2.9] | 0.27% [0.17, 0.39] | 30 [29-32] (n=1098) | 68 |
| R3nm v4, name labels only (analysis) | 2360 | 97.8% [95.4, 99.2] | 1.0% [0.0, 3.0] | 1.3% [0.4, 2.5] | 0.04% [0.01, 0.07] | 0 [0-1] (n=1098) | 5 |
| R2 az-ner PER | 4545 | 88.0% [84.7, 91.0] | 0.0% [0.0, 0.0] | 12.0% [9.0, 15.3] | 0.69% [0.51, 0.90] | 0 [0-0] (n=1098) | 42 |
| R2h az-ner PER + fold | 4545 | 88.0% [84.7, 91.0] | 0.0% [0.0, 0.0] | 12.0% [9.0, 15.3] | 0.69% [0.51, 0.90] | 0 [0-0] (n=1098) | 42 |
| R2p az-ner PER, page windows (analysis) | 4602 | 93.4% [91.4, 95.2] | 0.0% [0.0, 0.0] | 6.6% [4.8, 8.6] | 0.38% [0.27, 0.51] | 0 [0-0] (n=1098) | 10 |
| R4np v4 + rules (no passport rule) | 14540 | 57.3% [51.8, 62.9] | 41.3% [35.9, 46.5] | 1.5% [1.0, 2.0] | 0.27% [0.17, 0.39] | 42 [40-45] (n=1098) | 68 |
| R2R1np az-ner + rules | 13072 | 60.5% [55.0, 65.9] | 35.3% [30.1, 40.7] | 4.2% [3.2, 5.1] | 0.69% [0.51, 0.90] | 33 [32-34] (n=1098) | 42 |
| R2R4np az-ner + v4 + rules | 16127 | 58.2% [53.0, 63.4] | 37.2% [32.3, 42.1] | 4.6% [3.7, 5.5] | 0.94% [0.72, 1.19] | 42 [40-45] (n=1098) | 110 |
| R1np rules only (no passport rule) | 9298 | 50.4% [44.6, 56.5] | 49.6% [43.5, 55.4] | 0.0% [0.0, 0.0] | 0.00% [0.00, 0.00] | 33 [32-34] (n=1098) | 0 |

**easyocr / C4 rotated + docangle**

| system | redacted chars | on PII mentions (share of redacted chars) | on distractors (G25) | on neutral text (G25) | neutral redacted chars as share of all non-blank chars | distractor mentions flagged | spans on neutral text |
|---|---|---|---|---|---|---|---|
| R3 v4 (all labels) | 10174 | 58.6% [52.7, 64.6] | 39.1% [33.3, 44.6] | 2.3% [1.6, 3.2] | 0.30% [0.20, 0.43] | 30 [28-31] (n=1101) | 73 |
| R3nm v4, name labels only (analysis) | 2336 | 98.0% [96.1, 99.3] | 0.8% [0.0, 2.3] | 1.2% [0.4, 2.3] | 0.04% [0.01, 0.07] | 0 [0-0] (n=1101) | 5 |
| R2 az-ner PER | 4554 | 87.9% [84.6, 91.2] | 0.0% [0.0, 0.1] | 12.0% [8.8, 15.3] | 0.69% [0.50, 0.90] | 0 [0-0] (n=1101) | 42 |
| R2h az-ner PER + fold | 4554 | 87.9% [84.6, 91.2] | 0.0% [0.0, 0.1] | 12.0% [8.8, 15.3] | 0.69% [0.50, 0.90] | 0 [0-0] (n=1101) | 42 |
| R2p az-ner PER, page windows (analysis) | 4613 | 93.6% [91.4, 95.5] | 0.0% [0.0, 0.1] | 6.3% [4.4, 8.6] | 0.37% [0.26, 0.49] | 0 [0-0] (n=1101) | 10 |
| R4np v4 + rules (no passport rule) | 14605 | 57.7% [52.4, 62.9] | 40.7% [35.5, 45.6] | 1.6% [1.1, 2.3] | 0.30% [0.20, 0.43] | 41 [39-45] (n=1101) | 73 |
| R2R1np az-ner + rules | 13062 | 60.6% [55.2, 65.8] | 35.2% [30.2, 40.4] | 4.2% [3.2, 5.1] | 0.69% [0.50, 0.90] | 33 [32-34] (n=1101) | 42 |
| R2R4np az-ner + v4 + rules | 16180 | 58.5% [53.4, 63.5] | 36.7% [32.0, 41.3] | 4.8% [3.8, 5.7] | 0.98% [0.74, 1.24] | 41 [39-45] (n=1101) | 115 |
| R1np rules only (no passport rule) | 9306 | 50.6% [45.2, 56.7] | 49.4% [43.3, 54.8] | 0.0% [0.0, 0.0] | 0.00% [0.00, 0.00] | 33 [32-34] (n=1101) | 0 |

**tess_psm6 / C1 upright**

| system | redacted chars | on PII mentions (share of redacted chars) | on distractors (G25) | on neutral text (G25) | neutral redacted chars as share of all non-blank chars | distractor mentions flagged | spans on neutral text |
|---|---|---|---|---|---|---|---|
| R3 v4 (all labels) | 9477 | 62.3% [56.2, 68.2] | 35.3% [29.2, 41.6] | 2.4% [1.5, 3.3] | 0.28% [0.18, 0.38] | 27 [25-29] (n=1071) | 55 |
| R3nm v4, name labels only (analysis) | 2520 | 97.6% [96.1, 98.9] | 0.2% [0.0, 0.7] | 2.2% [0.9, 3.7] | 0.07% [0.03, 0.12] | 0 [0-0] (n=1071) | 11 |
| R2 az-ner PER | 4586 | 88.1% [85.0, 90.6] | 0.0% [0.0, 0.0] | 11.9% [9.4, 15.0] | 0.68% [0.53, 0.85] | 0 [0-0] (n=1071) | 47 |
| R2h az-ner PER + fold | 4557 | 88.6% [85.7, 91.0] | 0.0% [0.0, 0.0] | 11.4% [9.0, 14.3] | 0.64% [0.50, 0.80] | 0 [0-0] (n=1071) | 45 |
| R2p az-ner PER, page windows (analysis) | 4603 | 93.6% [91.2, 95.5] | 0.0% [0.0, 0.0] | 6.4% [4.5, 8.8] | 0.36% [0.26, 0.49] | 0 [0-0] (n=1071) | 9 |
| R4np v4 + rules (no passport rule) | 12958 | 61.0% [55.4, 66.3] | 37.3% [32.0, 42.8] | 1.7% [1.1, 2.4] | 0.28% [0.18, 0.38] | 37 [35-40] (n=1071) | 63 |
| R2R1np az-ner + rules | 11223 | 62.0% [56.2, 67.8] | 32.4% [26.8, 38.0] | 5.6% [4.6, 6.7] | 0.77% [0.61, 0.94] | 29 [28-30] (n=1071) | 55 |
| R2R4np az-ner + v4 + rules | 14422 | 61.3% [56.2, 66.2] | 33.5% [28.7, 38.4] | 5.2% [4.4, 6.1] | 0.93% [0.76, 1.10] | 37 [35-40] (n=1071) | 110 |
| R1np rules only (no passport rule) | 7567 | 50.9% [44.8, 57.7] | 48.0% [41.3, 54.2] | 1.1% [0.3, 1.9] | 0.10% [0.03, 0.18] | 29 [28-30] (n=1071) | 8 |

**tess_psm6 / C4 rotated + docangle**

| system | redacted chars | on PII mentions (share of redacted chars) | on distractors (G25) | on neutral text (G25) | neutral redacted chars as share of all non-blank chars | distractor mentions flagged | spans on neutral text |
|---|---|---|---|---|---|---|---|
| R3 v4 (all labels) | 9540 | 62.4% [56.2, 68.5] | 35.7% [29.4, 42.0] | 1.9% [1.1, 2.6] | 0.22% [0.14, 0.30] | 28 [26-29] (n=1072) | 50 |
| R3nm v4, name labels only (analysis) | 2512 | 97.9% [96.5, 99.1] | 0.2% [0.0, 0.7] | 1.9% [0.8, 3.2] | 0.06% [0.02, 0.10] | 0 [0-0] (n=1072) | 11 |
| R2 az-ner PER | 4555 | 88.5% [85.3, 91.1] | 0.4% [0.0, 1.1] | 11.2% [8.6, 14.4] | 0.63% [0.48, 0.81] | 0 [0-0] (n=1072) | 47 |
| R2h az-ner PER + fold | 4566 | 88.2% [85.3, 90.7] | 0.4% [0.0, 1.1] | 11.4% [9.0, 14.3] | 0.64% [0.51, 0.79] | 0 [0-0] (n=1072) | 46 |
| R2p az-ner PER, page windows (analysis) | 4588 | 93.3% [90.8, 95.2] | 0.0% [0.0, 0.0] | 6.7% [4.8, 9.2] | 0.38% [0.27, 0.51] | 0 [0-0] (n=1072) | 14 |
| R4np v4 + rules (no passport rule) | 12976 | 61.3% [55.8, 66.7] | 37.3% [31.9, 42.8] | 1.4% [0.8, 1.9] | 0.22% [0.14, 0.30] | 37 [35-40] (n=1072) | 52 |
| R2R1np az-ner + rules | 11126 | 62.4% [56.5, 68.4] | 32.8% [27.2, 38.4] | 4.8% [3.9, 5.8] | 0.65% [0.51, 0.83] | 29 [28-31] (n=1072) | 49 |
| R2R4np az-ner + v4 + rules | 14397 | 61.6% [56.5, 66.7] | 33.7% [28.9, 38.6] | 4.7% [4.0, 5.5] | 0.83% [0.68, 1.01] | 37 [35-40] (n=1072) | 99 |
| R1np rules only (no passport rule) | 7501 | 51.3% [44.9, 58.0] | 48.5% [41.4, 54.9] | 0.3% [0.0, 0.7] | 0.02% [0.00, 0.06] | 29 [27-30] (n=1072) | 2 |

### D2. Over-redaction on an absolute scale

Paired difference of redacted characters as a share of ALL non-blank characters of the pages (absolute scale; the G25 shares above are shares of each system's own redacted characters and are not comparable across systems with different totals), percentage points

| engine / condition | contrast | chars on distractors | chars on neutral text |
|---|---|---|---|
| gt / C0 | R2 - R3 | -5.65 pp [-6.90, -4.55]† | +0.49 pp [+0.33, +0.67]† |
| gt / C0 | R2R4np - R4np | +0.00 pp [+0.00, +0.00] | +0.62 pp [+0.48, +0.79]† |
| tess_psm6_eng / C1 | R2 - R3 | -5.01 pp [-6.16, -3.94]† | +0.37 pp [+0.19, +0.58]† |
| tess_psm6_eng / C1 | R2R4np - R4np | +0.00 pp [+0.00, +0.00] | +0.65 pp [+0.51, +0.81]† |
| tess_psm6_eng / C4 | R2 - R3 | -5.17 pp [-6.30, -4.10]† | +0.39 pp [+0.22, +0.59]† |
| tess_psm6_eng / C4 | R2R4np - R4np | +0.00 pp [+0.00, +0.00] | +0.59 pp [+0.45, +0.75]† |
| easyocr / C1 | R2 - R3 | -5.14 pp [-6.37, -4.09]† | +0.42 pp [+0.24, +0.62]† |
| easyocr / C1 | R2R4np - R4np | +0.00 pp [+0.00, +0.00] | +0.66 pp [+0.49, +0.86]† |
| easyocr / C4 | R2 - R3 | -5.04 pp [-6.18, -4.05]† | +0.39 pp [+0.20, +0.59]† |
| easyocr / C4 | R2R4np - R4np | +0.00 pp [+0.00, +0.01] | +0.68 pp [+0.49, +0.87]† |
| tess_psm6 / C1 | R2 - R3 | -4.13 pp [-5.14, -3.22]† | +0.40 pp [+0.22, +0.61]† |
| tess_psm6 / C1 | R2R4np - R4np | +0.00 pp [+0.00, +0.00] | +0.65 pp [+0.51, +0.82]† |
| tess_psm6 / C4 | R2 - R3 | -4.19 pp [-5.26, -3.26]† | +0.41 pp [+0.24, +0.62]† |
| tess_psm6 / C4 | R2R4np - R4np | +0.02 pp [+0.00, +0.06] | +0.61 pp [+0.47, +0.78]† |

### D3. Neutral-text spans

Most frequent redaction spans on clean GT text that overlap no aligned mention at all (neutral text; initials are not aligned, so a redacted initial lands here)

| system | label | text | count |
|---|---|---|---|
| R2 az-ner PER | PER | 'Borcalan' | 15 |
| R2 az-ner PER | PER | 'M.Y.' | 11 |
| R2 az-ner PER | PER | 'Borcalanın' | 10 |
| R2 az-ner PER | PER | 'VÖEN' | 4 |
| R2 az-ner PER | PER | 'ƏMƏK HAQQI' | 3 |
| R2 az-ner PER | PER | 'HESAB VƏ KART' | 3 |
| R2 az-ner PER | PER | 'ZAMİN' | 1 |
| R3 v4 (all labels) | BUILDINGNUM | '1' | 10 |
| R3 v4 (all labels) | TIME | '09:00' | 5 |
| R3 v4 (all labels) | TIME | '18:00' | 5 |
| R3 v4 (all labels) | BUILDINGNUM | '2' | 4 |
| R3 v4 (all labels) | AGE | '25' | 4 |
| R3 v4 (all labels) | GIVENNAME | 'Zamin' | 4 |
| R3 v4 (all labels) | DATE | '22' | 2 |
| R3 v4 (all labels) | DATE | '24' | 2 |
| R3 v4 (all labels) | DATE | '18' | 1 |
| R3 v4 (all labels) | DATE | '20' | 1 |
| R2p az-ner PER, page windows (analysis) | PER | 'Borcalanın' | 3 |
| R2p az-ner PER, page windows (analysis) | PER | 'Zamin\nZamin' | 3 |
| R2p az-ner PER, page windows (analysis) | PER | 'ZAMİN\nZamin' | 1 |
| R2p az-ner PER, page windows (analysis) | PER | 'Borcalan' | 1 |
| R2p az-ner PER, page windows (analysis) | PER | '____________' | 1 |

### E. Names by rendering

**gt / C0 clean GT text**: given-name and surname mentions by rendering of the GT string (all caps = at least two letters, all upper case); leak share % [95% CI] (n)

| rendering | readable mentions | R3 | R2 | R4np | R2R4np |
|---|---|---|---|---|---|
| all caps | 35 | 86 [74-97] (n=35) | 17 [6-30] (n=35) | 86 [74-97] (n=35) | 14 [4-27] (n=35) |
| capitalised or mixed | 396 | 24 [19-29] (n=396) | 2 [1-3] (n=396) | 24 [19-29] (n=396) | 1 [0-2] (n=396) |
| lower case | 0 | n/a | n/a | n/a | n/a |

**tess_psm6_eng / C1 upright**: given-name and surname mentions by rendering of the GT string (all caps = at least two letters, all upper case); leak share % [95% CI] (n)

| rendering | readable mentions | R3 | R2 | R4np | R2R4np |
|---|---|---|---|---|---|
| all caps | 35 | 83 [70-94] (n=35) | 11 [3-23] (n=35) | 83 [70-94] (n=35) | 11 [3-23] (n=35) |
| capitalised or mixed | 396 | 25 [20-30] (n=396) | 2 [0-3] (n=396) | 25 [20-30] (n=396) | 1 [0-2] (n=396) |
| lower case | 0 | n/a | n/a | n/a | n/a |

**easyocr / C1 upright**: given-name and surname mentions by rendering of the GT string (all caps = at least two letters, all upper case); leak share % [95% CI] (n)

| rendering | readable mentions | R3 | R2 | R4np | R2R4np |
|---|---|---|---|---|---|
| all caps | 34 | 82 [70-94] (n=34) | 12 [3-24] (n=34) | 82 [70-94] (n=34) | 12 [3-24] (n=34) |
| capitalised or mixed | 396 | 26 [21-31] (n=396) | 3 [1-5] (n=396) | 26 [21-31] (n=396) | 2 [1-3] (n=396) |
| lower case | 0 | n/a | n/a | n/a | n/a |

**tess_psm6 / C1 upright**: given-name and surname mentions by rendering of the GT string (all caps = at least two letters, all upper case); leak share % [95% CI] (n)

| rendering | readable mentions | R3 | R2 | R4np | R2R4np |
|---|---|---|---|---|---|
| all caps | 35 | 83 [70-94] (n=35) | 11 [3-23] (n=35) | 83 [70-94] (n=35) | 11 [3-23] (n=35) |
| capitalised or mixed | 396 | 24 [19-30] (n=396) | 2 [0-3] (n=396) | 24 [19-30] (n=396) | 1 [0-1] (n=396) |
| lower case | 0 | n/a | n/a | n/a | n/a |

### F. Names by kind

**gt / C0 clean GT text**: leak share of given-name and surname mentions by kind, % [95% CI] (n)

| kind | R3 | R2 | R2R4np |
|---|---|---|---|
| base form | 26 [21-31] (n=352) | 1 [0-1] (n=352) | 0 [0-1] (n=352) |
| case-inflected | 7 [0-14] (n=44) | 11 [2-20] (n=44) | 5 [0-10] (n=44) |
| upper-case form | 86 [74-97] (n=35) | 17 [6-30] (n=35) | 14 [4-27] (n=35) |
| with a diacritic letter | 26 [20-33] (n=204) | 4 [1-7] (n=204) | 2 [1-5] (n=204) |
| without | 31 [24-39] (n=227) | 2 [1-4] (n=227) | 1 [0-3] (n=227) |
| given names | 32 [24-40] (n=161) | 2 [0-4] (n=161) | 1 [0-2] (n=161) |
| surnames | 27 [21-33] (n=270) | 4 [2-6] (n=270) | 3 [1-5] (n=270) |

**tess_psm6_eng / C1 upright**: leak share of given-name and surname mentions by kind, % [95% CI] (n)

| kind | R3 | R2 | R2R4np |
|---|---|---|---|
| base form | 27 [21-33] (n=352) | 0 [0-1] (n=352) | 0 [0-1] (n=352) |
| case-inflected | 7 [0-14] (n=44) | 11 [2-20] (n=44) | 5 [0-10] (n=44) |
| upper-case form | 83 [70-94] (n=35) | 11 [3-23] (n=35) | 11 [3-23] (n=35) |
| with a diacritic letter | 27 [21-35] (n=204) | 3 [1-6] (n=204) | 2 [1-5] (n=204) |
| without | 31 [24-39] (n=227) | 2 [0-3] (n=227) | 1 [0-2] (n=227) |
| given names | 31 [23-39] (n=161) | 2 [0-4] (n=161) | 1 [0-2] (n=161) |
| surnames | 29 [22-35] (n=270) | 3 [1-5] (n=270) | 2 [1-4] (n=270) |

**easyocr / C1 upright**: leak share of given-name and surname mentions by kind, % [95% CI] (n)

| kind | R3 | R2 | R2R4np |
|---|---|---|---|
| base form | 28 [23-33] (n=352) | 2 [1-3] (n=352) | 1 [0-2] (n=352) |
| case-inflected | 11 [2-22] (n=44) | 11 [2-21] (n=44) | 7 [0-13] (n=44) |
| upper-case form | 82 [70-94] (n=34) | 12 [3-24] (n=34) | 12 [3-24] (n=34) |
| with a diacritic letter | 28 [22-35] (n=204) | 5 [2-9] (n=204) | 3 [1-6] (n=204) |
| without | 33 [24-42] (n=226) | 2 [1-4] (n=226) | 2 [0-4] (n=226) |
| given names | 31 [23-39] (n=161) | 2 [1-5] (n=161) | 2 [0-4] (n=161) |
| surnames | 30 [24-36] (n=269) | 4 [2-7] (n=269) | 3 [1-5] (n=269) |

**tess_psm6 / C1 upright**: leak share of given-name and surname mentions by kind, % [95% CI] (n)

| kind | R3 | R2 | R2R4np |
|---|---|---|---|
| base form | 27 [21-33] (n=352) | 0 [0-1] (n=352) | 0 [0-1] (n=352) |
| case-inflected | 5 [0-11] (n=44) | 11 [2-20] (n=44) | 2 [0-7] (n=44) |
| upper-case form | 83 [70-94] (n=35) | 11 [3-23] (n=35) | 11 [3-23] (n=35) |
| with a diacritic letter | 27 [20-34] (n=204) | 3 [1-6] (n=204) | 2 [0-4] (n=204) |
| without | 31 [24-39] (n=227) | 2 [0-3] (n=227) | 1 [0-2] (n=227) |
| given names | 31 [23-39] (n=161) | 2 [0-4] (n=161) | 1 [0-2] (n=161) |
| surnames | 28 [22-35] (n=270) | 3 [1-5] (n=270) | 2 [0-3] (n=270) |

### G. Overlap of R3 and R2 misses

Readable given-name and surname mentions by outcome (R3 / R2): the union can only help where the two models miss different mentions

| engine / condition | mentions | both redacted | R3 only | R2 only | both leak |
|---|---|---|---|---|---|
| gt / C0 | 431 | 301 | 5 | 117 | 8 |
| tess_psm6_eng / C1 | 431 | 301 | 3 | 120 | 7 |
| tess_psm6_eng / C4 | 431 | 301 | 3 | 118 | 9 |
| easyocr / C1 | 430 | 295 | 4 | 120 | 11 |
| easyocr / C4 | 431 | 295 | 4 | 122 | 10 |
| tess_psm6 / C1 | 431 | 301 | 4 | 120 | 6 |
| tess_psm6 / C4 | 431 | 303 | 3 | 116 | 9 |

### H. Which names does R2 / R3 leak

* R2 az-ner PER, clean GT text: 13 leaked given-name/surname mentions, 13 distinct strings; most frequent: TALIBLI (1), Orxana (1), TAHİRLİ (1), Billurəyə (1), İsfəndiyarovanı (1), Müslümlünü (1), MÜSLÜMLÜ (1), Mirvariyə (1), Vilayətova (1), AQİLLİ (1), SƏLİMLİ (1), DAVUDLU (1), Əlövsətli (1)

* R3 v4 (all labels), clean GT text: 125 leaked given-name/surname mentions, 91 distinct strings; most frequent: Mirvari (5), Həşimli (4), Fidan (4), Humay (3), Novruzlu (3), Müslümlü (3), Akifli (3), Eynulla (2), AXTAROV (2), Bahar (2), Ulduzov (2), ORXANOVA (2), Musalı (2), Tahirli (2)

### I. ORG and LOC spans of az-ner (diagnostics)

ORG and LOC spans of az-ner on the 90 clean GT dev pages (recorded, never redacted by R2)

| quantity | count |
|---|---|
| ORG spans | 149 |
| LOC spans | 342 |
| LOC overlaps a CITY/ADDRESS PII mention | 163 |
| LOC overlaps a CITY/ADDRESS distractor | 120 |
| LOC overlaps a PII mention | 168 |
| ORG overlaps an org_name distractor | 84 |
| ORG overlaps a PII mention | 0 |
| CITY/ADDRESS PII mentions covered >= 50% by LOC spans (of 95) | 78 |

### J. Runtime

GPU: NVIDIA GeForce RTX 3060 Laptop GPU; 90 dev GT pages, median of 3 runs, memo cleared before each run; one page per call = first 20 pages. Peak VRAM = `torch.cuda.max_memory_allocated` during the batched run; BOTH models were resident in the process (R3 and R2 weights, and the R2p/R3nm wrappers share them), so the first number includes the other model's weights; the number in brackets is the peak above what was already allocated before the run.

| system | ms per page, batched | ms per page, one per call | peak VRAM MiB (above the weights resident at that moment) |
|---|---|---|---|
| R2 az-ner (xlm-roberta-base, fp16) | 15.6 | 14.3 | 843 (21) |
| R3 v4 (69M, bf16 autocast) | 14.0 | not measured | 1649 (826) |
| R2 on CPU, fp32 (10 pages) | 190 | not measured | n/a |

Windows on the clean GT pages. R2 (sentence segmentation, as shipped by az-ner): 2545 segments, longest 81 sub-word tokens, 0 segments above 510, so no sliding window is needed on these pages. R2p (whole page as one sequence): 90 pages, median 336.5 and longest 865 sub-word tokens, 9 pages above 510, 99 windows in total (510 tokens, 128 overlap).

### K. Names seen in az-ner's training data

Exact case-folded token match against the 4388 distinct PER tokens of az-ner's training file (the file is only read). Leak share of given-name and surname mentions, % [95% CI] (n = readable mentions of the row's kind).

| engine / condition | kind | readable mentions | R3 | R2 | R2p |
|---|---|---|---|---|---|
| gt / C0 | name token seen as PER in az-ner training data | 68 | 19 [10-28] (n=68) | 0 [0-0] (n=68) | 0 [0-0] (n=68) |
| gt / C0 | not seen | 363 | 31 [25-36] (n=363) | 4 [2-5] (n=363) | 0 [0-1] (n=363) |
| tess_psm6_eng / C1 | name token seen as PER in az-ner training data | 68 | 21 [11-30] (n=68) | 0 [0-0] (n=68) | 0 [0-0] (n=68) |
| tess_psm6_eng / C1 | not seen | 363 | 31 [25-37] (n=363) | 3 [1-4] (n=363) | 1 [0-1] (n=363) |
| easyocr / C1 | name token seen as PER in az-ner training data | 68 | 21 [11-30] (n=68) | 0 [0-0] (n=68) | 0 [0-0] (n=68) |
| easyocr / C1 | not seen | 362 | 32 [27-38] (n=362) | 4 [2-7] (n=362) | 1 [0-2] (n=362) |
| tess_psm6 / C1 | name token seen as PER in az-ner training data | 68 | 21 [11-30] (n=68) | 0 [0-0] (n=68) | 0 [0-0] (n=68) |
| tess_psm6 / C1 | not seen | 363 | 31 [25-37] (n=363) | 3 [1-4] (n=363) | 0 [0-1] (n=363) |

### L. Provenance

az-ner checkpoint: `~/Projects/az-ner/models/final/az-ner-xlmr`; weights sha256 `7692151e2ba4f73f27bbc07ba8076d46874f4d5beb6fd96506c3b8c7dfc0be2a`; config sha256 `4e5d9687fd503adf28c3341d16d7e4805675eea705cf4ed2bd97231e38022b94`; `src/redact/azner.py` sha256 `c96853717e8803d63d07a4abf5f4bc586f96491a9bbe83fffffd1d84733befd9`.

<!-- GENERATED:END -->
