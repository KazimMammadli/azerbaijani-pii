# OOG-test2: a fresh, frozen real-text PII test set

> Paths in this report refer to the development repository; the texts themselves are not published.

Built 2026-12-16, after the v5 models were trained and selected.

## Why

The first OOG set (216 name spans) has been evaluated 5+ times, and 86.1% of its name spans are in the v5 name
lists. It no longer measures how the redactor does on unseen text and unseen names. OOG-test2 replaces it as the
test set.

## Rules of use

- **Frozen.** The texts are `data/oog_test2/texts.jsonl` (git-ignored), sha256
  `e7827af179bb3f832fc8d4cef547900ffccc5be34de2a71abd88fcae13d76d07`, also stored in
  `data/oog_test2/FROZEN_OOG_TEST2.sha256`.
- **One use per model version,** for the final report only. It is never used for thresholds, unions,
  post-processing rules, data fixes or any other choice. Selection stays on OOG-dev.
- **Leak numbers are reported twice:** for all name spans, and separately for the name spans that are not in the
  v5 name lists (`python scripts/16_build_oog_test2.py novelty`).

## How it was built (`scripts/16_build_oog_test2.py`)

1. **Candidates** (2026-12-16):
   - RSS news from apa.az, az.trend.az, modern.az, kulis.az and qafqazinfo.az. These items are newer than every
     training and selection step. report.az, oxu.az and azertag.az refused automated access; musavat.com returned
     no items.
   - Random az.wikipedia pages and pages from person-named street categories.
   - URLs of OOG and OOG-dev were excluded.
2. **Excerpts** of 60–240 words.
3. **Disjointness:** 0 of 225 texts had more than 5% word 8-gram overlap with OOG, OOG-dev or the v5 training
   data. From the 95 random Wikipedia pages, 30 were sampled with seed 20261216, leaving 160 texts.
4. **Double annotation** under the OOG-dev guide (`reports/06_oog_dev_guide.md`), by two annotators from
   different model families. Neither saw the other's labels or any model output.
   - Occurrence counts were normalised with the same rule for both (`fix-occ`): A had 13 changes, B had 1.
   - Agreement:

     | | spans |
     |---|---|
     | A | 700 |
     | B | 681 |
     | both | 640 |

     Pairwise F1 on PII spans: 0.927. All-span exact agreement (distractors included): 0.768.
5. **Adjudication** (`data/oog_test2/adjudicate.py`, every single-annotator PII span decided explicitly):
   - 34 texts that either annotator marked sensitive were dropped.
   - 640 agreed PII spans were kept.
   - Of the PII spans only one annotator gave, 43 were accepted (1 relabelled) and 22 rejected. The reasons:
     - particles and articles (`da`, `de`, `Al`) stay outside the span;
     - `ibn X` is one PATRONYMIC span;
     - a fictional film character is not a person;
     - an honorific title (`Mirzə`) is not a name;
     - multi-word foreign surnames are split per word.
   - 100 distractors were kept.
   - 17 Wikipedia candidates that name a person were re-filed as `wiki_mixed`.

## Result

| | count |
|---|---|
| texts | 126 (news 96, wiki_mixed 17, pii_free 13) |
| GIVENNAME | 313 |
| SURNAME | 351 |
| PATRONYMIC | 14 |
| GIVENNAME_INITIAL | 5 |
| distractors | 100 (toponym 78, work 11, org 7, common word 4) |
| name spans (GIVENNAME + SURNAME) not in the v5 name lists | 134 / 664 (20.2%): GIVENNAME 31 / 313, SURNAME 103 / 351 |

## Limits

- **Names, not identifiers.** The set has no structured identifiers (FIN, IBAN, phone). Identifier recall is
  still measured on `gen2/test.jsonl`.
- **The unseen-name subset is small.** With 134 spans, a leak rate there has a wide confidence interval (about
  ±6 points at 20%).
- **Two families are tiny.** `pii_free` (13 texts) and `hard_negative` (all re-filed or dropped) are too small to
  measure over-masking. Over-masking stays measured on OOG-dev and `gen2/test`.

## v5 results (one-time, 2026-12-16)

Kaggle CPU kernel `az-rag-pii-v5-oogtest2-eval`. The same five systems as `reports/12_v5_final_eval.md`; model
weights and thresholds were verified by sha256 against the models used for report 12. Outputs are in
`data/eval/oogtest2_v5/`.

Name leak counts a span as leaked when less than 50% of its non-space characters are masked. The CI is a 95%
Wilson interval.

| system | all names (664) | in v5 lists (530) | not in v5 lists (134) | strict 100% coverage | non-PII chars masked |
|---|---|---|---|---|---|
| G5_tuned | 35 (5.27%) [3.8, 7.2] | 34 (6.42%) | 1 (0.75%) [0.1, 4.1] | 35 | 0.37% |
| M5_50 | 26 (3.92%) [2.7, 5.7] | 23 (4.34%) | 3 (2.24%) [0.8, 6.4] | 29 | 0.48% |
| G5_tuned+PostProc | 31 (4.67%) [3.3, 6.6] | 30 (5.66%) | 1 (0.75%) | 31 | 0.51% |
| M5_50+PostProc | 23 (3.46%) [2.3, 5.1] | 20 (3.77%) | 3 (2.24%) | 26 | 0.64% |
| G5_tuned+M5_50+PostProc | 11 (1.66%) [0.9, 2.9] | 11 (2.08%) | 0 (0.0%) [0.0, 2.8] | 11 | 0.79% |

**Reading:**
- On fresh text the leak rates are higher than on the old OOG: the ensemble leaks 1.66% here against 0/216 there.
  OOG-test2 is the honest number.
- Names that are not in the v5 lists do not leak more than listed names. The 134-span subset is small, so this
  only rules out a large gap.
- No system reaches 0 leaks.
