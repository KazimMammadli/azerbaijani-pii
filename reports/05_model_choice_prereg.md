# 05 Pre-registration: which backbone for the own PII tagger (GLiNER vs XLM-R)

Date: 2026-12-09. Written **before** any training or zero-shot result of the candidates below exists. Nothing here is a measurement; every number quoted is either a prior project measurement (with its source) or a threshold set now. The frozen az-rag test split and `generalization_test.jsonl` were not opened to write this.

## 1. Question and candidates

**Question.** Under the same data and budget, which tagger leaks fewer readable name mentions on documents and names it has never seen, at an equal over-redaction cost: a label-prompted span extractor (GLiNER) or a fixed-tag token classifier (XLM-R)? And is any trained model needed at all?

What frames it: az-ner's seen/unseen entity recall is 0.9649 / 0.8554 (MODEL_CARD, Wikipedia text). In az-rag, v4 leaks ~29% of readable name mentions on clean text (`03_leakage_dev.md`), so the target is finding names, not OCR robustness (decision 2026-12-08). GLiNER-multi's backbone is reportedly mDeBERTa-v3 (the model page does not name it; verify in `config.json`); mDeBERTa-v3 and XLM-R are both CC100-pretrained encoders of similar size, so I expect **training data, not architecture**, to drive unseen-name recall.

| id | system | role | train? | cost decision |
|---|---|---|---|---|
| B0 | R4np (v4 ∪ rules) | incumbent | no | keep |
| B1 | R2 = `az-ner-xlmr` as-is (PER → name) ∪ rules | baseline | no | keep (result pending from other agent) |
| Z1 | `urchade/gliner_multi-v2.1` zero-shot ∪ rules | baseline | no | keep |
| Z2 | `fastino/gliner2-privacy-filter-PII-multi` zero-shot ∪ rules | baseline | no | keep, inference only (card lists 7 European languages; not a fine-tune base: different library) |
| Z3 | `nvidia/gliner-PII` | — | — | **cut**: card tags English, base is GLiNER large (570M), NVIDIA Open Model License |
| G | GLiNER fine-tune from `gliner_multi-v2.1` | arm | yes | keep |
| X | XLM-R token classifier from `xlm-roberta-base` | arm | yes | keep |
| Xa | same, init from `az-ner-xlmr` encoder (new head) | secondary arm | yes | keep, cheap; not decision-driving (see 6) |

**License verification (read the model page, `config.json`, and the training-data cards; snippets are not evidence).** For each: license in metadata AND README text; license of every training dataset; base-model license chain; commercial/redistribution terms for a derived Apache-2.0 model; parameter count from weights.

| id | specific things to check |
|---|---|
| Z1/G | page says Apache-2.0, 209M (table) vs 0.3B (safetensors), data `urchade/pile-mistral-v0.1`: check that dataset's license and the generating-LLM terms; backbone and `max_len` in config |
| Z2 | Apache-2.0, 205M (card) vs 0.3B (metadata), synthetic data not human-checked; check GLiNER2 base license and data release |
| Xa | inherits azWikiNER (CC BY-SA 4.0) and the WikiANN conflict already logged 2026-12-03 |
| X | `xlm-roberta-base` MIT |

## 2. Fair fine-tuning protocol (G vs X vs Xa)

| item | identical for every arm |
|---|---|
| training pages | one frozen file set (section 3), SHA-256 in a manifest |
| PII-free pages | 20% of training pages, with distractors kept. Justification: az-ner neg0 → neg20 cut entity-free FP from 34.7% to 1.6% with no loss on gold `azwikiner_test` (`az-ner/reports/05_negatives.md`) |
| label set | GIVENNAME, SURNAME, PATRONYMIC, CITY, STREET, BUILDINGNUM, DATE, TELEPHONENUM, EMAIL, FIN, IDCARDNUM, PASSPORTNUM, TAXNUM, IBAN, CREDITCARDNUMBER; flat spans on the scorer's top-level units; final system is always model ∪ R1 rules |
| span convention | gold char spans → whitespace words; a word partly inside a span is labelled (case suffix included); output mapped back to char spans and scored by the unchanged `src/leak` scorer |
| input normalisation | 1:1 look-alike folding (`src/redact/homoglyph.py`) at train and inference, for baselines too |
| long pages | same word window (256 words, stride 128), max-score merge, for both arms |
| seeds | 42, 43, 44 |
| budget | same epochs (≤ 5) and pages; LR grid of 3 values per arm on seed 42, best by the selection rule, then 3 seeds |
| selection | dev only (section 5) |

**Making prompts and tags comparable.** GLiNER's label strings are fixed once (English descriptive names, e.g. "first name", "surname", "patronymic (father's name)"), written before training and used both in training and inference. For zero-shot Z1/Z2 at most 3 pre-declared prompt variants are tried on dev. XLM-R uses BIO over the same labels, first-subword labelling, softmax plus a deterministic BIO repair (orphan I → B); CRF is out of scope. **Thresholds:** GLiNER has a score threshold; XLM-R gets one too (min entity probability). Each arm's threshold is chosen on dev at the **same over-redaction budget** (section 5), so recall is compared at a matched operating point, not at defaults.

**Flexibility test (the author's argument for GLiNER, measured, not assumed).** G is trained with PATRONYMIC and EMAIL withheld from its label list (and the matching X run likewise), then prompted for them at inference. Retained recall on these two labels is the flexibility score; X scores 0 by construction. Main G/X runs use the full label set.

## 3. Training data

1. Stage-2 generator: pool B names only (210 given, 125 surname stems), **new template themes and phrasings** disjoint from dev/test templates (PLAN Addım 6).
2. **Extra name diversity:** more real names from Wikidata (CC0) via a fresh query, minus every normalised/inflected form of the 254 held-out CC0 atoms and of pool A. These are real spellings not produced by the stem+suffix generator, so a model cannot pass by learning `-ov/-eva`. azWikiNER PER spans are a second option only if the CC BY-SA licence is accepted for the model card; Xa already saw them.
3. OCR-like noise as light augmentation (25% of training pages, dev confusion table), identical across arms.
4. Never in training: CC0 held-out names, pool A, dev/test templates, the out-of-generator set.

## 4. Evaluation sets

| set | answers | status |
|---|---|---|
| az-rag dev pages, C0 and `tess_psm6_eng` C1 | primary selection: name leak at matched over-redaction | exists (pool A names = unseen for G/X) |
| name-origin probe: CC0 vs A vs B on dev pages | real vs generator names; B is **seen** for G/X, so B − A = morphology memorisation, A − CC0 = generator artefact | other agent building it. **Split the 254 CC0 atoms now by hash into probe-dev / probe-test halves**; only probe-dev used for selection |
| case slice: dev C0 lower-cased and az-upper-cased | ALL-CAPS headers, lowercase input (az-ner: 0.575 / 0.525 F1) | build by script |
| over-redaction | redacted chars on neutral text; redaction rate of distractor GIVENNAME, ORG, POSITION; FP pages among PII-free pages | scorer exists (G25) |
| `generalization_val` / `_test` (az-ner) | PER only, sanity guard | exists but only 23 / 22 PER spans, mostly public figures, and the test sentences are readable in `scripts/build_generalization_bench.py`. **Guard only, never decisive** |
| out-of-generator (OOG) PII documents | headline generalisation (decision 2026-12-08) | **missing.** 30 short documents in phrasing not from our templates, names from probe-test CC0 half. Must be written by the author (an agent shares the generator's phrasing priors); an agent only provides the annotation format and checks |
| `LocalDoc/pii_benchmark` | no regression on clean text | exists, evaluation only |
| az-rag frozen test split | final, once | frozen |

## 5. Metrics, CIs, decision rule

Primary metric: **share of readable name mentions (GIVENNAME + SURNAME) leaked**, dev, `tess_psm6_eng` C1, seed-mean. Secondary: page-level name leakage, CC0-probe-dev leak, case slice, identifier/contact leak, pages/s and peak VRAM on the RTX 3060.

CIs: 95% percentile bootstrap over documents, 1000 resamples, seed 20261204, one shared index matrix (paired). For trained arms each resample averages the 3 seeds' predictions per arm before differencing.

**Over-redaction budget (fixed now):** neutral-text redacted chars ≤ R3's dev C1 value (2.4%, G25) and distractor GIVENNAME/ORG/POSITION redaction rate ≤ R3's + 5 pp. Every leak number is printed next to these.

| step | rule |
|---|---|
| gate (before training) | best of B0, B1, Z1, Z2 within budget leaks < 5% of readable names on dev C1 **and** CC0-probe-dev → **stop, no model**. ≥ 10% → train. 5–10% → train X only |
| G vs X | winner if seed-mean name leak lower by ≥ 2 pp with paired CI excluding 0, **and** CC0-probe-dev leak not worse by > 3 pp, **and** within budget |
| tie (neither condition) | GLiNER if its retained recall on withheld labels ≥ 0.50 and its licence chain checks clean; otherwise X (fewer moving parts, MIT base) |
| union | ship model ∪ v4 only if it lowers name leak ≥ 2 pp (CI excludes 0) and stays within budget |
| Xa | replaces X only if it beats X by the G-vs-X rule and the CC0/azWikiNER overlap check is zero |
| final | the chosen system is frozen, then run once on OOG, probe-test, az-rag test, `generalization_test`; reported whatever the result |

## 6. Risks

| risk | mitigation |
|---|---|
| template learning: dev pages share layouts with training data | new templates; OOG set as headline |
| shared generator morphology (`-ov/-eva`) inflates A recall | Wikidata names in training; B − A and A − CC0 gaps reported |
| GLiNER over-prediction (Z2 card: precision 0.35–0.37, names over-predicted) | matched over-redaction budget; hard negatives |
| threshold leakage | thresholds on dev only; never retuned after a test run |
| label-prompt sensitivity | prompts fixed before training; ≤ 3 zero-shot variants, all reported |
| fine-tuning erases GLiNER's zero-shot ability | withheld-label test |
| Xa contamination: azWikiNER real names may overlap CC0 | overlap count before using Xa's probe numbers |
| OCR noise tokenisation, Cyrillic look-alikes | folding for every system; C1 reported next to C0 |
| window limits on long pages | identical windowing; check GLiNER `max_len` |
| BIO errors (az-ner: 22 invalid transitions on val) | BIO repair; counted |
| fp16 instability on T4 | log NaN/inf losses; rerun in fp32 if any |
| tiny sets (22–23 PER; 30 OOG docs) | wide CIs stated; no decision from `generalization_*` |

## 7. Work list

| # | task | where |
|---|---|---|
| 1 | licence verification (table 1), written into this file's appendix | local, web |
| 2 | CC0 dev/test hash split; CC0 vs azWikiNER PER overlap count | local |
| 3 | Wikidata CC0 name expansion with exclusions; manifest | local |
| 4 | stage-2 generator: new templates, pool B + expansion, 20% PII-free, noise; manifest | local CPU |
| 5 | case-slice and over-redaction budget scripts | local |
| 6 | OOG set: annotation format for the author; author writes 30 docs; SHA-256 | author |
| 7 | zero-shot Z1, Z2 on dev; gate decision | local GPU (inference, 90 pages) or Kaggle |
| 8 | G, X, Xa: LR grid seed 42, then 3 seeds; download predictions, models, metrics; MLflow | Kaggle T4 |
| 9 | selection on dev per section 5; write choice into PLAN log | local |
| 10 | freeze: model weights + tokenizer, label strings, thresholds, window, folding, scorer commit, all manifests | local |
| 11 | single final run on all frozen sets; report `05_own_model.md` | local / Kaggle |

Change against the 2026-12-08 decision: it allowed one fine-tune; this plan runs G and X head-to-head because the author asked which generalizes better, and each arm costs a few Kaggle GPU hours.
