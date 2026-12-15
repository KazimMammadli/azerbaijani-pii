# 04 All-labels comparison of the PII detectors, dev split

Date: 2026-12-09. **Dev split only, first measurement, not a final result.** Question: which of the candidate PII detectors finds the most of each sensitive entity type on the az-rag dev pages (60 documents, 90 pages; 991 readable PII mentions on clean text, 14 labels)? Everything below comes from `scripts/05_models_dev.py`, which reuses the scorer, alignment, T = 0.7 and the document-level bootstrap of `src/leak` (1000 resamples, seed 20261204, one shared index matrix), so R3, R2, R4np, R2R1np and R2R4np reproduce the numbers of `reports/03_leakage_dev.md` and `reports/04_azner_dev.md` (R3 given name recall 68%, R2 98%). The frozen test split was never loaded (the script has no option for it). Results are in `data/leak/models/` (git-ignored); older reports and their inputs were not touched. Conditions: C0 (ground-truth text), `tess_psm6_eng` C1 and `easyocr` C1. **Not measured:** C2-C5, PaddleOCR, the test split, any generator-external document, `LocalDoc/pii_benchmark`, any fine-tuned model.

Systems. Single: R3 (LocalDoc v4 with its own post-processing), R2 (the author's az-ner, PER spans only), R_v2 (LocalDoc `private_ner_azerbaijani_v2`), R_v3 (LocalDoc `pii-ner-azerbaijani-v3`), R_v3pp (the v3 weights through v4's published `pii_ner.py`, as v4's card lists as "v3 + v4 post-processing"; built with `PiiNer(v3_dir, assets=v4_dir)`, no patching), Z1 / Z1d / Z1az (GLiNER `gliner_multi-v2.1` zero-shot with prompt variant 1 plain English / 2 descriptive English / 3 Azerbaijani words, score 0.5), R1np (the project's rules, no passport rule). Unions with R1np declared in advance: R_v2R1np, R_v3R1np, Z1R1np (variant 1); R4np, R2R1np and R2R4np (R2 + R3 + R1np) already existed. For every model any entity label counts as redaction. "Entity recall" = share of readable mentions covered at >= 50% (strict rule of the old reports), "found" is not "labelled correctly" (section F shows both). Z1 is the only system run in fp32; all others run in fp16 or v4's bf16 autocast (section H, I).

## Limits (read before using any number)

1. **Dev synthetic corpus.** Documents are generated from templates, names are built from a name list plus suffixes, distractors contain no person-like names. Absolute recalls are likely higher than on real documents. Only 60 documents: CIs are wide for labels with few mentions (PASSPORTNUM n = 18, TAXNUM n = 11, CREDITCARDNUMBER n = 12).
2. **The rule set is optimistic on clean text.** R1np was written from the generator's own formats (FIN, IBAN, VOEN, phone, date, e-mail), so its 100% on FIN, IBAN, TAXNUM, TELEPHONENUM, EMAIL and DATE on clean text says that the rules match the generator, not that rules will find these on real documents. It falls on OCR text (FIN 85%, IBAN 69% on `tess_psm6_eng`). It has no passport rule (0% on PASSPORTNUM by construction), no name or address rule (0%). Do not read "best single system R1np" as "rules beat models".
3. **GLiNER prompts were fixed before running** (sha256 in section K, pinned by a test), all three variants are reported and no prompt was chosen by dev results; Z1 is zero-shot, not tuned. The score thresholds 0.3 and 0.7 (section E) are a sensitivity table, not a selection. Z1 at the default 0.5 is not Z1 at its best operating point: at 0.3 it finds much more (and over-redacts more), so "Z1 is weak" is a statement about the 0.5 default.
4. **v2 and v3 were trained by LocalDoc on their own data.** v2 on `LocalDoc/pii_ner_azerbaijani`, v3 on `LocalDoc/pii_ner_azerbaijani_extended` (530K rows, mostly template-generated, per its card), v4 on the current version of the same extended dataset. These datasets are template-based like our generator; I did not check name or template overlap between them and the dev corpus, so a part of v2's strength on names and phones can be template familiarity. R2 (az-ner) was trained on azWikiNER (Wikipedia text).
5. **One annotator pipeline.** The ground truth is the generator's, with the project's label map (`ACCEPT`: FIN, ID card and passport count as interchangeable "right label"; ADDRESS accepts STREET, BUILDINGNUM, CITY, ZIPCODE). ADDRESS is one composite mention in the ground truth and several spans for most models; the 50% rule can therefore split a model's address coverage in ways that depend on its span granularity.
6. No test split, no multiple-comparison correction, "best" = highest point estimate (CIs often overlap: the table says so), the pooled row weights labels by their mention counts.
7. The model decoders differ from the cards in three documented ways (`src/redact/localdoc.py`): length-preserving lowercasing (`İ` to `i`), whole-page tokenization with 510-token windows (128 overlap) instead of truncation, any label counts. On text that fits one window the output equals the card's own code (slow tests for v2 and v3). R_v3pp was run with v4's filters on (Luhn and 16-digit card filter, code-like names dropped), as R3 is.
8. Speed and VRAM are one run on one laptop GPU (section H); the GPU was otherwise idle but the CPU was not controlled.

## Headline (all from the tables below; clean text C0, then `tess_psm6_eng` C1 in brackets)

1. **Pooled over all 14 labels, no single model finds most of the PII.** Best single model R_v2: 80% [78-82] ([80% [78-82]]); R3 (v4) 64% [61-67] ([63%]); R_v3pp 61%, R_v3 58%, R2 52%, Z1 46% (Z1az 45%, Z1d 7%). The rules alone: 45% (42%). So the model that is best by label depends on the label, which is what section A shows.
2. **Who finds what (section A, point estimates, C0).** Names: R2 98% given name and 96% surname, R_v2 89% and 95% (CI of the surname overlaps R2), R3 68% and 73%, R_v3 48% and 78%, Z1 48% and 36%. Patronymic: R2 100% (scored by the father's name child), R_v2 55%. Identifiers: IDCARDNUM, CREDITCARDNUMBER and TAXNUM are found by R_v2 (100% each) and by the rules; PASSPORTNUM: R_v2 72% [47-93] and R_v3pp 61%, everything else lower (n = 18); FIN: only the rules (100% on clean text, 85% on OCR) and Z1az / Z1 (78% / 71%); the models trained by LocalDoc find 14-39%. IBAN: rules 100% (69% on OCR), every model <= 36%. TELEPHONENUM: R_v2 100% [100-100] (98% on OCR), R3 76%. EMAIL: R_v3pp 100% (91% on OCR), R_v3 94%. DATE: Z1 and Z1az 97% (R3 67%, R_v2 61%). ADDRESS: Z1az 93% [86-98] (97% on OCR), R3 86%, R_v2 81%. CITY: R3, R_v3 and R_v3pp 100%.
3. **Unions (section C).** R2R4np (az-ner + v4 + rules) is the best pre-existing union: 97% [96-97] pooled on C0 (94% on `tess_psm6_eng`); R_v2R1np (v2 + rules) 95% [93-96] (93%), with one model instead of two and with PASSPORTNUM 72%; R4np 85%, R2R1np 87%, R_v3R1np 82%, Z1R1np 71%. After the rules, the remaining gaps on clean text are PASSPORTNUM (R2R4np 6%; R_v2R1np 72%) and ADDRESS (86% at best); on OCR text FIN and IBAN also stay open (best union on `tess_psm6_eng`: 86-95% and 69-74%). A union of R2, R_v2 and R1np was not declared in advance and was not measured.
4. **Over-redaction (section D, clean text).** Distractor mentions flagged: R_v3 13% [10-18] (lowest among the models with a pooled recall above 10%), Z1 15% [11-21], R_v3pp 21%, R_v2 28% [22-35], R3 33% [31-34], rules 36%, R2 0% (PER only); neutral-text redaction as share of all non-blank characters: R_v3 0.09%, R3 0.15%, R_v2 0.22%, Z1 1.01% (Z1az 0.81%), R2 0.64%. Unions raise distractor flags to 40-50% because the rules flag distractor identifiers (R_v2R1np 50% [46-55], R4np 44%, R_v3R1np 43%, Z1R1np 40%). So the model with the most recall (R_v2) is not the one that over-redacts least.
5. **GLiNER (section E).** At 0.5 the descriptive prompt (Z1d) finds almost nothing (7% pooled, 95 spans on 90 pages) because its scores stay low; at 0.3 Z1 pooled recall is 74% [72-77], Z1az 72% [70-75], Z1d 34% [30-37], with neutral-text redaction about 2% of non-blank characters for Z1 and Z1az. At 0.7 Z1 finds 12%.
6. **Right label (sections F, G).** For names, dates, phones, e-mails, cards the labels are right in almost every found mention. Wrong labels: v2, v3 and v3pp tag IBANs as CREDITCARDNUMBER or ZIPCODE (found, wrong label); Z1 tags FINs as IBAN or ADDRESS (54 FIN mentions found, only 28% of all FIN carry an accepted label); PASSPORTNUM is labelled ZIPCODE by v3 and v3pp. Redaction by a wrong label still removes the text.
7. **fp16 and speed (sections H, I).** fp16 changes the span list of 2 (v2) and 3 (v3) of 90 pages, 3 spans each; GLiNER in fp16 differs on 25 pages, so Z1 was run in fp32. Per page on the RTX 3060, each model timed alone: R_v2 4.6 ms, R_v3 10.0, R3 13.8, R_v3pp 14.3, R2 16.9, Z1 78.2 (fp32); peak VRAM 253 to 2167 MiB.

## Licences and downloads

Read from each model page's README (the `license:` field of the front matter and the licence text in the body), section J. Findings that matter: v2 is CC-BY-4.0 in both places; **v3 says MIT in the metadata and in its table, but the licence text at the end of its README is the CC BY 4.0 explanation** (a contradiction on the page itself); GLiNER `gliner_multi-v2.1` is apache-2.0 (its README table lists the earlier `gliner_multi` release as cc-by-nc-4.0; the licence of its training data `urchade/pile-mistral-v0.1` was not checked here); **v4 (R3) is cc-by-nc-4.0**, which matters for any use beyond research; az-ner's MODEL_CARD has no licence field (training data azWikiNER, CC BY-SA 4.0 per the card). Downloaded into the default Hugging Face hub cache: `LocalDoc/private_ner_azerbaijani_v2` 1.127 GB (weights 1.110 GB), `LocalDoc/pii-ner-azerbaijani-v3` 0.289 GB, `urchade/gliner_multi-v2.1` 1.156 GB (safetensors only, the duplicate `pytorch_model.bin` of 1.16 GB was not fetched); in addition 4.2 MB of config and tokenizer files of `microsoft/mdeberta-v3-base` (MIT), which the `gliner` package needs to build the model (the weights of that backbone were not downloaded). The cache grew by 2.58 GB in total. The `gliner` package (0.2.30) is installed in a separate venv `~/.venvs/gliner` (system site packages of the conda env `aiml`, plus `gliner` and `sentencepiece` 0.2.1; the existing `~/.venvs/ortgpu` and `ocrtest` were not changed). Inference ran locally on the RTX 3060 Laptop (small models, 90 pages): the allowed local exception to the Kaggle-first rule.

## Reproduce

```bash
systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 ~/.venvs/gliner/bin/python scripts/05_models_dev.py   # run + report (dev only)
~/.venvs/gliner/bin/python scripts/05_models_dev.py --report-only                                                      # rebuild the tables
~/.venvs/ortgpu/bin/python -m pytest -o addopts="" -q -p no:warnings -m "not slow" tests                                # fast suite
~/.venvs/gliner/bin/python -m pytest -o addopts="" -q -m slow tests/test_redact_localdoc.py tests/test_redact_zeroshot.py   # needs the cached models
```

<!-- GENERATED:BEGIN (scripts/05_models_dev.py; do not edit by hand) -->

### A. Who finds what

Per label, over the READABLE mentions of the 90 dev pages. 'Best' = highest point estimate; the CI is the document-level bootstrap (60 documents). A label where several systems tie at the top is listed with all of them. Rules (R1np) are included as a single system; the rule recall on clean text is optimistic (see the preface).

**gt / C0 clean GT text**: entity recall, % [95% CI], best point estimate among the nine single systems (bold; ties listed), the next system below it, and the best union (model + rules, or az-ner + v4 + rules)

| label | n readable mentions | best single system | next best single system | best union |
|---|---|---|---|---|
| GIVENNAME | 161 | **R2** 98 [96-100] | R_v2 89 [83-95] | R2R4np 99 [98-100] |
| SURNAME | 270 | **R2** 96 [94-98] | R_v2 95 [92-98] (CIs overlap) | R2R4np 97 [95-99] |
| PATRONYMIC | 88 | **R2** = **R1np** 100 [100-100] | R_v2 55 [44-66] | R4np = R2R1np = R2R4np = R_v2R1np = R_v3R1np = Z1R1np 100 [100-100] |
| FIN | 76 | **R1np** 100 [100-100] | Z1az 78 [64-89] | R4np = R2R1np = R2R4np = R_v2R1np = R_v3R1np = Z1R1np 100 [100-100] |
| IDCARDNUM | 60 | **R3** = **R_v2** = **R_v3** = **R_v3pp** = **R1np** 100 [100-100] | Z1az 47 [33-61] | R4np = R2R1np = R2R4np = R_v2R1np = R_v3R1np = Z1R1np 100 [100-100] |
| PASSPORTNUM | 18 | **R_v2** 72 [47-93] | Z1az 67 [44-88] (CIs overlap) | R_v2R1np 72 [47-93] |
| TAXNUM | 11 | **R_v2** = **R1np** 100 [100-100] | R_v3pp 55 [25-85] | R4np = R2R1np = R2R4np = R_v2R1np = R_v3R1np = Z1R1np 100 [100-100] |
| IBAN | 39 | **R1np** 100 [100-100] | R_v2 36 [20-52] | R4np = R2R1np = R2R4np = R_v2R1np = R_v3R1np = Z1R1np 100 [100-100] |
| CREDITCARDNUMBER | 12 | **R3** = **R_v2** = **R1np** 100 [100-100] | R_v3 92 [73-100] (CIs overlap) | R4np = R2R1np = R2R4np = R_v2R1np = R_v3R1np = Z1R1np 100 [100-100] |
| TELEPHONENUM | 59 | **R_v2** = **R1np** 100 [100-100] | R3 76 [65-87] | R4np = R2R1np = R2R4np = R_v2R1np = R_v3R1np = Z1R1np 100 [100-100] |
| EMAIL | 36 | **R_v3pp** = **R1np** 100 [100-100] | R_v3 94 [86-100] (CIs overlap) | R4np = R2R1np = R2R4np = R_v2R1np = R_v3R1np = Z1R1np 100 [100-100] |
| DATE | 66 | **R1np** 100 [100-100] | Z1 97 [92-100] (CIs overlap) | R4np = R2R1np = R2R4np = R_v2R1np = R_v3R1np = Z1R1np 100 [100-100] |
| ADDRESS | 59 | **Z1az** 93 [86-98] | R3 86 [77-95] (CIs overlap) | R4np = R2R4np 86 [77-95] |
| CITY | 36 | **R3** = **R_v3** = **R_v3pp** 100 [100-100] | Z1 89 [77-98] | R4np = R2R4np = R_v3R1np 100 [100-100] |
| ALL 14 labels pooled | 991 | **R_v2** 80 [78-82] | R3 64 [61-67] | R2R4np 97 [96-97] |

**tess_psm6_eng / C1 upright**: entity recall, % [95% CI], best point estimate among the nine single systems (bold; ties listed), the next system below it, and the best union (model + rules, or az-ner + v4 + rules)

| label | n readable mentions | best single system | next best single system | best union |
|---|---|---|---|---|
| GIVENNAME | 161 | **R2** 98 [96-100] | R_v2 90 [83-96] | R2R4np 99 [98-100] |
| SURNAME | 270 | **R2** 97 [95-99] | R_v2 96 [93-98] (CIs overlap) | R2R4np 98 [96-99] |
| PATRONYMIC | 88 | **R2** = **R1np** 100 [100-100] | R_v2 55 [43-65] | R4np = R2R1np = R2R4np = R_v2R1np = R_v3R1np = Z1R1np 100 [100-100] |
| FIN | 74 | **R1np** 85 [76-92] | Z1az 77 [65-88] (CIs overlap) | Z1R1np 95 [89-99] |
| IDCARDNUM | 60 | **R3** = **R_v2** = **R_v3** = **R_v3pp** 100 [100-100] | R1np 98 [95-100] (CIs overlap) | R4np = R2R4np = R_v2R1np = R_v3R1np 100 [100-100] |
| PASSPORTNUM | 18 | **R_v2** 72 [48-92] | R_v3pp 61 [38-83] (CIs overlap) | R_v2R1np 72 [48-92] |
| TAXNUM | 11 | **R_v2** = **R1np** 100 [100-100] | R_v3pp 64 [33-92] | R4np = R2R1np = R2R4np = R_v2R1np = R_v3R1np = Z1R1np 100 [100-100] |
| IBAN | 39 | **R1np** 69 [54-83] | R_v2 36 [20-52] | R_v3R1np 74 [60-87] |
| CREDITCARDNUMBER | 12 | **R3** = **R_v2** = **R1np** 100 [100-100] | R_v3 92 [73-100] (CIs overlap) | R4np = R2R1np = R2R4np = R_v2R1np = R_v3R1np = Z1R1np 100 [100-100] |
| TELEPHONENUM | 59 | **R1np** 100 [100-100] | R_v2 98 [95-100] (CIs overlap) | R4np = R2R1np = R2R4np = R_v2R1np = R_v3R1np = Z1R1np 100 [100-100] |
| EMAIL | 35 | **R_v3pp** 91 [81-100] | R1np 83 [69-94] (CIs overlap) | R4np = R2R4np 91 [81-100] |
| DATE | 66 | **R1np** 100 [100-100] | Z1 97 [92-100] (CIs overlap) | R4np = R2R1np = R2R4np = R_v2R1np = R_v3R1np = Z1R1np 100 [100-100] |
| ADDRESS | 59 | **Z1az** 97 [91-100] | R3 85 [75-93] (CIs overlap) | R4np = R2R4np 85 [75-93] |
| CITY | 36 | **R3** 100 [100-100] | R_v3pp 94 [86-100] (CIs overlap) | R4np = R2R4np 100 [100-100] |
| ALL 14 labels pooled | 988 | **R_v2** 80 [78-82] | R3 63 [60-66] | R2R4np 94 [93-95] |

**easyocr / C1 upright**: entity recall, % [95% CI], best point estimate among the nine single systems (bold; ties listed), the next system below it, and the best union (model + rules, or az-ner + v4 + rules)

| label | n readable mentions | best single system | next best single system | best union |
|---|---|---|---|---|
| GIVENNAME | 161 | **R2** 98 [95-99] | R_v2 87 [80-93] | R2R4np 98 [96-100] |
| SURNAME | 269 | **R2** 96 [93-98] | R_v2 96 [92-98] (CIs overlap) | R2R4np 97 [95-99] |
| PATRONYMIC | 85 | **R2** 96 [92-100] | R1np 74 [65-83] | R2R4np 98 [94-100] |
| FIN | 76 | **Z1az** 78 [65-88] | R1np 75 [64-85] (CIs overlap) | Z1R1np 88 [79-95] |
| IDCARDNUM | 60 | **R3** = **R_v2** = **R_v3pp** 100 [100-100] | R_v3 98 [94-100] (CIs overlap) | R4np = R2R4np = R_v2R1np 100 [100-100] |
| PASSPORTNUM | 18 | **R_v2** = **R_v3pp** 61 [36-83] | Z1az 50 [25-72] (CIs overlap) | R_v2R1np 61 [36-83] |
| TAXNUM | 11 | **R_v2** = **R1np** 100 [100-100] | R_v3pp 55 [25-85] | R4np = R2R1np = R2R4np = R_v2R1np = R_v3R1np = Z1R1np 100 [100-100] |
| IBAN | 39 | **R1np** 77 [63-89] | R_v2 31 [16-45] | R4np = R2R4np = R_v2R1np 82 [70-92] |
| CREDITCARDNUMBER | 12 | **R3** = **R_v2** = **R_v3pp** = **R1np** 100 [100-100] | R_v3 83 [57-100] (CIs overlap) | R4np = R2R1np = R2R4np = R_v2R1np = R_v3R1np = Z1R1np 100 [100-100] |
| TELEPHONENUM | 59 | **R_v2** = **R1np** 100 [100-100] | R_v3pp 80 [69-89] | R4np = R2R1np = R2R4np = R_v2R1np = R_v3R1np = Z1R1np 100 [100-100] |
| EMAIL | 36 | **R_v3pp** 94 [86-100] | R_v3 75 [61-89] (CIs overlap) | R_v3R1np 78 [65-91] |
| DATE | 66 | **Z1** = **Z1az** 100 [100-100] | R1np 92 [85-99] | Z1R1np 100 [100-100] |
| ADDRESS | 59 | **Z1az** 88 [79-97] | R3 83 [73-92] (CIs overlap) | R4np = R2R4np 83 [73-92] |
| CITY | 36 | **R3** = **R_v3** = **R_v3pp** 100 [100-100] | Z1az 89 [76-98] | R4np = R2R4np = R_v3R1np 100 [100-100] |
| ALL 14 labels pooled | 987 | **R_v2** 77 [74-79] | R3 62 [58-65] | R2R4np 92 [91-93] |

### B. Per-label entity recall, single systems

**gt / C0 clean GT text**: entity recall (share of readable mentions redacted, strict 50% rule), % [95% CI] (n)

| label | R3 | R2 | R_v2 | R_v3 | R_v3pp | Z1 | Z1d | Z1az | R1np |
|---|---|---|---|---|---|---|---|---|---|
| GIVENNAME | 68 [60-76] (n=161) | 98 [96-100] (n=161) | 89 [83-95] (n=161) | 48 [40-58] (n=161) | 52 [43-62] (n=161) | 48 [41-56] (n=161) | 3 [1-6] (n=161) | 41 [34-49] (n=161) | 0 [0-0] (n=161) |
| SURNAME | 73 [67-79] (n=270) | 96 [94-98] (n=270) | 95 [92-98] (n=270) | 78 [71-85] (n=270) | 73 [65-79] (n=270) | 36 [30-41] (n=270) | 2 [1-4] (n=270) | 31 [25-36] (n=270) | 0 [0-0] (n=270) |
| PATRONYMIC | 38 [26-48] (n=88) | 100 [100-100] (n=88) | 55 [44-66] (n=88) | 19 [11-28] (n=88) | 23 [14-33] (n=88) | 50 [41-60] (n=88) | 5 [1-9] (n=88) | 47 [37-57] (n=88) | 100 [100-100] (n=88) |
| FIN | 21 [12-31] (n=76) | 0 [0-0] (n=76) | 39 [27-52] (n=76) | 14 [7-23] (n=76) | 22 [13-34] (n=76) | 71 [58-82] (n=76) | 34 [23-47] (n=76) | 78 [64-89] (n=76) | 100 [100-100] (n=76) |
| IDCARDNUM | 100 [100-100] (n=60) | 0 [0-0] (n=60) | 100 [100-100] (n=60) | 100 [100-100] (n=60) | 100 [100-100] (n=60) | 12 [4-21] (n=60) | 10 [3-19] (n=60) | 47 [33-61] (n=60) | 100 [100-100] (n=60) |
| PASSPORTNUM | 6 [0-17] (n=18) | 0 [0-0] (n=18) | 72 [47-93] (n=18) | 22 [5-44] (n=18) | 61 [39-82] (n=18) | 33 [13-59] (n=18) | 33 [13-59] (n=18) | 67 [44-88] (n=18) | 0 [0-0] (n=18) |
| TAXNUM | 27 [0-60] (n=11) | 0 [0-0] (n=11) | 100 [100-100] (n=11) | 27 [0-57] (n=11) | 55 [25-85] (n=11) | 0 [0-0] (n=11) | 9 [0-33] (n=11) | 0 [0-0] (n=11) | 100 [100-100] (n=11) |
| IBAN | 3 [0-9] (n=39) | 0 [0-0] (n=39) | 36 [20-52] (n=39) | 26 [12-41] (n=39) | 28 [15-43] (n=39) | 5 [0-13] (n=39) | 0 [0-0] (n=39) | 13 [3-24] (n=39) | 100 [100-100] (n=39) |
| CREDITCARDNUMBER | 100 [100-100] (n=12) | 0 [0-0] (n=12) | 100 [100-100] (n=12) | 92 [73-100] (n=12) | 92 [73-100] (n=12) | 0 [0-0] (n=12) | 0 [0-0] (n=12) | 0 [0-0] (n=12) | 100 [100-100] (n=12) |
| TELEPHONENUM | 76 [65-87] (n=59) | 0 [0-0] (n=59) | 100 [100-100] (n=59) | 73 [61-84] (n=59) | 75 [62-85] (n=59) | 46 [33-59] (n=59) | 0 [0-0] (n=59) | 7 [2-14] (n=59) | 100 [100-100] (n=59) |
| EMAIL | 69 [54-85] (n=36) | 19 [7-35] (n=36) | 67 [50-83] (n=36) | 94 [86-100] (n=36) | 100 [100-100] (n=36) | 8 [0-19] (n=36) | 0 [0-0] (n=36) | 0 [0-0] (n=36) | 100 [100-100] (n=36) |
| DATE | 67 [55-78] (n=66) | 0 [0-0] (n=66) | 61 [48-72] (n=66) | 18 [9-28] (n=66) | 41 [29-52] (n=66) | 97 [92-100] (n=66) | 14 [6-23] (n=66) | 97 [92-100] (n=66) | 100 [100-100] (n=66) |
| ADDRESS | 86 [77-95] (n=59) | 0 [0-0] (n=59) | 81 [71-90] (n=59) | 69 [56-81] (n=59) | 71 [59-82] (n=59) | 75 [63-85] (n=59) | 7 [2-14] (n=59) | 93 [86-98] (n=59) | 0 [0-0] (n=59) |
| CITY | 100 [100-100] (n=36) | 0 [0-0] (n=36) | 86 [70-100] (n=36) | 100 [100-100] (n=36) | 100 [100-100] (n=36) | 89 [77-98] (n=36) | 0 [0-0] (n=36) | 89 [76-98] (n=36) | 0 [0-0] (n=36) |
| ALL 14 labels pooled | 64 [61-67] (n=991) | 52 [50-54] (n=991) | 80 [78-82] (n=991) | 58 [55-61] (n=991) | 61 [57-64] (n=991) | 46 [42-50] (n=991) | 7 [5-9] (n=991) | 45 [41-49] (n=991) | 45 [44-47] (n=991) |

**tess_psm6_eng / C1 upright**: entity recall (share of readable mentions redacted, strict 50% rule), % [95% CI] (n)

| label | R3 | R2 | R_v2 | R_v3 | R_v3pp | Z1 | Z1d | Z1az | R1np |
|---|---|---|---|---|---|---|---|---|---|
| GIVENNAME | 69 [61-77] (n=161) | 98 [96-100] (n=161) | 90 [83-96] (n=161) | 49 [40-58] (n=161) | 52 [43-62] (n=161) | 52 [44-59] (n=161) | 4 [2-8] (n=161) | 45 [37-54] (n=161) | 0 [0-0] (n=161) |
| SURNAME | 71 [65-78] (n=270) | 97 [95-99] (n=270) | 96 [93-98] (n=270) | 76 [69-83] (n=270) | 72 [65-79] (n=270) | 40 [34-46] (n=270) | 3 [2-5] (n=270) | 35 [29-40] (n=270) | 0 [0-0] (n=270) |
| PATRONYMIC | 36 [26-47] (n=88) | 100 [100-100] (n=88) | 55 [43-65] (n=88) | 19 [11-28] (n=88) | 20 [13-30] (n=88) | 55 [46-63] (n=88) | 7 [2-12] (n=88) | 51 [41-61] (n=88) | 100 [100-100] (n=88) |
| FIN | 18 [9-27] (n=74) | 0 [0-0] (n=74) | 38 [26-51] (n=74) | 12 [5-21] (n=74) | 23 [13-34] (n=74) | 72 [61-82] (n=74) | 36 [25-49] (n=74) | 77 [65-88] (n=74) | 85 [76-92] (n=74) |
| IDCARDNUM | 100 [100-100] (n=60) | 0 [0-0] (n=60) | 100 [100-100] (n=60) | 100 [100-100] (n=60) | 100 [100-100] (n=60) | 15 [7-26] (n=60) | 12 [5-20] (n=60) | 45 [32-60] (n=60) | 98 [95-100] (n=60) |
| PASSPORTNUM | 6 [0-19] (n=18) | 0 [0-0] (n=18) | 72 [48-92] (n=18) | 17 [0-37] (n=18) | 61 [38-83] (n=18) | 17 [0-36] (n=18) | 17 [0-36] (n=18) | 61 [39-83] (n=18) | 0 [0-0] (n=18) |
| TAXNUM | 27 [0-60] (n=11) | 0 [0-0] (n=11) | 100 [100-100] (n=11) | 27 [0-57] (n=11) | 64 [33-92] (n=11) | 0 [0-0] (n=11) | 36 [9-71] (n=11) | 0 [0-0] (n=11) | 100 [100-100] (n=11) |
| IBAN | 3 [0-9] (n=39) | 0 [0-0] (n=39) | 36 [20-52] (n=39) | 23 [11-38] (n=39) | 23 [10-38] (n=39) | 5 [0-13] (n=39) | 0 [0-0] (n=39) | 18 [7-32] (n=39) | 69 [54-83] (n=39) |
| CREDITCARDNUMBER | 100 [100-100] (n=12) | 0 [0-0] (n=12) | 100 [100-100] (n=12) | 92 [73-100] (n=12) | 92 [73-100] (n=12) | 0 [0-0] (n=12) | 0 [0-0] (n=12) | 0 [0-0] (n=12) | 100 [100-100] (n=12) |
| TELEPHONENUM | 76 [65-87] (n=59) | 0 [0-0] (n=59) | 98 [95-100] (n=59) | 71 [59-82] (n=59) | 78 [67-87] (n=59) | 49 [37-62] (n=59) | 0 [0-0] (n=59) | 7 [2-14] (n=59) | 100 [100-100] (n=59) |
| EMAIL | 66 [50-82] (n=35) | 14 [3-28] (n=35) | 66 [50-82] (n=35) | 77 [63-90] (n=35) | 91 [81-100] (n=35) | 9 [0-19] (n=35) | 0 [0-0] (n=35) | 0 [0-0] (n=35) | 83 [69-94] (n=35) |
| DATE | 65 [52-77] (n=66) | 0 [0-0] (n=66) | 64 [52-75] (n=66) | 20 [10-30] (n=66) | 39 [27-52] (n=66) | 97 [92-100] (n=66) | 14 [6-23] (n=66) | 97 [92-100] (n=66) | 100 [100-100] (n=66) |
| ADDRESS | 85 [75-93] (n=59) | 0 [0-0] (n=59) | 83 [73-92] (n=59) | 71 [59-82] (n=59) | 75 [63-85] (n=59) | 80 [69-90] (n=59) | 5 [0-12] (n=59) | 97 [91-100] (n=59) | 0 [0-0] (n=59) |
| CITY | 100 [100-100] (n=36) | 3 [0-9] (n=36) | 86 [70-100] (n=36) | 92 [81-100] (n=36) | 94 [86-100] (n=36) | 89 [78-98] (n=36) | 0 [0-0] (n=36) | 89 [76-98] (n=36) | 0 [0-0] (n=36) |
| ALL 14 labels pooled | 63 [60-66] (n=988) | 52 [50-54] (n=988) | 80 [78-82] (n=988) | 56 [53-59] (n=988) | 60 [57-63] (n=988) | 49 [45-52] (n=988) | 8 [6-10] (n=988) | 48 [44-52] (n=988) | 42 [40-44] (n=988) |

**easyocr / C1 upright**: entity recall (share of readable mentions redacted, strict 50% rule), % [95% CI] (n)

| label | R3 | R2 | R_v2 | R_v3 | R_v3pp | Z1 | Z1d | Z1az | R1np |
|---|---|---|---|---|---|---|---|---|---|
| GIVENNAME | 69 [61-77] (n=161) | 98 [95-99] (n=161) | 87 [80-93] (n=161) | 48 [40-57] (n=161) | 52 [44-60] (n=161) | 43 [36-52] (n=161) | 4 [1-7] (n=161) | 42 [35-49] (n=161) | 0 [0-0] (n=161) |
| SURNAME | 70 [64-76] (n=269) | 96 [93-98] (n=269) | 96 [92-98] (n=269) | 77 [70-84] (n=269) | 72 [66-79] (n=269) | 38 [31-44] (n=269) | 4 [2-6] (n=269) | 36 [30-42] (n=269) | 0 [0-0] (n=269) |
| PATRONYMIC | 38 [26-49] (n=85) | 96 [92-100] (n=85) | 46 [35-57] (n=85) | 18 [10-26] (n=85) | 22 [13-33] (n=85) | 42 [32-53] (n=85) | 6 [1-11] (n=85) | 40 [30-50] (n=85) | 74 [65-83] (n=85) |
| FIN | 12 [5-20] (n=76) | 0 [0-0] (n=76) | 22 [14-32] (n=76) | 11 [4-17] (n=76) | 13 [6-21] (n=76) | 71 [60-82] (n=76) | 22 [14-33] (n=76) | 78 [65-88] (n=76) | 75 [64-85] (n=76) |
| IDCARDNUM | 100 [100-100] (n=60) | 0 [0-0] (n=60) | 100 [100-100] (n=60) | 98 [94-100] (n=60) | 100 [100-100] (n=60) | 13 [5-23] (n=60) | 7 [2-14] (n=60) | 38 [25-52] (n=60) | 98 [94-100] (n=60) |
| PASSPORTNUM | 6 [0-20] (n=18) | 0 [0-0] (n=18) | 61 [36-83] (n=18) | 28 [9-50] (n=18) | 61 [38-83] (n=18) | 17 [0-36] (n=18) | 22 [5-44] (n=18) | 50 [25-72] (n=18) | 0 [0-0] (n=18) |
| TAXNUM | 27 [0-60] (n=11) | 0 [0-0] (n=11) | 100 [100-100] (n=11) | 27 [0-57] (n=11) | 55 [25-85] (n=11) | 0 [0-0] (n=11) | 9 [0-29] (n=11) | 0 [0-0] (n=11) | 100 [100-100] (n=11) |
| IBAN | 5 [0-13] (n=39) | 0 [0-0] (n=39) | 31 [16-45] (n=39) | 15 [5-28] (n=39) | 26 [12-40] (n=39) | 5 [0-13] (n=39) | 0 [0-0] (n=39) | 18 [7-31] (n=39) | 77 [63-89] (n=39) |
| CREDITCARDNUMBER | 100 [100-100] (n=12) | 0 [0-0] (n=12) | 100 [100-100] (n=12) | 83 [57-100] (n=12) | 100 [100-100] (n=12) | 0 [0-0] (n=12) | 0 [0-0] (n=12) | 0 [0-0] (n=12) | 100 [100-100] (n=12) |
| TELEPHONENUM | 75 [63-85] (n=59) | 0 [0-0] (n=59) | 100 [100-100] (n=59) | 73 [61-84] (n=59) | 80 [69-89] (n=59) | 46 [32-59] (n=59) | 0 [0-0] (n=59) | 8 [2-17] (n=59) | 100 [100-100] (n=59) |
| EMAIL | 56 [38-72] (n=36) | 22 [9-38] (n=36) | 53 [37-69] (n=36) | 75 [61-89] (n=36) | 94 [86-100] (n=36) | 6 [0-14] (n=36) | 0 [0-0] (n=36) | 0 [0-0] (n=36) | 56 [39-71] (n=36) |
| DATE | 64 [51-75] (n=66) | 0 [0-0] (n=66) | 62 [50-73] (n=66) | 30 [19-41] (n=66) | 48 [37-60] (n=66) | 100 [100-100] (n=66) | 14 [6-23] (n=66) | 100 [100-100] (n=66) | 92 [85-99] (n=66) |
| ADDRESS | 83 [73-92] (n=59) | 0 [0-0] (n=59) | 80 [68-90] (n=59) | 63 [50-75] (n=59) | 68 [55-79] (n=59) | 75 [63-86] (n=59) | 5 [0-11] (n=59) | 88 [79-97] (n=59) | 0 [0-0] (n=59) |
| CITY | 100 [100-100] (n=36) | 0 [0-0] (n=36) | 86 [70-100] (n=36) | 100 [100-100] (n=36) | 100 [100-100] (n=36) | 86 [70-98] (n=36) | 0 [0-0] (n=36) | 89 [76-98] (n=36) | 0 [0-0] (n=36) |
| ALL 14 labels pooled | 62 [58-65] (n=987) | 51 [49-53] (n=987) | 77 [74-79] (n=987) | 56 [53-59] (n=987) | 60 [57-63] (n=987) | 45 [41-49] (n=987) | 6 [4-8] (n=987) | 46 [42-50] (n=987) | 38 [36-40] (n=987) |

### C. Per-label entity recall, unions

**gt / C0 clean GT text**: entity recall of the pre-declared unions and of the two older ones (R4np, R2R1np, R2R4np), % [95% CI] (n)

| label | R4np | R2R1np | R2R4np | R_v2R1np | R_v3R1np | Z1R1np |
|---|---|---|---|---|---|---|
| GIVENNAME | 68 [60-76] (n=161) | 98 [96-100] (n=161) | 99 [98-100] (n=161) | 89 [83-95] (n=161) | 48 [40-58] (n=161) | 48 [41-56] (n=161) |
| SURNAME | 73 [67-79] (n=270) | 96 [94-98] (n=270) | 97 [95-99] (n=270) | 95 [92-98] (n=270) | 78 [71-85] (n=270) | 36 [30-41] (n=270) |
| PATRONYMIC | 100 [100-100] (n=88) | 100 [100-100] (n=88) | 100 [100-100] (n=88) | 100 [100-100] (n=88) | 100 [100-100] (n=88) | 100 [100-100] (n=88) |
| FIN | 100 [100-100] (n=76) | 100 [100-100] (n=76) | 100 [100-100] (n=76) | 100 [100-100] (n=76) | 100 [100-100] (n=76) | 100 [100-100] (n=76) |
| IDCARDNUM | 100 [100-100] (n=60) | 100 [100-100] (n=60) | 100 [100-100] (n=60) | 100 [100-100] (n=60) | 100 [100-100] (n=60) | 100 [100-100] (n=60) |
| PASSPORTNUM | 6 [0-17] (n=18) | 0 [0-0] (n=18) | 6 [0-17] (n=18) | 72 [47-93] (n=18) | 22 [5-44] (n=18) | 33 [13-59] (n=18) |
| TAXNUM | 100 [100-100] (n=11) | 100 [100-100] (n=11) | 100 [100-100] (n=11) | 100 [100-100] (n=11) | 100 [100-100] (n=11) | 100 [100-100] (n=11) |
| IBAN | 100 [100-100] (n=39) | 100 [100-100] (n=39) | 100 [100-100] (n=39) | 100 [100-100] (n=39) | 100 [100-100] (n=39) | 100 [100-100] (n=39) |
| CREDITCARDNUMBER | 100 [100-100] (n=12) | 100 [100-100] (n=12) | 100 [100-100] (n=12) | 100 [100-100] (n=12) | 100 [100-100] (n=12) | 100 [100-100] (n=12) |
| TELEPHONENUM | 100 [100-100] (n=59) | 100 [100-100] (n=59) | 100 [100-100] (n=59) | 100 [100-100] (n=59) | 100 [100-100] (n=59) | 100 [100-100] (n=59) |
| EMAIL | 100 [100-100] (n=36) | 100 [100-100] (n=36) | 100 [100-100] (n=36) | 100 [100-100] (n=36) | 100 [100-100] (n=36) | 100 [100-100] (n=36) |
| DATE | 100 [100-100] (n=66) | 100 [100-100] (n=66) | 100 [100-100] (n=66) | 100 [100-100] (n=66) | 100 [100-100] (n=66) | 100 [100-100] (n=66) |
| ADDRESS | 86 [77-95] (n=59) | 0 [0-0] (n=59) | 86 [77-95] (n=59) | 81 [71-90] (n=59) | 69 [56-81] (n=59) | 75 [63-85] (n=59) |
| CITY | 100 [100-100] (n=36) | 0 [0-0] (n=36) | 100 [100-100] (n=36) | 86 [70-100] (n=36) | 100 [100-100] (n=36) | 89 [77-98] (n=36) |
| ALL 14 labels pooled | 85 [83-87] (n=991) | 87 [86-88] (n=991) | 97 [96-97] (n=991) | 95 [93-96] (n=991) | 82 [80-85] (n=991) | 71 [68-73] (n=991) |

**tess_psm6_eng / C1 upright**: entity recall of the pre-declared unions and of the two older ones (R4np, R2R1np, R2R4np), % [95% CI] (n)

| label | R4np | R2R1np | R2R4np | R_v2R1np | R_v3R1np | Z1R1np |
|---|---|---|---|---|---|---|
| GIVENNAME | 69 [61-77] (n=161) | 98 [96-100] (n=161) | 99 [98-100] (n=161) | 90 [83-96] (n=161) | 49 [40-58] (n=161) | 52 [44-59] (n=161) |
| SURNAME | 71 [65-78] (n=270) | 97 [95-99] (n=270) | 98 [96-99] (n=270) | 96 [93-98] (n=270) | 76 [69-83] (n=270) | 40 [34-46] (n=270) |
| PATRONYMIC | 100 [100-100] (n=88) | 100 [100-100] (n=88) | 100 [100-100] (n=88) | 100 [100-100] (n=88) | 100 [100-100] (n=88) | 100 [100-100] (n=88) |
| FIN | 86 [78-94] (n=74) | 85 [76-92] (n=74) | 86 [78-94] (n=74) | 91 [83-96] (n=74) | 86 [78-94] (n=74) | 95 [89-99] (n=74) |
| IDCARDNUM | 100 [100-100] (n=60) | 98 [95-100] (n=60) | 100 [100-100] (n=60) | 100 [100-100] (n=60) | 100 [100-100] (n=60) | 98 [95-100] (n=60) |
| PASSPORTNUM | 6 [0-19] (n=18) | 0 [0-0] (n=18) | 6 [0-19] (n=18) | 72 [48-92] (n=18) | 17 [0-37] (n=18) | 17 [0-36] (n=18) |
| TAXNUM | 100 [100-100] (n=11) | 100 [100-100] (n=11) | 100 [100-100] (n=11) | 100 [100-100] (n=11) | 100 [100-100] (n=11) | 100 [100-100] (n=11) |
| IBAN | 72 [56-86] (n=39) | 69 [54-83] (n=39) | 72 [56-86] (n=39) | 69 [54-83] (n=39) | 74 [60-87] (n=39) | 69 [54-83] (n=39) |
| CREDITCARDNUMBER | 100 [100-100] (n=12) | 100 [100-100] (n=12) | 100 [100-100] (n=12) | 100 [100-100] (n=12) | 100 [100-100] (n=12) | 100 [100-100] (n=12) |
| TELEPHONENUM | 100 [100-100] (n=59) | 100 [100-100] (n=59) | 100 [100-100] (n=59) | 100 [100-100] (n=59) | 100 [100-100] (n=59) | 100 [100-100] (n=59) |
| EMAIL | 91 [81-100] (n=35) | 83 [69-94] (n=35) | 91 [81-100] (n=35) | 89 [76-97] (n=35) | 89 [76-97] (n=35) | 86 [72-97] (n=35) |
| DATE | 100 [100-100] (n=66) | 100 [100-100] (n=66) | 100 [100-100] (n=66) | 100 [100-100] (n=66) | 100 [100-100] (n=66) | 100 [100-100] (n=66) |
| ADDRESS | 85 [75-93] (n=59) | 0 [0-0] (n=59) | 85 [75-93] (n=59) | 83 [73-92] (n=59) | 71 [59-82] (n=59) | 80 [69-90] (n=59) |
| CITY | 100 [100-100] (n=36) | 3 [0-9] (n=36) | 100 [100-100] (n=36) | 86 [70-100] (n=36) | 92 [81-100] (n=36) | 89 [78-98] (n=36) |
| ALL 14 labels pooled | 82 [79-85] (n=988) | 85 [83-86] (n=988) | 94 [93-95] (n=988) | 93 [91-95] (n=988) | 79 [76-82] (n=988) | 70 [68-73] (n=988) |

**easyocr / C1 upright**: entity recall of the pre-declared unions and of the two older ones (R4np, R2R1np, R2R4np), % [95% CI] (n)

| label | R4np | R2R1np | R2R4np | R_v2R1np | R_v3R1np | Z1R1np |
|---|---|---|---|---|---|---|
| GIVENNAME | 69 [61-77] (n=161) | 98 [95-99] (n=161) | 98 [96-100] (n=161) | 87 [80-93] (n=161) | 48 [40-57] (n=161) | 43 [36-52] (n=161) |
| SURNAME | 70 [64-76] (n=269) | 96 [93-98] (n=269) | 97 [95-99] (n=269) | 96 [92-98] (n=269) | 77 [70-84] (n=269) | 38 [31-44] (n=269) |
| PATRONYMIC | 82 [74-90] (n=85) | 96 [92-100] (n=85) | 98 [94-100] (n=85) | 79 [70-86] (n=85) | 75 [66-84] (n=85) | 80 [72-88] (n=85) |
| FIN | 75 [64-85] (n=76) | 75 [64-85] (n=76) | 75 [64-85] (n=76) | 75 [64-85] (n=76) | 76 [65-87] (n=76) | 88 [79-95] (n=76) |
| IDCARDNUM | 100 [100-100] (n=60) | 98 [94-100] (n=60) | 100 [100-100] (n=60) | 100 [100-100] (n=60) | 98 [94-100] (n=60) | 98 [94-100] (n=60) |
| PASSPORTNUM | 6 [0-20] (n=18) | 0 [0-0] (n=18) | 6 [0-20] (n=18) | 61 [36-83] (n=18) | 28 [9-50] (n=18) | 17 [0-36] (n=18) |
| TAXNUM | 100 [100-100] (n=11) | 100 [100-100] (n=11) | 100 [100-100] (n=11) | 100 [100-100] (n=11) | 100 [100-100] (n=11) | 100 [100-100] (n=11) |
| IBAN | 82 [70-92] (n=39) | 77 [63-89] (n=39) | 82 [70-92] (n=39) | 82 [69-92] (n=39) | 77 [63-89] (n=39) | 77 [63-89] (n=39) |
| CREDITCARDNUMBER | 100 [100-100] (n=12) | 100 [100-100] (n=12) | 100 [100-100] (n=12) | 100 [100-100] (n=12) | 100 [100-100] (n=12) | 100 [100-100] (n=12) |
| TELEPHONENUM | 100 [100-100] (n=59) | 100 [100-100] (n=59) | 100 [100-100] (n=59) | 100 [100-100] (n=59) | 100 [100-100] (n=59) | 100 [100-100] (n=59) |
| EMAIL | 64 [47-79] (n=36) | 69 [53-84] (n=36) | 69 [53-84] (n=36) | 72 [57-86] (n=36) | 78 [65-91] (n=36) | 61 [44-76] (n=36) |
| DATE | 98 [95-100] (n=66) | 92 [85-99] (n=66) | 98 [95-100] (n=66) | 97 [92-100] (n=66) | 94 [87-100] (n=66) | 100 [100-100] (n=66) |
| ADDRESS | 83 [73-92] (n=59) | 0 [0-0] (n=59) | 83 [73-92] (n=59) | 80 [68-90] (n=59) | 63 [50-75] (n=59) | 75 [63-86] (n=59) |
| CITY | 100 [100-100] (n=36) | 0 [0-0] (n=36) | 100 [100-100] (n=36) | 86 [70-100] (n=36) | 100 [100-100] (n=36) | 86 [70-98] (n=36) |
| ALL 14 labels pooled | 78 [76-81] (n=987) | 82 [80-84] (n=987) | 92 [91-93] (n=987) | 89 [87-91] (n=987) | 76 [73-78] (n=987) | 65 [62-68] (n=987) |

### D. Over-redaction (same definition as section D of reports/04_azner_dev.md and G25 of reports/03_leakage_dev.md)

**gt / C0 clean GT text**

| system | redacted chars | on PII mentions (share of redacted chars) | on distractors (G25) | on neutral text (G25) | neutral redacted chars as share of all non-blank chars | distractor mentions flagged | spans on neutral text |
|---|---|---|---|---|---|---|---|
| R3 v4 | 10958 | 57.2% [51.1, 63.3] | 41.6% [35.8, 47.6] | 1.1% [0.6, 1.6] | 0.15% [0.08, 0.23] | 33 [31-34] (n=1102) | 44 |
| R2 az-ner (PER) | 4696 | 89.0% [85.9, 91.6] | 0.0% [0.0, 0.0] | 11.0% [8.4, 14.1] | 0.64% [0.49, 0.83] | 0 [0-0] (n=1102) | 47 |
| R_v2 LocalDoc v2 | 11685 | 65.1% [62.0, 68.4] | 33.4% [30.0, 36.6] | 1.5% [1.1, 2.0] | 0.22% [0.15, 0.30] | 28 [22-35] (n=1102) | 60 |
| R_v3 LocalDoc v3 | 8403 | 71.9% [68.3, 76.0] | 27.3% [23.3, 30.7] | 0.9% [0.6, 1.1] | 0.09% [0.06, 0.11] | 13 [10-18] (n=1102) | 54 |
| R_v3pp v3 + v4 post-proc. | 9712 | 65.5% [61.8, 69.9] | 33.6% [29.3, 37.3] | 0.9% [0.7, 1.1] | 0.11% [0.08, 0.13] | 21 [16-27] (n=1102) | 50 |
| Z1 GLiNER prompt 1 | 7755 | 59.6% [55.7, 64.4] | 29.8% [24.9, 33.7] | 10.6% [9.1, 12.1] | 1.01% [0.83, 1.20] | 15 [11-21] (n=1102) | 48 |
| Z1d GLiNER prompt 2 | 864 | 76.3% [68.1, 84.8] | 12.0% [1.6, 20.6] | 11.7% [7.0, 18.6] | 0.13% [0.08, 0.18] | 0 [0-1] (n=1102) | 28 |
| Z1az GLiNER prompt 3 | 7677 | 60.5% [57.1, 64.0] | 30.9% [27.2, 34.6] | 8.6% [7.0, 10.1] | 0.81% [0.64, 0.98] | 16 [12-21] (n=1102) | 46 |
| R1np rules | 10988 | 52.5% [47.3, 57.7] | 47.5% [42.3, 52.7] | 0.0% [0.0, 0.0] | 0.00% [0.00, 0.00] | 36 [35-36] (n=1102) | 0 |
| R4np v4 + rules | 15926 | 58.2% [53.0, 63.3] | 41.1% [36.0, 46.1] | 0.8% [0.4, 1.1] | 0.15% [0.08, 0.23] | 44 [41-47] (n=1102) | 44 |
| R2R1np az-ner + rules | 14516 | 60.5% [55.2, 65.6] | 36.0% [31.3, 40.9] | 3.6% [2.9, 4.3] | 0.64% [0.49, 0.83] | 36 [35-36] (n=1102) | 47 |
| R2R4np az-ner + v4 + rules | 17298 | 58.6% [53.6, 63.7] | 37.8% [33.3, 42.4] | 3.6% [2.9, 4.3] | 0.77% [0.60, 0.97] | 44 [41-47] (n=1102) | 91 |
| R_v2R1np v2 + rules | 17598 | 57.1% [52.7, 61.5] | 41.9% [37.6, 46.3] | 1.0% [0.7, 1.3] | 0.22% [0.15, 0.30] | 50 [46-55] (n=1102) | 60 |
| R_v3R1np v3 + rules | 15629 | 58.2% [53.1, 63.2] | 41.4% [36.4, 46.4] | 0.5% [0.3, 0.6] | 0.09% [0.06, 0.11] | 43 [41-47] (n=1102) | 54 |
| Z1R1np GLiNER p1 + rules | 14989 | 55.2% [51.0, 59.6] | 39.3% [34.1, 44.3] | 5.5% [4.3, 6.6] | 1.01% [0.83, 1.20] | 40 [38-43] (n=1102) | 48 |

**tess_psm6_eng / C1 upright**

| system | redacted chars | on PII mentions (share of redacted chars) | on distractors (G25) | on neutral text (G25) | neutral redacted chars as share of all non-blank chars | distractor mentions flagged | spans on neutral text |
|---|---|---|---|---|---|---|---|
| R3 v4 | 10455 | 58.9% [52.8, 65.0] | 38.7% [32.7, 44.7] | 2.4% [1.5, 3.2] | 0.30% [0.20, 0.41] | 31 [29-32] (n=1075) | 60 |
| R2 az-ner (PER) | 4680 | 88.3% [85.3, 90.9] | 0.0% [0.0, 0.0] | 11.7% [9.1, 14.7] | 0.68% [0.53, 0.85] | 0 [0-0] (n=1075) | 48 |
| R_v2 LocalDoc v2 | 11297 | 66.9% [63.8, 70.2] | 31.0% [27.6, 34.3] | 2.0% [1.5, 2.6] | 0.28% [0.21, 0.36] | 26 [20-33] (n=1075) | 69 |
| R_v3 LocalDoc v3 | 7922 | 72.6% [68.7, 77.2] | 24.9% [20.7, 28.6] | 2.5% [1.5, 3.6] | 0.24% [0.14, 0.35] | 11 [8-16] (n=1075) | 90 |
| R_v3pp v3 + v4 post-proc. | 9287 | 66.3% [62.5, 70.5] | 31.4% [27.4, 35.0] | 2.3% [1.5, 3.1] | 0.26% [0.18, 0.36] | 19 [14-26] (n=1075) | 68 |
| Z1 GLiNER prompt 1 | 8027 | 60.4% [57.0, 64.3] | 30.1% [25.6, 34.1] | 9.5% [8.1, 11.1] | 0.95% [0.77, 1.14] | 17 [12-22] (n=1075) | 44 |
| Z1d GLiNER prompt 2 | 901 | 79.6% [71.2, 87.7] | 8.1% [0.0, 15.8] | 12.3% [7.0, 19.0] | 0.14% [0.08, 0.21] | 0 [0-1] (n=1075) | 28 |
| Z1az GLiNER prompt 3 | 7800 | 62.4% [59.4, 65.7] | 29.8% [26.1, 33.3] | 7.8% [6.2, 9.5] | 0.75% [0.57, 0.96] | 16 [13-21] (n=1075) | 42 |
| R1np rules | 10023 | 51.3% [46.0, 57.1] | 47.9% [42.1, 53.2] | 0.8% [0.2, 1.4] | 0.10% [0.03, 0.18] | 34 [33-35] (n=1075) | 8 |
| R4np v4 + rules | 14989 | 58.4% [53.1, 63.6] | 39.9% [34.9, 45.1] | 1.6% [1.1, 2.2] | 0.30% [0.20, 0.41] | 42 [39-45] (n=1075) | 68 |
| R2R1np az-ner + rules | 13611 | 60.1% [54.9, 65.5] | 35.3% [30.4, 40.1] | 4.6% [3.8, 5.4] | 0.78% [0.61, 0.96] | 34 [33-35] (n=1075) | 56 |
| R2R4np az-ner + v4 + rules | 16410 | 58.8% [53.8, 63.9] | 36.5% [31.9, 41.2] | 4.7% [3.9, 5.5] | 0.95% [0.77, 1.15] | 42 [39-45] (n=1075) | 116 |
| R_v2R1np v2 + rules | 16583 | 57.6% [53.2, 61.7] | 40.6% [36.4, 44.9] | 1.9% [1.4, 2.3] | 0.38% [0.29, 0.48] | 47 [44-52] (n=1075) | 77 |
| R_v3R1np v3 + rules | 14735 | 57.9% [52.9, 62.9] | 40.8% [35.9, 45.8] | 1.3% [0.8, 2.0] | 0.24% [0.14, 0.35] | 42 [39-46] (n=1075) | 98 |
| Z1R1np GLiNER p1 + rules | 14283 | 55.2% [50.7, 59.5] | 38.9% [33.8, 44.3] | 5.9% [4.8, 7.1] | 1.04% [0.86, 1.25] | 39 [37-42] (n=1075) | 52 |

**easyocr / C1 upright**

| system | redacted chars | on PII mentions (share of redacted chars) | on distractors (G25) | on neutral text (G25) | neutral redacted chars as share of all non-blank chars | distractor mentions flagged | spans on neutral text |
|---|---|---|---|---|---|---|---|
| R3 v4 | 10290 | 58.6% [52.5, 64.9] | 39.3% [33.1, 45.2] | 2.1% [1.4, 2.9] | 0.27% [0.17, 0.39] | 30 [29-32] (n=1098) | 68 |
| R2 az-ner (PER) | 4545 | 88.0% [84.7, 91.0] | 0.0% [0.0, 0.0] | 12.0% [9.0, 15.3] | 0.69% [0.51, 0.90] | 0 [0-0] (n=1098) | 42 |
| R_v2 LocalDoc v2 | 11542 | 64.2% [61.1, 67.5] | 33.8% [30.5, 36.9] | 1.9% [1.4, 2.6] | 0.28% [0.20, 0.38] | 29 [23-36] (n=1098) | 80 |
| R_v3 LocalDoc v3 | 7894 | 72.9% [68.8, 77.4] | 26.2% [21.8, 30.3] | 0.9% [0.6, 1.2] | 0.09% [0.06, 0.12] | 12 [9-18] (n=1098) | 70 |
| R_v3pp v3 + v4 post-proc. | 9665 | 65.1% [60.7, 69.8] | 33.8% [29.2, 38.1] | 1.1% [0.7, 1.5] | 0.13% [0.09, 0.19] | 23 [17-30] (n=1098) | 59 |
| Z1 GLiNER prompt 1 | 7705 | 57.9% [53.7, 62.4] | 30.0% [25.5, 34.1] | 12.1% [10.4, 13.6] | 1.18% [0.96, 1.39] | 15 [11-21] (n=1098) | 52 |
| Z1d GLiNER prompt 2 | 754 | 80.1% [72.5, 88.7] | 12.5% [2.1, 20.8] | 7.4% [3.4, 13.4] | 0.07% [0.03, 0.12] | 0 [0-1] (n=1098) | 14 |
| Z1az GLiNER prompt 3 | 7575 | 61.5% [57.9, 65.5] | 28.8% [24.6, 32.6] | 9.7% [8.0, 11.5] | 0.94% [0.73, 1.15] | 15 [11-20] (n=1098) | 44 |
| R1np rules | 9298 | 50.4% [44.6, 56.5] | 49.6% [43.5, 55.4] | 0.0% [0.0, 0.0] | 0.00% [0.00, 0.00] | 33 [32-34] (n=1098) | 0 |
| R4np v4 + rules | 14540 | 57.3% [51.8, 62.9] | 41.3% [35.9, 46.5] | 1.5% [1.0, 2.0] | 0.27% [0.17, 0.39] | 42 [40-45] (n=1098) | 68 |
| R2R1np az-ner + rules | 13072 | 60.5% [55.0, 65.9] | 35.3% [30.1, 40.7] | 4.2% [3.2, 5.1] | 0.69% [0.51, 0.90] | 33 [32-34] (n=1098) | 42 |
| R2R4np az-ner + v4 + rules | 16127 | 58.2% [53.0, 63.4] | 37.2% [32.3, 42.1] | 4.6% [3.7, 5.5] | 0.94% [0.72, 1.19] | 42 [40-45] (n=1098) | 110 |
| R_v2R1np v2 + rules | 16203 | 57.1% [52.2, 61.8] | 41.6% [36.9, 46.3] | 1.4% [1.0, 1.8] | 0.28% [0.20, 0.38] | 48 [44-52] (n=1098) | 80 |
| R_v3R1np v3 + rules | 14214 | 57.6% [52.2, 63.1] | 41.9% [36.4, 47.3] | 0.5% [0.4, 0.7] | 0.09% [0.06, 0.12] | 42 [39-45] (n=1098) | 70 |
| Z1R1np GLiNER p1 + rules | 13767 | 53.3% [48.9, 58.1] | 39.9% [34.1, 45.5] | 6.8% [5.3, 8.2] | 1.18% [0.96, 1.39] | 39 [37-41] (n=1098) | 52 |

### E. GLiNER sensitivity: prompt variant x score threshold

**gt / C0 clean GT text**: per-label entity recall of the three prompt variants at score 0.3 / 0.5 / 0.7 (sensitivity only; nothing is selected from this table)

| label | Z1 0.3 | Z1 0.5 | Z1 0.7 | Z1d 0.3 | Z1d 0.5 | Z1d 0.7 | Z1az 0.3 | Z1az 0.5 | Z1az 0.7 |
|---|---|---|---|---|---|---|---|---|---|
| GIVENNAME | 72 [65-79] (n=161) | 48 [41-56] (n=161) | 6 [2-10] (n=161) | 30 [24-38] (n=161) | 3 [1-6] (n=161) | 0 [0-0] (n=161) | 71 [65-78] (n=161) | 41 [34-49] (n=161) | 7 [4-11] (n=161) |
| SURNAME | 63 [58-68] (n=270) | 36 [30-41] (n=270) | 5 [3-7] (n=270) | 22 [18-27] (n=270) | 2 [1-4] (n=270) | 0 [0-0] (n=270) | 65 [60-70] (n=270) | 31 [25-36] (n=270) | 5 [2-8] (n=270) |
| PATRONYMIC | 80 [72-88] (n=88) | 50 [41-60] (n=88) | 5 [1-9] (n=88) | 43 [34-54] (n=88) | 5 [1-9] (n=88) | 0 [0-0] (n=88) | 82 [75-89] (n=88) | 47 [37-57] (n=88) | 8 [3-13] (n=88) |
| FIN | 100 [100-100] (n=76) | 71 [58-82] (n=76) | 1 [0-4] (n=76) | 95 [89-99] (n=76) | 34 [23-47] (n=76) | 0 [0-0] (n=76) | 100 [100-100] (n=76) | 78 [64-89] (n=76) | 18 [10-29] (n=76) |
| IDCARDNUM | 75 [62-88] (n=60) | 12 [4-21] (n=60) | 0 [0-0] (n=60) | 70 [59-81] (n=60) | 10 [3-19] (n=60) | 0 [0-0] (n=60) | 93 [84-100] (n=60) | 47 [33-61] (n=60) | 2 [0-5] (n=60) |
| PASSPORTNUM | 89 [71-100] (n=18) | 33 [13-59] (n=18) | 0 [0-0] (n=18) | 78 [57-95] (n=18) | 33 [13-59] (n=18) | 0 [0-0] (n=18) | 94 [80-100] (n=18) | 67 [44-88] (n=18) | 6 [0-19] (n=18) |
| TAXNUM | 64 [36-91] (n=11) | 0 [0-0] (n=11) | 0 [0-0] (n=11) | 64 [33-92] (n=11) | 9 [0-33] (n=11) | 0 [0-0] (n=11) | 73 [43-100] (n=11) | 0 [0-0] (n=11) | 0 [0-0] (n=11) |
| IBAN | 33 [18-49] (n=39) | 5 [0-13] (n=39) | 0 [0-0] (n=39) | 5 [0-13] (n=39) | 0 [0-0] (n=39) | 0 [0-0] (n=39) | 41 [25-56] (n=39) | 13 [3-24] (n=39) | 0 [0-0] (n=39) |
| CREDITCARDNUMBER | 8 [0-29] (n=12) | 0 [0-0] (n=12) | 0 [0-0] (n=12) | 0 [0-0] (n=12) | 0 [0-0] (n=12) | 0 [0-0] (n=12) | 0 [0-0] (n=12) | 0 [0-0] (n=12) | 0 [0-0] (n=12) |
| TELEPHONENUM | 83 [71-92] (n=59) | 46 [33-59] (n=59) | 19 [10-29] (n=59) | 2 [0-5] (n=59) | 0 [0-0] (n=59) | 0 [0-0] (n=59) | 37 [25-50] (n=59) | 7 [2-14] (n=59) | 0 [0-0] (n=59) |
| EMAIL | 36 [20-53] (n=36) | 8 [0-19] (n=36) | 3 [0-9] (n=36) | 8 [0-19] (n=36) | 0 [0-0] (n=36) | 0 [0-0] (n=36) | 0 [0-0] (n=36) | 0 [0-0] (n=36) | 0 [0-0] (n=36) |
| DATE | 100 [100-100] (n=66) | 97 [92-100] (n=66) | 67 [54-79] (n=66) | 48 [36-60] (n=66) | 14 [6-23] (n=66) | 2 [0-5] (n=66) | 100 [100-100] (n=66) | 97 [92-100] (n=66) | 73 [60-85] (n=66) |
| ADDRESS | 100 [100-100] (n=59) | 75 [63-85] (n=59) | 24 [14-36] (n=59) | 24 [14-36] (n=59) | 7 [2-14] (n=59) | 0 [0-0] (n=59) | 100 [100-100] (n=59) | 93 [86-98] (n=59) | 54 [41-67] (n=59) |
| CITY | 100 [100-100] (n=36) | 89 [77-98] (n=36) | 50 [32-68] (n=36) | 0 [0-0] (n=36) | 0 [0-0] (n=36) | 0 [0-0] (n=36) | 89 [76-98] (n=36) | 89 [76-98] (n=36) | 89 [76-98] (n=36) |
| ALL 14 labels pooled | 74 [72-77] (n=991) | 46 [42-50] (n=991) | 12 [9-14] (n=991) | 34 [30-37] (n=991) | 7 [5-9] (n=991) | 0 [0-0] (n=991) | 72 [70-75] (n=991) | 45 [41-49] (n=991) | 16 [13-19] (n=991) |

Over-redaction of the same nine runs

| run | redacted chars | distractor mentions flagged | neutral redacted chars as share of all non-blank chars | spans |
|---|---|---|---|---|
| Z1_t30 | 13957 | 30 [24-39] (n=1102) | 1.97% [1.66, 2.28] | 1192 |
| Z1 | 7755 | 15 [11-21] (n=1102) | 1.01% [0.83, 1.20] | 660 |
| Z1_t70 | 2453 | 5 [3-7] (n=1102) | 0.28% [0.17, 0.39] | 232 |
| Z1d_t30 | 4497 | 3 [2-4] (n=1102) | 0.89% [0.70, 1.09] | 460 |
| Z1d | 864 | 0 [0-1] (n=1102) | 0.13% [0.08, 0.18] | 95 |
| Z1d_t70 | 15 | 0 [0-0] (n=1102) | 0.00% [0.00, 0.00] | 1 |
| Z1az_t30 | 12859 | 27 [21-35] (n=1102) | 1.95% [1.55, 2.30] | 1123 |
| Z1az | 7677 | 16 [12-21] (n=1102) | 0.81% [0.64, 0.98] | 680 |
| Z1az_t70 | 3227 | 7 [5-10] (n=1102) | 0.31% [0.21, 0.43] | 318 |

**tess_psm6_eng / C1 upright**: per-label entity recall of the three prompt variants at score 0.3 / 0.5 / 0.7 (sensitivity only; nothing is selected from this table)

| label | Z1 0.3 | Z1 0.5 | Z1 0.7 | Z1d 0.3 | Z1d 0.5 | Z1d 0.7 | Z1az 0.3 | Z1az 0.5 | Z1az 0.7 |
|---|---|---|---|---|---|---|---|---|---|
| GIVENNAME | 71 [64-79] (n=161) | 52 [44-59] (n=161) | 7 [3-11] (n=161) | 27 [21-34] (n=161) | 4 [2-8] (n=161) | 0 [0-0] (n=161) | 73 [67-80] (n=161) | 45 [37-54] (n=161) | 6 [2-9] (n=161) |
| SURNAME | 66 [61-72] (n=270) | 40 [34-46] (n=270) | 6 [3-9] (n=270) | 19 [15-23] (n=270) | 3 [2-5] (n=270) | 0 [0-0] (n=270) | 70 [64-75] (n=270) | 35 [29-40] (n=270) | 4 [2-6] (n=270) |
| PATRONYMIC | 78 [71-86] (n=88) | 55 [46-63] (n=88) | 6 [1-10] (n=88) | 40 [30-50] (n=88) | 7 [2-12] (n=88) | 0 [0-0] (n=88) | 83 [75-91] (n=88) | 51 [41-61] (n=88) | 5 [1-10] (n=88) |
| FIN | 99 [96-100] (n=74) | 72 [61-82] (n=74) | 1 [0-4] (n=74) | 93 [87-99] (n=74) | 36 [25-49] (n=74) | 0 [0-0] (n=74) | 100 [100-100] (n=74) | 77 [65-88] (n=74) | 19 [10-28] (n=74) |
| IDCARDNUM | 85 [75-95] (n=60) | 15 [7-26] (n=60) | 0 [0-0] (n=60) | 73 [62-85] (n=60) | 12 [5-20] (n=60) | 0 [0-0] (n=60) | 97 [90-100] (n=60) | 45 [32-60] (n=60) | 0 [0-0] (n=60) |
| PASSPORTNUM | 83 [64-100] (n=18) | 17 [0-36] (n=18) | 0 [0-0] (n=18) | 78 [56-95] (n=18) | 17 [0-36] (n=18) | 0 [0-0] (n=18) | 100 [100-100] (n=18) | 61 [39-83] (n=18) | 6 [0-19] (n=18) |
| TAXNUM | 64 [36-90] (n=11) | 0 [0-0] (n=11) | 0 [0-0] (n=11) | 55 [25-86] (n=11) | 36 [9-71] (n=11) | 0 [0-0] (n=11) | 73 [43-100] (n=11) | 0 [0-0] (n=11) | 0 [0-0] (n=11) |
| IBAN | 49 [33-64] (n=39) | 5 [0-13] (n=39) | 0 [0-0] (n=39) | 5 [0-12] (n=39) | 0 [0-0] (n=39) | 0 [0-0] (n=39) | 49 [33-63] (n=39) | 18 [7-32] (n=39) | 0 [0-0] (n=39) |
| CREDITCARDNUMBER | 8 [0-29] (n=12) | 0 [0-0] (n=12) | 0 [0-0] (n=12) | 0 [0-0] (n=12) | 0 [0-0] (n=12) | 0 [0-0] (n=12) | 8 [0-29] (n=12) | 0 [0-0] (n=12) | 0 [0-0] (n=12) |
| TELEPHONENUM | 90 [82-97] (n=59) | 49 [37-62] (n=59) | 17 [8-27] (n=59) | 3 [0-9] (n=59) | 0 [0-0] (n=59) | 0 [0-0] (n=59) | 46 [33-58] (n=59) | 7 [2-14] (n=59) | 0 [0-0] (n=59) |
| EMAIL | 34 [19-50] (n=35) | 9 [0-19] (n=35) | 3 [0-10] (n=35) | 3 [0-10] (n=35) | 0 [0-0] (n=35) | 0 [0-0] (n=35) | 0 [0-0] (n=35) | 0 [0-0] (n=35) | 0 [0-0] (n=35) |
| DATE | 100 [100-100] (n=66) | 97 [92-100] (n=66) | 71 [59-82] (n=66) | 39 [28-52] (n=66) | 14 [6-23] (n=66) | 3 [0-8] (n=66) | 100 [100-100] (n=66) | 97 [92-100] (n=66) | 77 [66-88] (n=66) |
| ADDRESS | 98 [95-100] (n=59) | 80 [69-90] (n=59) | 29 [18-40] (n=59) | 34 [21-47] (n=59) | 5 [0-12] (n=59) | 0 [0-0] (n=59) | 100 [100-100] (n=59) | 97 [91-100] (n=59) | 56 [43-68] (n=59) |
| CITY | 100 [100-100] (n=36) | 89 [78-98] (n=36) | 58 [41-76] (n=36) | 0 [0-0] (n=36) | 0 [0-0] (n=36) | 0 [0-0] (n=36) | 92 [79-100] (n=36) | 89 [76-98] (n=36) | 83 [69-95] (n=36) |
| ALL 14 labels pooled | 76 [74-79] (n=988) | 49 [45-52] (n=988) | 13 [10-16] (n=988) | 32 [28-36] (n=988) | 8 [6-10] (n=988) | 0 [0-1] (n=988) | 75 [73-78] (n=988) | 48 [44-52] (n=988) | 15 [13-18] (n=988) |

Over-redaction of the same nine runs

| run | redacted chars | distractor mentions flagged | neutral redacted chars as share of all non-blank chars | spans |
|---|---|---|---|---|
| Z1_t30 | 14556 | 33 [27-41] (n=1075) | 2.12% [1.85, 2.40] | 1250 |
| Z1 | 8027 | 17 [12-22] (n=1075) | 0.95% [0.77, 1.14] | 685 |
| Z1_t70 | 2613 | 5 [3-7] (n=1075) | 0.29% [0.18, 0.39] | 247 |
| Z1d_t30 | 4456 | 3 [2-5] (n=1075) | 0.83% [0.64, 1.02] | 446 |
| Z1d | 901 | 0 [0-1] (n=1075) | 0.14% [0.08, 0.21] | 97 |
| Z1d_t70 | 30 | 0 [0-0] (n=1075) | 0.00% [0.00, 0.00] | 2 |
| Z1az_t30 | 13274 | 27 [21-35] (n=1075) | 2.01% [1.66, 2.36] | 1154 |
| Z1az | 7800 | 16 [13-21] (n=1075) | 0.75% [0.57, 0.96] | 686 |
| Z1az_t70 | 3106 | 7 [5-9] (n=1075) | 0.29% [0.19, 0.42] | 308 |

**easyocr / C1 upright**: per-label entity recall of the three prompt variants at score 0.3 / 0.5 / 0.7 (sensitivity only; nothing is selected from this table)

| label | Z1 0.3 | Z1 0.5 | Z1 0.7 | Z1d 0.3 | Z1d 0.5 | Z1d 0.7 | Z1az 0.3 | Z1az 0.5 | Z1az 0.7 |
|---|---|---|---|---|---|---|---|---|---|
| GIVENNAME | 67 [61-75] (n=161) | 43 [36-52] (n=161) | 8 [4-12] (n=161) | 27 [22-34] (n=161) | 4 [1-7] (n=161) | 0 [0-0] (n=161) | 69 [62-76] (n=161) | 42 [35-49] (n=161) | 9 [5-13] (n=161) |
| SURNAME | 71 [66-76] (n=269) | 38 [31-44] (n=269) | 6 [3-9] (n=269) | 21 [18-25] (n=269) | 4 [2-6] (n=269) | 0 [0-0] (n=269) | 73 [68-79] (n=269) | 36 [30-42] (n=269) | 6 [3-8] (n=269) |
| PATRONYMIC | 68 [58-79] (n=85) | 42 [32-53] (n=85) | 8 [4-14] (n=85) | 35 [26-45] (n=85) | 6 [1-11] (n=85) | 0 [0-0] (n=85) | 69 [60-80] (n=85) | 40 [30-50] (n=85) | 9 [4-16] (n=85) |
| FIN | 97 [93-100] (n=76) | 71 [60-82] (n=76) | 1 [0-4] (n=76) | 92 [85-99] (n=76) | 22 [14-33] (n=76) | 0 [0-0] (n=76) | 97 [93-100] (n=76) | 78 [65-88] (n=76) | 17 [8-26] (n=76) |
| IDCARDNUM | 77 [64-89] (n=60) | 13 [5-23] (n=60) | 0 [0-0] (n=60) | 78 [68-88] (n=60) | 7 [2-14] (n=60) | 0 [0-0] (n=60) | 100 [100-100] (n=60) | 38 [25-52] (n=60) | 0 [0-0] (n=60) |
| PASSPORTNUM | 89 [71-100] (n=18) | 17 [0-36] (n=18) | 0 [0-0] (n=18) | 89 [71-100] (n=18) | 22 [5-44] (n=18) | 0 [0-0] (n=18) | 100 [100-100] (n=18) | 50 [25-72] (n=18) | 6 [0-19] (n=18) |
| TAXNUM | 64 [33-92] (n=11) | 0 [0-0] (n=11) | 0 [0-0] (n=11) | 64 [33-92] (n=11) | 9 [0-29] (n=11) | 0 [0-0] (n=11) | 82 [56-100] (n=11) | 0 [0-0] (n=11) | 0 [0-0] (n=11) |
| IBAN | 41 [24-58] (n=39) | 5 [0-13] (n=39) | 0 [0-0] (n=39) | 3 [0-8] (n=39) | 0 [0-0] (n=39) | 0 [0-0] (n=39) | 54 [38-69] (n=39) | 18 [7-31] (n=39) | 0 [0-0] (n=39) |
| CREDITCARDNUMBER | 8 [0-29] (n=12) | 0 [0-0] (n=12) | 0 [0-0] (n=12) | 0 [0-0] (n=12) | 0 [0-0] (n=12) | 0 [0-0] (n=12) | 0 [0-0] (n=12) | 0 [0-0] (n=12) | 0 [0-0] (n=12) |
| TELEPHONENUM | 85 [73-95] (n=59) | 46 [32-59] (n=59) | 20 [11-31] (n=59) | 3 [0-9] (n=59) | 0 [0-0] (n=59) | 0 [0-0] (n=59) | 42 [29-56] (n=59) | 8 [2-17] (n=59) | 0 [0-0] (n=59) |
| EMAIL | 50 [33-67] (n=36) | 6 [0-14] (n=36) | 0 [0-0] (n=36) | 14 [3-26] (n=36) | 0 [0-0] (n=36) | 0 [0-0] (n=36) | 0 [0-0] (n=36) | 0 [0-0] (n=36) | 0 [0-0] (n=36) |
| DATE | 100 [100-100] (n=66) | 100 [100-100] (n=66) | 73 [62-82] (n=66) | 50 [38-62] (n=66) | 14 [6-23] (n=66) | 3 [0-8] (n=66) | 100 [100-100] (n=66) | 100 [100-100] (n=66) | 85 [75-93] (n=66) |
| ADDRESS | 92 [83-98] (n=59) | 75 [63-86] (n=59) | 27 [16-40] (n=59) | 34 [21-47] (n=59) | 5 [0-11] (n=59) | 0 [0-0] (n=59) | 97 [92-100] (n=59) | 88 [79-97] (n=59) | 54 [41-68] (n=59) |
| CITY | 100 [100-100] (n=36) | 86 [70-98] (n=36) | 58 [40-75] (n=36) | 0 [0-0] (n=36) | 0 [0-0] (n=36) | 0 [0-0] (n=36) | 89 [76-98] (n=36) | 89 [76-98] (n=36) | 86 [73-96] (n=36) |
| ALL 14 labels pooled | 75 [72-78] (n=987) | 45 [41-49] (n=987) | 14 [11-16] (n=987) | 34 [31-37] (n=987) | 6 [4-8] (n=987) | 0 [0-1] (n=987) | 74 [71-77] (n=987) | 46 [42-50] (n=987) | 17 [14-20] (n=987) |

Over-redaction of the same nine runs

| run | redacted chars | distractor mentions flagged | neutral redacted chars as share of all non-blank chars | spans |
|---|---|---|---|---|
| Z1_t30 | 14125 | 30 [23-39] (n=1098) | 2.11% [1.79, 2.46] | 1210 |
| Z1 | 7705 | 15 [11-21] (n=1098) | 1.18% [0.96, 1.39] | 659 |
| Z1_t70 | 2514 | 4 [3-6] (n=1098) | 0.37% [0.24, 0.50] | 232 |
| Z1d_t30 | 4575 | 4 [2-5] (n=1098) | 0.78% [0.62, 0.95] | 465 |
| Z1d | 754 | 0 [0-1] (n=1098) | 0.07% [0.03, 0.12] | 71 |
| Z1d_t70 | 31 | 0 [0-0] (n=1098) | 0.00% [0.00, 0.00] | 2 |
| Z1az_t30 | 13063 | 26 [20-34] (n=1098) | 2.12% [1.72, 2.51] | 1128 |
| Z1az | 7575 | 15 [11-20] (n=1098) | 0.94% [0.73, 1.15] | 665 |
| Z1az_t70 | 3330 | 7 [5-10] (n=1098) | 0.43% [0.29, 0.59] | 314 |

### F. Right label or only 'found'

**gt / C0 clean GT text**: share of readable mentions redacted at >= 50% / share redacted AND carrying an accepted label (`score.ACCEPT`: names count for names, FIN / ID card / passport are interchangeable, ADDRESS accepts STREET, BUILDINGNUM, CITY, ZIPCODE), %, point estimates, no CI

| label | R3 | R_v2 | R_v3 | R_v3pp | Z1 | Z1d | Z1az |
|---|---|---|---|---|---|---|---|
| GIVENNAME | 68 / 68 | 89 / 89 | 48 / 48 | 52 / 52 | 48 / 48 | 3 / 3 | 41 / 40 |
| SURNAME | 73 / 72 | 95 / 92 | 78 / 78 | 73 / 72 | 36 / 36 | 2 / 2 | 31 / 30 |
| PATRONYMIC | 38 / 38 | 55 / 55 | 19 / 19 | 23 / 23 | 50 / 50 | 5 / 5 | 47 / 47 |
| FIN | 21 / 21 | 39 / 39 | 14 / 14 | 22 / 22 | 71 / 28 | 34 / 34 | 78 / 34 |
| IDCARDNUM | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 12 / 8 | 10 / 10 | 47 / 27 |
| PASSPORTNUM | 6 / 0 | 72 / 72 | 22 / 0 | 61 / 0 | 33 / 33 | 33 / 33 | 67 / 44 |
| TAXNUM | 27 / 18 | 100 / 100 | 27 / 27 | 55 / 45 | 0 / 0 | 9 / 0 | 0 / 0 |
| IBAN | 3 / 0 | 36 / 0 | 26 / 0 | 28 / 0 | 5 / 5 | 0 / 0 | 13 / 8 |
| CREDITCARDNUMBER | 100 / 100 | 100 / 100 | 92 / 92 | 92 / 92 | 0 / 0 | 0 / 0 | 0 / 0 |
| TELEPHONENUM | 76 / 76 | 100 / 100 | 73 / 73 | 75 / 75 | 46 / 27 | 0 / 0 | 7 / 7 |
| EMAIL | 69 / 69 | 67 / 67 | 94 / 94 | 100 / 100 | 8 / 8 | 0 / 0 | 0 / 0 |
| DATE | 67 / 67 | 61 / 61 | 18 / 18 | 41 / 36 | 97 / 97 | 14 / 14 | 97 / 97 |
| ADDRESS | 86 / 86 | 81 / 81 | 69 / 69 | 71 / 71 | 75 / 75 | 7 / 7 | 93 / 92 |
| CITY | 100 / 100 | 86 / 83 | 100 / 100 | 100 / 100 | 89 / 89 | 0 / 0 | 89 / 89 |

**tess_psm6_eng / C1 upright**: share of readable mentions redacted at >= 50% / share redacted AND carrying an accepted label (`score.ACCEPT`: names count for names, FIN / ID card / passport are interchangeable, ADDRESS accepts STREET, BUILDINGNUM, CITY, ZIPCODE), %, point estimates, no CI

| label | R3 | R_v2 | R_v3 | R_v3pp | Z1 | Z1d | Z1az |
|---|---|---|---|---|---|---|---|
| GIVENNAME | 69 / 69 | 90 / 90 | 49 / 49 | 52 / 52 | 52 / 52 | 4 / 4 | 45 / 44 |
| SURNAME | 71 / 70 | 96 / 92 | 76 / 76 | 72 / 72 | 40 / 40 | 3 / 3 | 35 / 34 |
| PATRONYMIC | 36 / 36 | 55 / 55 | 19 / 19 | 20 / 20 | 55 / 55 | 7 / 7 | 51 / 51 |
| FIN | 18 / 18 | 38 / 36 | 12 / 12 | 23 / 22 | 72 / 31 | 36 / 36 | 77 / 42 |
| IDCARDNUM | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 15 / 13 | 12 / 12 | 45 / 25 |
| PASSPORTNUM | 6 / 6 | 72 / 61 | 17 / 0 | 61 / 0 | 17 / 17 | 17 / 17 | 61 / 39 |
| TAXNUM | 27 / 18 | 100 / 100 | 27 / 27 | 64 / 55 | 0 / 0 | 36 / 0 | 0 / 0 |
| IBAN | 3 / 0 | 36 / 0 | 23 / 0 | 23 / 0 | 5 / 5 | 0 / 0 | 18 / 10 |
| CREDITCARDNUMBER | 100 / 100 | 100 / 100 | 92 / 92 | 92 / 92 | 0 / 0 | 0 / 0 | 0 / 0 |
| TELEPHONENUM | 76 / 76 | 98 / 98 | 71 / 71 | 78 / 78 | 49 / 29 | 0 / 0 | 7 / 7 |
| EMAIL | 66 / 57 | 66 / 66 | 77 / 77 | 91 / 91 | 9 / 9 | 0 / 0 | 0 / 0 |
| DATE | 65 / 65 | 64 / 64 | 20 / 20 | 39 / 36 | 97 / 97 | 14 / 14 | 97 / 97 |
| ADDRESS | 85 / 85 | 83 / 83 | 71 / 71 | 75 / 75 | 80 / 75 | 5 / 5 | 97 / 97 |
| CITY | 100 / 100 | 86 / 83 | 92 / 92 | 94 / 94 | 89 / 89 | 0 / 0 | 89 / 89 |

**easyocr / C1 upright**: share of readable mentions redacted at >= 50% / share redacted AND carrying an accepted label (`score.ACCEPT`: names count for names, FIN / ID card / passport are interchangeable, ADDRESS accepts STREET, BUILDINGNUM, CITY, ZIPCODE), %, point estimates, no CI

| label | R3 | R_v2 | R_v3 | R_v3pp | Z1 | Z1d | Z1az |
|---|---|---|---|---|---|---|---|
| GIVENNAME | 69 / 69 | 87 / 87 | 48 / 48 | 52 / 52 | 43 / 43 | 4 / 4 | 42 / 40 |
| SURNAME | 70 / 69 | 96 / 94 | 77 / 77 | 72 / 72 | 38 / 37 | 4 / 4 | 36 / 35 |
| PATRONYMIC | 38 / 38 | 46 / 46 | 18 / 18 | 22 / 22 | 42 / 41 | 6 / 6 | 40 / 40 |
| FIN | 12 / 9 | 22 / 22 | 11 / 9 | 13 / 11 | 71 / 32 | 22 / 22 | 78 / 36 |
| IDCARDNUM | 100 / 100 | 100 / 100 | 98 / 98 | 100 / 100 | 13 / 10 | 7 / 7 | 38 / 20 |
| PASSPORTNUM | 6 / 6 | 61 / 50 | 28 / 6 | 61 / 6 | 17 / 11 | 22 / 22 | 50 / 22 |
| TAXNUM | 27 / 18 | 100 / 100 | 27 / 27 | 55 / 45 | 0 / 0 | 9 / 0 | 0 / 0 |
| IBAN | 5 / 0 | 31 / 0 | 15 / 0 | 26 / 0 | 5 / 5 | 0 / 0 | 18 / 15 |
| CREDITCARDNUMBER | 100 / 100 | 100 / 100 | 83 / 83 | 100 / 100 | 0 / 0 | 0 / 0 | 0 / 0 |
| TELEPHONENUM | 75 / 75 | 100 / 100 | 73 / 73 | 80 / 76 | 46 / 25 | 0 / 0 | 8 / 8 |
| EMAIL | 56 / 56 | 53 / 53 | 75 / 75 | 94 / 94 | 6 / 6 | 0 / 0 | 0 / 0 |
| DATE | 64 / 64 | 62 / 61 | 30 / 29 | 48 / 41 | 100 / 100 | 14 / 14 | 100 / 100 |
| ADDRESS | 83 / 83 | 80 / 80 | 63 / 63 | 68 / 68 | 75 / 71 | 5 / 5 | 88 / 86 |
| CITY | 100 / 100 | 86 / 83 | 100 / 100 | 100 / 100 | 86 / 86 | 0 / 0 | 89 / 89 |

### G. Wrong labels

Clean GT text (C0): for redacted mentions whose best-overlap label is NOT an accepted one, the labels the model gave (count). Redaction by a wrong label still removes the text; this only shows where the label is misleading.

| system | GT label | redacted mentions | wrong labels given |
|---|---|---|---|
| R3 | SURNAME | 197 | STREET 2 |
| R3 | PASSPORTNUM | 1 | ZIPCODE 1 |
| R3 | TAXNUM | 3 | TELEPHONENUM 1 |
| R3 | IBAN | 1 | ZIPCODE 1 |
| R_v2 | SURNAME | 257 | STREET 8 |
| R_v2 | IBAN | 14 | CREDITCARDNUMBER 14 |
| R_v2 | CITY | 31 | GIVENNAME 1 |
| R_v3 | PASSPORTNUM | 4 | ZIPCODE 4 |
| R_v3 | IBAN | 10 | CREDITCARDNUMBER 10 |
| R_v3pp | SURNAME | 196 | STREET 2 |
| R_v3pp | PASSPORTNUM | 11 | ZIPCODE 10, BUILDINGNUM 1 |
| R_v3pp | TAXNUM | 6 | TELEPHONENUM 1 |
| R_v3pp | IBAN | 11 | ZIPCODE 10, CREDITCARDNUMBER 1 |
| R_v3pp | DATE | 27 | BUILDINGNUM 3 |
| Z1 | FIN | 54 | IBAN 16, ADDRESS 14, STREET 3 |
| Z1 | IDCARDNUM | 7 | STREET 2 |
| Z1 | TELEPHONENUM | 27 | EMAIL 11 |
| Z1d | TAXNUM | 1 | FIN 1 |
| Z1az | GIVENNAME | 66 | PATRONYMIC 2 |
| Z1az | SURNAME | 83 | PATRONYMIC 3 |
| Z1az | FIN | 59 | ADDRESS 16, IBAN 9, STREET 8 |
| Z1az | IDCARDNUM | 28 | STREET 10, IBAN 1, ADDRESS 1 |
| Z1az | PASSPORTNUM | 12 | STREET 4 |
| Z1az | IBAN | 5 | STREET 1, FIN 1 |
| Z1az | ADDRESS | 55 | FIN 1 |

### H. Runtime and VRAM

GPU: NVIDIA GeForce RTX 3060 Laptop GPU; 90 clean dev GT pages. Each model was timed ALONE in a fresh process (median of 3 batched runs, result cache cleared before each run; 'one page per call' = the first 20 pages). Peak VRAM = `torch.cuda.max_memory_allocated` (weights + activations, without the CUDA context). R3 and R_v3pp run through v4's `pii_ner.py` (bf16 autocast, fp32 weights); R2, R_v2 and R_v3 run in fp16, Z1 (GLiNER) in fp32.

| system | ms per page, batched | ms per page, one per call | weights MiB | peak VRAM MiB |
|---|---|---|---|---|
| R3 v4 | 13.8 | 21.9 | 268 | 1102 |
| R2 az-ner (PER) | 16.9 | 14.4 | 546 | 575 |
| R_v2 LocalDoc v2 | 4.6 | 8.7 | 546 | 665 |
| R_v3 LocalDoc v3 | 10.0 | 16.1 | 133 | 253 |
| R_v3pp v3 + v4 post-proc. | 14.3 | 16.7 | 268 | 1102 |
| Z1 GLiNER prompt 1 | 78.2 | 51.0 | 1103 | 2167 |
| R1np rules (CPU, regex) | 0.31 | not measured | n/a | n/a |

The unions (model + R1np) cost the model plus the rules; the model runs and the rule runs are separate.

Pages that need more than one window on the clean dev GT text: v4_R3: 52 of 90 pages (149 windows, at most 4 per page); R_v2: 3 of 90 pages (93 windows, at most 2 per page); R_v3: 51 of 90 pages (147 windows, at most 4 per page); Z1: 25 of 90 pages (122 windows, at most 5 per page). Windows: 510 tokens with 128 overlap for v4, v2 and v3; 256 words with stride 128 for GLiNER.

### I. fp16 against fp32

fp16 against fp32 inference of the three newly added models on the 90 clean dev pages. R_v2 and R_v3 are used in fp16 in this report; Z1 is used in fp32 (the fp16 span list of GLiNER differs on more pages than for the other two, so fp32 is the reference for GLiNER).

| system | precision used in this report | pages | pages with different spans | spans (fp16) | spans (fp32) | spans present in one run only |
|---|---|---|---|---|---|---|
| R_v2 | fp16 | 90 | 2 | 1532 | 1533 | 3 |
| R_v3 | fp16 | 90 | 3 | 1267 | 1266 | 3 |
| Z1 | fp32 | 90 | 25 | 661 | 660 | 37 |

### J. Licences and downloaded sizes

Licence as written on each model page (the `license:` field of the README front matter, and any licence sentence in the README text, read from the downloaded README, not from memory). Sizes are the actual files in the Hugging Face cache snapshot (weights = `.safetensors` / `.bin` files; total = all files of the snapshot, the GLiNER `pytorch_model.bin` duplicate (1.16 GB) was NOT downloaded).

| model | used as | licence field | licence text in README body | weights on disk | all files of the snapshot |
|---|---|---|---|---|---|
| `LocalDoc/private_ner_azerbaijani_v2` | R_v2 | `cc-by-4.0` | ## CC BY 4.0 License — What It Allows; The **Creative Commons Attribution 4.0 International (CC BY 4.0)** license allows: | 1058.5 MiB (1.110 GB) | 1074.8 MiB (1.127 GB) |
| `LocalDoc/pii-ner-azerbaijani-v3` | R_v3 / R_v3pp | `mit` | / License / MIT /; ## CC BY 4.0 License — What It Allows; The **Creative Commons Attribution 4.0 International (CC BY 4.0)** license allows: | 266.7 MiB (0.280 GB) | 275.8 MiB (0.289 GB) |
| `urchade/gliner_multi-v2.1` | Z1, Z1d, Z1az | `apache-2.0` | / Release / Model Name / # of Parameters / Language / License / | 1102.3 MiB (1.156 GB) | 1102.3 MiB (1.156 GB) |
| `LocalDoc/pii-ner-azerbaijani-v4` | R3 (v4, already cached before this run) | `cc-by-nc-4.0` | no licence sentence in the README body | 266.7 MiB (0.280 GB) | 275.9 MiB (0.289 GB) |
| `microsoft/mdeberta-v3-base` | GLiNER backbone: config + tokenizer files only, fetched by the gliner package (no weights) | `mit` | no licence sentence in the README body | 0 B | 4.1 MiB (0.004 GB) |
| `FacebookAI/xlm-roberta-base` | R_v2 tokenizer (cached before this run; its weights are not used by R_v2) | `no README in the cached snapshot (not read)` | no licence sentence in the README body | 1063.9 MiB (1.116 GB) | 1077.4 MiB (1.130 GB) |
| `az-ner-xlmr` (local checkpoint of the author) | R2 | no licence field in MODEL_CARD.md | training data azWikiNER, CC BY-SA 4.0 per the model card | 1058.4 MiB (1.110 GB) | 1058.4 MiB (1.110 GB) |

### K. Provenance

* python 3.11.16, torch 2.5.1+cu121, transformers 5.16.1, gliner 0.2.30, GPU NVIDIA GeForce RTX 3060 Laptop GPU; T = 0.7.

* GLiNER prompts frozen before the first run: sha256 `3e168608d4a2e0f75756628890d20d4c7aa05cf3cfa9f6aae64e8bbf07060cfa` (fixed in `src/redact/zeroshot.py`, pinned by `tests/test_redact_zeroshot.py`).

* `scripts/05_models_dev.py` sha256 `f1cb9cde81b161c85df48bba02aceb1f416599d8fd08c4b0b2b7c88615e46f32`.

* `src/redact/localdoc.py` sha256 `b12d28328445b67047fc542580d65a188796655296e839ace52ce5dc23037348`.

* `src/redact/zeroshot.py` sha256 `6ca1ce4714c5a1aaad79126229ed7b8142902581c99ce056ef9a0104b89f8a37`.

* `src/redact/v4.py` sha256 `933bee76dac4865e9ab021dba2922c856097d47e2e8eb1c92acefd867d3b6375`.

* `src/redact/azner.py` sha256 `c96853717e8803d63d07a4abf5f4bc586f96491a9bbe83fffffd1d84733befd9`.

* `LocalDoc/private_ner_azerbaijani_v2` snapshot `a087291a178019319ffc2dda1a76868dcfd12390`: model.safetensors sha256 `51b296ad6d7359d18118e4269b6e7d74e8e61d5d2d495935ffb12a7a1f92a835`, tokenizer.json sha256 `f59925fcb90c92b894cb93e51bb9b4a6105c5c249fe54ce1c704420ac39b81af`

* `LocalDoc/pii-ner-azerbaijani-v3` snapshot `8b193cb3689184353c6c0fea4e9f549040ec173b`: model.safetensors sha256 `da3bf665c8c62a52d0e189279c79f8bdbb9302346fa85a563ae493a0cd155ec9`, tokenizer.json sha256 `35cafe4c87bb49218f3bc401534fe0d1387857fda81d32e396bd15b535bf43d8`

* `urchade/gliner_multi-v2.1` snapshot `443d26d654e0324125a96bebd8e796c14ff2efe6`: model.safetensors sha256 `2100142f31627531497850659dcb3821c99d5e71c08a8e01a98e4b11ef32a199`

* `LocalDoc/pii-ner-azerbaijani-v4` snapshot `6e1d85c7ad1767720611b00d18a6b8a0628b051a`: model.safetensors sha256 `75dd8f73996ab5f9c3ccc4abeed4cebf327663f239480dd6a18779c71fe7183c`, tokenizer.json sha256 `0722e3c99cf535c243e54e0459c1e18175972c896cfb2d16ab902bddfa0be460`

* `microsoft/mdeberta-v3-base` snapshot `a0484667b22365f84929a935b5e50a51f71f159d`: spm.model sha256 `13c8d666d62a7bc4ac8f040aab68e942c861f93303156cc28f5c7e885d86d6e3`

* `FacebookAI/xlm-roberta-base` snapshot `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089`: model.safetensors sha256 `6fd4797bc397c3b8b55d6bb5740366b57e6a3ce91c04c77f22aafc0c128e6feb`, sentencepiece.bpe.model sha256 `cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865`, tokenizer.json sha256 `a898ea75433890f6610f4e470b8ebeb0c21dce5c8dd61f892eb09eb5919d2e2c`

* az-ner checkpoint `~/Projects/az-ner/models/final/az-ner-xlmr`: weights sha256 `7692151e2ba4f73f27bbc07ba8076d46874f4d5beb6fd96506c3b8c7dfc0be2a`.

GLiNER label strings (position = canonical label):

| canonical label | prompt 1 | prompt 2 | prompt 3 |
|---|---|---|---|
| GIVENNAME | `first name` | `person's given name` | `ad` |
| SURNAME | `surname` | `person's family name` | `soyad` |
| PATRONYMIC | `patronymic` | `father's name (patronymic, e.g. 'Rəşid oğlu')` | `ata adı` |
| FIN | `FIN code` | `Azerbaijani personal identification code FIN (7 characters)` | `FİN kodu` |
| IDCARDNUM | `ID card number` | `identity card number of an Azerbaijani ID card` | `şəxsiyyət vəsiqəsinin nömrəsi` |
| PASSPORTNUM | `passport number` | `passport number (series and digits)` | `pasport nömrəsi` |
| TAXNUM | `tax number` | `taxpayer identification number (VÖEN)` | `vergi ödəyicisinin nömrəsi` |
| IBAN | `IBAN` | `bank account number in IBAN format (starts with AZ)` | `IBAN` |
| CREDITCARDNUMBER | `credit card number` | `bank card number (16 digits)` | `bank kartının nömrəsi` |
| TELEPHONENUM | `phone number` | `telephone number, including mobile numbers` | `telefon nömrəsi` |
| EMAIL | `email` | `email address` | `elektron poçt ünvanı` |
| DATE | `date` | `calendar date, for example a birth date` | `tarix` |
| ADDRESS | `address` | `postal address of a person` | `ünvan` |
| CITY | `city` | `name of the city where a person lives` | `şəhər` |
| STREET | `street` | `street name in an address` | `küçə` |
| BUILDINGNUM | `building number` | `house or apartment number in an address` | `bina nömrəsi` |

<!-- GENERATED:END -->
