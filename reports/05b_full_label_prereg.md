# 05b Pre-registration: full-label PII tagger, realistic synthetic data v2, simulated photos

Date: 2026-12-09. Written **before** the pending all-label comparison (LocalDoc v2/v3, GLiNER zero-shot, 14 labels, dev) is available, and before any v2 data exists. Every number here is either a prior project measurement (source given) or a threshold set now. The frozen synthetic test split and `data/oog` texts were not opened.

**New constraints (author, 2026-12-09):** (1) find every sensitive entity type, not only names; (2) the author does no manual work: no writing, printing, photographing, annotating or list checking; synthetic data is accepted but must be "very close to real"; (3) decisions by the reviewing model; GPU on Kaggle T4.

**Supersedes in `reports/05_model_choice_prereg.md`:** §1 candidate table (adds L arms, removes "R2 PER only" as the only az-ner baseline); §2 "label set" row; §3 items 1-3 (training data now includes generator v2); §4 rows "out-of-generator" (author-written 30 docs → the built 36-text OOG set plus a second model annotator) and "az-rag frozen test" (no longer the only final synthetic set); §5 primary metric, gate, over-redaction budget and tie rule (now per label group, below); §7 task 6 (author task, cancelled). Everything else there (seeds, windowing, folding, bootstrap, LR grid, withheld-label test, BIO repair) stays.

## A. Realism spec ("synthetic, very close to real")

**A1. Identifier formats.** Only what was verified is stated as fact; the rest is marked and must be re-checked (task E2).

| label | v2 format | evidence / status | v1 problem fixed |
|---|---|---|---|
| IBAN | `AZ` + 2 mod-97 check digits + 4-letter bank code + 20 digits (28 chars), printed compact and in groups of 4 | Wise country page (example `AZ21NABZ...`); real bank codes = first 4 letters of the BIC (PAHA, AIIB, IBAZ, NABZ seen in CBAR/BIC directories; "IBAN bank code = BIC prefix" is an inference) | fictional W/Q/X/Z codes (Tesseract `aze` cannot output W) |
| FIN | 7 alphanumeric chars | OECD TIN sheet | letter alphabet unverified |
| VÖEN | 10 digits, last digit 1 or 2, python-stdnum check digit; company vs individual entrepreneur by last digit (sources conflict on which is which) | python-stdnum, lookuptax; check algorithm unofficial | random 10 digits |
| passport | 1 letter + 8 digits | secondary sources only; prefix letter unverified | invented `AZ`+8 digits (R1 passport rule matched it) |
| ID card | series + number, two generations | **unverified** (search found no citable layout) | v1 `AZE`/`AA` + 7 digits, unverified |
| card | 16 digits Luhn, random BIN in 4/5 ranges, plus masked forms `4169 ** ** 1234` (masked = distractor) | Luhn standard | 7 public test BINs (memorisable) |
| phone | `+994 50 123 45 67`, `050-123-45-67`, `(012) 4xx xx xx`, compact; prefixes 10/50/51/55/60/70/77/99 | v1 list + 60 (unverified) | — |
| e-mail | random local parts on common real domains (gmail.com, mail.ru, box.az, outlook.com) and org domains | none needed | `example.*` domains are a shortcut a model can learn |
| new labels | VEHICLEPLATE, POSTCODE (`AZ1000` style), BANKACCOUNT (legacy 20-digit), BIRTHPLACE folded into CITY | all formats unverified | absent |

Random values with real bank codes can coincide with a real account; this is accepted (no value is used to transact) and stated in the data card.

**A2. Document families and layout.** 12 families: employment contract, loan agreement, account statement (table), payment order (payer/payee IBAN and VÖEN), invoice, power of attorney, application, reference letter (arayış), HR order (əmr), rental agreement, insurance policy, filled form/questionnaire with blanks. Layout elements: letterheads with org address/VÖEN/phone, round stamps overlapping text (partial occlusion), signature strokes, handwriting-font field values on `______` lines (font must cover ə, ğ, ı, İ, ş, ç, ö, ü: checked automatically; the author's own handwriting fonts from the calligraphr project are a candidate, other writers' fonts only with their consent), tables, two columns, QR/verification codes, page footers. Scan defects (on top of C2): skew ±2°, speckle, bleed-through 5-15%, fold lines, punch holes, toner streaks.

**A3. Name realism.** Case-form mix (nominative, genitive, dative, accusative, locative, ablative), surname-first in forms, ALL-CAPS 10% of name fields (headers, card-like fields), lower case 3% (e-mail bodies), initials (`Ə.R. Məmmədov`, `Məmmədov Ə.R.`), ASCII transliteration (`Mammadov`) and russified spellings (`Mamedov`), patronymic `oğlu/qızı` with case suffix, `-zadə/-li/-ova`, double and foreign names. Names: pool B + a Wikidata CC0 expansion; CC0 held-out and pool A excluded as before.

**A4. Distractors.** Person-derived toponyms and orgs (`Nərimanov rayonu`, "... adına"), streets named after people (labelled STREET), officials' positions, contract/order/case numbers, law article references, money, BIC and 6-digit bank codes, correspondent-account IBANs of banks, QR codes, masked values.

**A5. Policy change.** Identifiers are redacted regardless of owner (an individual entrepreneur's VÖEN is personal data and owner is not decidable from format). Org identifiers are therefore **not** over-redaction; they are reported in a separate "policy-redacted" column. Org and person *names* keep the old rule (org names are distractors).

**A6. Old vs new generator.** Reuse v1: name machinery (inflection, pools, disjointness checks), renderer, conditions, scorer. New (v2): value generators (A1), families and layouts (A2-A4), and two template authors: **v2-train** templates by the implementer model; **v2-test** templates written by a *different model family* (an LLM from a different model family) from a written spec and REF statistics only, never seeing v1 code or v2-train templates. A fourth source, **slot-filled LLM documents**: an LLM writes free text with typed slots (`{SURNAME:gen}`), the generator fills them, so labels stay exact. Train/test disjointness: max 8-gram Jaccard between train and test templates ≤ 0.05, checked by script.

**A7. Validation without a human.**

| check | method | pass rule |
|---|---|---|
| REF reference set | 40-60 new public Azerbaijani sample documents/forms, collected by an agent like OOG, URL/hash-disjoint from OOG, dev-usable (OOG stays final-only) | built |
| annotation reliability | REF and OOG annotated blind by a second model family; span F1 between annotators per label; disagreements adjudicated by fixed rules | report; label with F1 < 0.8 marked unreliable |
| text statistics | words/doc, sentence length, key:value line share, table share, entity density per 100 words, case-form and name-order distributions, function-word distribution; JS divergence to REF | v2 closer to REF than v1 on ≥ 6 of 8 |
| discriminator | char 3-5-gram logistic regression, entity values masked to type tokens, 5-fold AUC REF vs synthetic | AUC(v2) < AUC(v1), paired bootstrap CI excludes 0 |
| detector behaviour | frozen v4 and az-ner name recall on REF vs on v2-dev | \|REF − v2\| < \|REF − v1\| |

At most two generator revisions against these checks; all results reported, including failure. Passing means "closer to real than v1", never "realistic".

**A8. Internal e-qanun corpus (EQ), from the author's other project.** Inspected 2026-12-09 (format only): 404 JSONL files, 2,216 page records of real scanned legal acts; `ocr_text` on 2,147, `corrected_text` on 1,700 (all 1,700 also have `ocr_text`); median stored `cer` 0.152 (n = 1,977), `cer_corrected` 0.068 (n = 1,700). **0 of 2,216 images are local** (`image_path` points to a remote bucket; bucket credentials are not to be used). The 30k/40k selection folders hold only CSV metadata, no page text. `corrected_text` is a reference, **not** error-free ground truth: that project's own audit reports 66% error-free pages in its top 5k rank band and 0.2-3.4% word error by band. The engine behind `ocr_text` is not documented in the files: identify it first (E2b). Internal use only: no EQ text, image or real name enters any tracked file, published dataset or model card example. Tracked files may hold only counts, hashes and statistics.

| use | method | guard |
|---|---|---|
| real-scan OCR confusion table | char-level edit alignment of `ocr_text` vs `corrected_text` per page, after undoing line-end hyphenation and normalising whitespace; drop pages flagged `ocr_failed`, `duplicate`, `foreign_text`, `early_terminated`, `no_match` or `cer` > 0.5. Tabulate substitution/deletion/insertion by character, by glyph class (Azerbaijani diacritics, I/İ/ı, digits, `№`, punctuation, look-alikes) and by word type (number, capitalised, ALL-CAPS, suffix region) | reference noise inflates rates: report the table next to the page's `cer_corrected` band; engine-specific |
| noise augmentation | the EQ table and the render-based dev table each drive half of the confusion-noise pages (25% total, unchanged); the real OCR of v2 renders stays | not tuned on dev results |
| realism check of synthetic OCR noise | compare our Tesseract/EasyOCR error profile on rendered pages with the EQ profile: rank correlation of per-character error rates, share of errors on diacritics and digits | engine confound stated; descriptive only, no pass rule |
| PII-free text and hard negatives | paragraphs with no person-name match go to the 20% PII-free share (as rendered pages in v2 layouts): article numbers, `Qeydiyyat N ...`, `Protokol N ...`, act dates (`"16" oktyabr 2003-cü il`), ministry, bank and org names, person-derived names of organisations | **EQ pages are not PII-free as a whole**: signature blocks name officials. A paragraph counts as PII-free only if both an initials/surname regex and the frozen az-ner (PER) find nothing; otherwise it is excluded. EQ is capped at 30% of the PII-free share to avoid one register; n-gram overlap check against OOG (script, no model) drops any EQ page sharing a 12-gram with an OOG text |
| name-form statistics | distribution of real official name forms (`F.Məmmədov`, `E.S.Rüstəmova`, spacing, initial order, position in signature blocks, line-end hyphenation inside names) counted by regex; the v2 generator reproduces these **forms with pool-B names**, never the real names | real names stay internal; an optional silver eval slice (regex ∩ az-ner agreement) is internal, never decisive |
| realism statistics (A7) | EQ `corrected_text` is a second real reference stratum for vocabulary, line length, numbering and header statistics | reported separately from REF; v2 contracts and forms are not legal acts, so EQ is not a pass/fail target |

**What EQ cannot give:** any identifier, phone, e-mail, IBAN, card or address of a private person (none expected); any text type other than legal acts (no contracts, forms, statements or letters); private persons' names (only public officials, mostly as initials + surname); images for our own OCR engines (not local); clean ground truth (`corrected_text` has residual errors); evidence about photos.

## B. C5 replacement: C5s simulated photos

Pipeline on the 300-DPI render (seeded, parameters logged per page): procedural paper texture; page curl (mesh warp, amplitude 0-2% of height); perspective (corner jitter 2-8% of side, in-plane rotation ±5°); background margin; illumination gradient 0.6-1.0 and one cast-shadow polygon at 0.4-0.85; vignetting 0-30%; defocus σ 0.5-2.5 px and motion blur 0-7 px; downsample to 120-220 effective DPI; Poisson-Gaussian noise σ 2-10; JPEG 50-90; moiré (sinusoid period 3-8 px, amplitude 3-10 levels) only in a 10% "photo of a screen" subfamily. Labels are unchanged page text; scoring uses the existing aligner, no boxes needed. Named **C5s "simulated photo"** everywhere; never "phone photo". Validation: image statistics (Laplacian variance, illumination non-uniformity, estimated JPEG quality, OCR CER) compared with a licence-clear public real phone-capture document set (candidate sets to be found; licence and download size need the author's one-line approval). Ranges are calibrated on that set once, then frozen. If no set is usable, C5s is reported as "uncalibrated".

## C. Full-label model plan

**Label set (19):** GIVENNAME, SURNAME, PATRONYMIC, GIVENNAME_INITIAL, FIN, IDCARDNUM, PASSPORTNUM, TAXNUM, IBAN, BANKACCOUNT, CREDITCARDNUMBER, TELEPHONENUM, EMAIL, DATE, CITY, STREET, BUILDINGNUM, POSTCODE, VEHICLEPLATE. Groups: names, identifiers, contact, quasi.

| arm | base | licence (HF metadata only, read 2026-12-09) | status |
|---|---|---|---|
| X | `xlm-roberta-base` | MIT | always |
| G | `urchade/gliner_multi-v2.1` | Apache-2.0; data chain unchecked | always |
| Xa | az-ner encoder, new head | WikiANN conflict, azWikiNER CC BY-SA | only if L is not added |
| L2 | `LocalDoc/private_ner_azerbaijani_v2` (XLM-R) | CC-BY-4.0 (attribution; model would not be pure Apache) | branch 1b |
| L3 | `LocalDoc/pii-ner-azerbaijani-v3` (mmBERT-small, lower-cased training) | MIT | branch 1b |
| — | `LocalDoc/pii-ner-azerbaijani-v4` | **CC-BY-NC-4.0**: evaluation baseline only, never a base | — |
| — | `pii_ner_azerbaijani_extended` | not found publicly (HF API 401) | dropped |

Licence checks to do: README text vs metadata, training-data licences, base-model chain (mmBERT for L3), GLiNER `pile-mistral` terms, terms of the LLM that writes slot-filled and v2-test text (output-use for training), handwriting font licences.

**Training data:** v1 stage-2 (pool B, new themes) 30%, v2-train templates 40%, slot-filled LLM docs 30%; **20% PII-free pages** inside that mix (az-ner: entity-free FP 34.7% → 1.6%), hard negatives from A4 in every family. OCR noise on 25% of pages from real OCR of v2 renders (Tesseract `aze+eng` psm 6; EasyOCR if time) aligned back to labels, plus confusion-table noise (half render-based dev table, half real-scan EQ table, A8). Line-end hyphenation inside names and identifiers is rendered in v2 (seen in EQ). Case augmentation as A3. Never in training: CC0 held-out, pool A, v2-test templates, REF, OOG.

**Over-redaction budget (replaces §5 of 05):** neutral-text redacted chars ≤ 2.4% (R3 dev C1); non-identifier distractor redaction ≤ R3 + 5 pp; org identifiers reported, not budgeted (A5); OOG PII-free + hard-negative false name spans per 1000 words reported. Thresholds per arm chosen on dev at this budget (matched operating points).

**Decision rule, conditional on the pending comparison (E0).** v1-dev identifier numbers are artefact-biased (W/Q/X/Z codes, invented passport format, R1 written from the same formats), so E0 decides **names** only; identifiers are decided on v2-dev.

| branch | condition | action |
|---|---|---|
| 1a | best existing system S* (∪ R1) within budget leaks < 5% names on v1-dev and probe-dev, and on v2-dev every identifier/contact label ≥ 97% recall | no training; S* is frozen as the system; report is an audit |
| 1b | S* passes names but fails a group on v2-dev, and S* is L2 or L3 with clean licence | train X, G and L-ft (fine-tune S*), drop Xa |
| 2 | otherwise | train X, G, Xa (05 protocol, new labels and data) |

Winner among trained arms: the 05 G-vs-X rule applied per group with names first, then identifiers mean recall (≥ 2 pp, paired CI excludes 0), within budget; tie → withheld-label rule of 05, else X.

## D. Evaluation

| set | use | what it cannot show |
|---|---|---|
| v1 dev | selection, names | real phrasing; identifiers (artefacts) |
| v2-dev | selection, identifiers, thresholds | real context |
| REF (two-model annotated) | dev realism, name sanity | final claims |
| probe-dev / probe-test | name origin | documents |
| **OOG** (36 texts, 216 given+surname spans, 2 annotators) | final, names and false positives on real text | identifier recall (≈0 spans), scans, photos, ALL-CAPS names, private rare names |
| **v2-test** (templates by a second model family, frozen, SHA-256) at C0, C1, C4, C5s | final, all groups | real documents; it shares the generator's value formats |
| v1 test split | final, continuity with report 03 | as v1 dev |
| `LocalDoc/pii_benchmark` | regression only | — |

One final run after the freeze. 95% document bootstrap, 1000 resamples, seed 20261204, paired. **Declared contrasts:** (1) final − R4np, names, OOG; (2) final − R2R1np (az-ner + rules), names, OOG and v2-test; (3) final − R1 (frozen before v2), identifiers, v2-test; (4) C5s − C1 and C4 − C1, all groups, final system; (5) neutral and distractor over-redaction, final − R4np.

| group | success (v2-test unless stated) | failure |
|---|---|---|
| names | OOG leak ≤ 5%, upper CI ≤ 8%, and not worse than R2R1np by > 2 pp | otherwise |
| identifiers | each label recall ≥ 97%, lower CI ≥ 93% | any label below |
| contact | ≥ 95% each | below |
| quasi | ≥ 90% each | below |
| all | within budget | over budget |

**Claims allowed:** name leakage on real Azerbaijani text (OOG, model-annotated, n = 216); identifier recall on an independently written synthetic test; robustness to rendered scans and simulated photos. **Not allowed:** real-document identifier recall, real phone-photo performance, "production-ready", "realistic data" without "closer to real than v1".

## E. Work list

| # | task | where |
|---|---|---|
| E1 | licence checks (C table), appendix of this file | local web |
| E2 | format verification for A1 unverified rows; unverifiable → "plausible, unverified" in data card | local web |
| E2b | EQ: identify the OCR engine of `ocr_text`; build the real-scan confusion table, name-form statistics, PII-free paragraph filter, OOG n-gram overlap check; commit statistics only | local CPU (az-ner filter on local GPU) |
| E3 | freeze R1 rules and scorer commit | local |
| E4 | REF collection + two-model annotation; OOG second blind annotation, agreement, adjudication, re-hash | local, second model |
| E5 | realism statistics + discriminator; v1 baseline vs REF | local CPU |
| E6 | generator v2-train, value generators, families, layouts, defects | local CPU |
| E7 | slot-filled LLM documents | Kaggle (vLLM) or second model |
| E8 | v2-test templates by the second model family from spec; disjointness check; build v2-dev/test; freeze | second model, local |
| E9 | realism validation A7 (≤ 2 revisions) | local |
| E10 | C5s simulator, calibration, freeze | local CPU |
| E11 | OCR of v2 pages | local CPU / Kaggle CPU |
| E12 | read E0, choose branch; S* on v2-dev | local GPU (inference) |
| E13 | train arms, LR grid, 3 seeds, withheld-label run; download, MLflow | Kaggle T4 |
| E14 | selection and thresholds on dev | local |
| E15 | freeze; single final run; `05_own_model.md`, model and data cards | local / Kaggle |

**Freeze list:** EQ confusion table and filter (hashes), R1 rules, scorer, v2 generator commit and seeds, v2-test hash, REF and OOG hashes and adjudicated labels, C5s parameters, label strings, thresholds, windows, folding, weights + tokenizer.

**Cut first:** Xa/L-ft arm → withheld-label test → EasyOCR augmentation → moiré subfamily and C5s calibration (report "uncalibrated") → G arm. Never cut: OOG second annotation, independent v2-test, budget reporting, single final run.

**Obsolete PLAN items:** C5 print and photos (Addım 3, week-2 plan, spec "C5 = 30 sheets × 2 photos"); author spot-check of name lists (`names.py` note); author-written OOG (05 task 6); "second pass by a person" (`05_oog_set.md`) → second model; 30 hand labels for the faithfulness judge (Addım 5) → two-model agreement. HF upload stays a one-click author decision.

