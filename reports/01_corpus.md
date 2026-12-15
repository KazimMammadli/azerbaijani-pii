# 01 Synthetic corpus

Date: 2026-12-03 (second version, after review). Every number below was measured from `data/synth/` by `scripts/02_corpus_stats.py`, by `pytest`, or read from `data/synth/manifest.json`. Anything not listed is "not measured". All document content is synthetic Azerbaijani text; this report is in English.

## 1. What is generated

`python scripts/02_build_synth.py` (seed 20261203, 40 documents per type) writes:

| Path | Tracked | Content |
|---|---|---|
| `data/synth/docs/<doc_id>.json` | yes | ground truth per document: pages, text, entities with offsets, persons, facts |
| `data/synth/pdf/<doc_id>.pdf` | no (git-ignored) | rendered PDF (text layer included) |
| `data/synth/manifest.json` | yes | counts, per-document json sha256 and per-page text sha256, template-set hashes, font hashes, PDF check result |
| `data/synth/splits.json` | yes | `doc_id -> dev/test` |
| `data/synth/FROZEN_TEST.sha256` | yes | frozen hash of the test split plus the frozen test id list |
| `data/synth/name_pools.json` | yes | compiled name pools A ("docs") and B ("train2"), exported for stage 2 |

Totals: **200 documents, 299 pages, 8,641 entity mentions** (dev 60 docs / 90 pages / 2,603 mentions; test 140 docs / 209 pages / 6,038 mentions).

| doc_type | split | docs | pages | entity mentions |
|---|---|---|---|---|
| employment_contract | dev | 12 | 25 | 655 |
| employment_contract | test | 28 | 59 | 1521 |
| loan_extract | dev | 12 | 24 | 934 |
| loan_extract | test | 28 | 56 | 2177 |
| application | dev | 12 | 16 | 265 |
| application | test | 28 | 33 | 595 |
| certificate | dev | 12 | 12 | 356 |
| certificate | test | 28 | 28 | 820 |
| power_of_attorney | dev | 12 | 13 | 393 |
| power_of_attorney | test | 28 | 33 | 925 |

Pages per document: application 31x1 + 9x2; certificate 40x1; employment_contract 36x2 + 4x3; loan_extract 40x2; power_of_attorney 34x1 + 6x2.

The five types are an employment contract, a loan agreement extract, an application to a state body, an employer certificate and a power of attorney. No real institution, bank, company, logo or person is used (section 8). The Azerbaijani prose was written by the assistant and has not been reviewed by a native speaker.

## 2. Templates and fonts

20 templates (`<type>_1..4`), 4 per type. Each template = a Jinja2 theme file (own structure and decoration: letterhead rules, colour band, page frame, title style, key/value layout) + a type CSS include + a layout profile (font, size, margins, alignment, footer). The theme files are shared across types; the (theme, font, size) combination differs inside each type. Files: `src/generator/templates/*.j2`; profiles: `PROFILES` in `src/generator/render.py`.

| template_id | theme | font | pt | align |
|---|---|---|---|---|
| emp_1 / emp_2 / emp_3 / emp_4 | classic / modern / typewriter / form | Noto Serif / Noto Sans / Noto Sans Mono / Noto Sans Mono | 10.5 / 10 / 9.8 / 9.5 | justify / left / left / left |
| loan_1 / loan_2 / loan_3 / loan_4 | modern / classic / form / typewriter | Noto Serif / Noto Sans / Noto Sans / Noto Sans Mono | 10.5 / 10 / 9.5 / 9.5 | left |
| app_1 / app_2 / app_3 / app_4 | classic / typewriter / modern / form | Noto Serif / Noto Sans Mono / Noto Sans / Noto Serif | 12 / 10.8 / 11 / 11 | justify / left / left / left |
| cert_1 / cert_2 / cert_3 / cert_4 | form / classic / modern / typewriter | Noto Serif / Noto Sans / Noto Serif / Noto Sans Mono | 12 / 11.5 / 11 / 10.4 | justify / justify / left / left |
| poa_1 / poa_2 / poa_3 / poa_4 | classic / typewriter / modern / form | Noto Serif / Noto Sans Mono / Noto Sans / Noto Sans Mono | 11.5 / 10 / 10.5 / 9.6 | justify / left / left / left |

Every template is used in both splits (3 dev and 7 test documents each). Three font families are used (installed on this machine, nothing downloaded). `fontTools` confirms that all of `ə ı ğ ş ç ö ü Ə İ Ğ Ş Ç Ö Ü ₼` are in all three.

**Font integrity.** Fonts are resolved from an env override (`AZRAG_FONT_<KEY>_0`), then `fc-match`, then the Fedora default path. The resolved file's sha256 must equal the hash pinned in `src/generator/font_hashes.json`, otherwise rendering fails. The same hashes are written to the manifest. A different machine with different font builds therefore cannot silently produce a different corpus. The manifest stores per-page sha256 of the ground-truth text (no PDF or raster hashes).

**Font finding.** Inconsolata also passes the cmap coverage check but renders `Ə` as a plain `O` (its glyph is a composite reusing `O`), which would corrupt an OCR study on Azerbaijani letters, so it was dropped. The font check now flattens composite glyphs (`DecomposingRecordingPen`, which flags Inconsolata) and also rasterizes `Ə` vs `O` and `ə` vs `e` through the real pipeline; both must differ.

Page layout is deterministic: block heights are estimated per template, units (heading + first clause, key/value groups) stay on one page, and the PDF is checked to have exactly the planned number of pages.

## 3. Names: pools, orthography, split, diacritic balance

**Honest provenance.** The 186 CC0 names are too few for a three-way split (reports/00_tooling_check.md). The given names and surname stems were compiled by the assistant from general knowledge, are marked `source="compiled"`, are **not verified against an official register**, and the author is asked to spot-check them (`name_pools.json` is the review file). Native-speaker review of the suffix choices (-ov vs -ev vs -yev, -zadə, -li) and of the case-suffix output is pending.

Construction (`src/generator/names.py`):

1. **Orthography.** Every name has `name_orthography`: `native`, `russified` (Russian-style Latin spelling of a native name, e.g. Lala, Madina, Lamiya, Sarvan, Gabil) or `foreign` (e.g. Diana, Elina, Svetlana, Roza). Only `native` names enter the pools, both pools alike; 39 names were excluded (listed in `name_pools.json -> dropped.non_native`). Native spellings replaced the Latinised ones (Sərvan, Qabil, Cəmal, Yaqublu). The labels are the assistant's judgment. `Balaş` (gender mismatch seen in a loan document) was removed.
2. Normalization = lowercase, `İ->i`, then `ə->e ı->i ğ->g ş->s ç->c ö->o ü->u`.
3. **Collision rule on full inflected-form sets.** For every given name and surname stem the set of normalized forms (base, and all five case forms under both vowel-harmony classes, for both genders of the surname) is built. A name is dropped if its set intersects the held-out CC0 form set or the document vocabulary (every string constant of `content.py` and `lexicon.py`, so names equal to ordinary words such as Dövlət, Gəncə, Azadlıq, Baxış are excluded); 82 were dropped. After the pool split, docs-pool names whose forms intersect a pool-B form are dropped too (7). Result: the form sets of pool A, pool B and held-out CC0 are pairwise empty (asserted in `tests/test_names.py`).
4. **Stratified split.** Inside each stratum (given names: gender x has-diacritic; stems: has-diacritic) atoms are sorted by `sha256("az-rag-name-split-v1:" + normalized atom)` and alternate A, B, A, ...; a given name and a stem with the same normalized form land in the same pool. The assignment depends only on the name lists, not on the global seed.

| set | given names | surname stems |
|---|---|---|
| pool A "docs" | 206 (122 m, 84 f; 145 with a diacritic) | 123 (74 with a diacritic in the stem) |
| pool B "train2" | 210 (123 m, 87 f; 150 with a diacritic) | 125 (77 with a diacritic in the stem) |
| held-out CC0 (never used in documents) | 99 given + 87 surnames; 254 normalized atoms incl. suffix-stripped surname stems | |

Given names by (gender, diacritic) in pool A / pool B: m with 75 / 77, m without 47 / 46, f with 70 / 73, **f without 14 / 14**. Plain-spelling native female names are few, so plain female persons repeat names. Examples now present in both pools: Aynur, Arzu, Bahar, Sevil, Sevinc, Fidan, Sima.

Pool B is only exported (`data/synth/name_pools.json`); no stage-2 documents exist yet. Documents use 169 distinct given names and 109 distinct surname stems for 473 persons.

### Diacritic metric and balance

**Definition.** A name has a diacritic if its text contains one of `ə ı ğ ş ç ö ü` (or uppercase `Ə İ Ğ Ş Ç Ö Ü`). The metric is computed on **name text only**: the base form of GIVENNAME and SURNAME (case suffix not counted), and for a PATRONYMIC only the father's name, never the words "oğlu"/"qızı" (which contain ğ or ı and would otherwise make every patronymic count as diacritic). Initials have no flag. Each GIVENNAME/SURNAME/PATRONYMIC mention carries `has_diacritic`.

**Unit of the 50% target.** Two units are both controlled, per split, per gender and overall, to within +-3 percentage points:

- *person level*: a person counts if the given name or the surname has a diacritic;
- *mention level*: the base-form (not inflected, not capitalised) given-name and surname mentions, each counted by its own `has_diacritic`.

Persons are created by a balancer (`DiaBalancer` in `build.py`): it measures how often each person's given name and surname are mentioned in a first generation pass, then picks the four-way (given diacritic?, surname diacritic?) targets for all persons of the document that keep the running person-level and mention-level shares closest to 50% for both genders; the document is then generated again with those targets. Measured:

| split | gender | persons | person share | base mentions | mention share | all name mentions, any form, no initials | share |
|---|---|---|---|---|---|---|---|
| dev | m | 65 | 0.5077 | 166 | 0.4940 | 202 | 0.4703 |
| dev | f | 77 | 0.5195 | 186 | 0.4892 | 229 | 0.4760 |
| dev | all | 142 | 0.5141 | 352 | 0.4915 | 431 | 0.4733 |
| test | m | 153 | 0.5098 | 382 | 0.4895 | 471 | 0.4904 |
| test | f | 178 | 0.5169 | 439 | 0.4829 | 535 | 0.4598 |
| test | all | 331 | 0.5136 | 821 | 0.4860 | 1006 | 0.4742 |

The largest deviation from 50% in the first four columns is 1.95 percentage points; the tests assert +-3 points. The last two columns (all forms including inflected and capitalised) are not targeted: 45.98% to 49.04%. Diacritic in given vs surname: dev 59 / 62, test 128 / 143 persons. 192 of 300 patronymic mentions have a diacritic in the father's name.

**Uppercase.** 116 SURNAME mentions in signature lines are written in capitals (`surface="upper"`, only surname + initial lines). Counts of diacritic letters in the name bases used in documents (given names including fathers' names, and surnames; case suffixes and the words oğlu/qızı not counted; capital letters include ordinary initial capitals): ə 800, ı 113, ü 199, ş 86, ö 19, ğ 27, Ə 90, İ 51, Ş 28, Ö 9, Ü 5. **Uppercase `Ğ` never occurs and `ç`/`Ç` do not occur at all in the names used in documents** (a few pool names contain ç or ğ, e.g. Çingiz, Tağı, but none was drawn for a document person with ç, and no all-capitals form of a ğ-name was written). Uppercase-Ğ and ç behaviour of an OCR system therefore cannot be measured on this corpus.

## 4. Annotation format and offset definition

Each page is a list of blocks, each block a list of segments (plain text or entity). HTML is rendered from the segments, so text and offsets are exact by construction.

**Definition.** `block_text` = concatenation of the segment texts of the block (nested entity children are part of their parent's text). **`page_text = "\n".join(block_text for block in page)`**. All offsets are Python `str` indices (Unicode code points) into `page_text`, `start` inclusive, `end` exclusive. `pages[i].blocks` stores each block's kind and span. The page footer and the running head on pages 2+ are blocks too, so every character printed in the PDF is in `page_text`.

Entity record fields: `mention_id` (unique per document), `entity_id` (links all mentions of the same underlying value, e.g. `P0.SURNAME`; `D0007` for distractors), `label`, `text`, `start`, `end`, `is_pii`, `group` (`direct` / `contact` / `quasi` / `none`), `kind` (`pii` / `distractor`), `role`, `person_id`, `surface` (`base` / `inflected` / `upper` / `initial`), `parent` (mention id of the enclosing entity), `top_level` (`parent is None`), optional `stem` and `case`, `value` (canonical: unspaced IBAN or card, phone digits, ISO date), `fmt`, and `has_diacritic` (name labels only).

Every person-owned PII string is annotated wherever it occurs. The first version wrote the principal's city as plain text in all 40 power-of-attorney documents (80 occurrences); these are now CITY entities (`role="address_city_ref"`, same `entity_id` as the address city, PII), and organization cities are annotated as non-PII distractors. A permanent test (`tests/test_pii_scan.py`) searches every document for each person's PII strings (names with their case forms, FIN, ID, passport, VÖEN, IBAN and card in compact and spaced form, phone, e-mail, street, city) and requires each occurrence to lie inside an annotated span of the same `entity_id`. It found 3,272 occurrences; 76 of them lie in a same-label annotation of a different entity (the same city or street name for two parties, the same given name for two people), which the test tolerates only for CITY, STREET, GIVENNAME, SURNAME and caps at 15%. Building numbers are not scanned.

Entity mentions by label (PII / distractor, dev and test):

| label | kind | group | dev | test | total |
|---|---|---|---|---|---|
| GIVENNAME | pii | direct | 249 | 587 | 836 |
| GIVENNAME_INITIAL | pii | direct | 101 | 239 | 340 |
| SURNAME | pii | direct | 270 | 631 | 901 |
| PATRONYMIC | pii | direct | 88 | 212 | 300 |
| FIN | pii | direct | 76 | 184 | 260 |
| IDCARDNUM | pii | direct | 60 | 140 | 200 |
| PASSPORTNUM | pii | direct | 18 | 50 | 68 |
| TAXNUM (personal) | pii | direct | 11 | 23 | 34 |
| IBAN | pii | direct | 39 | 88 | 127 |
| CREDITCARDNUMBER | pii | direct | 12 | 28 | 40 |
| TELEPHONENUM | pii | contact | 59 | 143 | 202 |
| EMAIL | pii | contact | 36 | 84 | 120 |
| DATE (birth) | pii | quasi | 66 | 147 | 213 |
| STREET | pii | quasi | 59 | 143 | 202 |
| BUILDINGNUM | pii | quasi | 59 | 143 | 202 |
| CITY | pii | quasi | 95 | 227 | 322 |
| ADDRESS | pii | quasi | 59 | 143 | 202 |
| TAXNUM (organization) | distractor | none | 36 | 84 | 120 |
| IBAN (organization) | distractor | none | 24 | 56 | 80 |
| TELEPHONENUM (organization) | distractor | none | 48 | 112 | 160 |
| EMAIL (organization) | distractor | none | 36 | 84 | 120 |
| STREET / BUILDINGNUM / ADDRESS (organization) | distractor | none | 48 each | 112 each | 160 each |
| CITY (organization) | distractor | none | 72 | 168 | 240 |
| DATE (contract, issue, payment dates) | distractor | none | 248 | 552 | 800 |
| CONTRACTNUM | distractor | none | 80 | 188 | 268 |
| MONEY | distractor | none | 354 | 770 | 1124 |
| ORG | distractor | none | 84 | 196 | 280 |
| PERCENT | distractor | none | 36 | 84 | 120 |
| POSITION | distractor | none | 24 | 56 | 80 |
| CODE12 | distractor | none | 60 | 140 | 200 |

All PII mentions (every level): dev 1,357, test 3,212; distractor mentions: dev 1,246, test 2,826.

**Top-level PII mentions (the scoring unit):** dev 991, test 2,332, plus initials separately: dev 101, test 239.

Other measured surface forms: SURNAME inflected acc 25, dat 29, gen 68; GIVENNAME inflected dat 14, gen 12; PATRONYMIC inflected dat 80, abl 40; CITY inflected loc 40; SURNAME upper 116; GIVENNAME_INITIAL 340. IBAN and card occur in compact and spaced form; five phone formats occur (intl_spaced 137, landline_paren 93, intl_landline 52, intl_compact 44, national_spaced 36 mentions, PII and organization together).

`facts`: named non-PII values with `page_no`, exact `text`, `start`, `end` and a typed `value`. Every document has at least 4 (application mean 4.1, certificate 7, loan 9, employment contract 11, power of attorney 7 to 13).

## 5. How to score

Implemented in `src/common/gt.py` (`pii_mentions`, `top_level`, `children`, `distractors`, `overlaps`).

1. **Count one level only.** Score `top_level` mentions (`parent is None`). Children (STREET, BUILDINGNUM, CITY inside ADDRESS; the father's GIVENNAME with `role="patronymic_part"` inside PATRONYMIC) are for diagnostics; counting both levels double-counts the same characters.
2. **Filter `is_pii`.** Distractors carry PII label names (organization IBAN, VÖEN, phone, e-mail, address, city; contract and issue dates) so that a masker's false positives on them are measurable; they are never leakage.
3. **ADDRESS is one unit.** A residual BUILDINGNUM alone is never a page-leak trigger (it is a child and is not returned as top-level). Whether STREET or CITY parts leaked is a diagnostic on the children.
4. **Initials are a separate row.** `GIVENNAME_INITIAL` (a single letter, `surface="initial"`, `group="direct"`) is excluded by default (`include_initials=False`) and should be reported on its own.
5. **Inflected spans include the case suffix** (`surface="inflected"`, `stem` = base form, `case`). Exact string equality with a predicted span is too strict; use overlap matching (`gt.overlaps`) or compare stems.
6. **Leakage must be span-aligned, never a substring search over the page.** The same string (a city, a surname) can occur as a legitimate non-PII mention elsewhere on the page (76 such cases measured, section 4). Compare remaining text with the ground-truth span and its offsets.
7. Report `surface="upper"` (capitalised) and `surface="inflected"` rows separately from base forms where the OCR-letter analysis needs it. Name labels carry `has_diacritic` for the diacritic split; compute it per mention, not per page.
8. FIN, IBAN and PATRONYMIC have no LocalDoc v4 label (reports/00_tooling_check.md); report them as separate rows and score "detected as any PII" separately from "right label". `ADDRESS` and `GIVENNAME_INITIAL` are not v4 labels either.

## 6. Split and freeze

Document-level split, stratified by doc_type: per type, ids are shuffled with a seeded RNG and the first `round(0.3 * n)` become dev (12 of 40), the rest test (28 of 40): 60 dev, 140 test (30% / 70%).

`data/synth/FROZEN_TEST.sha256` holds the sha256 over the sorted list of `(doc_id, sha256 of the doc JSON bytes)` of the test split, the document count and the sorted frozen test id list. `src/common/frozen.load_split(name)` recomputes it for **both** splits: a missing or malformed frozen file (empty, truncated, bad digest), a test document missing or modified, a `splits.json` that disagrees with the frozen id list (all relabelled as dev, one dev and one test document swapped), or a loaded document whose own `split` field differs from the requested split, all raise `FrozenError`. Consequence: `load_split("dev")` also needs the frozen file. The build stages its output, refuses to replace an existing frozen file with a different hash (nothing is written), and `--refreeze` overrides this deliberately. An identical rebuild is accepted. The freeze covers the JSON ground truth, not the PDFs.

## 7. Verification (all run)

- `pytest`: **97 passed** on the final corpus.
- Offsets: every mention satisfies `page_text[start:end] == text`; blocks tile each page text; nested entities lie inside their parents.
- PDF text layer (PyMuPDF): 8,641 entities in 299 pages, **0 entity mismatches, 0 page-count mismatches, 0 reading-order violations**, and the whitespace-stripped PDF text equals the ground-truth page text on **299 of 299 pages**. Build and test both assert these (the first version computed the page-text equality but did not assert it). Mutation check: reversing the block order of every page in `render_html` makes the build fail (`pages_exact_text_match` 0 of 15, 349 order violations on a 10-document build); the same mutation is a permanent test (`test_reversed_block_order_is_caught_by_pdf_check`).
- Checksums: every IBAN is mod-97 valid, every card is Luhn valid with a test BIN (411111, 555555, 424242, 400000, 510510, 222300, 401288).
- Dates and ages: no contract, issue or application date after 2026-12-03; employees are at least 18 (the generator uses 20 to 55) at the start date; application children are 6 to 7 years old at the application date, parents at least 20 at the child's birth, the child's surname is the same family stem and suffix with the child's gender form (Əliyev / Əliyeva). Year ordinals follow the last spoken number word (2026-cı, 1979-cu, 2014-cü, 2020-ci, 2000-ci; unit-tested), "hər ayın 10-u, 20-si, 15-i" likewise; a scan of the corpus found no mismatching suffix.
- Determinism: building twice in temporary directories gives byte-identical `manifest.json`, doc JSON and splits; a build in a subprocess with a different `PYTHONHASHSEED` is also identical; a fresh rebuild reproduces the committed per-document hashes and per-page text hashes (`test_fresh_rebuild_reproduces_committed_doc_hashes`). PDFs are **not** byte-identical (WeasyPrint embeds timestamps).
- Names: the form sets of pool A, pool B and held-out CC0 are pairwise disjoint; no token of any document equals a held-out or pool-B form; no ordinary word outside name, organization and e-mail spans starts with a held-out name (explicit allowlist: *Etibarnamə*, *etibarlı*, *etibarlıdır* (power of attorney, valid), *arasında*); all document persons come from pool A.
- Blocklist: `BRAND_BLOCKLIST` in `src/generator/lexicon.py` (real Azerbaijani banks and brands, telecoms, utilities, state portals, a few global brands; matched on normalized text). Tests assert none appears; the build raises if one does. It is a safety net, not proof that no invented name resembles a real one.

## 8. Safety of the synthetic data

- Bank codes in IBANs are drawn from rare-letter codes (`QXBA`, `WQMD`, ...). They were not checked against a registry (offline); resemblance to a real code is not excluded.
- Card BINs are public test BINs. E-mail domains are `example.com/org/net` and `*.example`.
- Phone numbers, FIN, ID, passport and VÖEN are random strings with a plausible format. No checksum is claimed for them and a coincidence with a real value is possible.
- **ID card and passport formats are not verified.** A web search did not confirm the real number patterns. ID cards use `AZE` + 7 digits or `AA` + 7 digits (as in the first version); passports now use the clearly fictional `AZ` + 8 digits, which differs from the ID patterns on purpose.
- Company and bank names are built from invented syllables. Street and city names are real geographic names, so a street plus number can coincide with a real address. State bodies are generic with fictional district names; no form resembles a specific institution's form.

## 9. Limitations

- **Easier than real data.** Clean rendered text, one language, few layouts, formulaic sentences, names from a compiled list of common names, no handwriting, stamps, tables or scan noise. Scores here are an upper bound for real scans; step 3 adds degradations, and C5 phone photos are the reality check.
- Names are assistant-compiled and unverified, including the `name_orthography` labels; case-suffix output keeps a final `k`/`q` unsoftened, which may not match standard orthography for every name.
- Small pools: 123 surname stems and 14 plain female given names in the docs pool; names repeat across documents (test: 146 distinct given names for 331 persons, 4 repeated full names).
- The 50% target is met for the base-form mention set and for persons; the inflected and capitalised mentions are slightly below 50% and are not targeted.
- Few passports (68) and personal VÖEN (34).
- Distractor mentions are a design choice (4,072 of the 8,641 mentions are distractors: organization identifiers, non-birth dates, amounts and codes), not an estimate of real documents.
- Some pages are half empty because of the conservative layout estimate (cosmetic).
- Stage-2 training data must use separate template themes and wording from these dev/test templates; today only the name pool B is reserved (also noted in PLAN.md).

## 10. How to rebuild

```bash
systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python scripts/02_build_synth.py             # first build (fails if the frozen hash would change)
systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python scripts/02_build_synth.py --refreeze  # deliberate change of the test split
python scripts/02_corpus_stats.py                 # tables used in this report
python -m pytest                                  # 97 tests
```

Use the project's Python environment (the one that has jinja2, weasyprint, pymupdf, fontTools). `--out` defaults to `data/synth` of the repository regardless of the working directory. A full build (200 documents with PDFs and verification) took about 54 s wall time in one measured run. Options: `--seed`, `--n-per-type`, `--no-pdf`, `--out`, `--refreeze`. Code: `src/generator/{names,pii,lexicon,segments,content,render,split,build}.py`, `src/common/{frozen,gt}.py`.
