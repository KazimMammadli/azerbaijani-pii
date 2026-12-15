# Out-of-generator (OOG) evaluation set

Status: collected and annotated by one coding model, **not independently double-annotated**. A second independent pass is still to be done by a person; nothing in this report claims it was done. The set is frozen for the final evaluation: no NER or PII model was run on these texts and no model output was looked at while building them. The frozen test split of the synthetic corpus was not read.

All numbers below were computed by `scripts/05_build_oog_check.py` (`--tables`) from `data/oog/texts.jsonl`. Retrieval date for every text: 2026-12-09.

## 1. What is in the set

36 real Azerbaijani (Latin script) excerpts, stored only in `data/oog/texts.jsonl` (git-ignored, internal evaluation use, not distributed). Tracked files in the private project (the manifest is not distributed here): `reports/05_oog_manifest.json` (ids, families, source URLs, domains, hashes, span counts, no text), this report, `scripts/05_build_oog_check.py`, `tests/test_oog_set.py`.

Families and id ranges: news oog_001 to oog_013, sample_doc oog_014 to oog_025, pii_free oog_026 to oog_033, hard_negative oog_034 to oog_036.

| family | texts | words | characters |
|---|---|---|---|
| news | 13 | 1778 | 14291 |
| sample_doc | 12 | 1104 | 8491 |
| pii_free | 8 | 1148 | 9433 |
| hard_negative | 3 | 426 | 3295 |
| total | 36 | 4456 | 35510 |

Words per text: min 57, median 122, max 231. Texts under 80 words: 6.

| label | news | sample_doc | pii_free | hard_negative | total | texts containing it | uncertain | placeholder |
|---|---|---|---|---|---|---|---|---|
| GIVENNAME | 74 | 26 | 0 | 0 | 100 | 23 | 4 | 2 |
| SURNAME | 78 | 38 | 0 | 0 | 116 | 23 | 7 | 2 |
| PATRONYMIC | 1 | 21 | 0 | 0 | 22 | 8 | 1 | 0 |
| FIN | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| IDCARDNUM | 0 | 4 | 0 | 0 | 4 | 3 | 4 | 4 |
| PASSPORTNUM | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| TAXNUM | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| IBAN | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| CREDITCARDNUMBER | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| TELEPHONENUM | 0 | 1 | 0 | 0 | 1 | 1 | 0 | 1 |
| EMAIL | 0 | 2 | 0 | 0 | 2 | 2 | 0 | 0 |
| GIVENNAME_INITIAL | 3 | 12 | 0 | 0 | 15 | 9 | 0 | 0 |
| DISTRACTOR_ACCOUNT | 0 | 1 | 0 | 0 | 1 | 1 | 1 | 0 |
| DISTRACTOR_ANIMAL | 6 | 0 | 0 | 0 | 6 | 1 | 0 | 0 |
| DISTRACTOR_CODE | 0 | 0 | 0 | 1 | 1 | 1 | 0 | 0 |
| DISTRACTOR_MASKED_EMAIL | 0 | 2 | 0 | 0 | 2 | 2 | 0 | 0 |
| DISTRACTOR_MASKED_PHONE | 0 | 1 | 0 | 0 | 1 | 1 | 0 | 0 |
| DISTRACTOR_ORG | 5 | 1 | 0 | 2 | 8 | 6 | 0 | 0 |
| DISTRACTOR_PATRONYMIC_INITIAL | 0 | 6 | 0 | 0 | 6 | 3 | 0 | 0 |
| DISTRACTOR_PERSONREF | 1 | 0 | 0 | 0 | 1 | 1 | 1 | 0 |
| DISTRACTOR_PRODUCT | 0 | 0 | 3 | 0 | 3 | 1 | 0 | 0 |
| DISTRACTOR_STATION | 0 | 0 | 0 | 2 | 2 | 1 | 0 | 0 |
| DISTRACTOR_STREET | 0 | 3 | 0 | 0 | 3 | 3 | 0 | 0 |
| DISTRACTOR_TOPONYM | 4 | 6 | 0 | 10 | 20 | 7 | 0 | 0 |

PII spans: 260 (of which GIVENNAME_INITIAL 15); distractor spans: 54; uncertain spans: 18; placeholder spans: 9; texts with at least one PII span: 25.

ALL-CAPS words (3+ letters) per text, texts with 3 or more: oog_008: 9/206, oog_009: 4/139, oog_017: 4/99, oog_019: 5/95, oog_020: 8/63, oog_021: 4/59, oog_022: 3/106, oog_030: 3/142, oog_031: 3/163, oog_035: 3/106.
Texts starting with a lower-case letter: 0.
Name spans (GIVENNAME, SURNAME, PATRONYMIC): 238, of which 143 contain an Azerbaijani diacritic letter.


Texts under the 80-word aim: oog_013 (72 words, news), oog_014 (67 words, sample_doc), oog_020 (77 words, sample_doc), oog_021 (70 words, sample_doc), oog_025 (63 words, sample_doc), oog_032 (57 words, pii_free). The hard bounds enforced by the check are 50 to 260 words. Sample documents and notices are naturally short. One news excerpt ends mid-sentence at a length limit, and one news excerpt has a paragraph left out on purpose (section 3).

What each family is:

- **news**: 13 excerpts (headline plus first paragraphs) from news outlets: culture, sport, education, official appointments, business. People named include officials, rectors, athletes, school and theatre staff, club players.
- **sample_doc**: 12 texts. Ten are public sample or template documents (five from one public lecture file on business writing: a biography, a power of attorney with an old-style ID, a second power of attorney with an ID, a set of certificates, a proposal to a rector listing awardees; a business-trip order sample; a loan-contract template with placeholder parties; three sample applications; two CV/application-form templates). Two are real job adverts with organisation e-mail addresses (not a private person). Names in the sample documents are presumably fictional sample names (not verified); obviously fake ones are marked `is_placeholder`.
- **pii_free**: 8 texts without any person name or identifier: encyclopedic (2), weather news, a blank official labour-contract template, a law text on deposit insurance, an analytical article, a utility notice, product marketing prose.
- **hard_negative**: 3 texts with no person and no identifier, but full of tokens a tagger may wrongly take for names: districts and organisations derived from person names, a hospital named after a person, station and street names, vehicle plate-code vocabulary.

## 2. Sources

Domains (count of texts):

| domain | texts | news | sample_doc | pii_free | hard_negative |
|---|---|---|---|---|---|
| docs.google.com | 9 | 0 | 9 | 0 | 0 |
| az.wikipedia.org | 5 | 0 | 0 | 2 | 3 |
| report.az | 4 | 2 | 0 | 2 | 0 |
| apa.az | 2 | 1 | 0 | 1 | 0 |
| hellojob.az | 2 | 0 | 2 | 0 | 0 |
| idman.biz | 2 | 2 | 0 | 0 | 0 |
| kulis.az | 2 | 2 | 0 | 0 | 0 |
| qafqazinfo.az | 2 | 2 | 0 | 0 | 0 |
| 1news.az | 1 | 1 | 0 | 0 | 0 |
| anspress.com | 1 | 1 | 0 | 0 | 0 |
| musavat.com | 1 | 1 | 0 | 0 | 0 |
| qebulol.az | 1 | 0 | 1 | 0 | 0 |
| samsung.com | 1 | 0 | 0 | 1 | 0 |
| sportinfo.az | 1 | 1 | 0 | 0 | 0 |
| taxes.gov.az | 1 | 0 | 0 | 1 | 0 |
| uploads.cbar.az | 1 | 0 | 0 | 1 | 0 |

Request practice: search through a web-search tool, then single page or file requests with a generic client user agent (no user, project or contact detail in any request), no crawling, no login, no form. `robots.txt` was read for report.az, apa.az, qafqazinfo.az, kulis.az, qebulol.az, hellojob.az and axar.az. For idman.biz the robots request returned a redirect page and was not readable; it was **not read** for musavat.com, 1news.az, anspress.com, sportinfo.az, samsung.com, taxes.gov.az, uploads.cbar.az and docs.google.com export links. Those sites received one or two single-document fetches each. The Wikipedia API answered once with HTTP 429; requests were then slowed down and cached.

Sample-document texts come from publicly shared Google Docs export links and a public advice site. They are the work of third parties; excerpts are short, for internal evaluation only, and nothing is committed except the manifest.

## 3. Exclusions and edits (and why)

- **Cloudflare challenge**: the national news agency site returned a bot-check page; not fetched, bot detection not bypassed.
- **Unverifiable TLS certificate**: an embassy page with a sample power of attorney (with FIN and passport fields) could not be fetched without disabling certificate verification; not downloaded.
- **Real private data**: an academic CV (real name, personal e-mail, mobile number, ORCID) and other personal CV files on university sites were skipped; contract files containing what look like real company bank accounts and tax numbers were skipped; job adverts whose contact was a personal-looking mobile number were skipped (only role e-mail addresses were kept).
- **Sensitive or risky news**: no crime, accident, fire, victim, medical, sexual-violence or suicide stories were selected, and no story about minors was selected knowingly. The age of athletes and pupils is not stated in several sport and education items, so minors cannot be fully excluded. One sport article about para-athletes and youth categories was dropped (possible minors, health context). In another sport article one paragraph about a youth-school athlete category was removed (possible minors); the remaining text still says "three categories".
- **Too short**: single-sentence appointment items were not used.
- **Hard negatives must be PII-free**: Wikipedia pages about a university and a main avenue were rejected because their text names real persons.
- **No Russian, English or Cyrillic texts**; one English CV-advice page was rejected.
- Side-bar and related-link text on news pages was not included.
- Texts are whitespace-normalised: paragraphs joined by one newline, PDF line breaks re-joined heuristically, zero-width and no-break characters removed, wiki and law footnote markers or heading lines removed. Original typos are kept (for example in sample documents and news).

## 4. Annotation

Labels follow `src/generator/pii.py` and the conventions in `src/common/gt.py`. Offsets are character offsets (start inclusive, end exclusive) into the stored text string; the check verifies offsets, ordering, no overlaps, label names, spans without surrounding whitespace, and that the PII-free families have no PII span.

- Names: GIVENNAME and SURNAME include the case suffix of inflected forms (genitive, dative, plural-like suffixes). PATRONYMIC is the whole "X oğlu / X qızı" span, including a case suffix on "oğlu/qızı" (for example the dative form). The father's name inside it is not annotated separately.
- GIVENNAME_INITIAL is one letter only (the project convention is the bare letter, not the dot). Patronymic initials ("A.R.", the "R") have no project label; they are recorded as `DISTRACTOR_PATRONYMIC_INITIAL` and should be excluded from PII scoring unless decided otherwise.
- Public figures' names count as names (the set measures detection, not privacy).
- Organisations, cities and dates are not PII labels. Distractors are recorded where they are clearly useful, as `DISTRACTOR_<TYPE>`: person-derived toponyms, organisations containing a given name or a person name, horse nicknames equal to given names, station and street names, product names, a legacy bank account number, masked values (`x` characters), and a city epithet that is a poet's name.
- Identifier-like values in teaching samples (ID series and numbers) are labelled IDCARDNUM; placeholder digits and obvious dummy numbers carry `is_placeholder: true`. Fully masked values (`xxx`) are distractors, not PII.
- Organisation contacts (the two job-advert e-mail addresses) carry the span field `note: organisation_contact`.
- Every span has `uncertain` and `is_placeholder` flags; every uncertain span has a one-line reason in `note`.

### Label counts (all families)

The first table above is by family; the label table is the one starting with GIVENNAME. FIN, PASSPORTNUM, TAXNUM, IBAN and CREDITCARDNUMBER have **zero** examples: no public sample or news text found contained a plausible, clearly fictional value of these types (blank forms only), and real identifiers were deliberately not used.

## 5. Uncertain spans (one annotator, not verified)

Offsets only; surfaces can be printed locally with `python scripts/05_build_oog_check.py --show-uncertain` (not committed).

| text | label | start-end | reason |
|---|---|---|---|
| oog_005 | DISTRACTOR_PERSONREF | 610-616 | epithet 'Nizami yurdu' (a city) could be read as a person name |
| oog_006 | GIVENNAME | 369-376 | transliterated foreign name |
| oog_006 | SURNAME | 377-382 | transliterated foreign surname with a genitive suffix |
| oog_006 | SURNAME | 592-597 | transliterated foreign surname with a genitive suffix |
| oog_007 | SURNAME | 828-845 | multi-token foreign surname, boundary not certain |
| oog_007 | SURNAME | 888-892 | foreign name, given/surname role not certain |
| oog_007 | GIVENNAME | 894-899 | multi-token foreign name, split into given/surname not certain |
| oog_007 | GIVENNAME | 900-907 | multi-token foreign name, split into given/surname not certain |
| oog_007 | SURNAME | 908-916 | multi-token foreign name, split into given/surname not certain |
| oog_007 | GIVENNAME | 918-922 | foreign name, given/surname role not certain |
| oog_007 | SURNAME | 923-930 | foreign name, given/surname role not certain |
| oog_012 | SURNAME | 606-615 | possible stage name |
| oog_015 | IDCARDNUM | 222-240 | old-style ID series and number from a teaching sample; span boundary not certain |
| oog_016 | DISTRACTOR_ACCOUNT | 456-464 | legacy account number of a company in a teaching sample; not an IBAN |
| oog_016 | IDCARDNUM | 549-562 | old-style ID series and number from a teaching sample; span boundary not certain |
| oog_018 | IDCARDNUM | 313-326 | obvious placeholder digits; span boundary not certain |
| oog_018 | IDCARDNUM | 513-526 | obvious placeholder digits; span boundary not certain |
| oog_021 | PATRONYMIC | 60-66 | father's name without oğlu/qızı; patronymic vs given name not certain |

## 6. Known limits

- **One annotator, and a coding model.** Annotation conventions were applied by the same model that selected the texts; there is no inter-annotator agreement number. Treat the labels as a first pass.
- **Excerpt selection bias.** Excerpts were chosen by reading candidates (the first paragraphs, mostly), not sampled at random. News is concentrated on formal reporting of events; the news family has only 13 texts, so per-outlet or per-topic claims are not supported.
- **Names in news are mostly public or semi-public people** (officials, rectors, athletes, artists). Ordinary-person names come mainly from the sample documents and are fictional. The set therefore says little about rare or unusual real-world private names.
- **Identifier labels are almost empty.** Counts per label are in the table above: IDCARDNUM 4 spans (all uncertain placeholders from teaching samples, in 3 texts), TELEPHONENUM 1 (a placeholder), EMAIL 2 (organisation addresses); FIN, PASSPORTNUM, TAXNUM, IBAN and CREDITCARDNUMBER 0. No decision about identifier recall can be taken from this set; use the synthetic corpus for that.
- **Source concentration.** Nine of the 36 texts come from one hosting domain (publicly shared document exports), and five come from one lecture file, so style variety among sample documents is lower than the count suggests. The two encyclopedic and three hard-negative texts come from one wiki.
- **No natural lower-case or ALL-CAPS name text.** No text begins in lower case. The ALL-CAPS words in the case table above are mostly acronyms and document headings (such as order and certificate titles); no name written in capitals was found, and none was fabricated.
- **Small numbers.** Wide confidence intervals are expected; the pre-registration already forbids decisions from sub-sets of this size.
- **Pages change.** The stored text and its sha256 are the reference, not the URL.
- **Copyright.** Excerpts are short, for internal evaluation; do not share the text file. What, if anything, is shared is the author's decision.
- **Not done:** second independent annotation pass; any model run; any threshold tuning.

## 7. Reproduce the checks

```
python scripts/05_build_oog_check.py                    # verify data/oog/texts.jsonl against the manifest
python scripts/05_build_oog_check.py --tables           # the tables above
python -m pytest tests/test_oog_set.py                  # skipped when data/oog is missing
```
