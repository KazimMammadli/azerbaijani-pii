# OOG-dev: collection, double annotation and adjudication

OOG-dev is a real-text PII validation set for system selection. The frozen OOG set (`reports/05_oog_set.md`) stays a one-time test. Guide: `reports/06_oog_dev_guide.md`. Manifest (no text): `reports/06_oog_dev_manifest.json` (not distributed). Texts: `data/oog_dev/texts.jsonl` (git-ignored, not distributed).

## Collection

- **Candidates.** 163 excerpts, 60 to 240 words each, retrieved on 2026-12-13 by `scripts/06_build_oog_dev.py`:
  - 54 news items from the RSS feeds of report.az, apa.az, az.trend.az, modern.az and kulis.az;
  - 55 random az.wikipedia articles;
  - 54 az.wikipedia pages about streets, metro stations, districts and parks.
- **Disjoint from OOG.** No URL is shared with the OOG manifest. Word 8-gram overlap with every OOG text is at most 5% for every candidate. The script printed only ids and numbers; no OOG text was read.
- **No sample documents.** Real public sample documents with filled-in names were not found in usable form. The pages found were writing advice, or contracts with redacted parties. This family is absent; see Known limits.

## Annotation

- Two annotators labelled all 163 texts independently with the same guide. Neither saw the other's labels or any model output.
- Both annotators are language models. No person annotated or reviewed the set.
- Agreement on PII spans (exact offsets and label):
  - annotator A 969 spans, annotator B 939, both 898;
  - pairwise F1 0.941;
  - 74 rows had at least one disagreement.

## Adjudication

The adjudicator is a third model pass. Decisions are encoded in `data/oog_dev/adjudicate.py` (not distributed).

- **Spans both annotators agree on** are kept as they are.
- **PII spans only one annotator gave** are rejected unless accepted one by one. 112 such items were reviewed by hand. The rules applied:
  - Names written in another script (Cyrillic, Arabic) or another language form (e.g. the English form in parentheses) are names.
  - Nobiliary particles (`von`, `fon`, `de`) are not part of the surname span. Arabic `ibn X` is labelled PATRONYMIC, by analogy with `X oğlu`.
  - Honorific titles (`Mirzə`, `Molla`, `Seyid`, `Şeyx`, `Hacı`) are not name spans. 3 agreed spans were removed by this rule.
  - A person's name inside a competition, building or epithet title is a distractor, not PII (e.g. `Nizami Gəncəviyə 100 məktub`, `Hacınskinin evi`, `Yorklu`).
  - The emergency short code `112` is not PII.
  - Historical names (`Anuş Təkin`, `Ələddin Təkiş`) are names. Which part is given name and which is surname does not matter for the label-agnostic leak metric.
- **Distractors** from annotator A are kept, plus any from annotator B that do not overlap a kept span. Distractors are never scored as PII.
- **Sensitive texts.** A text marked sensitive by either annotator (crime, accident, death, illness, minors) is dropped: 20 texts.
- **Reference trailers.** 10 Wikipedia texts were cut before their reference or link trailer (archive notes, URLs, Cyrillic-only citation lines). Spans in the removed part were dropped.
- **Re-filed families.** 70 Wikipedia texts collected as PII-free or hard negative turned out to name a person, usually the person a street is named after. They are re-filed as `wiki_mixed`.

## Result

| family | texts |
|---|---|
| news | 43 |
| wiki_mixed | 70 |
| pii_free | 17 |
| hard_negative | 13 |
| total | 143 |

Spans:
- PII: GIVENNAME 409, SURNAME 387, PATRONYMIC 18, GIVENNAME_INITIAL 15.
- Distractors: toponym 328, work 49, organisation 30, patronymic initial 8, product 3, common word 1.

No FIN, ID-card, passport, tax, IBAN, card, phone or e-mail value occurs. Structured identifiers are measured only on the synthetic test sets.

## Known limits

- Every label comes from language models; nobody checked them by hand.
- There are no sample or filled-in documents, so no structured identifiers in real text.
- The set is dominated by encyclopedic text. News is 43 texts.
- 30 texts contain no PII (pii_free 17, hard_negative 13). False positives on PII-free text are measured on about 30 texts.
