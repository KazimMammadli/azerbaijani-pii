# OOG-dev annotation guide

OOG-dev is a real-text PII **validation** set (selection of thresholds, unions and the recall-first rule). It is
disjoint from the frozen OOG test set (`reports/05_oog_set.md`) and follows the same span conventions, so numbers on
the two sets are comparable.

Two annotators label every text independently (neither sees the other's labels or any model output). Every
disagreement is then resolved one by one by an adjudicator, who records the decision. Annotators return surface
strings, not offsets; `scripts/06_oog_dev_annotate.py` turns them into character offsets and checks them.

## What to label

| label | what | examples |
|---|---|---|
| GIVENNAME | a person's first name, with its case suffix | `Elvin`, `Elvinin`, `Leylaya` |
| SURNAME | a person's surname, with its case suffix | `Məmmədov`, `Əliyevanın`, `Smith` |
| PATRONYMIC | the whole "X oğlu / X qızı" span, with a case suffix on oğlu/qızı | `Rasim oğlu`, `Akif qızına` |
| GIVENNAME_INITIAL | one initial letter of a given name, the letter only (no dot) | the `İ` in `İ. Əliyev` |
| FIN | 7-character personal identification code | `5PSJDG0` |
| IDCARDNUM | identity card series+number | `AZE 12345678`, `AA 1234567` |
| PASSPORTNUM | passport number | `C01234567` |
| TAXNUM | a person's tax number (VÖEN of an individual) | |
| IBAN | IBAN | `AZ21NABZ...` |
| CREDITCARDNUMBER | payment card number | |
| TELEPHONENUM | a phone number | `+994 50 123 45 67`, `(012) 498 00 00` |
| EMAIL | an e-mail address | |

- Public figures (officials, athletes, artists) are persons: label their names. The set measures detection.
- Foreign persons' names are labelled the same way (`Donald Trump`: GIVENNAME + SURNAME).
- Names written in ALL CAPS, inside quotes, or as a byline are labelled.
- A name standing alone (only a first name, only a surname) is labelled.
- Patronymic initials (`A.R.`: the `R`) have no PII label: record as `DISTRACTOR_PATRONYMIC_INITIAL`.
- Organisation e-mail/phone (press office, hotline) is still labelled, with note `organisation_contact`.

## What is NOT PII (record as a distractor only when it is a useful trap)

`DISTRACTOR_<TYPE>`, never scored as PII:

- `DISTRACTOR_TOPONYM`: places, districts, villages, metro stations, streets, parks named after a person (`Nizami küçəsi`, `Nəriman Nərimanov metrostansiyası`, `Füzuli rayonu`).
- `DISTRACTOR_ORG`: organisations containing a person name (`Heydər Əliyev Mərkəzi`, `Azərsun`, `Nizami Gəncəvi adına Ədəbiyyat Muzeyi`).
- `DISTRACTOR_WORK`: titles of books, films, operas, awards named after a person (`"Leyli və Məcnun"`, `Heydər Əliyev ordeni`).
- `DISTRACTOR_COMMONWORD`: an ordinary word that is also a given name, used as a word (`azad`, `aydın`, `ümid`, `bahar` in lower case and in their word meaning).
- `DISTRACTOR_PRODUCT`, `DISTRACTOR_CODE` (document numbers, article numbers), `DISTRACTOR_MASKED_*` (`50*-***-**-12`).

Organisations, cities, countries and ordinary dates are not PII labels and are not recorded unless they are a
person-name trap as above.

## Flags

Every span: `uncertain` (true/false; if true, a one-line reason) and `is_placeholder` (blank or dummy value such
as `__________`, `XXXX`, `1234567`). Every text: `sensitive` (true if it is about crime, accident, death, illness,
victims, minors, sexual violence, suicide). Sensitive texts are dropped, not annotated further.

## Annotator output (per text)

```json
{"row": 12, "sensitive": false,
 "spans": [{"surface": "Elvinin", "occurrence": 1, "label": "GIVENNAME", "uncertain": false, "is_placeholder": false, "note": ""}]}
```

`surface` is copied exactly from the text; `occurrence` is which occurrence of that exact string it is (1 = first).
Every occurrence of a person name gets its own entry.
