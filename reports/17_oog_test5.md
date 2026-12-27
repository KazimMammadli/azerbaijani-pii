# OOG-test5: final test of the single-model system (v8)

> The texts are not published. The set was scored once for v8, on 2026-12-27, after the model, thresholds and rules
> were fixed. It is spent: any later change to the system needs a fresh set.

## The set

1,044 Azerbaijani texts with 6,009 PII items; 392 texts contain no PII. Label counts and the checksum of the gold file
are in [`17_oog_test5_manifest.json`](17_oog_test5_manifest.json).

| Group | Texts | Source |
|---|---:|---|
| Chat | 416 | written by LLMs |
| Document | 284 | written by LLMs |
| Long document | 94 | written by LLMs |
| Real | 250 | web and Wikipedia paragraphs |

- Two LLMs from different families wrote the 794 texts on 32 topics. They were told neither the labelling policy nor
  the known errors of the system. The real paragraphs were sampled without looking at any model's output.
- Texts sharing an 8-word sequence with training, development or earlier test data were dropped (6 of 1,050).
- Two LLM annotators labelled every text independently (agreement F1 0.995); a third settled 31 disputed places.
  **No human checked the labels.**
- Places where the policy leaves the choice open are optional: they count neither as leaks nor as false masks.

## Metrics

- **Leak:** less than half of the item's non-space characters are masked.
- **Any character visible:** at least one non-space character of the item is not masked.
- **Clean texts masked:** share of the PII-free texts with at least one false mask.
- **F1:** strict, span and label, on the reported spans, not the mask. It covers 15 labels: ID cards and
  passports count as one label, initials as given
  names, and patronymics, IBANs, bank accounts and vehicle plates are left out.
- Intervals: 95%, bootstrap over texts, 1,000 resamples.

## Result

| Metric | v8 | 95% interval |
|---|---:|---|
| Leak | 1.95% (117/6,009) | 1.50–2.43% |
| Any character visible | 2.28% | 1.82–2.78% |
| Names leaked (incl. patronymics and initials) | 17 of 2,485 | |
| Clean texts masked | 7.1% (28/392) | 4.8–9.8% |
| Non-PII characters masked | 0.39% | 0.31–0.48% |
| F1 | 0.933 | 0.925–0.940 |

F1 uses a name list that is not in this repository to cut case suffixes off the reported spans; without it F1 is
0.932. The mask is the same either way.

| Group | Leak | Clean texts masked | F1 |
|---|---:|---:|---:|
| Chat | 4.88% (43/881) | 4.6% (8/175) | 0.903 |
| Document | 0.92% (21/2,291) | 8.3% (8/96) | 0.962 |
| Long document | 1.73% (39/2,257) | 12.5% (2/16) | 0.939 |
| Real | 2.41% (14/580) | 9.5% (10/105) | 0.851 |

| Label | Leaked | Label | Leaked | Label | Leaked |
|---|---:|---|---:|---|---:|
| `GIVENNAME` | 1/986 | `TIME` | 12/348 | `TAXNUM` | 0/103 |
| `SURNAME` | 1/908 | `STREET` | 2/246 | `IDCARDNUM` | 0/99 |
| `DATE` | 2/475 | `PATRONYMIC` | 0/232 | `IBAN` | 0/96 |
| `CITY` | 22/472 | `EMAIL` | 0/230 | `CREDITCARDNUMBER` | 2/68 |
| `BUILDINGNUM` | 36/410 | `AGE` | 4/158 | `PASSPORTNUM` | 0/60 |
| `GIVENNAME_INITIAL` | 15/359 | `FIN` | 0/129 | `BANKACCOUNT` | 1/50 |
| `TELEPHONENUM` | 0/352 | `POSTCODE` | 18/119 | `VEHICLEPLATE` | 1/109 |

## Limits

- Most texts are model-written, so the numbers may not carry over to every kind of real document.
- The labels follow this project's own policy, and annotators and writers come from the same two model families.
- Messages built around codes that look like PII (orders, tracking, products) are rarer here than in some uses. On such
  messages the system masks clean text more often than the 7.1% above.
