# Comparison with other open PII models

2026-12-30. v8 against seven open models on OOG-test5, the final test set of this repository (1,044 texts, 392 of them
without personal data; [`17_oog_test5.md`](17_oog_test5.md)). v8 did not change after its final test. The comparison
code and the label mapping were fixed first, then each model was scored once.

## Method

- Every model is scored only on the label types it is meant to find, and v8 is scored on the same items. Percentages of
  different models therefore cover different items: compare each model with v8 in its own row, not with the other rows.
- An item is **leaked** when less than half of its characters are masked. The label a model gives does not matter.
- **Names** are given names, surnames and patronymics (2,126 items, the same for every model; initials are not included).
- **False masks**: share of the 392 texts without personal data in which something was masked. Labels outside our
  definition of personal data (organisation, URL, amount, job title and similar) are ignored.
- Intervals are 95% paired bootstrap intervals over texts (1,000 resamples).

## Results

| Model | Azerbaijani on its card | Types | Items | Its leak | v8 leak, same items | v8 minus model, points |
|---|---|---:|---:|---:|---:|---|
| [newmean-ai/pii-large](https://huggingface.co/newmean-ai/pii-large) | yes | 16 | 4,560 | 10.09% (460) | 1.82% (83) | −9.81 to −6.74 |
| [LocalDoc v4.1](https://huggingface.co/LocalDoc/pii-ner-azerbaijani-v4) | yes | 17 | 5,395 | 12.09% (652) | 1.85% (100) | −11.97 to −8.69 |
| [toghrultahirov/pii_mbert_az](https://huggingface.co/toghrultahirov/pii_mbert_az) | not stated | 4 | 2,598 | 18.75% (487) | 0.92% (24) | −20.01 to −15.55 |
| [urchade/gliner_multi_pii-v1](https://huggingface.co/urchade/gliner_multi_pii-v1) | no | 17 | 4,669 | 23.52% (1,098) | 1.80% (84) | −23.38 to −20.15 |
| [LocalDoc v3](https://huggingface.co/LocalDoc/pii-ner-azerbaijani-v3) | yes | 17 | 5,395 | 29.10% (1,570) | 1.85% (100) | −28.95 to −25.56 |
| [OpenMed/privacy-filter-multilingual-v2](https://huggingface.co/OpenMed/privacy-filter-multilingual-v2) | no | 16 | 5,259 | 34.57% (1,818) | 1.94% (102) | −34.24 to −31.00 |
| [openai/privacy-filter](https://huggingface.co/openai/privacy-filter) | no | 12 | 4,169 | 41.66% (1,737) | 1.99% (83) | −42.51 to −36.97 |

| Model | Names leaked | Texts with a false mask | v8 minus model, points |
|---|---:|---:|---|
| **v8** | **0.09%** (2) | **7.1%** (28) | |
| gliner_multi_pii-v1 | 5.41% (115) | 32.9% (129) | −30.86 to −20.75 |
| newmean pii-large | 8.33% (177) | 16.1% (63) | −13.11 to −4.99 |
| LocalDoc v4.1 | 10.35% (220) | 7.4% (29) | −3.83 to +3.29, no difference shown |
| pii_mbert_az | 18.77% (399) | 27.8% (109) | −25.94 to −15.65 |
| LocalDoc v3 | 21.45% (456) | 49.2% (193) | −47.62 to −36.57 |
| OpenMed v2 | 32.78% (697) | 74.7% (293) | −72.78 to −62.77 |
| openai/privacy-filter | 40.31% (857) | 15.3% (60) | −12.80 to −3.67 |

## On LocalDoc's own benchmark

[LocalDoc/pii_benchmark](https://huggingface.co/datasets/LocalDoc/pii_benchmark) was built by others and follows other
label rules: 7,887 messages, 6,867 items, 2,485 messages without personal data. All label types of the benchmark count here.

| | v8 | LocalDoc v4.1 | v8 minus LocalDoc, points |
|---|---:|---:|---|
| Leak | **1.57%** (108) | 8.20% (563) | −7.30 to −5.95 |
| Messages with a false mask | 17.3% (431) | **11.4%** (284) | +4.30 to +7.58 |
| F1, 15 labels | **0.915** | 0.907 | +0.001 to +0.015 |

v8 leaks less there but masks more clean messages, mostly codes taken for a tax number or a FIN. Earlier versions of our system were
measured on this benchmark during development, so it is not a fully unseen set for v8. The
280,499 last-stage training rows share no message and no 8-word sequence with it.

## Limits

- OOG-test5 was built for this project and follows our label rules, which can favour v8. Most texts are LLM-written, and
  the labels come from LLM annotators without a human check.
- The test texts are not released: publishing them would let them enter training data. `scripts/evaluate.py` scores v8 on
  your own labelled texts.
- Three of the models do not list Azerbaijani, so their numbers show how they transfer to it, not their general quality.
- Some multilingual models may not count a city on its own as personal data. The name columns avoid this.
- About 62% of v8's last-stage training rows come from LocalDoc's open dataset, on which LocalDoc v3 and v4 were also trained.

## Settings

| Model | Revision | Settings |
|---|---|---|
| LocalDoc v4.1 | `fab721cc76` | its own `pii_ner.py` |
| LocalDoc v3 | `8b193cb368` | lowercased input as documented, windows of 510 tokens |
| newmean pii-large | `1434be9ffb` | `model_q4.onnx`, windows of 254 tokens, overlap 64, no pattern layer. The default `model_q4e.onnx` did not load in our ONNX Runtime 1.30.0 |
| pii_mbert_az | `19ccbeb916` | windows of 510 tokens |
| gliner_multi_pii-v1 | `1fcf13e85f` | threshold 0.5, 13 label prompts, windows of 150 words |
| OpenMed v2 | `0d0c0430fa` | bfloat16, constrained BIOES decoding, no windows |
| openai/privacy-filter | `7ffa9a043d` | bfloat16, constrained BIOES decoding, no windows |
