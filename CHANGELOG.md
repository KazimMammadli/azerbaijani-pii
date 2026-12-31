# Changelog

## Unreleased

**Added**

- [Live demo](https://huggingface.co/spaces/kazimammad/azerbaijani-pii) of the current system on Hugging Face.
- [Model weights](https://huggingface.co/kazimammad/azerbaijani-pii-v8) of v8 under CC BY 4.0.
- Comparison with seven open PII models (`reports/18_model_comparison.md`).
- Leak under unusual spelling (lower case, capitals, ASCII letters, look-alikes, typos) in the README and model card.
- Sample of 30 labelled texts with the system's output (`data/sample/`) and the labelling rules (`docs/LABELLING.md`).

## 2.0.0 (2026-12-28)

**Added**

- The current system, v8: one mDeBERTa token classifier plus the rule layer (`load_v8`, `--v8`,
  `configs/pii_system_v8.json`). It replaces GLiNER + rule layer as the main system.
- Labels `TIME` and `AGE`; `DATE` now covers any calendar date, not only birth dates.
- Rules for streets, building numbers and cities, and context checks that keep order and tracking codes visible.
- `scripts/evaluate.py` scores a system on your own labelled texts.
- New demo video of v8 (`docs/demo/`).
- Final test report (`reports/17_oog_test5.md`) and training record (`docs/TRAINING.md`).

**Fixed**

- Overlapping spans are masked as their union. Before, the end of a lower-scoring span could stay visible.

**Changed**

- Code licence: Apache 2.0 (version 1.0.0 was under PolyForm Noncommercial 1.0.0).
- Names and places are masked up to the end of the word, including the case suffix (`mask_spans(whole_words=True)`).

**Removed**

- Three early development reports (`reports/04_*`), superseded by the later evaluations.

## 1.0.0 (2026-12-15)

- First release: synthetic-data generator, GLiNER training, rule layer and leakage evaluation.
