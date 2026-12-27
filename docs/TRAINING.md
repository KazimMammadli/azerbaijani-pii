# How the current model was trained and checked

This page records how v8 was made: runs, compute, choices and the checks behind the reported numbers. Times come from
the training logs. Results are in [`reports/17_oog_test5.md`](../reports/17_oog_test5.md), data in
[`DATA_CARD.md`](../DATA_CARD.md).

## Training runs

The model starts from `microsoft/mdeberta-v3-base` and was trained in three stages, each continuing from the previous
one:

| Stage | Starts from | Rows | Epochs | Learning rate | Seed | Time on one Tesla T4 |
|---|---|---:|---:|---:|---:|---:|
| v7.1 | `mdeberta-v3-base` | 247,679 | 2 | 2e-5 | 43 | 6 h 36 min |
| v7.3 | v7.1 | 89,402 | 1 | 1e-5 | 42 | 1 h 21 min |
| **v8** | v7.3 | 280,499 | 1 | 1e-5 | 42 | 3 h 46 min |
| **Total** | | | | | | **11 h 43 min** |

These times include validation. They cover only the runs that led to the final model. All experiments since the first
version, including discarded models, used at least 77 hours of Kaggle notebook time (sum of the 18 completed training
logs that were kept; most notebooks had two T4 GPUs).

Settings shared by the three stages: batch size 8 with gradient accumulation 2, windows of up to 512 tokens, 32-bit
precision, AdamW with weight decay 0.01, linear schedule with 10% warm-up, gradient clipping at 1.0. Look-alike
Cyrillic letters inside Latin words are folded before tokenisation.

Command for one stage, with your own data in the format of [`gen2_format.md`](gen2_format.md):

```bash
AZPII_LABELSET=v6 python -m src.pii_train.train_token_cls \
  --model-name microsoft/mdeberta-v3-base --train-jsonl train.jsonl --val-jsonl val.jsonl --out-dir out \
  --lr 2e-5 --epochs 2 --batch-size 8 --grad-accum 2 --seed 43
```

## How v8 was chosen

1. **Policy first.** One written policy says for every label what is masked, where a span ends and which places are
   optional. Training labels were corrected and the development set was labelled under it.
2. **Development set.** 1,622 texts, 4,023 PII items, 656 texts without PII, labelled twice by independent LLM
   annotators (agreement F1 0.971). Errors were read only in part A; part B gave numbers only.
3. **Two learning rates** (1e-5 and 2e-5) were trained. 1e-5 leaked less on part A and was kept; the thresholds and
   rules were also set on part A.
4. **One look at part B**, against the previous system, a union of two models (v7.3).

| Development set | Leak, A | Clean texts masked, A | F1, A | Leak, B | Clean texts masked, B | F1, B |
|---|---:|---:|---:|---:|---:|---:|
| Two models (v7.3) | 1.62% | 11.5% | 0.861 | 2.56% | 7.3% | 0.860 |
| **One model (v8)** | 1.28% | 8.6% | 0.875 | 2.16% | 7.3% | 0.869 |

v8 was kept: it is at least as good as the two-model system on every measure in the table and needs one model instead
of two. A further round on 148,282 rows was no better on part A, so training stopped there.

## Checks

- **Test used once.** The final test set was built after v8 was fixed and scored once. Nothing was changed afterwards.
- **Overlap.** Test texts sharing an 8-word sequence with training, development or earlier test data were dropped.
- **Checksums.** Training inputs, model weights and test labels are pinned with SHA-256.
- **Same code, same output.** The rule layer in this repository gives the same masks on the test set as the development
  code that produced the numbers.
- **Labels.** Test labels were made by two independent LLM annotators; a third settled the differences.

To score a model on your own labelled texts with the same metrics, use `scripts/evaluate.py`.
