# PII Dev Model Selection Summary

- **Budget:** neutral chars <= `2.4%`, non-ID distractors <= `38.0%`
- **Winner:** `l2-s43` (arm `L2`, threshold `0.8`, val micro-F1 `0.9775`)

## Arm Summary (mean ± std across seeds)

| Arm | Variant | Seeds | v2-val F1 | v2-val-clean F1 | v2-val Names Rec | v2-val ID Rec | v2-val Neutral % |
|---|---|---:|---:|---:|---:|---:|---:|
| L2 | standalone | 3 | 0.9755 ± 0.0018 | 0.9769 ± 0.0017 | 0.983 | 0.9732 | 0.0054 |
| L2 | with_r1np | 3 | 0.9217 ± 0.0022 | 0.9234 ± 0.0023 | 0.9831 | 0.9899 | 2.7787 |
| X | standalone | 3 | 0.9733 ± 0.0029 | 0.9745 ± 0.0023 | 0.9811 | 0.9709 | 0.0 |
| X | with_r1np | 3 | 0.9204 ± 0.0022 | 0.9221 ± 0.0016 | 0.9811 | 0.9921 | 2.7733 |

## Per-Checkpoint Results

| Checkpoint | Arm | Thresh | In Budget | v2-val F1 | v2-val-clean F1 | +R1np F1 | Neutral % |
|---|---|---:|:---:|---:|---:|---:|---:|
| l2-s43 | L2 | 0.8 | yes | 0.9775 | 0.9787 | 0.9235 | 0.0161 |
| xlmr-s42 | X | 0.8 | yes | 0.9758 | 0.9764 | 0.9226 | 0.0 |
| l2-s44 | L2 | 0.8 | yes | 0.975 | 0.9767 | 0.9222 | 0.0 |
| l2-s42 | L2 | 0.7 | yes | 0.974 | 0.9753 | 0.9193 | 0.0 |
| xlmr-s43 | X | 0.8 | yes | 0.9741 | 0.9751 | 0.9204 | 0.0 |
| xlmr-s44 | X | 0.8 | yes | 0.9701 | 0.972 | 0.9182 | 0.0 |
