# PII Dev Model Selection Summary

- **Budget:** neutral chars <= `2.4%`, non-ID distractors <= `38.0%`
- **Winner:** `gliner-s42` (arm `G`, threshold `0.4`, val micro-F1 `0.9865`)

## Arm Summary (mean ± std across seeds)

| Arm | Variant | Seeds | v2-val F1 | v2-val-clean F1 | v2-val Names Rec | v2-val ID Rec | v2-val Neutral % |
|---|---|---:|---:|---:|---:|---:|---:|
| G | standalone | 3 | 0.986 ± 0.001 | 0.987 ± 0.0004 | 0.9943 | 0.9773 | 0.273 |
| G | with_r1np | 3 | 0.9295 ± 0.0012 | 0.9309 ± 0.0009 | 0.9943 | 0.9964 | 3.0464 |

## Per-Checkpoint Results

| Checkpoint | Arm | Thresh | In Budget | v2-val F1 | v2-val-clean F1 | +R1np F1 | Neutral % |
|---|---|---:|:---:|---:|---:|---:|---:|
| gliner-s42 | G | 0.4 | yes | 0.9865 | 0.9873 | 0.929 | 0.1606 |
| gliner-s44 | G | 0.4 | yes | 0.9867 | 0.9872 | 0.9308 | 0.3783 |
| gliner-s43 | G | 0.8 | yes | 0.9849 | 0.9865 | 0.9286 | 0.2802 |
