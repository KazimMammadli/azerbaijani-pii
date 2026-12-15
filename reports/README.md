# Reports

Numbered in the order of the work. `00` to `04` are the early steps: tooling, the first synthetic corpus and a
comparison of existing Azerbaijani PII detectors, which motivated training an own model. `05` onwards cover that
model. Earlier model versions (v2 to v4) are superseded by v5 but kept as a record.

The project began with a study of PII leakage through OCR of scanned pages. Its code and reports are not part of this
repository; some rows of the `04` reports (conditions `C1` to `C4`) come from that study's OCR output.

| File | Content |
|---|---|
| `00_tooling_check.md` | Tooling check: existing PII model, name lists, benchmark |
| `01_corpus.md` | First synthetic corpus |
| `04_azner_dev.md`, `04_models_dev.md`, `04_name_origin_probe.md` | Early detector comparisons and a name-origin probe |
| `05_licences.md` | Licence reading of candidate base models |
| `05_model_choice_prereg.md`, `05b_full_label_prereg.md` | Pre-registrations: backbone choice; full-label tagger and gates |
| `05_oog_set.md` | OOG real-text set description |
| `05_own_model.md` | v2 models (historical, superseded by v5) |
| `06_oog_dev_guide.md`, `06_oog_dev_adjudication.md` | OOG-dev annotation guide and double annotation |
| `11_v5_data.md` | v5 training data: counts, name resources, checks |
| `12_v5_final_eval.md` | v5 final evaluation with disclosures |

Script stages in `scripts/`: `00_*` name fetch and a smoke test of an existing PII model; `02` synthetic corpus;
`05` detector comparisons, real-text set, name-origin probe; `06` real-text dev set and PII datasets; `07`-`08` v2
evaluation; `09`-`10` v2 and v3 training data; `11_*` v5 names, dataset build and acceptance check; `12` template and
dev evaluation; `13` final v5 evaluation; `14` ONNX export and benchmark; `15` strict-coverage re-score.
