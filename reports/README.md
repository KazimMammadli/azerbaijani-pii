# Reports

Numbered in the order of the work. `00` to `04` are the early steps: tooling, the first synthetic corpus and a
comparison of existing Azerbaijani PII detectors, which motivated training an own model. `05` onwards cover that
model.

The reports are a dated lab record and keep the short codes used during the work:

| Code | Meaning |
|---|---|
| `v2` to `v5` | Training rounds. `v5` is the last round of the GLiNER system. The current system is `v8` (one mDeBERTa model), see `17_oog_test5.md`; reports up to `16` describe the earlier rounds. |
| `G5`, `G5_tuned` | The final fine-tuned GLiNER model; `_tuned` = with per-label thresholds. |
| `M5` | The final mDeBERTa token classifier (comparison baseline). |
| `PostProc` | The rule layer (`src/redact/postproc.py`). |
| `OOG`, `oog_dev` | The 36 real Azerbaijani texts (216 person names) used as the real-text test set, and its development counterpart. |
| `gen2/test` | 800 held-out synthetic documents. |
| `az-rag` | Internal codename of the parent project (retrieval over scanned documents). It is still visible in some Kaggle kernel and dataset names. |
| `az-ner` | An earlier private Azerbaijani NER project of the same author. Its checkpoint was one of the compared detectors in the `04` reports. It is not part of this repository. |

Paths under `data/` and `models/` that the reports cite but that are not in the repository are not distributed. This covers the training and test JSONL files, the real-text set, the name lists, manifests such as `05_oog_manifest.json`, model checkpoints and helper scripts such as `data/oog_dev/adjudicate.py`.

The project began with a study of PII leakage through OCR of scanned pages. Its code and reports are not part of this
repository; some rows of the `04` reports (conditions `C1` to `C4`) come from that study's OCR output. Some early
reports still refer to its tools (Tesseract, EasyOCR, `docangle`) and OCR conditions (`C1` to `C5s`).

| File | Content |
|---|---|
| `00_tooling_check.md` | Tooling check: existing PII model, name lists, benchmark |
| `01_corpus.md` | First synthetic corpus |
| `04_azner_dev.md`, `04_models_dev.md`, `04_name_origin_probe.md` | Early detector comparisons and a name-origin probe |
| `05_licences.md` | Licence reading of candidate base models |
| `05_model_choice_prereg.md`, `05b_full_label_prereg.md` | Pre-registrations: backbone choice; full-label tagger and gates |
| `05_oog_set.md` | OOG real-text set description |
| `05_own_model.md` | Second-round models (historical) |
| `06_oog_dev_guide.md`, `06_oog_dev_adjudication.md` | OOG-dev annotation guide and double annotation |
| `11_training_data.md` | Final training data: counts, name resources, checks |
| `12_final_evaluation.md` | Final evaluation of the GLiNER system, with disclosures |
| `16_oog_test2.md`, `16_oog_test2_manifest.json` | Real-text test set of person names |
| `17_oog_test5.md`, `17_oog_test5_manifest.json` | Final test of the current system (v8) |

Script stages in `scripts/`: `00_*` name fetch and merge; `02` synthetic corpus;
`05` detector comparisons, real-text set, name-origin probe; `06` real-text dev set and PII datasets; `07`-`08` v2
evaluation; `09`-`10` v2 and v3 training data; `11_*` v5 names, dataset build and acceptance check; `12` template and
dev evaluation; `13` final v5 evaluation; `14` ONNX export and benchmark; `15` strict-coverage re-score.
