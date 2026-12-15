# Report 05: licence reading for the candidate base models of the Azerbaijani PII tagger

**Status:** a reading of public pages and files on **2026-12-09**. It is not legal advice and it is not a legal opinion. "Verdict" below means "what the public text appears to allow", nothing more. Before a public release, the final licence/attribution text should be checked by someone qualified, and any point marked *unclear* should be settled with the rights holder in writing.

**Goal being checked:** fine-tune a base model for an Azerbaijani PII tagger, use it commercially in production, and publish the fine-tuned weights under a permissive licence (Apache-2.0 or MIT).

**Method.** Everything was read with `curl` (generic user agent, public pages only, no login, no weights downloaded): Hugging Face model and dataset READMEs (`raw/main/README.md`), the Hub metadata (`/api/models/<id>`, `/api/datasets/<id>`), commit history (`/commits/main`) and the README at old commits, `config.json` files, GitHub `LICENSE` files, the GLiNER paper (arXiv 2311.08526), the CC BY 4.0 legal code, and the Wikimedia Terms of Use. One 1.5 KB byte range of `urchade/pile-mistral-v0.1/data.json` was read to see what the texts look like. Local files read: `~/Projects/az-ner/models/final/az-ner-xlmr/MODEL_CARD.md`, the azWikiNER `README.md`/`CITATION.bib`, and the az-ner and az-rag internal project notes and reports.

---

## 1. Verdict table

| # | Candidate | Metadata licence | README / LICENSE-file licence | Verdict |
|---|---|---|---|---|
| 1 | `FacebookAI/xlm-roberta-base` | MIT | README front matter MIT, no licence text in the body, no `LICENSE` file on the Hub; GitHub `facebookresearch/fairseq` `LICENSE` is MIT | **OK with attribution** |
| 2 | `microsoft/mdeberta-v3-base` | MIT | front matter MIT, no licence text in body, no `LICENSE` file on the Hub; GitHub `microsoft/DeBERTa` `LICENSE` is MIT | **OK with attribution** |
| 3 | `LocalDoc/mmBERT-small-en-az` | MIT | front matter MIT, no licence text in body, no `LICENSE` file; upstream `jhu-clsp/mmBERT` `LICENSE` is MIT | **OK with attribution** (one open point: Gemma 2 tokenizer, section 3.3) |
| 4 | `urchade/gliner_multi-v2.1` | Apache-2.0 | front matter Apache-2.0, README table says Apache-2.0 for v2.1; GitHub `urchade/GLiNER` `LICENSE` is Apache-2.0 | **OK with attribution**, **unclear** on the provenance of the training texts (Pile passages) |
| 5 | `LocalDoc/private_ner_azerbaijani_v2` | CC-BY-4.0 | same: end of README has a "CC BY 4.0 License - What It Allows" section | **OK with attribution** (CC BY credit; base is XLM-R, so the MIT notice too) |
| 6 | `LocalDoc/pii-ner-azerbaijani-v3` | **MIT** | **contradiction:** table row "License: MIT", but the README ends with a "CC BY 4.0 License - What It Allows" section | **OK with attribution** if both sets of notices are kept; **unclear** which licence the author means (section 2.1) |
| 7 | `LocalDoc/pii-ner-azerbaijani-v4` | CC-BY-NC-4.0 | README header says the same; no licence sentence in the body; model files include `pii_ner.py`, `lexicon.json`, `trim_rules*.json` with no separate licence | **Evaluation only** |
| 8 | `az-ner-xlmr` (own model, `~/Projects/az-ner/models/final/az-ner-xlmr`) | none (local model card has no licence field) | MODEL_CARD names data "azWikiNER 1.0.0 ... CC BY-SA 4.0"; azWikiNER README says CC BY-SA 4.0 but the Zenodo record says CC BY 4.0 | **Unclear** (share-alike data of conflicting provenance; section 2.2) |

Auxiliary items (not base models, but they decide the chain):

| Item | Metadata licence | Text / file | Verdict |
|---|---|---|---|
| `urchade/pile-mistral-v0.1` (GLiNER v2.1 training data) | apache-2.0 | README has only the front matter, no description, no source statement; texts are Pile passages | **Unclear** (labels: Apache chain; texts: unknown rights) |
| `LocalDoc/pii_ner_azerbaijani_extended` (data of v3 and v4) | cc-by-4.0, public, not gated | README ends with the CC BY 4.0 section; ~49K rows generated with GPT-4 | **OK with attribution**, one downstream question on the LLM terms |
| `LocalDoc/pii_ner_azerbaijani` (data of v2) | cc-by-4.0, public | synthetic, from `az-data-generator` (Apache-2.0) | **OK with attribution** |
| `LocalDoc/pii_benchmark` (v4 evaluation set) | **none declared** | README has no licence text | **Evaluation only, do not redistribute**; ask the author |
| `mistralai/Mistral-7B-Instruct-v0.2` (labeller of pile-mistral) | apache-2.0 | public, not gated | Apache-2.0, no output restriction in the licence |

---

## 2. Contradictions between sources

### 2.1 LocalDoc v3: MIT in metadata, CC BY 4.0 at the end of the README
- Front matter: `license: mit`. Model Details table: `License | MIT`. API tags: `license:mit`.
- The last section of the same README is titled "CC BY 4.0 License - What It Allows" and says "Use the model for any purpose, including commercial use ... Give appropriate credit". It ends with a link to the CC BY 4.0 deed.
- Commit history: the README was created on 2026-03-16 in two commits ("Update README.md" at 07:15 and 07:17); both revisions already contain the MIT front matter and the CC BY section. So this is not a later change of licence. It looks like the CC BY block was copied from the v2 README template (v2 is CC-BY-4.0 and has the identical block; the v3 block even says "the model" in the same words). I cannot tell which of the two is the intended one.
- No `LICENSE` file exists in the repository (`raw/main/LICENSE` returns "Entry not found").
- Practical reading: both licences are permissive and both allow commercial use and Apache-2.0 re-release. The CC BY text adds a credit duty that MIT does not (MIT requires the copyright notice and permission text instead). Following the stricter credit duty satisfies both. The cleaner route is a one-line email asking LocalDoc to state the licence.
- Same pattern in the same family: `mmBERT-small-en-az` has `license: mit` and no CC BY section; its model card names no copyright holder and has no `LICENSE` file.

### 2.2 azWikiNER: README says CC BY-SA 4.0, Zenodo metadata says CC BY 4.0
- `data/external/azwikiner/azwikiner-1.0.0/README.md` (local copy): "CC BY-SA 4.0. The underlying text comes from Wikipedia via WikiAnn and is therefore share-alike. The full license text is in LICENSE.txt."
- Zenodo record 22019336 (public API): `license: {"id": "cc-by-4.0"}`; file list: `README.md`, `requirements.txt`, `CITATION.bib`, `CHANGES.md`, `azwikiner-1.0.0.zip`.
- The local extracted copy contains no `LICENSE.txt`, although the README points to it.
- The README is the more careful statement and is the safer one to follow (Wikipedia text is itself share-alike: the Wikimedia Terms of Use, last edited 2026-10-25, say text is under CC BY-SA 4.0 and GFDL; older dumps are CC BY-SA 3.0 plus GFDL). The Zenodo field appears to be a metadata slip, but I cannot confirm that.

### 2.3 WikiANN (source of azWikiNER): conflicting licences, as already logged
Recorded on 2026-12-03 in `PLAN.md`/`docs/spec.md`: HF dataset card `unknown`, upstream repo `afshinrahimi/mmner` Apache-2.0, SEACrowd Apache-2.0, bgGLUE CC BY-SA 3.0. Re-checked today only for the HF card: `unimelb-nlp/wikiann` still shows `license:unknown`. The text is Wikipedia, so a share-alike reading cannot be ruled out whatever the label tool says.

### 2.4 GLiNER: card says nothing about the data, other sources say Mistral
- `urchade/pile-mistral-v0.1` README contains only `license: apache-2.0`. It names no generating model and no source corpus.
- The model README table lists v0/v1 (trained on the ChatGPT-labelled Pile-NER) as `cc-by-nc-4.0` and v2/v2.1 as `apache-2.0`. That is consistent with the author's move to Mistral-labelled data (the NC label follows the ChatGPT-generated data: `Universal-NER/Pile-NER-type` states "Attribution-NonCommercial 4.0 International" and "collected by prompting gpt-3.5-turbo-0301").
- Which LLM labelled `pile-mistral-v0.1` is not on the dataset card. Indirect evidence only: a public GitHub discussion (`urchade/GLiNER` #60, 2024-04-11) where the maintainer posts the generation script, whose default weights are `mistralai/Mistral-7B-Instruct-v0.2` (Apache-2.0 per its Hub metadata), and where a user says a LinkedIn post stated Mistral. A Hub discussion on the dataset (#2) points to the same GitHub thread. I did not find an authoritative statement and I did not read the LinkedIn post.
- The paper (arXiv 2311.08526) describes only the earlier Pile-NER data (50,000 Pile texts, labelled with ChatGPT).

### 2.5 An earlier note of ours is out of date
`reports/05b_full_label_prereg.md` lists `pii_ner_azerbaijani_extended` as "not found publicly (HF API 401)". Today `https://huggingface.co/api/datasets/LocalDoc/pii_ner_azerbaijani_extended` returns 200, `gated: false`, `private: false`, licence `cc-by-4.0`, 530,913 rows, with the "Validated annotations" revision dated 2026-09-26. It can be listed as a usable (attribution-bound) training source.

### 2.6 v3 and v4 do not use the same version of the dataset
v4's README says the annotations v3 was trained on are under dataset tag `v1`; the current `main` is the revised version. Licence is the same (cc-by-4.0) on both, so this does not change the licence, only which data would be reproduced.

---

## 3. Per-candidate detail

### 3.1 `FacebookAI/xlm-roberta-base` — OK with attribution
| Field | Finding |
|---|---|
| Metadata licence | `mit`; not gated |
| README / LICENSE | front matter `license: mit`; body has no licence sentence; no `LICENSE` file on the Hub. `facebookresearch/fairseq` `LICENSE`: MIT, "Copyright (c) Facebook, Inc. and its affiliates." |
| Training data | "2.5TB of filtered CommonCrawl data containing 100 languages" (README). The CC-100 corpus page (`data.statmt.org/cc-100`) says the data is generated with CC-Net and "No claims of intellectual property are made on the work of preparation of the corpus." HF `statmt/cc100` metadata: `license:unknown`. |
| Base chain | none (pretrained from scratch) |
| Fine-tuning | allowed (MIT) |
| Releasing fine-tuned weights under Apache-2.0 | allowed; the MIT notice must travel with the weights (see section 6) |
| Not determined | rights in the underlying web text (the usual position for every web-pretrained encoder; nobody grants it in the card) |

### 3.2 `microsoft/mdeberta-v3-base` — OK with attribution
| Field | Finding |
|---|---|
| Metadata licence | `mit`; not gated |
| README / LICENSE | front matter MIT; no licence sentence in the body; no Hub `LICENSE`. `microsoft/DeBERTa` `LICENSE`: MIT, "Copyright (c) Microsoft Corporation." |
| Training data | "trained with CC100 multilingual data" (2.5T), same corpus as XLM-R |
| Base chain | none |
| Fine-tuning / Apache-2.0 release | allowed; keep the MIT notice |
| Side note, not a licence point | the README language list and the API `language` list do not include `az`, unlike XLM-R |

### 3.3 `LocalDoc/mmBERT-small-en-az` — OK with attribution, one open point
| Field | Finding |
|---|---|
| Metadata licence | `mit`; base_model tag `jhu-clsp/mmBERT-small` (finetune); not gated |
| README / LICENSE | front matter MIT; body has no licence sentence; no `LICENSE` file; no copyright holder named. Upstream `jhu-clsp/mmBERT` GitHub `LICENSE`: MIT, "Copyright (c) 2026 JHU-CLSP". |
| What it is | a vocabulary-truncated copy of `jhu-clsp/mmBERT-small` (256,000 -> 71,751 tokens; transformer layers unchanged, embeddings sliced). It is therefore a modified copy of an MIT model; the card cites the mmBERT paper (arXiv 2509.06888) |
| Training data (of the parent) | Hub tags: `jhu-clsp/mmbert-pretrain-p1-fineweb2-langs`, `-p2-fineweb2-remaining`, `-p3-others`, `-midtraining`, `-decay`, all labelled `mit` on the Hub. README: "Filtered DCLM (English), FineWeb2 (multilingual), FineWeb2-HQ ..., Wikipedia (MegaWika), code repositories (StarCoder, ProLong), academic papers (ArXiv, PeS2o), and community discussions (StackExchange)." HF `HuggingFaceFW/fineweb-2`: `odc-by`. Mixed upstream licences (Wikipedia and StackExchange text are share-alike; code and papers vary) sit behind an "mit" dataset label; I did not trace them one by one. |
| Open point | the README architecture table says "Tokenizer: Gemma 2". Whether Google's Gemma terms apply to a reused Gemma tokenizer vocabulary was **not determined** (I did not find any statement of it in the mmBERT or LocalDoc cards, and I did not read the Gemma terms at the time of writing). |
| Fine-tuning / Apache-2.0 release | allowed under MIT; keep the JHU-CLSP MIT notice (the LocalDoc card does not carry one, so take it from the upstream repo) |

### 3.4 `urchade/gliner_multi-v2.1` (+ `urchade/pile-mistral-v0.1`) — OK with attribution, provenance unclear
| Field | Finding |
|---|---|
| Metadata licence | `apache-2.0`; dataset tag `urchade/pile-mistral-v0.1`; not gated; files `model.safetensors`, `pytorch_model.bin` |
| README / LICENSE | Apache-2.0 in front matter; the version table lists v2.1 (incl. multi) as `apache-2.0`; GitHub `urchade/GLiNER` `LICENSE`: Apache License 2.0 (API `spdx_id` Apache-2.0). No `LICENSE` file on the model page. |
| Base chain | `gliner_config.json`: `"model_name": "microsoft/mdeberta-v3-base"` (MIT, see 3.2) |
| Training data | `urchade/pile-mistral-v0.1`: Hub licence Apache-2.0, public, files `README.md` (front matter only) and `data.json` (41.9 MB, tokenised text plus entity annotations). First bytes show a news-style English article, i.e. Pile passages. Labels: Mistral-labelled (see 2.4); script default `Mistral-7B-Instruct-v0.2`, Apache-2.0. Open Hub discussions on the dataset ask about the construction (#2) and the format (#1, #3); the dataset card gives no answer. |
| Obligations for fine-tuning | Apache-2.0: keep the licence and NOTICE for the parts you reuse, mark modified files, no trademark use |
| Releasing under Apache-2.0 | allowed, same licence family. Note the model class is GLiNER (needs the `gliner` library; its licence is Apache-2.0) |
| Not determined | (a) the licence and consent status of the source passages in the Pile (the Pile mixes web, books, code and papers; Apache-2.0 on the annotation file does not grant rights in the texts); (b) whether the passages are the same 50,000 texts as `Pile-NER-type` (that dataset's labels are CC BY-NC and ChatGPT-made; the texts themselves are Pile in either case); (c) the exact Mistral model and prompt, beyond the GitHub script. The dataset card should be treated as incomplete. |

### 3.5 `LocalDoc/private_ner_azerbaijani_v2` — OK with attribution
| Field | Finding |
|---|---|
| Metadata licence | `cc-by-4.0`; `base_model: FacebookAI/xlm-roberta-base` (finetune); dataset `LocalDoc/pii_ner_azerbaijani`; `new_version: LocalDoc/pii-ner-azerbaijani-v3`; not gated |
| README / LICENSE | "CC BY 4.0 License - What It Allows" at the end: use for any purpose including commercial, share, adapt; must "Give appropriate credit ... (e.g., name, link to the license, and indicate if changes were made)"; no endorsement; no extra restrictions. No `LICENSE` file. Consistent with the metadata. |
| Training data | `LocalDoc/pii_ner_azerbaijani`: cc-by-4.0, public, 120,634 rows, "synthetically generated" with `az-data-generator` (GitHub repo licence Apache-2.0). Where the generator's name/surname lists come from was not checked. |
| Base chain | XLM-R (MIT, Facebook) |
| Fine-tuning / Apache-2.0 release | Allowed. CC BY 4.0 section 3 (read from the legal code): keep creator identification, copyright notice, licence and disclaimer notices, a link to the material, state that you modified it, and the licence URI; "the Adapter's License You apply must not prevent recipients of the Adapted Material from complying with this Public License" (Apache-2.0 does not). "No downstream restrictions" (section 2) means you cannot add restrictions on the CC BY material itself. Plus the MIT notice for XLM-R. |
| Not determined | whether weights count as copyrightable "Licensed Material" at all (a legal question I did not research); the dataset card says labels were validated only in the later `extended` version, not for this one |

### 3.6 `LocalDoc/pii-ner-azerbaijani-v3` — OK with attribution, licence text self-contradictory
| Field | Finding |
|---|---|
| Metadata licence | `mit`; `base_model: LocalDoc/mmBERT-small-en-az` (finetune); dataset `LocalDoc/pii_ner_azerbaijani_extended`; not gated |
| README / LICENSE | table "License | MIT"; final section "CC BY 4.0 License - What It Allows" (contradiction, section 2.1). No `LICENSE` file. |
| Training data | `LocalDoc/pii_ner_azerbaijani_extended` (530K rows): ~481K template rows (original plus 3 transliterations, from the synthetic generator), ~25K "LLM-generated PII", ~15K LLM hard negatives, ~10K LLM mixed. The dataset card says the LLM data was "Generated using GPT-4 with az-data-generator". Dataset licence cc-by-4.0. The model was trained on the `v1` annotations. |
| Base chain | v3 -> `LocalDoc/mmBERT-small-en-az` (MIT) -> `jhu-clsp/mmBERT-small` (MIT; Gemma 2 tokenizer, see 3.3) |
| Fine-tuning / Apache-2.0 release | allowed under either reading; keep the MIT notices (LocalDoc if you take MIT, JHU-CLSP upstream) and also the CC BY credit to be safe |
| Not determined | which licence LocalDoc intends; whether OpenAI's terms for GPT-4 output place any condition on the downstream use of the generated rows (I did not read the OpenAI terms at the time of writing; LocalDoc as the generating party is the one bound by them, and the dataset is published as CC BY 4.0) |
| Quality note (not licence) | v4's card reports v3 "as documented" at strict F1 0.640 on `LocalDoc/pii_benchmark` against 0.851 for v4; v3 needs lowercase input |

### 3.7 `LocalDoc/pii-ner-azerbaijani-v4` — evaluation only
| Field | Finding |
|---|---|
| Metadata licence | `cc-by-nc-4.0`; `base_model: LocalDoc/mmBERT-small-en-az`; dataset `pii_ner_azerbaijani_extended`; not gated |
| README / LICENSE | header `license: cc-by-nc-4.0`; no licence sentence in the body (so no contradiction, but also no extra explanation); no `LICENSE` file |
| Training data | extended dataset (cc-by-4.0, current validated version) plus the author's augmentations (lowercase copies, 60K city-replaced copies, 30% partial transliteration). Checkpoint selection used one half of `LocalDoc/pii_benchmark` (no licence declared, section 1) |
| Note | the NC term is set by LocalDoc on the weights although the base (MIT) and the data (CC BY) are not NC. `lexicon.json` and `trim_rules*.json` in the repo carry no separate licence and no stated source. |
| Use | evaluation baseline only. Do not fine-tune from it, distil from it, use its predictions as training labels, or ship it or its post-processing in a product. Whether NC covers its outputs is not stated; the earlier note in `reports/00_tooling_check.md` (do not use its outputs as training labels for the Apache-2.0 model) is the safe reading and stays. |

### 3.8 `az-ner-xlmr` (own model) — unclear
Read from `MODEL_CARD.md`, `README.md` and the azWikiNER files.
| Field | Finding |
|---|---|
| Licence of the model | not stated (the card has no licence field) |
| Base chain | `xlm-roberta-base` (MIT) |
| Training data | azWikiNER 1.0.0 (16,740 sentences, "CC BY-SA 4.0" per the card and the dataset README; Zenodo metadata says CC BY 4.0, section 2.2); built by correcting the Azerbaijani portion of WikiANN (WikiANN licence conflicting, section 2.3) whose text is Wikipedia (CC BY-SA 4.0 / CC BY-SA 3.0 plus GFDL per the Wikimedia Terms of Use); GPE/FAC/TIME etc. layers in azWikiNER were added by zero-shot tagging with the DeepPavlov OntoNotes model (not checked: that model's licence and the OntoNotes data behind it); plus 3,000 entity-free negative sentences from `az_negatives_pool.jsonl`, which the notes describe as LLM-built with 2-5% noise (generator, prompt, and terms not recorded in the files I read). |
| Obligations | CC BY-SA requires attribution and, for Adapted Material, the same licence. Whether a trained tagger is "Adapted Material" of the training corpus is unsettled and I did not resolve it. |
| Existing project position | `docs/spec.md` accepts that sharing BERT/XLM-R trained on Wikipedia under Apache/MIT is common practice and says to state the source and the conflict in the model card. That is a risk decision, not a licence grant. |
| Verdict | unclear. It cannot be called clean for an Apache-2.0 release without either a decision to accept the share-alike risk, or retraining the head on data with clean licences (the synthetic generator data in the plan is such a route). |

---

## 4. What the chain implies

**(a) Fine-tuning.** Of the public models, every one except v4 can be fine-tuned and used commercially. The licences that bite are attribution licences (MIT notice, CC BY credit), not restrictions. v4 cannot. The az-ner checkpoint carries the share-alike question of its data.

**(b) Releasing fine-tuned weights as Apache-2.0.**
- From an MIT base (XLM-R, mDeBERTa, mmBERT): yes. MIT has no copyleft; the duty is to keep the copyright and permission notice with "all copies or substantial portions".
- From an Apache-2.0 base (GLiNER): yes, with the Apache duties (licence copy, NOTICE, mark changes). The training-text provenance stays open (3.4).
- From a CC BY 4.0 model (v2, v3 if read as CC BY): yes if the credit/change notices are kept and no extra restriction is put on that material. The Apache NOTICE file is a natural place for the credit.
- From a share-alike source (az-ner via azWikiNER/WikiANN): not shown to be safe; flagged.
- From a NC source (v4): no.
- Data you train on (not only the base) also counts: `pii_ner_azerbaijani_extended` and `pii_ner_azerbaijani` bring CC BY credit duties even if the base is MIT.

---

## 5. Recommendation order (cleanest first)

1. **`xlm-roberta-base`** — MIT in metadata and in the upstream repository, no contradiction found, no derived-data question beyond the CC-100 web pretraining. Includes Azerbaijani in its language list. Duty: MIT notice.
2. **`microsoft/mdeberta-v3-base`** — same licence picture as 1 (MIT, Microsoft). Duty: MIT notice. Its card does not list Azerbaijani.
3. **`LocalDoc/mmBERT-small-en-az`** — MIT all the way up (LocalDoc card, upstream repo, upstream datasets labelled MIT). Open point: the Gemma 2 tokenizer. Duty: MIT notices (LocalDoc has none; use the JHU-CLSP one).
4. **`urchade/gliner_multi-v2.1`** — Apache-2.0 on model, repo, data, and (by script) labeller, with mDeBERTa MIT backbone. Open point: rights in the Pile passages and an undocumented data card. Duty: Apache notices.
5. **`LocalDoc/private_ner_azerbaijani_v2`** — CC BY 4.0 stated consistently in three places, XLM-R base, CC BY synthetic data. Duty: CC BY credit + MIT notice. Weaker model than v3/v4 by the cards' own numbers, but the clean copy of the LocalDoc family.
6. **`LocalDoc/pii-ner-azerbaijani-v3`** — usable, but the licence text contradicts itself (2.1). Ask LocalDoc to confirm in writing; until then comply with both.
7. **`az-ner-xlmr`** — unclear (share-alike and conflicting WikiANN / azWikiNER licences; undocumented negatives and zero-shot labeller). Fine as an internal experiment; not recommended as the base of a published Apache-2.0 model without a decision.
8. **`LocalDoc/pii-ner-azerbaijani-v4`** and **`LocalDoc/pii_benchmark`** — evaluation only (NC weights; benchmark has no licence).

Training data from LocalDoc (`pii_ner_azerbaijani_extended`, `pii_ner_azerbaijani`) is attribution-bound (CC BY 4.0) and independent of which encoder is picked.

---

## 6. Attribution text the release would need

Put the following in a `NOTICE` file next to the weights, and repeat the short form in the model card. Include only the blocks for the components that were actually used.

**A. If the base is `xlm-roberta-base` (MIT):**
```
This model was fine-tuned from XLM-RoBERTa base (FacebookAI/xlm-roberta-base),
which is distributed under the MIT License.
Copyright (c) Facebook, Inc. and its affiliates.
Source: https://huggingface.co/FacebookAI/xlm-roberta-base
Reference: Conneau et al., "Unsupervised Cross-lingual Representation Learning
at Scale", arXiv:1911.02116.
Permission notice (MIT License): Permission is hereby granted, free of charge,
to any person obtaining a copy of this software and associated documentation
files (the "Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish, distribute,
sublicense, and/or sell copies of the Software, and to permit persons to whom
the Software is furnished to do so, subject to the following conditions: The
above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS
IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE
AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

**B. If the base is `microsoft/mdeberta-v3-base` (MIT):** same block with "mDeBERTa-v3 base (microsoft/mdeberta-v3-base)", "Copyright (c) Microsoft Corporation.", source `https://huggingface.co/microsoft/mdeberta-v3-base`, reference He et al., arXiv:2111.09543.

**C. If the base is `LocalDoc/mmBERT-small-en-az` or LocalDoc v3 under MIT:** two MIT blocks (same wording as A):
```
Derived from mmBERT-small-en-az by LocalDoc (https://huggingface.co/LocalDoc/mmBERT-small-en-az, MIT),
a vocabulary-truncated version of mmBERT-small by JHU-CLSP
(https://huggingface.co/jhu-clsp/mmBERT-small, MIT, Copyright (c) 2026 JHU-CLSP).
Reference: Marone et al., "mmBERT: A Modern Multilingual Encoder with Annealed
Language Learning", arXiv:2509.06888.
```

**D. If the base is GLiNER `urchade/gliner_multi-v2.1` (Apache-2.0):**
```
This model is a fine-tuned derivative of GLiNER (urchade/gliner_multi-v2.1),
Copyright the GLiNER authors, licensed under the Apache License, Version 2.0
(https://www.apache.org/licenses/LICENSE-2.0). Changes were made: fine-tuned on
<our data>, <label set>, <date>. Backbone: microsoft/mdeberta-v3-base (MIT,
Copyright (c) Microsoft Corporation). Reference: Zaratiana, Tomeh, Holat,
Charnois, "GLiNER: Generalist Model for Named Entity Recognition using
Bidirectional Transformer", arXiv:2311.08526.
```
(plus the Apache-2.0 licence text file, and the model's own NOTICE if the upstream repository provides one; none was found on the model page.)

**E. If LocalDoc v2/v3 (as CC BY 4.0) or the LocalDoc datasets were used (CC BY 4.0 credit):**
```
Contains material from "PII NER Azerbaijani v2/v3" (LocalDoc,
https://huggingface.co/LocalDoc/<model>) and/or the dataset "PII NER Azerbaijani
Extended" (LocalDoc, https://huggingface.co/datasets/LocalDoc/pii_ner_azerbaijani_extended),
licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
Changes: fine-tuned on <our data> with <label set>; <what else was changed>.
Licensor listed on the source page: LocalDoc. This notice does not imply
endorsement by the licensor.
```
If the training data is the dataset, name it and its revision (tag or commit). If the LocalDoc dataset contributes GPT-4-generated rows, say so in the data section of the card as the source page does.

**F. If anything share-alike (azWikiNER) were used**, additionally: the dataset citation (Ibiyev & Novak, "Using Zero-Shot Transfer to Initialize azWikiNER", TSD 2021, doi:10.1007/978-3-030-83527-9_26; dataset DOI 10.5281/zenodo.22019336), the CC BY-SA 4.0 notice, a note that the underlying text is from Wikipedia via WikiANN, and the statement of the licence conflict. Whether this is enough for an Apache-2.0 release is *unclear* (section 3.8).

**Short form for the model card (all routes):** "Base model: <name> (<licence>, <holder>). Training data: <names, licences>. See NOTICE for full attribution. This model is released under Apache-2.0; it is a reading of upstream licences, not legal advice."

---

## 7. What I could not determine

1. **Pile passage rights** (GLiNER chain): the licence of the texts inside `pile-mistral-v0.1`, and whether they are the same texts as the CC BY-NC `Pile-NER-type` dataset.
2. **Which Mistral model labelled `pile-mistral-v0.1`**: only an indirect GitHub script default (Mistral-7B-Instruct-v0.2) and a second-hand LinkedIn reference were found; the dataset card is silent.
3. **Gemma 2 tokenizer** in mmBERT: whether Gemma terms apply to the reused vocabulary; not stated by the mmBERT or LocalDoc cards, and I did not read the Gemma terms.
4. **Upstream licences of mmBERT's pretraining corpora** (mixed sources behind an "mit" Hub label), and of the CommonCrawl text under XLM-R/mDeBERTa. These are usual for encoders but not granted by the cards.
5. **LocalDoc v3 intended licence** (MIT vs CC BY 4.0), no `LICENSE` file, no contact answer.
6. **OpenAI terms for the GPT-4-generated rows** in the LocalDoc extended dataset: not read; effect on a downstream user unknown.
7. **Where `az-data-generator` gets its name, surname and street lists**: its repo is Apache-2.0, but the data sources were not checked.
8. **azWikiNER licence**: CC BY-SA 4.0 (README) vs CC BY 4.0 (Zenodo metadata); `LICENSE.txt` is referenced in the README but is not in the local copy or in the Zenodo file list. Also not checked: the DeepPavlov OntoNotes tagger and OntoNotes data behind the GPE/TIME layers, and the generator behind `az_negatives_pool.jsonl`.
9. **Whether model weights are covered by CC BY, CC BY-SA, or MIT as copyright subject matter at all**, and whether a model trained on share-alike text is "Adapted Material". Not researched; legal question.
10. **`LocalDoc/pii_benchmark`** has no licence at all; permission would have to come from LocalDoc.
11. **mDeBERTa and XLM-R `LICENSE` files on the Hub**: none; the MIT text was read from the upstream GitHub repositories, not from the model pages.
