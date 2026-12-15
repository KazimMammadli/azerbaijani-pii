# gen2 Synthetic Data Format & Template Specification

This is the reference specification of the template and output format of the `gen2` generator. The name inputs it mentions are not distributed.

`src/gen2/` is a deterministic, text-level synthetic generator for Azerbaijani PII tagging (`GEN2_VERSION = "2.0.0"`). Every sample is derived from an integer seed via SHA-256 keyed streams (`derive_seed` / `rng_for`), with exact character offsets computed by concatenating `Piece` objects (`text[start:end] == span["text"]` by construction).

## 1. JSONL Output Schema

Each rendered document (`render_template`, `render_sample`, `generate_corpus`) is a JSON-serializable dictionary:

```json
{
  "doc_id": "gen2_train_00000",
  "family": "employment_contract",
  "split": "train",
  "text": "...",
  "spans": [
    {
      "start": 42,
      "end": 49,
      "label": "GIVENNAME",
      "text": "Rəşad",
      "neg": null,
      "mark": null
    }
  ],
  "initials": [
    {
      "start": 512,
      "end": 513,
      "label": "GIVENNAME_INITIAL",
      "text": "R"
    }
  ],
  "metadata": {
    "seed": 12345,
    "template_id": "emp_contract_train_formal",
    "layout": "formal",
    "pii_free": false,
    "label_initials": false,
    "org_address_pii": false,
    "hard_negatives": [
      {"start": 18, "end": 30, "neg": "doc_num", "text": "№ 1482/26"}
    ],
    "containers": [
      {"start": 210, "end": 258, "label": "ADDRESS", "text": "Bakı şəhəri, Nizami küçəsi 12, mənzil 4"}
    ]
  }
}
```

### Invariants

- **Exact alignment:** For every entry in `spans`, `initials`, `metadata.hard_negatives`, and `metadata.containers`, `text[start:end] == entry["text"]` (Python `str` / Unicode code-point indices, `start` inclusive, `end` exclusive).
- **Flat non-overlapping spans:** `spans` is sorted by `(start, end)` with `prev_end <= start` and `start < end`.
- **Hard negatives stay `O`:** Pieces with `label=None` and `neg != None` (e.g., `org_surname`, `org_addr`, `district`, `doc_num`, `money`, `percent`, `date`, `bic`, `mfo`, `masked_card`, `position`, `dept`, `law`, `qr_code`, `phrase`) are never emitted into `spans`; they are tracked in `metadata.hard_negatives` for error analysis.
- **Container markers:** `Piece("", mark="open:ADDRESS")` / `Piece("", mark="close:ADDRESS")` bracket natural-person addresses and are recorded in `metadata.containers` (never in `spans`).

## 2. Label Set (18 + 1)

Defined in `src/gen2/config.py`:

| Group | Labels | Notes |
|---|---|---|
| Names | `GIVENNAME`, `SURNAME`, `PATRONYMIC`, `GIVENNAME_INITIAL` | `GIVENNAME_INITIAL` is recorded in `initials` and exported to `spans` only when `label_initials=True` |
| Identifiers | `FIN`, `IDCARDNUM`, `PASSPORTNUM`, `TAXNUM`, `IBAN`, `BANKACCOUNT`, `CREDITCARDNUMBER`, `VEHICLEPLATE` | Checksums: IBAN mod-97, card Luhn; others follow format spec (unverified) |
| Contact | `TELEPHONENUM`, `EMAIL` | Mobile, landline, personal & org emails |
| Quasi-identifiers | `DATE`, `STREET`, `BUILDINGNUM`, `CITY`, `POSTCODE` | `DATE` is birth-date only; `CITY` includes `birthplace` |

Optional container label (metadata only): `ADDRESS` (`CONTAINER_LABELS`).

## 3. Annotation Policy (`POLICY`)

1. **Date (`POLICY["date"]`):** `DATE` is labelled **only** when it is a person's date of birth (`{p.birth}`). Contract, order, statement, issue, expiry, and payment dates (`{doc.date*}`) are distractors labelled `O` (`neg="date"`).
2. **Owner (`POLICY["owner"]` & `ORG_ADDRESS_PII = False`):**
   - Identifiers and contact values (`FIN`, `IDCARDNUM`, `PASSPORTNUM`, `TAXNUM`, `IBAN`, `BANKACCOUNT`, `CREDITCARDNUMBER`, `TELEPHONENUM`, `EMAIL`, `VEHICLEPLATE`) are labelled regardless of owner (both natural persons and organisations/banks).
   - Person names, birth dates, and address components (`STREET`, `BUILDINGNUM`, `CITY`, `POSTCODE`) are labelled **only** when they belong to a natural person. Organisation addresses (`{c.addr}`, `{b.addr}`) remain `O` (`neg="org_addr"`) unless `org_address_pii=True`.
3. **Initials (`POLICY["initials"]`):** Single-letter initials (`Ə.R. Məmmədov`, `F.Məmmədov`) are `O` by default (`label_initials=False`) and stored in `initials`; setting `label_initials=True` exports them to `spans` as `GIVENNAME_INITIAL`.
4. **Patronymic (`POLICY["patronymic"]`):** `PATRONYMIC` covers the full `Rəşid oğlu` / `Əli qızı` span including case suffix, or bare father's name under `{p.father}`.
5. **Address (`POLICY["address"]`):** `STREET` covers street name + type word (`Nizami küçəsi`); `BUILDINGNUM` covers building/house token (`12`, `12A`, `45/3`); apartment numbers (`mənzil ...`), district names (`Nərimanov rayonu`, `neg="district"`), and generic `şəhəri` tokens are `O`. `POSTCODE` includes the `AZ` prefix when formatted.
6. **Inflection (`POLICY["inflection"]`):** Spans include their Azerbaijani case suffix (`Əliyevə`, `Bakıda`, `Rəşid oğlunun`).
7. **Organisation & generic distractors (`POLICY["org"]`):** Organisation names (including surname-derived company names, `neg="org_surname"`), monetary amounts, contract/order/protocol numbers, job titles, law references, BICs, MFOs, and masked card numbers are `O`.

## 4. Template DSL & `{ent.field:mods}` Syntax

Templates (`src/gen2/template.py`) combine plain text, directives, and slots.

### Entity Declarations & Default Kinds

Entities can be declared in `Template(..., decl={...})` or inline via `[[decl ...]]`:

```text
[[decl p=person:m p2=person:f:fam=p c=org b=bank]]
```

- Kinds: `person` (optional `:m` / `:f` and `:fam=<ent>` to share surname stem), `org`, `bank`, `ie` (individual entrepreneur).
- Undeclared aliases infer kind by first character: `b*` -> `bank`, `c*`/`o*` -> `org`, anything else -> `person`.

### Slots: `{ent.field:mods}`

- **Person name forms:** `full`, `sf` (surname first), `sfp`, `fsp`, `ini`, `ini1`, `ini2`, `given`, `surname`, `patr`, `father`, `name` (random weighted form).
- **Person & Org PII fields:** `fin`, `id`, `passport`, `voen`, `iban`, `corr`, `acct`, `card`, `phone`, `phone2`, `mobile`, `landline`, `email`, `plate`, `birth` (person), `birthplace` (person), `addr`/`address`, `street`, `bldg`, `city`, `zip`, `district`, `apt`, `bankname` (person).
- **Org-only non-PII fields:** `name`, `word`, `bic`, `mfo`, `site`.
- **Built-in `doc` distractor namespace:** `{doc.date}`, `{doc.date2}`, `{doc.contract}`, `{doc.order}`, `{doc.refnum}`, `{doc.case}`, `{doc.policy}`, `{doc.invoice}`, `{doc.protocol}`, `{doc.money}`, `{doc.money2}`, `{doc.salary}`, `{doc.deposit}`, `{doc.premium}`, `{doc.percent}`, `{doc.term}`, `{doc.pos}`, `{doc.dept}`, `{doc.law}`, `{doc.qr}`, `{doc.schedule}`, `{doc.loan_purpose}`, `{doc.cert_purpose}`, `{doc.poa_scope}`, `{doc.app_subject}`, `{doc.item}`, `{doc.year}`, `{rep_i}`.

#### Modifiers (`mods`, comma-separated)

- **Case:** `nom`, `dat`, `gen`, `acc`, `loc`, `abl`.
- **Casing:** `up` (Azerbaijani uppercase), `low` (Azerbaijani lowercase), `nocaps` (disable random sample-level caps/lower/translit).
- **Transliteration:** `intl` / `ascii`, `ru` (note: transliteration suppresses Azerbaijani case inflection and forces nominative, rendering patronymic tails as `oglu` / `qizi`; random sample-level `translit_p` only fires on nominative slots so explicit template cases are preserved).
- **Format overrides:**
  - IBAN / card: `compact`, `group4`, `dash4`, `group2` (IBAN), `masked` (card distractor, `O`). `{b.corr}` generates a distinct correspondent IBAN (`Org.corr_iban`) separate from `{b.iban}`.
  - ID / passport / plate: `plain` (no spaces/hyphens).
  - Phone: `land`, `mob`, or style names in `values.PHONE_STYLES` / `values.LAND_STYLES`.
  - Dates (`birth` / `doc.date*`): `dot`, `slash`, `dash`, `iso`, `long`, `text`, `textcap`, `dot_il`, `short`.
  - Addresses: `p0`..`p13` to pin a specific `ADDR_PATTERNS` index.

### Control Directives

- `[[opt:PROB]] ... [[/opt]]` — include body with probability `PROB`.
- `[[if COND]] ... [[else]] ... [[/if]]` — conditional on `split == '...'`, `ent.gender == 'm'`, `p:0.5`, `has:ent`, `rep_i > 1`, `and`/`or`/`not`, or `ctx.vars` flags.
- `[[alt]] branch1 [[|]] branch2 [[/alt]]` — uniform random choice among branches.
- `[[rep:MIN..MAX:loc1,loc2]] ... [[/rep]]` — repeat block `N in [MIN, MAX]` times, advancing `ctx.scope`, setting 1-based `ctx.rep_i`, and creating fresh entities for `loc1, loc2` per iteration while keeping outer entities intact.
- `[[scope:loc1]] ... [[/scope]]` — single-iteration scoped block.
- Escaped braces: `{{` and `}}` render literal `{` and `}`.

## 5. Document Families (`src/gen2/families/`)

All 12 PII families plus `pii_free`:

- `employment_contract`, `loan_agreement`, `account_statement`, `payment_order`, `invoice`, `power_of_attorney`, `application`, `reference_letter`, `hr_order`, `rental_agreement`, `insurance_policy`, `filled_form`
- `pii_free` (0 PII spans, dense hard negatives; default 20% share in `generate_corpus`)

Layouts span `formal`, `form`, `table`, `prose`, `email`, `chat`, and `ocr_like`, covering all 6 Azerbaijani cases and `GIVENNAME_INITIAL`.

## 6. Noise & Augmentation (`src/gen2/noise.py`)

`apply_noise(sample, *, seed, profile="medium")` applies seeded non-mutating edits via `TextEdit(start, end, repl)` and recomputes all offsets in `spans`, `initials`, `metadata.hard_negatives`, and `metadata.containers`, verifying `text[s:e] == span["text"]` after every transform:

- `apply_homoglyphs`: 1:1 Cyrillic look-alike substitution (`values.HOMOGLYPH_TO_CYR`).
- `drop_diacritics`: 1:1 Azerbaijani diacritic removal (`ə->e`, `ı->i`, `İ->I`, `ğ->g`, `ş->s`, `ç->c`, `ö->o`, `ü->u`).
- `apply_confusion_noise`: character and multi-char (`m<->rn`, `cl->d`, digits/diacritics) OCR confusions.
- `apply_hyphenation`: line-end hyphenation (`-\n`) inside long words and identifiers.
- `apply_whitespace_artifacts`: extra spaces, line breaks, and dropped post-punctuation spaces.

## 7. Disjointness Guarantees

1. **Name pools (`src/gen2/namebank.py`):**
   - `NameBank` loads **only** Pool B (`"train2"` in `data/synth/name_pools.json` (not distributed)).
   - Pool A (`"docs"`) and held-out CC0 (`data/names/az_names_cc0.csv`, not distributed) inflected forms are placed in `bank.forbidden` and never sampled. Any Pool B atom whose native or transliterated (`intl`/`ru`) forms collide with `bank.forbidden` is dropped at load time. Static word lists (`STREET_WORDS`, `DISTRICTS`, `CITIES`, `POSITIONS`) are filtered against `bank.forbidden`.
   - Pool B atoms are split into `train` (85%) and `val` (15%, also used for `test`) with disjoint normalized inflected-form sets (`tr.forms & va.forms == set()`).
2. **Template disjointness (`src/gen2/render.py`):**
   - `train` and `val` templates live in `src/gen2/families/{contracts,banking,official,forms,pii_free}.py`, while `v2-test` (`split="test"`) templates live in `src/gen2/families/test_independent.py` (clean-room authored independently from the written spec).
   - Word 8-gram Jaccard (`max_template_jaccard` / `pooled_template_jaccard`) between `train`, `val`, and `test` templates is verified `<= 0.05` (both raw and slot-stripped) in `tests/test_gen2.py`.
