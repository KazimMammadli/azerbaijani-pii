"""Build the synthetic corpus: documents (JSON), PDFs, manifest, splits, frozen test hash."""
from __future__ import annotations

import hashlib
import itertools
import json
import re
import shutil
import tempfile
from pathlib import Path

import jinja2
import pymupdf
import weasyprint

from ..common import frozen
from . import content, lexicon, names, render
from .content import BUILDERS, DOC_TYPES, TYPE_CODE, Ctx, mention_weights
from .lexicon import BRAND_BLOCKLIST
from .segments import PAGE_TEXT_DEFINITION, Flattener
from .split import assign_splits, assign_templates, derive_seed, rng_for

ROOT = Path(__file__).resolve().parents[2]
GENERATOR_VERSION = "2.0"
DEFAULT_SEED = 20261203
CC0_PATH = ROOT / "data" / "names" / "az_names_cc0.csv"
DEFAULT_OUT = ROOT / "data" / "synth"
MAX_PAGES = 3


class FrozenExistsError(RuntimeError):
    pass


def dumps(obj, indent=None) -> str:
    if indent:
        return json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=indent) + "\n"
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"


_TOK = re.compile(r"[^\W\d_]+", re.U)


def text_hygiene(doc: dict, forbidden_forms: set[str]) -> list[str]:
    """Problems: a token equal to a held-out / pool-B inflected form, or a blocklisted brand."""
    probs = []
    block_single = {names.normalize(b) for b in BRAND_BLOCKLIST if " " not in b}
    block_multi = [names.normalize(b) for b in BRAND_BLOCKLIST if " " in b]
    for pg in doc["pages"]:
        toks = _TOK.findall(pg["text"])
        for t in toks:
            n = names.normalize(t)
            if n in forbidden_forms:
                probs.append(f"forbidden name form {t!r}")
            if n in block_single:
                probs.append(f"blocklisted token {t!r}")
        flat = " ".join(names.normalize(t) for t in toks)
        for m in block_multi:
            if m in flat:
                probs.append(f"blocklisted phrase {m!r}")
    return probs


class DiaBalancer:
    """Chooses diacritic targets (dia_given, dia_surname) per person so that, per split, the running share of
    diacritic names stays near 50% at PERSON level and at MENTION level (base given-name + surname mentions),
    for each gender and overall. Unit of the 50% target: see reports/01_corpus.md."""

    def __init__(self):
        self.c = {g: [0, 0, 0, 0] for g in ("m", "f")}  # persons, persons with diacritic, mentions, diacritic mentions

    @staticmethod
    def _share(a, b):
        return 0.5 if b == 0 else a / b

    def _cost(self, add):
        cost = 0.0
        tot = [0, 0, 0, 0]
        for g in ("m", "f"):
            n = [self.c[g][i] + add[g][i] for i in range(4)]
            cost += (self._share(n[1], n[0]) - 0.5) ** 2 + (self._share(n[3], n[2]) - 0.5) ** 2
            tot = [tot[i] + n[i] for i in range(4)]
        cost += (self._share(tot[1], tot[0]) - 0.5) ** 2 + (self._share(tot[3], tot[2]) - 0.5) ** 2
        return cost

    def choose(self, genders, weights, family_parent, rng):
        opts = []
        for i in range(len(genders)):
            opts.append([(False, None), (True, None)] if family_parent[i] is not None
                        else [(a, b) for a in (False, True) for b in (False, True)])
        scored = []
        for combo in itertools.product(*opts):
            pats = list(combo)
            for i, p in enumerate(pats):
                if family_parent[i] is not None:
                    pats[i] = (p[0], pats[family_parent[i]][1])
            add = {"m": [0, 0, 0, 0], "f": [0, 0, 0, 0]}
            for i, (dg, ds) in enumerate(pats):
                a = add[genders[i]]
                a[0] += 1
                a[1] += int(dg or ds)
                a[2] += weights[i][0] + weights[i][1]
                a[3] += weights[i][0] * dg + weights[i][1] * ds
            scored.append((self._cost(add), pats))
        best = min(c for c, _ in scored)
        near = [p for c, p in scored if c <= best + 2e-4]
        return rng.choice(near)

    def update(self, doc):
        gender = {p["person_id"]: p["gender"] for p in doc["persons"]}
        for p in doc["persons"]:
            a = self.c[p["gender"]]
            a[0] += 1
            a[1] += int(p["has_diacritic"])
        for pg in doc["pages"]:
            for e in pg["entities"]:
                if e["person_id"] and e["label"] in ("GIVENNAME", "SURNAME") and e["role"] in ("given", "surname") \
                        and e["surface"] == "base":
                    a = self.c[gender[e["person_id"]]]
                    a[2] += 1
                    a[3] += int(e["has_diacritic"])


def _run_builder(doc_type, ctx, tid):
    prof = render.full_profile(tid)
    units, head = BUILDERS[doc_type](ctx, prof)
    return units, head, prof


def make_doc(seed: int, doc_id: str, doc_type: str, tid: str, split: str, pools, balancer: DiaBalancer, forbid: set,
             forbidden_forms: set):
    """Return (doc dict, page blocks used for rendering). Two passes: the first measures mention counts per
    person, the balancer then fixes the diacritic targets, the second pass builds the final document."""
    def fresh(patterns):
        return Ctx(rng_for(seed, "doc", doc_id), pools, doc_id, doc_type, seed, patterns, forbid)

    c1 = fresh(None)
    units1, _, _ = _run_builder(doc_type, c1, tid)
    weights = mention_weights(units1, len(c1.persons))
    genders = [p.gender for p in c1.persons]
    fam = [p.family_parent for p in c1.persons]
    patterns = balancer.choose(genders, weights, fam, rng_for(seed, "balance-choice", doc_id))
    ctx = fresh(patterns)
    units, head, prof = _run_builder(doc_type, ctx, tid)
    assert mention_weights(units, len(ctx.persons)) == weights, doc_id
    page_blocks = render.paginate(units, head, prof)
    if len(page_blocks) > MAX_PAGES:
        raise RuntimeError(f"{doc_id} ({tid}) needs {len(page_blocks)} pages (> {MAX_PAGES})")
    fl = Flattener()
    pages, facts = [], {}
    for i, blks in enumerate(page_blocks, 1):
        text, ents, fcts, bspans = fl.page(blks, i)
        pages.append({"page_no": i, "text": text, "entities": ents, "blocks": bspans})
        for f in fcts:
            name = f.pop("name")
            if name in facts:
                raise RuntimeError(f"duplicate fact {name} in {doc_id}")
            facts[name] = f
    persons = []
    for p in ctx.persons:
        eids = sorted({e["entity_id"] for pg in pages for e in pg["entities"] if e["person_id"] == p.pid})
        persons.append({
            "person_id": p.pid, "role": p.role, "gender": p.gender, "given_name": p.given, "surname": p.surname,
            "surname_stem": p.stem, "surname_suffix_tag": p.tag, "father_name": p.father, "patronymic": p.patronymic,
            "has_diacritic": p.diacritic, "diacritic_in_given": p.dia_given, "diacritic_in_surname": p.dia_surname,
            "birth_date": "%04d-%02d-%02d" % p.birth, "family_parent": p.family_parent,
            "name_pool": "docs", "entity_ids": eids,
        })
    doc = {
        "doc_id": doc_id, "doc_type": doc_type, "template_id": tid, "split": split, "language": "az",
        "seed": {"global": seed, "doc": derive_seed(seed, "doc", doc_id)},
        "generator_version": GENERATOR_VERSION,
        "persons": persons, "orgs": [{"org_id": o["oid"], "name": o["name"]} for o in ctx.orgs],
        "pages": pages, "facts": facts,
    }
    if len(facts) < 4:
        raise RuntimeError(f"{doc_id} has only {len(facts)} facts")
    probs = text_hygiene(doc, forbidden_forms)
    if probs:
        raise RuntimeError(f"{doc_id}: {probs[:3]}")
    for p in ctx.persons:
        for n in (p.given, p.surname, p.father):
            if names.forms_of_word(n) & pools.heldout["forms"]:
                raise RuntimeError(f"{doc_id}: person name {n} collides with held-out CC0")
    balancer.update(doc)
    return doc, page_blocks


def build(out_dir: Path | str, seed: int = DEFAULT_SEED, n_per_type: int = 40, render_pdf: bool = True,
          refreeze: bool = False, cc0_path: Path | str = CC0_PATH, verbose: bool = False) -> dict:
    out_dir = Path(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.stage-", dir=out_dir.parent))
    try:
        manifest = _build_into(stage, seed, n_per_type, render_pdf, cc0_path, verbose)
        _install(stage, out_dir, manifest, refreeze)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return manifest


def _build_into(stage: Path, seed, n_per_type, render_pdf, cc0_path, verbose) -> dict:
    (stage / "docs").mkdir()
    if render_pdf:
        (stage / "pdf").mkdir()
    vocab = lexicon.static_vocabulary()
    pools = names.build_pools(cc0_path, vocab)
    forbid = pools.heldout["forms"] | pools.forms("docs") | pools.forms("train2")
    forbidden_forms = pools.heldout["forms"] | pools.forms("train2")
    ids_by_type = {dt: [f"{TYPE_CODE[dt]}-{i:03d}" for i in range(1, n_per_type + 1)] for dt in DOC_TYPES}
    splits = assign_splits(ids_by_type, seed)
    tmpl = assign_templates(ids_by_type, splits, seed, render.template_ids)
    balancers = {sp: DiaBalancer() for sp in ("dev", "test")}
    pdf_stats = {"docs_checked": 0, "pages_checked": 0, "entities_checked": 0, "entity_mismatches": 0,
                 "page_count_mismatches": 0, "pages_exact_text_match": 0, "order_violations": 0,
                 "mismatch_examples": []}
    entries, hashes = [], {}
    for dt in DOC_TYPES:
        for did in sorted(ids_by_type[dt]):
            sp = splits[did]
            doc, page_blocks = make_doc(seed, did, dt, tmpl[did], sp, pools, balancers[sp], forbid, forbidden_forms)
            path = stage / "docs" / f"{did}.json"
            path.write_text(dumps(doc), encoding="utf-8")
            hashes[did] = frozen.file_sha256(path)
            n_ent = sum(len(p["entities"]) for p in doc["pages"])
            entries.append({"doc_id": did, "doc_type": dt, "template_id": tmpl[did], "split": sp,
                            "n_pages": len(doc["pages"]), "n_entities": n_ent, "json_sha256": hashes[did],
                            "page_text_sha256": render.page_text_hashes(doc)})
            if render_pdf:
                html = render.render_html(did, dt, tmpl[did], page_blocks)
                n = render.write_pdf(html, stage / "pdf" / f"{did}.pdf")
                v = render.verify_pdf(stage / "pdf" / f"{did}.pdf", doc)
                pdf_stats["docs_checked"] += 1
                if not v["page_count_ok"]:
                    pdf_stats["page_count_mismatches"] += 1
                    pdf_stats["mismatch_examples"].append({"doc_id": did, "pages_in_pdf": n, "pages_in_json": len(doc["pages"])})
                else:
                    pdf_stats["pages_checked"] += v["pages"]
                    pdf_stats["entities_checked"] += v["entities"]
                    pdf_stats["entity_mismatches"] += len(v["entity_mismatches"])
                    pdf_stats["order_violations"] += v["order_violations"]
                    pdf_stats["pages_exact_text_match"] += v["pages_exact_text"]
                    pdf_stats["mismatch_examples"].extend(v["entity_mismatches"][:3])
            if verbose:
                print(did, tmpl[did], sp, len(doc["pages"]), "pages", flush=True)
    if render_pdf:
        pdf_stats["mismatch_examples"] = pdf_stats["mismatch_examples"][:10]
        pdf_stats["run"] = True
        if (pdf_stats["entity_mismatches"] or pdf_stats["page_count_mismatches"] or pdf_stats["order_violations"]
                or pdf_stats["pages_exact_text_match"] != pdf_stats["pages_checked"]):
            raise RuntimeError(f"PDF text-layer verification failed: {pdf_stats}")
    else:
        pdf_stats = {"run": False}
    (stage / "splits.json").write_text(dumps(dict(sorted(splits.items())), indent=1), encoding="utf-8")
    (stage / "name_pools.json").write_text(dumps(names.export_pools(pools), indent=1), encoding="utf-8")
    test_ids = sorted(d for d, s in splits.items() if s == "test")
    test_hash = frozen.split_hash(stage / "docs", test_ids)
    all_hash = hashlib.sha256("".join(f"{d}\t{hashes[d]}\n" for d in sorted(hashes)).encode()).hexdigest()
    manifest = {
        "generator_version": GENERATOR_VERSION, "seed": seed, "n_per_type": n_per_type,
        "page_text_definition": PAGE_TEXT_DEFINITION,
        "n_docs": len(entries), "n_pages": sum(e["n_pages"] for e in entries),
        "docs_sha256": all_hash, "frozen_test_sha256": test_hash, "n_test_docs": len(test_ids),
        "frozen_test_ids": test_ids,
        "docs": entries,
        "templates": render.template_hashes(), "fonts": render.font_report(),
        "name_pools_sha256": hashlib.sha256((stage / "name_pools.json").read_bytes()).hexdigest(),
        "heldout_cc0_sha256": hashlib.sha256(Path(cc0_path).read_bytes()).hexdigest(),
        "pdf_check": pdf_stats,
        "tooling": {"weasyprint": weasyprint.__version__, "pymupdf": pymupdf.__version__, "jinja2": jinja2.__version__},
    }
    (stage / "manifest.json").write_text(dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def _install(stage: Path, out_dir: Path, manifest: dict, refreeze: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        existing = frozen.read_frozen_digest(out_dir)
    except frozen.FrozenError:
        existing = "malformed" if not refreeze else None
    new = manifest["frozen_test_sha256"]
    if existing is not None and existing != new and not refreeze:
        raise FrozenExistsError(
            f"{frozen.FROZEN_NAME} exists with a different hash ({existing[:12]}... vs new {new[:12]}...). "
            "The test split would change. Re-run with --refreeze to overwrite it deliberately; nothing was written.")
    for sub in ("docs", "pdf"):
        tgt = out_dir / sub
        if tgt.exists():
            shutil.rmtree(tgt)
        if (stage / sub).exists():
            shutil.move(str(stage / sub), str(tgt))
    for f in ("splits.json", "name_pools.json", "manifest.json"):
        shutil.move(str(stage / f), str(out_dir / f))
    if existing != new:
        frozen.write_frozen(out_dir, new, manifest["frozen_test_ids"])
