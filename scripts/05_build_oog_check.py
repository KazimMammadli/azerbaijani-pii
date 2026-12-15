"""Out-of-generator (OOG) evaluation set: manifest writer and integrity checker.

The OOG set is ~36 short real Azerbaijani texts (news, public sample documents, PII-free prose, hard negatives) annotated with
character-offset spans, the headline generalisation test of the own PII tagger (reports/05_model_choice_prereg.md, section 4).
The texts live ONLY in data/oog/texts.jsonl (git-ignored, internal evaluation use). What is tracked is the manifest
(reports/05_oog_manifest.json: ids, families, source URLs, hashes, span counts, NO text) and the report (reports/05_oog_set.md).

This script never runs a model. It only checks the file against its own manifest.

Usage
  python scripts/05_build_oog_check.py                       # verify data/oog/texts.jsonl against the manifest
  python scripts/05_build_oog_check.py --tables              # markdown count tables (every number in the report comes from here)
  python scripts/05_build_oog_check.py --show-uncertain      # uncertain spans WITH surface text (local use, do not commit the output)
  python scripts/05_build_oog_check.py --write-manifest --sources SOURCES.json
      SOURCES.json = {id: {"source_url": ..., "retrieval_date": "YYYY-MM-DD", "note": optional}}; writes the manifest.

Span format (texts.jsonl, one JSON object per line):
  {"id", "family", "text", "spans": [{"start", "end", "label", "uncertain", "is_placeholder", ["note"]}]}
  start inclusive, end exclusive, character offsets into `text`. Labels follow src/generator/pii.py LABELS plus
  DISTRACTOR_<TYPE> (never PII). PATRONYMIC covers the whole "X oğlu/qızı" span, inflected forms include the case suffix,
  GIVENNAME_INITIAL is the single letter only (as in src/generator/content.py), organisations/cities/dates are not PII labels.
"""
import argparse
import hashlib
import json
import sys
import unicodedata
from collections import Counter, OrderedDict
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "oog" / "texts.jsonl"
MANIFEST = ROOT / "reports" / "05_oog_manifest.json"

PII_LABELS = ("GIVENNAME", "SURNAME", "PATRONYMIC", "FIN", "IDCARDNUM", "PASSPORTNUM", "TAXNUM", "IBAN",
              "CREDITCARDNUMBER", "TELEPHONENUM", "EMAIL", "GIVENNAME_INITIAL")
FAMILIES = ("news", "sample_doc", "pii_free", "hard_negative")
MIN_WORDS, MAX_WORDS = 50, 260       # hard bounds enforced by the check
TARGET_MIN_WORDS = 80                # the collection aim; shorter texts are listed, not rejected
ZERO_WIDTH = ("​", "‌", "‍", "﻿", "\xa0")


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_texts(path: Path = DATA) -> list[dict]:
    items = []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            if line.strip():
                items.append(json.loads(line))
    return items


def label_ok(lab: str) -> bool:
    return lab in PII_LABELS or (lab.startswith("DISTRACTOR_") and len(lab) > len("DISTRACTOR_"))


def is_pii(lab: str) -> bool:
    return lab in PII_LABELS


def validate_texts(items: list[dict]) -> list[str]:
    """Structural checks of texts.jsonl. Returns a list of error strings (empty = ok)."""
    errs = []
    ids = [it.get("id") for it in items]
    if len(set(ids)) != len(ids):
        errs.append("duplicate ids")
    for it in items:
        i = it.get("id")
        for k in ("id", "family", "text", "spans"):
            if k not in it:
                errs.append(f"{i}: missing key {k}")
        if errs and any(e.startswith(f"{i}: missing") for e in errs):
            continue
        t = it["text"]
        if it["family"] not in FAMILIES:
            errs.append(f"{i}: bad family {it['family']}")
        if unicodedata.normalize("NFC", t) != t:
            errs.append(f"{i}: text is not NFC")
        if any(z in t for z in ZERO_WIDTH):
            errs.append(f"{i}: zero-width or no-break characters in text")
        nw = len(t.split())
        if not (MIN_WORDS <= nw <= MAX_WORDS):
            errs.append(f"{i}: {nw} words outside [{MIN_WORDS}, {MAX_WORDS}]")
        prev_end = 0
        spans = it["spans"]
        for j, s in enumerate(spans):
            tag = f"{i} span {j}"
            if not all(isinstance(s.get(k), int) for k in ("start", "end")):
                errs.append(f"{tag}: start/end not int")
                continue
            a, b = s["start"], s["end"]
            if not (0 <= a < b <= len(t)):
                errs.append(f"{tag}: offsets {a},{b} out of range (len {len(t)})")
                continue
            if a < prev_end:
                errs.append(f"{tag}: overlaps or is not sorted (start {a} < previous end {prev_end})")
            prev_end = max(prev_end, b)
            lab = s.get("label", "")
            if not label_ok(lab):
                errs.append(f"{tag}: invalid label {lab!r}")
            surf = t[a:b]
            if surf != surf.strip():
                errs.append(f"{tag}: span has leading/trailing whitespace")
            if lab == "GIVENNAME_INITIAL" and len(surf) != 1:
                errs.append(f"{tag}: initial must be one character, got {len(surf)}")
            if not isinstance(s.get("uncertain"), bool) or not isinstance(s.get("is_placeholder"), bool):
                errs.append(f"{tag}: uncertain/is_placeholder must be bool")
            if s.get("is_placeholder") and not is_pii(lab):
                errs.append(f"{tag}: is_placeholder on a non-PII label")
            if s.get("uncertain") and not s.get("note"):
                errs.append(f"{tag}: uncertain span without a note")
        if it["family"] in ("pii_free", "hard_negative"):
            bad = [s["label"] for s in spans if is_pii(s["label"])]
            if bad:
                errs.append(f"{i}: family {it['family']} must have no PII spans, found {sorted(set(bad))}")
    return errs


def text_stats(it: dict) -> dict:
    spans = it["spans"]
    counts = Counter(s["label"] for s in spans)
    return {
        "char_count": len(it["text"]),
        "word_count": len(it["text"].split()),
        "sha256": sha256_text(it["text"]),
        "span_counts": OrderedDict(sorted(counts.items())),
        "n_pii_spans": sum(v for k, v in counts.items() if is_pii(k)),
        "n_distractor_spans": sum(v for k, v in counts.items() if not is_pii(k)),
        "uncertain": sum(1 for s in spans if s["uncertain"]),
        "placeholder": sum(1 for s in spans if s["is_placeholder"]),
    }


def build_manifest(items: list[dict], sources: dict, file_sha: str) -> dict:
    texts = []
    for it in items:
        src = sources[it["id"]]
        url = src["source_url"]
        row = OrderedDict(id=it["id"], family=it["family"], source_url=url,
                          site_domain=urlparse(url).netloc.removeprefix("www."),
                          retrieval_date=src["retrieval_date"])
        row.update(text_stats(it))
        if src.get("note"):
            row["note"] = src["note"]
        texts.append(row)
    return OrderedDict(
        description="Out-of-generator (OOG) PII evaluation set: manifest only, no text content. Texts are in data/oog/texts.jsonl (git-ignored).",
        n_texts=len(items),
        texts_jsonl_sha256=file_sha,
        pii_labels=list(PII_LABELS),
        texts=texts,
    )


def check_manifest(items: list[dict], manifest: dict, file_sha: str) -> list[str]:
    errs = []
    if manifest.get("texts_jsonl_sha256") != file_sha:
        errs.append("texts.jsonl sha256 does not match the manifest")
    if manifest.get("n_texts") != len(items) or len(manifest.get("texts", [])) != len(items):
        errs.append("text count differs from the manifest")
    byid = {r["id"]: r for r in manifest.get("texts", [])}
    for it in items:
        r = byid.get(it["id"])
        if r is None:
            errs.append(f"{it['id']}: not in the manifest")
            continue
        st = text_stats(it)
        for k, v in st.items():
            got = r.get(k)
            if k == "span_counts":
                got = dict(got or {})
                v = dict(v)
            if got != v:
                errs.append(f"{it['id']}: manifest {k} = {got!r}, recomputed {v!r}")
        if r.get("family") != it["family"]:
            errs.append(f"{it['id']}: family differs from the manifest")
        for k in ("source_url", "site_domain", "retrieval_date"):
            if not r.get(k):
                errs.append(f"{it['id']}: manifest has no {k}")
    return errs


def tables(items: list[dict]) -> str:
    """Markdown tables, every number computed here."""
    out = []
    fam_n = Counter(it["family"] for it in items)
    fam_w = {f: sum(len(it["text"].split()) for it in items if it["family"] == f) for f in FAMILIES}
    fam_c = {f: sum(len(it["text"]) for it in items if it["family"] == f) for f in FAMILIES}
    out.append("| family | texts | words | characters |\n|---|---|---|---|")
    for f in FAMILIES:
        out.append(f"| {f} | {fam_n[f]} | {fam_w[f]} | {fam_c[f]} |")
    out.append(f"| total | {len(items)} | {sum(fam_w.values())} | {sum(fam_c.values())} |")
    allw = sorted(len(it["text"].split()) for it in items)
    out.append(f"\nWords per text: min {allw[0]}, median {allw[len(allw) // 2]}, max {allw[-1]}. "
               f"Texts under {TARGET_MIN_WORDS} words: {sum(1 for w in allw if w < TARGET_MIN_WORDS)}.\n")
    labels = sorted({s["label"] for it in items for s in it["spans"]}, key=lambda l: (not is_pii(l), l))
    labels = [l for l in PII_LABELS if True] + [l for l in labels if not is_pii(l)]
    out.append("| label | " + " | ".join(FAMILIES) + " | total | texts containing it | uncertain | placeholder |\n|---|" + "---|" * (len(FAMILIES) + 4))
    for lab in labels:
        per = [sum(1 for it in items if it["family"] == f for s in it["spans"] if s["label"] == lab) for f in FAMILIES]
        tot = sum(per)
        ntext = sum(1 for it in items if any(s["label"] == lab for s in it["spans"]))
        unc = sum(1 for it in items for s in it["spans"] if s["label"] == lab and s["uncertain"])
        ph = sum(1 for it in items for s in it["spans"] if s["label"] == lab and s["is_placeholder"])
        out.append(f"| {lab} | " + " | ".join(map(str, per)) + f" | {tot} | {ntext} | {unc} | {ph} |")
    pii = [s for it in items for s in it["spans"] if is_pii(s["label"])]
    out.append(f"\nPII spans: {len(pii)} (of which GIVENNAME_INITIAL {sum(1 for s in pii if s['label'] == 'GIVENNAME_INITIAL')}); "
               f"distractor spans: {sum(1 for it in items for s in it['spans'] if not is_pii(s['label']))}; "
               f"uncertain spans: {sum(1 for it in items for s in it['spans'] if s['uncertain'])}; "
               f"placeholder spans: {sum(1 for it in items for s in it['spans'] if s['is_placeholder'])}; "
               f"texts with at least one PII span: {sum(1 for it in items if any(is_pii(s['label']) for s in it['spans']))}.")
    # case mix (natural upper/lower-case share), letters only
    def upper_share(t):
        words = [w for w in t.replace("\n", " ").split() if sum(c.isalpha() for c in w) >= 3]
        up = [w for w in words if w.upper() == w and any(c.isalpha() for c in w)]
        return len(up), len(words)
    cap = [(it["id"], *upper_share(it["text"])) for it in items]
    heavy = [(i, u, n) for i, u, n in cap if u >= 3]
    out.append("\nALL-CAPS words (3+ letters) per text, texts with 3 or more: " +
               (", ".join(f"{i}: {u}/{n}" for i, u, n in heavy) or "none") + ".")
    low = [it["id"] for it in items if it["text"][:1].islower()]
    out.append(f"Texts starting with a lower-case letter: {len(low)}.")
    pn = [s for it in items for s in it["spans"] if s["label"] in ("GIVENNAME", "SURNAME", "PATRONYMIC")]
    out.append(f"Name spans (GIVENNAME, SURNAME, PATRONYMIC): {len(pn)}, of which {sum(1 for it in items for s in it['spans'] if s['label'] in ('GIVENNAME','SURNAME','PATRONYMIC') and any(ch in it['text'][s['start']:s['end']] for ch in 'əƏöÖüÜçÇşŞğĞıİ'))} contain an Azerbaijani diacritic letter.")
    return "\n".join(out)


def sources_table(manifest: dict) -> str:
    c = Counter(r["site_domain"] for r in manifest["texts"])
    fam = {}
    for r in manifest["texts"]:
        fam.setdefault(r["site_domain"], Counter())[r["family"]] += 1
    rows = ["| domain | texts | " + " | ".join(FAMILIES) + " |\n|---|---|" + "---|" * len(FAMILIES)]
    for d, n in sorted(c.items(), key=lambda kv: (-kv[1], kv[0])):
        rows.append(f"| {d} | {n} | " + " | ".join(str(fam[d][f]) for f in FAMILIES) + " |")
    return "\n".join(rows)


def uncertain_table(items: list[dict], with_surface: bool = False) -> str:
    rows = ["| text | label | start-end | reason |" + (" surface |" if with_surface else "") + "\n|---|---|---|---|" + ("---|" if with_surface else "")]
    for it in items:
        for s in it["spans"]:
            if s["uncertain"]:
                rows.append(f"| {it['id']} | {s['label']} | {s['start']}-{s['end']} | {s['note']} |" +
                            (f" {it['text'][s['start']:s['end']]} |" if with_surface else ""))
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--tables", action="store_true", help="print markdown count tables")
    ap.add_argument("--show-uncertain", action="store_true", help="print uncertain spans with their surface text (local use)")
    ap.add_argument("--write-manifest", action="store_true")
    ap.add_argument("--sources", type=Path)
    a = ap.parse_args()

    if not a.data.exists():
        print(f"{a.data} is missing (git-ignored data); nothing to check")
        return 0
    items = load_texts(a.data)
    errs = validate_texts(items)
    if errs:
        print("\n".join(errs))
        print(f"FAILED: {len(errs)} structural errors")
        return 1
    file_sha = sha256_file(a.data)

    if a.write_manifest:
        if not a.sources:
            ap.error("--write-manifest needs --sources")
        sources = json.loads(a.sources.read_text(encoding="utf-8"))
        missing = [it["id"] for it in items if it["id"] not in sources]
        if missing:
            ap.error(f"no source entry for {missing}")
        man = build_manifest(items, sources, file_sha)
        a.manifest.write_text(json.dumps(man, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {a.manifest} ({len(items)} texts)")

    manifest = json.loads(a.manifest.read_text(encoding="utf-8"))
    errs = check_manifest(items, manifest, file_sha)
    if a.tables:
        print(tables(items))
        print("\nSources:\n" + sources_table(manifest))
        print("\nUncertain spans:\n" + uncertain_table(items))
    if a.show_uncertain:
        print(uncertain_table(items, with_surface=True))
    if errs:
        print("\n".join(errs))
        print(f"FAILED: {len(errs)} manifest mismatches")
        return 1
    print(f"OK: {len(items)} texts, {sum(len(it['spans']) for it in items)} spans, manifest matches, sha256 {file_sha[:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
