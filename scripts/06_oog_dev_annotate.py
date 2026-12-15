"""OOG-dev annotation plumbing: batches for annotators, surface->offset conversion, double-annotation diff, final file.

Annotators return surface strings + occurrence numbers (reports/06_oog_dev_guide.md); this script maps them to
character offsets, reports inter-annotator agreement and writes the disagreement list for adjudication. It never
runs a NER/PII model.

Usage
  python scripts/06_oog_dev_annotate.py batches [--size 15]          # data/oog_dev/batches/batch_NN.json
  python scripts/06_oog_dev_annotate.py diff DIR_A DIR_B             # agreement + data/oog_dev/disagreements.json
  python scripts/06_oog_dev_annotate.py finalize DECISIONS.json      # data/oog_dev/texts.jsonl + manifest + checks
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "oog_dev"
MANIFEST = ROOT / "reports" / "06_oog_dev_manifest.json"
PII_LABELS = ("GIVENNAME", "SURNAME", "PATRONYMIC", "FIN", "IDCARDNUM", "PASSPORTNUM", "TAXNUM", "IBAN",
              "CREDITCARDNUMBER", "TELEPHONENUM", "EMAIL", "GIVENNAME_INITIAL")
NO_PII_FAMILIES = ("pii_free", "hard_negative")


def load_raw() -> list[dict]:
    return [json.loads(l) for l in (D / "raw.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def valid_label(lab: str) -> bool:
    return lab in PII_LABELS or (lab.startswith("DISTRACTOR_") and lab[11:].replace("_", "").isalpha())


def to_offsets(text: str, spans: list[dict]) -> tuple[list[dict], list[str]]:
    """surface + occurrence -> start/end. Returns (spans, errors)."""
    out, errs = [], []
    for sp in spans:
        surf, occ = sp.get("surface", ""), int(sp.get("occurrence", 1))
        if not surf or surf != surf.strip():
            errs.append(f"bad surface {surf!r}")
            continue
        pos, k = -1, 0
        while k < occ:
            pos = text.find(surf, pos + 1)
            if pos < 0:
                break
            k += 1
        if pos < 0:
            errs.append(f"{surf!r} occurrence {occ} not found")
            continue
        if not valid_label(sp.get("label", "")):
            errs.append(f"bad label {sp.get('label')!r} for {surf!r}")
            continue
        out.append({"start": pos, "end": pos + len(surf), "label": sp["label"],
                    "uncertain": bool(sp.get("uncertain", False)), "is_placeholder": bool(sp.get("is_placeholder", False)),
                    **({"note": sp["note"]} if sp.get("note") else {})})
    out.sort(key=lambda s: (s["start"], s["end"]))
    for a, b in zip(out, out[1:]):
        if b["start"] < a["end"]:
            errs.append(f"overlap {text[a['start']:a['end']]!r} / {text[b['start']:b['end']]!r}")
    return out, errs


def cmd_batches(a) -> None:
    raw = load_raw()
    bd = D / "batches"
    bd.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(raw), a.size):
        rows = [{"row": j, "family": raw[j]["family"], "text": raw[j]["text"]} for j in range(i, min(i + a.size, len(raw)))]
        (bd / f"batch_{i // a.size:02d}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(raw)} rows -> {len(list(bd.glob('batch_*.json')))} batches in {bd}")


def read_annotator(dir_: Path) -> dict[int, dict]:
    out = {}
    for f in sorted(Path(dir_).glob("*.json")):
        for r in json.loads(f.read_text(encoding="utf-8")):
            out[int(r["row"])] = r
    return out


def key(s: dict) -> tuple:
    return (s["start"], s["end"], s["label"])


def cmd_diff(a) -> None:
    raw = load_raw()
    A, B = read_annotator(Path(a.dir_a)), read_annotator(Path(a.dir_b))
    missing = [i for i in range(len(raw)) if i not in A or i not in B]
    if missing:
        print(f"rows not annotated by both: {missing}")
    agree = only_a = only_b = 0
    pii_agree = pii_a = pii_b = 0
    dis, errors = [], []
    for i, rec in enumerate(raw):
        if i in missing:
            continue
        text = rec["text"]
        sa, ea = to_offsets(text, A[i].get("spans", []))
        sb, eb = to_offsets(text, B[i].get("spans", []))
        errors += [f"row {i} A: {e}" for e in ea] + [f"row {i} B: {e}" for e in eb]
        ka, kb = {key(s): s for s in sa}, {key(s): s for s in sb}
        agree += len(ka.keys() & kb.keys())
        only_a += len(ka.keys() - kb.keys())
        only_b += len(kb.keys() - ka.keys())
        pa = {k for k in ka if k[2] in PII_LABELS}
        pb = {k for k in kb if k[2] in PII_LABELS}
        pii_agree += len(pa & pb)
        pii_a += len(pa)
        pii_b += len(pb)
        items = []
        for k in sorted(ka.keys() ^ kb.keys()):
            s = ka.get(k) or kb.get(k)
            items.append({"by": "A" if k in ka else "B", "surface": text[k[0]:k[1]], "start": k[0], "end": k[1],
                          "label": k[2], "context": text[max(0, k[0] - 60):k[1] + 60].replace("\n", " "),
                          "note": s.get("note", "")})
        if items or bool(A[i].get("sensitive")) != bool(B[i].get("sensitive")):
            dis.append({"row": i, "family": rec["family"], "sensitive_A": bool(A[i].get("sensitive")),
                        "sensitive_B": bool(B[i].get("sensitive")), "items": items})
    tot = agree + only_a + only_b
    f1 = 2 * pii_agree / (pii_a + pii_b) if (pii_a + pii_b) else 1.0
    print(f"all spans: agree {agree}, only A {only_a}, only B {only_b} (exact agreement {agree / tot:.3f})" if tot else "no spans")
    print(f"PII spans: A {pii_a}, B {pii_b}, both {pii_agree}, pairwise F1 {f1:.3f}")
    print(f"rows with a disagreement: {len(dis)}; conversion errors: {len(errors)}")
    for e in errors[:30]:
        print("  ", e)
    (D / "disagreements.json").write_text(json.dumps(dis, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (D / "agreement.json").write_text(json.dumps({"agree": agree, "only_a": only_a, "only_b": only_b, "pii_a": pii_a,
                                                   "pii_b": pii_b, "pii_both": pii_agree, "pii_pairwise_f1": round(f1, 4),
                                                   "conversion_errors": errors}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def cmd_finalize(a) -> None:
    """DECISIONS.json: {"rows": {row: {"drop": bool, "reason": str, "family": optional, "spans": [annotator-format spans]}}}."""
    raw = load_raw()
    dec = json.loads(Path(a.decisions).read_text(encoding="utf-8"))["rows"]
    texts, manifest, problems = [], [], []
    for i, rec in enumerate(raw):
        d = dec.get(str(i))
        if d is None:
            problems.append(f"row {i}: no decision")
            continue
        if d.get("drop"):
            continue
        fam = d.get("family", rec["family"])  # a PII-free candidate that turns out to name a person is re-filed
        spans, errs = to_offsets(rec["text"], d.get("spans", []))
        problems += [f"row {i}: {e}" for e in errs]
        if fam in NO_PII_FAMILIES and any(s["label"] in PII_LABELS for s in spans):
            problems.append(f"row {i}: PII span in a {fam} text")
        for s in spans:
            if s.get("uncertain") and not s.get("note"):
                problems.append(f"row {i}: uncertain span without a note")
        oid = f"oogdev_{len(texts) + 1:03d}"
        texts.append({"id": oid, "family": fam, "text": rec["text"], "spans": spans})
        manifest.append({"id": oid, "family": fam, "candidate_family": rec["family"], "source_url": rec["url"], "site_domain": rec["site"],
                         "retrieval_date": rec["retrieval_date"], "word_count": rec["word_count"],
                         "sha256": hashlib.sha256(rec["text"].encode("utf-8")).hexdigest(),
                         "span_counts": dict(Counter(s["label"] for s in spans))})
    if problems:
        print("\n".join(problems))
        sys.exit(1)
    body = "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in texts)
    (D / "texts.jsonl").write_text(body, encoding="utf-8")
    MANIFEST.write_text(json.dumps({"description": "OOG-dev real-text PII validation set: manifest only, no text. "
                                    "Texts in data/oog_dev/texts.jsonl (git-ignored).", "n_texts": len(texts),
                                    "texts_jsonl_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
                                    "pii_labels": list(PII_LABELS), "texts": manifest}, ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")
    fam = Counter(t["family"] for t in texts)
    lab = Counter(s["label"] for t in texts for s in t["spans"])
    print(f"{len(texts)} texts {dict(fam)}\nlabels {dict(lab)}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("batches")
    p.add_argument("--size", type=int, default=15)
    p = sub.add_parser("diff")
    p.add_argument("dir_a")
    p.add_argument("dir_b")
    p = sub.add_parser("finalize")
    p.add_argument("decisions")
    a = ap.parse_args(argv)
    {"batches": cmd_batches, "diff": cmd_diff, "finalize": cmd_finalize}[a.cmd](a)


if __name__ == "__main__":
    main()
