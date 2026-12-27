"""Score the current system on your own labelled texts, with the metrics of reports/17_oog_test5.md.

python scripts/evaluate.py --model <dir> --data gold.jsonl      (or --rules-only)

One JSON object per line: {"text": "...", "spans": [{"start": 0, "end": 5, "label": "GIVENNAME"}, ...]}. The label OPT marks a
place that may be masked or not: it counts neither as a leak nor as a false mask.
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pii_train.api import load_v8, rules_only  # noqa: E402
from src.redact.base import extend_to_word_end, union_intervals  # noqa: E402
from src.redact.entities import entity_spans  # noqa: E402

# F1 covers 15 labels: ID cards and passports count as one label, initials as given names; labels not listed are left out
F1_LABEL = {k: k for k in ("GIVENNAME", "SURNAME", "CITY", "DATE", "CREDITCARDNUMBER", "PASSPORTNUM", "EMAIL", "TAXNUM", "FIN",
                           "TELEPHONENUM", "POSTCODE", "BUILDINGNUM", "STREET", "TIME", "AGE")}
F1_LABEL.update(IDCARDNUM="PASSPORTNUM", GIVENNAME_INITIAL="GIVENNAME")


def f1_view(spans):
    return {(a, b, F1_LABEL[lab]) for a, b, lab in spans if lab in F1_LABEL}


def count(row, predicted):
    """[items, leaked, any character visible, clean text, clean text masked, other characters, of them masked, tp, fp, fn]"""
    text, gold = row["text"], [s for s in row["spans"] if s["label"] != "OPT"]
    free = {k for s in row["spans"] if s["label"] == "OPT" for k in range(s["start"], s["end"])}
    masked = {k for a, b in union_intervals(extend_to_word_end(text, predicted)) for k in range(a, b) if not text[k].isspace()}
    leaked = visible = 0
    pii = set()
    for s in gold:
        need = {k for k in range(s["start"], s["end"]) if not text[k].isspace()}
        leaked += len(need & masked) < len(need) / 2
        visible += bool(need - masked)
        pii |= need
    for e in {s["end"] for s in row["spans"]}:  # a case suffix is masked with its word and is not a false mask
        while e < len(text) and (text[e].isalpha() or text[e] in "-'’"):
            free.add(e)
            e += 1
    other = {k for k in range(len(text)) if not text[k].isspace()} - pii - free
    g, places = f1_view((s["start"], s["end"], s["label"]) for s in gold), {(s["start"], s["end"]) for s in gold if s["label"] in F1_LABEL}
    p = f1_view((s.start, s.end, s.label) for s in entity_spans(text, predicted)
                if (s.start, s.end) in places or not free.intersection(range(s.start, s.end)))
    return [len(gold), leaked, visible, not gold, not gold and bool(masked & other), len(other), len(masked & other),
            len(g & p), len(p - g), len(g - p)]


def metrics(rows):
    items, leaked, visible, clean, hit, other, masked, tp, fp, fn = map(sum, zip(*rows))
    return {"leak %": 100 * leaked / max(1, items), "any character visible %": 100 * visible / max(1, items),
            "clean texts masked %": 100 * hit / max(1, clean), "non-PII characters masked %": 100 * masked / max(1, other),
            "F1": 2 * tp / max(1, 2 * tp + fp + fn)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    system = ap.add_mutually_exclusive_group(required=True)
    system.add_argument("--model", help="directory of a trained token classifier")
    system.add_argument("--rules-only", action="store_true")
    ap.add_argument("--data", required=True, type=Path)
    args = ap.parse_args()
    data = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line.strip()]
    redactor = rules_only() if args.rules_only else load_v8(args.model)
    rows = [count(r, p) for r, p in zip(data, redactor.redact_many([r["text"] for r in data]))]
    rng = random.Random(0)
    draws = [metrics(rng.choices(rows, k=len(rows))) for _ in range(1000)]
    print(f"{len(rows)} texts, {sum(r[0] for r in rows)} PII items, {sum(r[3] for r in rows)} texts without PII")
    for name, value in metrics(rows).items():
        v = sorted(d[name] for d in draws)
        print(f"{name:30} {value:7.3f}   95% [{v[25]:.3f}, {v[974]:.3f}]")


if __name__ == "__main__":
    main()
