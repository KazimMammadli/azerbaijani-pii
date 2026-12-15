"""OOG-dev: a real-text PII *validation* set, disjoint from the frozen OOG test set.

Why: the synthetic validation data (gen2 val, v1 dev) is saturated (~99.7% recall) and did not predict the
real-text (OOG) ranking of systems. OOG-dev is used for selection (thresholds, unions, the recall-first rule);
the frozen OOG set stays a one-time test.

Disjointness from OOG is checked without anyone reading OOG text: URLs are compared with the OOG manifest, and
word 8-gram overlap with data/oog/texts.jsonl is computed by this script, which prints only ids and numbers.

Texts live only in data/oog_dev/ (git-ignored). This script never runs a NER/PII model.

Usage
  python scripts/06_build_oog_dev.py candidates              # RSS + Wikipedia candidates -> data/oog_dev/candidates.json
  python scripts/06_build_oog_dev.py fetch                   # download + extract excerpts -> data/oog_dev/raw.jsonl
  python scripts/06_build_oog_dev.py add-doc FILE.json       # add hand-picked sample documents (list of {url, family, text})
  python scripts/06_build_oog_dev.py overlap                 # max 8-gram overlap of every text with the OOG set (numbers only)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
import urllib.parse
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "oog_dev"
OOG_TEXTS = ROOT / "data" / "oog" / "texts.jsonl"
OOG_MANIFEST = ROOT / "reports" / "05_oog_manifest.json"
UA = "Mozilla/5.0 (X11; Linux x86_64) research-corpus-builder"
SEED = 20261213
MIN_WORDS, MAX_WORDS, TARGET_WORDS = 60, 240, 170

FEEDS = {
    "report.az": "https://report.az/rss/",
    "apa.az": "https://apa.az/rss",
    "musavat.com": "https://musavat.com/rss",
    "az.trend.az": "https://az.trend.az/feeds/index.rss",
    "modern.az": "https://modern.az/rss",
    "kulis.az": "https://kulis.az/rss",
}
NEWS_PER_SITE = 12            # oversample; the annotated set keeps ~50 news texts

WIKI_API = "https://az.wikipedia.org/w/api.php"
# Hard negatives: pages full of person-derived names that are NOT persons (streets, stations, districts, schools).
HARD_NEG_CATEGORIES = [
    "Kateqoriya:Bakı_küçələri",
    "Kateqoriya:Bakı_metropoliteninin_stansiyaları",
    "Kateqoriya:Azərbaycanın_rayonları",
    "Kateqoriya:Bakının_parkları",
    "Kateqoriya:Gəncə_küçələri",
]
WIKI_PII_FREE_N = 30
HARD_NEG_N = 30


def fetch_url(url: str, timeout: int = 20, tries: int = 5) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            if exc.code != 429 or k == tries - 1:
                raise
            time.sleep(5 * (k + 1))  # polite back-off on rate limiting
    raise RuntimeError("unreachable")


def oog_urls() -> set[str]:
    m = json.loads(OOG_MANIFEST.read_text(encoding="utf-8"))
    return {t["source_url"].rstrip("/") for t in m["texts"]}


def rss_items(xml: str) -> list[tuple[str, str]]:
    items = []
    for block in re.findall(r"<item\b.*?</item>", xml, flags=re.S):
        link = re.search(r"<link>\s*(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?\s*</link>", block, flags=re.S)
        title = re.search(r"<title>\s*(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?\s*</title>", block, flags=re.S)
        if link:
            items.append((link.group(1).strip(), (title.group(1).strip() if title else "")))
    return items


def wiki(params: dict) -> dict:
    q = urllib.parse.urlencode({**params, "format": "json", "formatversion": "2"})
    return json.loads(fetch_url(f"{WIKI_API}?{q}"))


def cmd_candidates(_a) -> None:
    rng = random.Random(SEED)
    banned = oog_urls()
    cands: list[dict] = []
    for site, feed in FEEDS.items():
        try:
            items = [(u, t) for u, t in rss_items(fetch_url(feed)) if u.rstrip("/") not in banned]
        except Exception as exc:  # a dead feed only shrinks the pool
            print(f"feed {site}: {exc!r}", file=sys.stderr)
            continue
        rng.shuffle(items)
        for u, t in items[:NEWS_PER_SITE]:
            cands.append({"family": "news", "url": u, "title": t, "site": site})
        print(f"{site}: {len(items)} items, took {min(len(items), NEWS_PER_SITE)}")

    rand = wiki({"action": "query", "list": "random", "rnnamespace": 0, "rnlimit": 200})["query"]["random"]
    rng.shuffle(rand)
    for p in rand[: WIKI_PII_FREE_N * 5]:
        cands.append({"family": "pii_free", "url": "https://az.wikipedia.org/wiki/" + urllib.parse.quote(p["title"].replace(" ", "_")),
                      "title": p["title"], "site": "az.wikipedia.org"})

    members = []
    for cat in HARD_NEG_CATEGORIES:
        try:
            r = wiki({"action": "query", "list": "categorymembers", "cmtitle": cat, "cmlimit": 200, "cmnamespace": 0})
            members += [m["title"] for m in r["query"]["categorymembers"]]
        except Exception as exc:
            print(f"category {cat}: {exc!r}", file=sys.stderr)
    rng.shuffle(members)
    for t in members[: HARD_NEG_N * 2]:
        cands.append({"family": "hard_negative", "url": "https://az.wikipedia.org/wiki/" + urllib.parse.quote(t.replace(" ", "_")),
                      "title": t, "site": "az.wikipedia.org"})

    cands = [c for c in cands if c["url"].rstrip("/") not in banned]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "candidates.json").write_text(json.dumps(cands, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(cands)} candidates -> {OUT / 'candidates.json'}")


def excerpt(text: str, target: int = TARGET_WORDS, max_words: int = MAX_WORDS) -> str:
    """Leading paragraphs up to ~target words, cut at a sentence end, never past max_words."""
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n", text) if p.strip()]
    out, n = [], 0
    for p in paras:
        w = len(p.split())
        if n + w > max_words:
            sents = re.split(r"(?<=[.!?])\s+", p)
            for s in sents:
                if n + len(s.split()) > max_words:
                    break
                out.append(s)
                n += len(s.split())
            break
        out.append(p)
        n += w
        if n >= target:
            break
    return "\n".join(out).strip()


def extract_page(c: dict) -> str | None:
    if c["site"] == "az.wikipedia.org":
        title = urllib.parse.unquote(c["url"].rsplit("/wiki/", 1)[1]).replace("_", " ")
        pages = wiki({"action": "query", "prop": "extracts", "explaintext": 1, "exsectionformat": "plain", "titles": title})["query"]["pages"]
        body = pages[0].get("extract", "") if pages else ""
        return body or None
    import trafilatura

    html = fetch_url(c["url"])
    body = trafilatura.extract(html, include_comments=False, include_tables=False, favor_precision=True)
    if not body:
        return None
    return (c.get("title", "").strip() + "\n" + body).strip() if c.get("title") else body


def norm(s: str) -> str:
    s = s.replace("\xa0", " ").replace("​", "").replace("‌", "").replace("‍", "").replace("﻿", "")
    return re.sub(r"[ \t]+", " ", s).strip()


def cmd_fetch(_a) -> None:
    cands = json.loads((OUT / "candidates.json").read_text(encoding="utf-8"))
    raw_path = OUT / "raw.jsonl"
    done = {json.loads(l)["url"] for l in raw_path.read_text(encoding="utf-8").splitlines()} if raw_path.exists() else set()
    with open(raw_path, "a", encoding="utf-8") as f:
        for c in cands:
            if c["url"] in done:
                continue
            try:
                body = extract_page(c)
            except Exception as exc:
                print(f"skip {c['url']}: {exc!r}", file=sys.stderr)
                continue
            if not body:
                continue
            ex = norm(excerpt(body))
            nw = len(ex.split())
            if not (MIN_WORDS <= nw <= MAX_WORDS):
                continue
            rec = {**c, "text": ex, "word_count": nw, "retrieval_date": time.strftime("%Y-%m-%d"),
                   "sha256": hashlib.sha256(ex.encode("utf-8")).hexdigest()}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            time.sleep(2.0 if c["site"] == "az.wikipedia.org" else 0.5)
    n = sum(1 for _ in raw_path.open(encoding="utf-8"))
    print(f"{n} texts in {raw_path}")


def cmd_add_doc(a) -> None:
    docs = json.loads(Path(a.file).read_text(encoding="utf-8"))
    banned = oog_urls()
    with open(OUT / "raw.jsonl", "a", encoding="utf-8") as f:
        for d in docs:
            assert d["url"].rstrip("/") not in banned, f"OOG url: {d['url']}"
            ex = norm(d["text"])
            rec = {"family": d.get("family", "sample_doc"), "url": d["url"], "title": d.get("title", ""),
                   "site": urllib.parse.urlparse(d["url"]).netloc, "text": ex, "word_count": len(ex.split()),
                   "retrieval_date": time.strftime("%Y-%m-%d"), "sha256": hashlib.sha256(ex.encode("utf-8")).hexdigest(),
                   **({"note": d["note"]} if d.get("note") else {})}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"added {len(docs)}")


def shingles(text: str, n: int = 8) -> set[tuple]:
    w = re.findall(r"\w+", text.lower())
    return {tuple(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


def cmd_overlap(_a) -> None:
    """Prints only ids and numbers: OOG text is never shown."""
    oog = [json.loads(l) for l in OOG_TEXTS.read_text(encoding="utf-8").splitlines() if l.strip()]
    oog_sh = [(o["id"], shingles(o["text"])) for o in oog]
    oog_hashes = {hashlib.sha256(o["text"].encode("utf-8")).hexdigest() for o in oog}
    recs = [json.loads(l) for l in (OUT / "raw.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    flagged = 0
    for i, r in enumerate(recs):
        sh = shingles(r["text"])
        best, best_id = 0.0, None
        for oid, osh in oog_sh:
            if sh and osh:
                ov = len(sh & osh) / min(len(sh), len(osh))
                if ov > best:
                    best, best_id = ov, oid
        same = r["sha256"] in oog_hashes
        if best > 0.05 or same:
            flagged += 1
            print(f"row {i} ({r['family']}, {r['site']}): max 8-gram overlap {best:.3f} with {best_id}{' IDENTICAL' if same else ''}")
    print(f"{len(recs)} texts checked, {flagged} with overlap > 5% (these are dropped before annotation)")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("candidates")
    sub.add_parser("fetch")
    p = sub.add_parser("add-doc")
    p.add_argument("file")
    sub.add_parser("overlap")
    a = ap.parse_args(argv)
    {"candidates": cmd_candidates, "fetch": cmd_fetch, "add-doc": cmd_add_doc, "overlap": cmd_overlap}[a.cmd](a)


if __name__ == "__main__":
    main()
