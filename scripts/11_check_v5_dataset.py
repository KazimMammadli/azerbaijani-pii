"""Acceptance check for the v5 PII training data (see reports/11_v5_data.md).

Never runs a model. Reads the v5 output and name lists, plus the frozen evaluation sets, which it uses only for
exact-hash and word n-gram overlap and never prints. Exit code 0 means every hard check passed.

Usage:
  python scripts/11_check_v5_dataset.py            # full acceptance check
  python scripts/11_check_v5_dataset.py --quick    # skip the contamination scan (development only)
  python scripts/11_check_v5_dataset.py --report   # reviewer-only extra numbers; not part of acceptance
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V5 = ROOT / "data" / "gen2_v5"
NAMES = ROOT / "data" / "names_v5"
V3_TRAIN = ROOT / "data" / "gen2_v3" / "train_v3.jsonl"
EVAL_JSONL = {  # read only for overlap; their text is never printed
    "oog": ROOT / "data" / "oog" / "texts.jsonl",
    "oog_dev": ROOT / "data" / "oog_dev" / "texts.jsonl",
    "gen2_test": ROOT / "data" / "gen2" / "test.jsonl",
    "gen2_val": ROOT / "data" / "gen2" / "val.jsonl",
}
EVAL_JSON_DIRS = {"synth_docs": ROOT / "data" / "synth" / "docs"}

LABELS = {"GIVENNAME", "SURNAME", "PATRONYMIC", "FIN", "IDCARDNUM", "PASSPORTNUM", "TAXNUM", "IBAN", "BANKACCOUNT",
          "CREDITCARDNUMBER", "TELEPHONENUM", "EMAIL", "DATE", "STREET", "BUILDINGNUM", "CITY", "POSTCODE", "VEHICLEPLATE"}
NAME_LABELS = {"GIVENNAME", "SURNAME", "PATRONYMIC"}
HN_TYPES = {"person_toponym", "person_org", "person_work", "person_award", "title", "commonword"}
EPONYM_TYPES = {"person_toponym", "person_org", "person_work", "person_award"}
FAMILY_MIN = {"v5_news_public": 6000, "v5_news_people": 5000, "v5_bio": 4000, "v5_historical": 3000,
              "v5_foreign": 3000, "v5_hardneg_eponym": 4000, "v5_mixed_person_eponym": 3000,
              "v5_commonword": 1500, "v5_pii_free": 3000}
NEW_FAMILIES = set(FAMILY_MIN)
NO_SPAN_FAMILIES = {"v5_hardneg_eponym", "v5_commonword", "v5_pii_free"}
CSV_SPEC = {  # file: (header, minimum rows, key column for dedup)
    "az_given.csv": (["name", "gender", "origin", "native", "source"], 1500, "name"),
    "az_surnames.csv": (["name", "gender", "origin", "native", "source"], 1500, "name"),
    "foreign_given.csv": (["name", "gender", "origin", "native", "source"], 2000, "name"),
    "foreign_surnames.csv": (["name", "gender", "origin", "native", "source"], 2000, "name"),
    "public_figures.csv": (["full_name", "given", "surname", "patronymic", "gender", "origin", "native", "role",
                            "birth_year", "death_year"], 800, "full_name"),
    "eponyms.csv": (["eponym", "person_part", "type"], 600, "eponym"),
}
# Titles never belong inside a multi-word name span (a one-word span may be a real given name, e.g. Sultan).
HONORIFICS = {"mirzə", "molla", "seyid", "şeyx", "hacı", "kərbəlayi", "məşədi", "sultan", "xan", "şah", "bəy", "xanım",
              "paşa", "ağa", "cənab"}
POSITIONS = {"prezident", "prezidenti", "nazir", "naziri", "səfir", "səfiri", "deputat", "deputatı", "kral", "kraliça",
             "baş", "general", "professor", "akademik", "doktor", "lider", "lideri", "kansler", "kansleri", "mer", "meri"}
PARTICLES = {"fon", "von", "van", "de", "di", "dos"}
AZ_NAME_RE = re.compile(r"^[A-Za-zƏəĞğIıİiÖöŞşÜüÇç -]+$")
COMMON_WORDS = {"azad", "aydın", "ümid", "bahar", "gül", "nur", "şəfa", "ulduz", "dəniz", "qələbə", "səbr", "vüsal"}
CASE_SUFFIXES = sorted({"nın", "nin", "nun", "nün", "ın", "in", "un", "ün", "ya", "yə", "a", "ə", "nı", "ni", "nu",
                        "nü", "ı", "i", "u", "ü", "da", "də", "dan", "dən", "la", "lə", "yla", "ylə", "na", "nə", "nda",
                        "ndə", "ndan", "ndən"}, key=len, reverse=True)
ARTICLE = re.compile(r"^ə[lrsşndzt]-")
MIN = {"inflected_pct": 30.0, "foreign_pct_lo": 25.0, "foreign_pct_hi": 45.0, "unmatched_name_pct_max": 15.0,
       "unique_given": 1500, "unique_surname": 1500, "upper_pct": 5.0, "lower_pct": 3.0, "skeletons": 300,
       "structured_pct": 5.0, "title_rows_pct_news_public": 20.0, "public_figure_spans_pct": 8.0,
       "initial_rows": 200, "bio_date_rows": 100}
MAX = {"top_skeleton_pct": 2.0, "top_name_string_pct": 1.0, "ngram_overlap": 0.05}

problems: list[str] = []
facts: dict = {}


def fail(msg: str) -> None:
    problems.append(msg)


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def az_lower(s: str) -> str:
    return unicodedata.normalize("NFC", s).replace("I", "ı").replace("İ", "i").lower()


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def canon(row: dict) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True)


# ------------------------------------------------------------------ name lists
def female_forms(base: str) -> set:
    b = az_lower(base)
    out = {b}
    if b.endswith(("ov", "ev")):
        out.add(b + "a")
    if b.endswith(("ski", "skiy")):
        out.add(re.sub(r"skiy?$", "skaya", b))
        out.add(re.sub(r"skiy?$", "ska", b))
    if b.endswith(("ов", "ев")):
        out.add(b + "а")
    if b.endswith("ский"):
        out.add(b[:-2] + "ая")
    return out


class NameIndex:
    """Maps every known surface form (lower-case, NFC) to (base, is_foreign)."""

    def __init__(self) -> None:
        self.form: dict[str, tuple[str, bool]] = {}
        self.public_pairs: set[tuple[str, str]] = set()
        self.public_single: set[str] = set()

    def add(self, name: str, foreign: bool, surname: bool) -> None:
        for tok in name.split():
            norm = ARTICLE.sub("", az_lower(tok))
            if not norm:
                continue
            forms = female_forms(norm) if surname else {norm}
            for f in forms:
                prev = self.form.get(f)
                # a name in both lists counts as Azerbaijani
                self.form[f] = (norm, (prev[1] and foreign) if prev else foreign)

    def lookup(self, word: str) -> tuple[str | None, bool, bool]:
        """Return (base, is_foreign, inflected) for one word, or (None, False, False)."""
        w = ARTICLE.sub("", az_lower(word.strip(".,;:!?\"'«»()")))
        if w in self.form:
            b, f = self.form[w]
            return b, f, False
        for s in CASE_SUFFIXES:
            if w.endswith(s) and len(w) - len(s) >= 2:
                r = w[: -len(s)]
                if r in self.form:
                    b, f = self.form[r]
                    return b, f, True
                if r.endswith(("oğlu", "qızı")):
                    return r, False, True
        return None, False, False


def check_csvs() -> NameIndex:
    idx = NameIndex()
    for fn, (header, n_min, key) in CSV_SPEC.items():
        p = NAMES / fn
        if not p.exists():
            fail(f"missing data/names_v5/{fn}")
            continue
        with p.open(encoding="utf-8", newline="") as f:
            rd = csv.DictReader(f)
            if rd.fieldnames != header:
                fail(f"{fn}: header {rd.fieldnames} != {header}")
                continue
            rows = list(rd)
        keys = [unicodedata.normalize("NFC", r[key]).strip() for r in rows]
        if len(rows) < n_min:
            fail(f"{fn}: {len(rows)} rows < {n_min}")
        dup = len(keys) - len(set(keys))
        if dup:
            fail(f"{fn}: {dup} duplicate {key} values")
        nfc = sum(1 for r in rows for v in r.values() if v and unicodedata.normalize("NFC", v) != v)
        if nfc:
            fail(f"{fn}: {nfc} values not NFC-normalised")
        facts.setdefault("csv_rows", {})[fn] = len(rows)
        if fn == "eponyms.csv":
            bad = sum(1 for r in rows if r["type"] not in EPONYM_TYPES)
            if bad:
                fail(f"eponyms.csv: {bad} rows with an unknown type")
            continue
        for r in rows:
            if fn == "public_figures.csv":
                foreign = r["origin"] != "az"
                for part, sur in (("given", False), ("surname", True), ("patronymic", False)):
                    v = r[part].strip()
                    if v:
                        if not AZ_NAME_RE.fullmatch(v) or "w" in v.lower():
                            fail(f"public_figures.csv: non-Azerbaijani spelling in {part}: {v!r}")
                        idx.add(v, foreign, sur)
                g_tok = ARTICLE.sub("", az_lower(r["given"].split()[-1])) if r["given"].strip() else ""
                s_tok = ARTICLE.sub("", az_lower(r["surname"].split()[-1])) if r["surname"].strip() else ""
                if g_tok and s_tok:
                    idx.public_pairs.add((g_tok, s_tok))
                elif g_tok or s_tok:
                    idx.public_single.add(g_tok or s_tok)
                if r["native"]:
                    for tok in r["native"].split():
                        idx.add(tok, foreign, True)
            else:
                v = r["name"].strip()
                if not AZ_NAME_RE.fullmatch(v) or "w" in v.lower():
                    fail(f"{fn}: non-Azerbaijani spelling in name: {v!r}")
                is_sur = "surname" in fn
                idx.add(v, fn.startswith("foreign"), is_sur)
                if r["native"]:
                    idx.add(r["native"], fn.startswith("foreign"), is_sur)
    return idx


# ------------------------------------------------------------------ outputs
def check_files() -> tuple[list[str], list[str]]:
    for p in (V5 / "train_v5.jsonl", V5 / "train_gliner_v5.jsonl", V5 / "v5_build_stats.json",
              ROOT / "scripts" / "11_build_pii_v5_dataset.py", ROOT / "scripts" / "11_fetch_names_v5.py",
              ROOT / "reports" / "11_v5_data.md", NAMES / "SOURCES.md"):
        if not p.exists():
            fail(f"missing {p.relative_to(ROOT)}")
    if not (V5 / "train_v5.jsonl").exists() or not (V5 / "train_gliner_v5.jsonl").exists():
        return [], []
    a = [l for l in (V5 / "train_v5.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    b = [l for l in (V5 / "train_gliner_v5.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if a != b:
        fail("train_gliner_v5.jsonl is not identical to train_v5.jsonl (same rows, same order)")
    st = V5 / "v5_build_stats.json"
    if st.exists():
        s = json.loads(st.read_text(encoding="utf-8"))
        for fn in ("train_v5.jsonl", "train_gliner_v5.jsonl"):
            if (s.get("sha256") or {}).get(fn) != sha256(V5 / fn):
                fail(f"v5_build_stats.json sha256 for {fn} is missing or wrong")
        if s.get("seed") != 20261214:
            fail("v5_build_stats.json seed is not 20261214")
    gi = ROOT / ".gitignore"
    if gi.exists():
        lines = gi.read_text(encoding="utf-8").splitlines()
        for need in ("data/gen2_v5/", "data/names_v5/raw/"):
            if need not in lines:
                fail(f".gitignore lacks {need}")
    return a, b


def check_v3_kept(rows: list[dict]) -> int:
    if not V3_TRAIN.exists():
        fail("data/gen2_v3/train_v3.jsonl missing: cannot verify that v3 rows were kept")
        return 0
    have = {canon(r) for r in rows}
    v3 = [json.loads(l) for l in V3_TRAIN.read_text(encoding="utf-8").splitlines() if l.strip()]
    changed = sum(1 for r in v3 if canon(r) not in have)
    facts["v3_rows"] = len(v3)
    if changed:
        fail(f"{changed} v3 rows missing or changed in v5 (all v3 rows must be kept unchanged)")
    return len(v3)


def check_rows(new: list[dict], all_rows: list[dict], n_v3: int) -> None:
    bad = 0

    def bad_row(msg: str) -> None:
        nonlocal bad
        bad += 1
        if bad <= 8:
            fail(msg)

    if n_v3 and len(all_rows) != n_v3 + len(new):
        fail(f"total rows {len(all_rows)} != v3 ({n_v3}) + new ({len(new)})")
    ids = Counter(r.get("doc_id") for r in all_rows)
    dup = [k for k, v in ids.items() if v > 1]
    if dup:
        fail(f"duplicate doc_id: {len(dup)} (e.g. {dup[:3]})")
    for r in new:
        t, md, did = r.get("text", ""), r.get("metadata"), r.get("doc_id")
        if r.get("split") != "train" or not isinstance(r.get("spans"), list) or not isinstance(md, dict):
            bad_row(f"{did}: split/spans/metadata malformed")
            continue
        if not re.fullmatch(rf"v5-{re.escape(r['family'])}-\d{{6}}", str(did)):
            bad_row(f"{did}: doc_id does not follow v5-<family>-<6 digits>")
        if md.get("source") != "v5" or md.get("case") not in ("orig", "lower", "upper") or not isinstance(md.get("pii_free"), bool):
            bad_row(f"{did}: metadata source/case/pii_free invalid")
        if md.get("pii_free") != (len(r["spans"]) == 0):
            bad_row(f"{did}: pii_free must be true exactly when spans is empty")
        intervals: list[tuple[int, int, str]] = []
        prev = 0
        for sp in sorted(r["spans"], key=lambda s: s["start"]):
            ok = (sp.get("label") in LABELS and 0 <= sp["start"] < sp["end"] <= len(t) and sp["start"] >= prev
                  and t[sp["start"]:sp["end"]] == sp.get("text") and sp["text"] == sp["text"].strip())
            if not ok:
                bad_row(f"{did}: bad span {sp}")
                break
            prev = sp["end"]
            intervals.append((sp["start"], sp["end"], "span"))
        for ini in r.get("initials") or []:
            if not (ini.get("label") == "GIVENNAME_INITIAL" and 0 <= ini["start"] < ini["end"] <= len(t)
                    and ini["end"] - ini["start"] == 1 and t[ini["start"]:ini["end"]] == ini.get("text")
                    and ini["text"].isalpha()):
                bad_row(f"{did}: bad initial {ini} (one letter, dot outside)")
                break
            intervals.append((ini["start"], ini["end"], "initial"))
        for hn in md.get("hard_negatives") or []:
            if not (hn.get("neg") in HN_TYPES and 0 <= hn["start"] < hn["end"] <= len(t)
                    and t[hn["start"]:hn["end"]] == hn.get("text") and hn["text"] == hn["text"].strip()):
                bad_row(f"{did}: bad hard negative {hn}")
                break
            intervals.append((hn["start"], hn["end"], "hard_negative"))
        intervals.sort()
        for (s1, e1, k1), (s2, e2, k2) in zip(intervals, intervals[1:]):
            if s2 < e1:
                bad_row(f"{did}: overlapping {k1} ({s1}:{e1}) and {k2} ({s2}:{e2})")
                break
    if bad:
        fail(f"{bad} rows with schema/offset errors in total")


def check_content(new: list[dict], idx: NameIndex) -> None:
    fam = Counter(r["family"] for r in new)
    facts["new_rows_by_family"] = dict(sorted(fam.items()))
    for f, n in FAMILY_MIN.items():
        if fam.get(f, 0) < n:
            fail(f"{f}: {fam.get(f, 0)} rows < {n}")
    extra = set(fam) - NEW_FAMILIES
    if extra:
        fail(f"unknown v5 families: {sorted(extra)}")

    n_name = n_infl = n_foreign = n_unmatched = n_public = n_pat = 0
    given, surname, strings = set(), set(), Counter()
    title_in_span = particle_in_span = commonword_as_name = 0
    for r in new:
        t = r["text"]
        lower_row = r["metadata"].get("case") == "lower"
        row_ns: list[tuple[str, str]] = []
        for sp in sorted(r["spans"], key=lambda x: x["start"]):
            if sp["label"] not in NAME_LABELS:
                continue
            s = sp["text"]
            toks = s.split()
            n_name += 1
            strings[az_lower(s)] += 1
            low = [az_lower(x) for x in toks]
            if len(toks) >= 2 and (low[0] in HONORIFICS | POSITIONS or low[-1] in HONORIFICS):
                title_in_span += 1
            if len(toks) == 1 and low[0] in POSITIONS:
                title_in_span += 1
            if sp["label"] == "SURNAME" and ((len(toks) >= 2 and low[0] in PARTICLES) or low[0].startswith(("al-", "el-"))):
                particle_in_span += 1
            if not lower_row and s == az_lower(s) and az_lower(s) in COMMON_WORDS:
                commonword_as_name += 1
            if sp["label"] == "PATRONYMIC":
                n_pat += 1
                if az_lower(toks[-1]) not in ("oğlu", "qızı"):
                    n_infl += any(az_lower(toks[-1]).startswith(x) for x in ("oğlu", "qızı"))
                continue
            base, foreign, infl = idx.lookup(toks[-1])
            if base is None:
                n_unmatched += 1
                continue
            n_infl += infl
            n_foreign += foreign
            row_ns.append((sp["label"], base))
            (given if sp["label"] == "GIVENNAME" else surname).add(base)
        pub_idx: set[int] = set()
        for j, (lab, b) in enumerate(row_ns):
            if b in idx.public_single:
                pub_idx.add(j)
            if j + 1 < len(row_ns):
                lab2, b2 = row_ns[j + 1]
                if (lab == "GIVENNAME" and lab2 == "SURNAME" and (b, b2) in idx.public_pairs) or (
                    lab == "SURNAME" and lab2 == "GIVENNAME" and (b2, b) in idx.public_pairs
                ):
                    pub_idx.add(j)
                    pub_idx.add(j + 1)
        n_public += len(pub_idx)
    gs = max(1, n_name - n_pat - n_unmatched)
    top_str, top_n = strings.most_common(1)[0] if strings else ("", 0)
    facts.update(name_spans=n_name, unique_given=len(given), unique_surname=len(surname),
                 inflected_pct=round(100 * n_infl / max(1, n_name), 1),
                 foreign_pct=round(100 * n_foreign / gs, 1),
                 public_figure_spans_pct=round(100 * n_public / gs, 1),
                 unmatched_name_pct=round(100 * n_unmatched / max(1, n_name), 1),
                 top_name_string_pct=round(100 * top_n / max(1, n_name), 2))
    if len(given) < MIN["unique_given"]:
        fail(f"unique given names used {len(given)} < {MIN['unique_given']}")
    if len(surname) < MIN["unique_surname"]:
        fail(f"unique surnames used {len(surname)} < {MIN['unique_surname']}")
    if facts["inflected_pct"] < MIN["inflected_pct"]:
        fail(f"inflected name spans {facts['inflected_pct']}% < {MIN['inflected_pct']}%")
    if not MIN["foreign_pct_lo"] <= facts["foreign_pct"] <= MIN["foreign_pct_hi"]:
        fail(f"foreign name spans {facts['foreign_pct']}% outside {MIN['foreign_pct_lo']}-{MIN['foreign_pct_hi']}%")
    if facts["public_figure_spans_pct"] < MIN["public_figure_spans_pct"]:
        fail(f"public-figure name spans {facts['public_figure_spans_pct']}% < {MIN['public_figure_spans_pct']}%")
    if facts["unmatched_name_pct"] > MIN["unmatched_name_pct_max"]:
        fail(f"{facts['unmatched_name_pct']}% of name spans match no name list (> {MIN['unmatched_name_pct_max']}%)")
    if facts["top_name_string_pct"] > MAX["top_name_string_pct"]:
        fail(f"one name string is {facts['top_name_string_pct']}% of name spans (> {MAX['top_name_string_pct']}%)")
    if title_in_span:
        fail(f"{title_in_span} name spans contain a title (titles stay outside the span)")
    if particle_in_span:
        fail(f"{particle_in_span} SURNAME spans start with a forbidden particle (fon/von/van/de/di/dos/al-/el-)")
    if commonword_as_name:
        fail(f"{commonword_as_name} lower-case common words labelled as names")

    cases = Counter(r["metadata"].get("case") for r in new)
    facts["case_rows"] = dict(cases)
    for mode, key in (("upper", "upper_pct"), ("lower", "lower_pct")):
        pct = 100 * cases.get(mode, 0) / max(1, len(new))
        if pct < MIN[key]:
            fail(f"{mode}-case rows {pct:.1f}% < {MIN[key]}%")

    def hns(r, types):
        return [h for h in r["metadata"].get("hard_negatives") or [] if h.get("neg") in types]

    by = defaultdict(list)
    for r in new:
        by[r["family"]].append(r)
    for f in NO_SPAN_FAMILIES:
        n = sum(1 for r in by[f] if r["spans"])
        if n:
            fail(f"{f}: {n} rows contain spans (this family must have none)")
    checks = (("v5_hardneg_eponym", lambda r: hns(r, EPONYM_TYPES)),
              ("v5_commonword", lambda r: hns(r, {"commonword"})),
              ("v5_mixed_person_eponym", lambda r: hns(r, EPONYM_TYPES) and any(s["label"] in NAME_LABELS for s in r["spans"])))
    for f, ok in checks:
        n = sum(1 for r in by[f] if not ok(r))
        if n:
            fail(f"{f}: {n} rows lack the required hard negative / person span")
    np_rows = by["v5_news_public"]
    tpct = 100 * sum(1 for r in np_rows if hns(r, {"title"})) / max(1, len(np_rows))
    facts["news_public_rows_with_title_pct"] = round(tpct, 1)
    if tpct < MIN["title_rows_pct_news_public"]:
        fail(f"v5_news_public rows with a title hard negative {tpct:.1f}% < {MIN['title_rows_pct_news_public']}%")
    news = by["v5_news_public"] + by["v5_news_people"]
    spct = 100 * sum(1 for r in news if any(s["label"] in ("TELEPHONENUM", "EMAIL") for s in r["spans"])) / max(1, len(news))
    facts["news_rows_with_phone_or_email_pct"] = round(spct, 1)
    if spct < MIN["structured_pct"]:
        fail(f"news rows with a phone/e-mail {spct:.1f}% < {MIN['structured_pct']}%")
    hist = sum(1 for r in by["v5_historical"] if any(s["label"] in ("TELEPHONENUM", "EMAIL") for s in r["spans"]))
    if hist:
        fail(f"v5_historical: {hist} rows contain phones/e-mails")
    ini_rows = sum(1 for r in by["v5_news_people"] + by["v5_bio"] if r.get("initials"))
    bio_dates = sum(1 for r in by["v5_bio"] if any(s["label"] == "DATE" for s in r["spans"]))
    facts.update(initial_rows=ini_rows, bio_date_rows=bio_dates)
    if ini_rows < MIN["initial_rows"]:
        fail(f"rows with initials in v5_news_people+v5_bio: {ini_rows} < {MIN['initial_rows']}")
    if bio_dates < MIN["bio_date_rows"]:
        fail(f"v5_bio rows with full birth DATE: {bio_dates} < {MIN['bio_date_rows']}")

    for f in NEW_FAMILIES:
        sk = Counter(skeleton(r) for r in by[f])
        if not sk:
            continue
        top = 100 * sk.most_common(1)[0][1] / sum(sk.values())
        facts.setdefault("skeletons", {})[f] = {"distinct": len(sk), "top_pct": round(top, 2)}
        if len(sk) < MIN["skeletons"]:
            fail(f"{f}: only {len(sk)} distinct sentence skeletons (< {MIN['skeletons']})")
        if top > MAX["top_skeleton_pct"]:
            fail(f"{f}: one skeleton is {top:.1f}% of the family (> {MAX['top_skeleton_pct']}%)")


def skeleton(r: dict) -> str:
    """Text with spans, hard negatives and digits masked, lower-cased: two rows from one template collide."""
    marks = [(s["start"], s["end"], s["label"]) for s in r["spans"]]
    marks += [(h["start"], h["end"], "HN") for h in r["metadata"].get("hard_negatives") or []]
    marks += [(i["start"], i["end"], "INI") for i in r.get("initials") or []]
    t, out, pos = r["text"], [], 0
    for s, e, lab in sorted(marks):
        if s < pos:
            continue
        out.append(t[pos:s])
        out.append("<" + lab + ">")
        pos = e
    out.append(t[pos:])
    s = re.sub(r"\d+", "0", az_lower("".join(out)))
    return re.sub(r"\s+", " ", s).strip()


# ------------------------------------------------------------------ contamination
def words(text: str) -> list[str]:
    return re.findall(r"\w+", az_lower(text))


def grams(w: list[str], n: int) -> set:
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def eval_texts() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for name, p in EVAL_JSONL.items():
        if not p.exists():
            fail(f"evaluation file for {name} not found: contamination cannot be checked")
            continue
        out[name] = [json.loads(l).get("text", "") for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    for name, d in EVAL_JSON_DIRS.items():
        if not d.is_dir():
            fail(f"evaluation dir for {name} not found: contamination cannot be checked")
            continue
        docs = []
        for p in sorted(d.glob("*.json")):
            strs: list[str] = []

            def walk(x):
                if isinstance(x, str):
                    strs.append(x)
                elif isinstance(x, dict):
                    for v in x.values():
                        walk(v)
                elif isinstance(x, list):
                    for v in x:
                        walk(v)
            walk(json.loads(p.read_text(encoding="utf-8")))
            docs.append("\n".join(strs))
        out[name] = docs
    return out


def check_contamination(new: list[dict]) -> None:
    for name, docs in eval_texts().items():
        exact = {" ".join(words(d)) for d in docs if len(words(d)) >= 3}
        idx8: dict[str, list[int]] = defaultdict(list)
        idx5: dict[str, list[int]] = defaultdict(list)
        sizes8: dict[int, int] = {}
        sizes5: dict[int, int] = {}
        short_eval: set[int] = set()
        for i, d in enumerate(docs):
            w = words(d)
            if len(w) >= 8:
                g8 = grams(w, 8)
                sizes8[i] = len(g8)
                for x in g8:
                    if len(idx8[x]) < 50:
                        idx8[x].append(i)
            if len(w) >= 5:
                g5 = grams(w, 5)
                sizes5[i] = len(g5)
                if len(w) < 8:
                    short_eval.add(i)
                for x in g5:
                    if len(idx5[x]) < 50:
                        idx5[x].append(i)
        worst, flagged, exact_hits = 0.0, 0, 0
        for r in new:
            w = words(r["text"])
            exact_hits += " ".join(w) in exact
            row_worst = 0.0
            row_flag = False
            if len(w) >= 8 and sizes8:
                g8 = grams(w, 8)
                hits8: Counter = Counter()
                for x in g8:
                    for i in idx8.get(x, ()):
                        hits8[i] += 1
                for i, c in hits8.items():
                    ov = c / max(1, min(len(g8), sizes8[i]))
                    row_worst = max(row_worst, ov)
                    if ov > MAX["ngram_overlap"]:
                        row_flag = True
            if len(w) >= 5 and sizes5 and (len(w) < 8 or short_eval):
                g5 = grams(w, 5)
                hits5: Counter = Counter()
                for x in g5:
                    for i in idx5.get(x, ()):
                        if len(w) < 8 or i in short_eval:
                            hits5[i] += 1
                for i, c in hits5.items():
                    if len(w) < 8:
                        ov = c / max(1, min(len(g5), sizes5[i]))
                        if c >= 2 and ov > 0.25:
                            row_worst = max(row_worst, ov)
                            row_flag = True
                    elif c >= sizes5[i]:
                        # entire 5-7 word eval doc appears verbatim inside this training row
                        row_worst = max(row_worst, 1.0)
                        row_flag = True
            worst = max(worst, row_worst)
            flagged += row_flag
        facts.setdefault("contamination", {})[name] = {
            "docs": len(docs), "max_overlap": round(worst, 3), "rows_over_threshold": flagged, "exact_copies": exact_hits}
        if flagged or exact_hits:
            fail(f"{flagged} new rows overlap {name} by > {MAX['ngram_overlap']:.0%} n-grams, {exact_hits} exact copies")


# ------------------------------------------------------------------ reviewer-only
def report(idx: NameIndex) -> None:
    """Coverage of OOG-dev gold names by the v5 lists. Reviewer-only: never part of acceptance or of the build."""
    p = EVAL_JSONL["oog_dev"]
    tot = hit = 0
    for d in read_jsonl(p):
        for sp in d["spans"]:
            if sp["label"] in ("GIVENNAME", "SURNAME"):
                tot += 1
                hit += idx.lookup(d["text"][sp["start"]:sp["end"]].split()[-1])[0] is not None
    print(json.dumps({"oogdev_name_spans_in_v5_lists_pct": round(100 * hit / max(1, tot), 1)}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="skip the contamination scan (development only)")
    ap.add_argument("--report", action="store_true", help="reviewer-only extra numbers")
    a = ap.parse_args()
    idx = check_csvs()
    if a.report:
        report(idx)
        return
    lines, _ = check_files()
    if lines:
        rows = [json.loads(l) for l in lines]
        n_v3 = check_v3_kept(rows)
        new = [r for r in rows if (r.get("metadata") or {}).get("source") == "v5" or str(r.get("family", "")).startswith("v5_")]
        facts["new_rows"] = len(new)
        pre = len(problems)
        check_rows(new, rows, n_v3)
        if len(problems) == pre:
            check_content(new, idx)
        if not a.quick:
            check_contamination(new)
        else:
            fail("--quick skips the contamination scan: not a valid acceptance run")
    print(json.dumps(facts, ensure_ascii=False, indent=1))
    if problems:
        print(f"\nFAILED ({len(problems)}):")
        for p in problems:
            print(" -", p)
        sys.exit(1)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
