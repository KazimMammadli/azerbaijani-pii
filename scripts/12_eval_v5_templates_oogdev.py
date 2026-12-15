"""Ablation of general structural templates & document-level propagation on top of v5 models (G5 + M5).

Evaluates strictly on dev/validation splits (`data/oog_dev/texts.jsonl`, `data/gen2/val.jsonl`,
`data/gen2/val_clean.jsonl`). Frozen `data/oog/` and `data/gen2/test.jsonl` are never accessed.

Templates tested (all 100% general structural/syntactic rules — zero hardcoded name lists):
  - R1id   : deterministic identifier/contact/patronymic rules from R1np (excluding context-blind DATE)
  - T1_ini : attach single-letter given-name initial (`X.` or `X. Y.`) immediately adjacent to a detected SURNAME
  - T2_ibn : Arabic nasab patronymic (`ibn / bin / binti <CapName>`), extending R1's `<CapName> oğlu/qızı`
  - T3_kin : unquoted `<CapSurname> qardaşları` and non-eponym `<CapGiven> xan/şah/paşa`
  - T4_aut : genitive author/composer (`<CapName(s)+GEN> "<Title>" <literary/musical genre noun>`)
  - T5_doc : within-document person coreference propagation (propagates high-confidence person spans
             found in the same document to inflected mentions not followed by eponym headwords)
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.gen2.namebank import az_lower
from src.generator.names import inflect as _base_inflect
from src.pii_train import eval_utils as EU
from src.redact.base import Redactor, Span, union_intervals
from src.redact.compose import Memo, Union
from src.redact.rules import build_rules

UPPER = "A-ZƏÖÜÇŞĞİ"
LOWER = "a-zəöüçşğı"
ALPHA = UPPER + LOWER
VOWELS = frozenset("aıoueəiöü")
BACK_VOWELS = frozenset("aıou")

# 1. Pre-surname initial: `X.` or `X. Y.` immediately before a predicted SURNAME
_PRE_INI_RE = re.compile(rf"(?<!\w)([{UPPER}])\.(?:\s*[{UPPER}]\.)?\s*$", re.U)
# Post-surname citation initial: `Surname V. İ.`
_POST_INI_RE = re.compile(rf"^\s+([{UPPER}])\.\s*[{UPPER}]\.", re.U)

# 2. Arabic nasab patronymic: `ibn Abbas`, `ibn Əbdülmüttəlib`, `ibn Əbu Talibi`
_NASAB_RE = re.compile(
    rf"(?<!\w)(?:ibn|bin|binti)\s+(?:Əbu\s+)?[{UPPER}][{LOWER}]+(?:[-'’][{ALPHA}]+)*(?:\s+ibn\s+[{UPPER}][{LOWER}]+)?",
    re.U,
)

# 3. Unquoted `<CapSurname> qardaşları` and non-eponym `<CapGiven> xan/şah/paşa`
_QARDASLARI_RE = re.compile(rf"(?<![\w«\"“”'])([{UPPER}][{LOWER}]{{2,}})\s+qardaşları[{LOWER}]*", re.U)
_POST_HON_RE = re.compile(
    rf"(?<![\w«\"“”'])([{UPPER}][{LOWER}]{{2,}})\s+(?:xan|şah|paşa|xatun)(?:ın|in|un|ün|a|ə|ı|i|dan|dən|la|lə)?(?!\w)",
    re.U,
)

# Eponym headwords following a name that indicate a place, institution, award, or work (NOT a person)
_EPONYM_AFTER_RE = re.compile(
    r"^\s*(?:adına|küçə|prospekt|metrostansiya|stansiya|rayon|park|meydan|bağ|xiyaban|bulvar|qəsəbə|"
    r"körpü|mərkəz|fond|orden|medal|mükafat|kubok|təqaüd|universitet|məktəb|lisey|gimnaziya|teatr|"
    r"muzey|kitabxana|filarmoniya|stadion|aeroport|hava\s+limanı|xəstəxana|klinika|institut|akademiya|"
    r"zavod|kinostudiya|məscid|qala|karvansara|hamam|abidə|heykəl)",
    re.I | re.U,
)

# 4. Genitive human author/composer before a quoted literary/musical work + genre noun
_GEN_SUFFIX = r"(?:nın|nin|nun|nün|ın|in|un|ün)"
_GENRE_NOUNS = (
    r"(?:romans|opera|roman|nağıl|poema|şeir|pyes|hekayə|povest|simfoniya|balet|"
    r"komediya|faciə|dram|novella|elegiya|qəzəl|dastan|epopeya|süita|sonata|konsert)"
)
_GEN_AUTHOR_GENRE_RE = re.compile(
    rf"(?<!\w)([{UPPER}][{LOWER}]{{2,}}(?:\s+[{UPPER}][{LOWER}]{{2,}})?{_GEN_SUFFIX}),?\s+"
    rf"[«\"“][^»\"”\n]{{2,70}}[»\"”][{LOWER}]*\s+(?:adlı\s+)?{_GENRE_NOUNS}[{LOWER}]*",
    re.U,
)

# Non-person capitalized words that should never be treated as genitive authors or propagated
_NON_PERSON_CAPS = frozenset({
    "azərbaycan", "türkiyə", "rusiya", "iran", "gürcüstan", "ermənistan", "almaniya", "fransa",
    "ingiltərə", "britaniya", "italiya", "ispaniya", "çin", "yaponiya", "hindistan", "qazaxıstan",
    "özbəkistan", "türkmənistan", "qırğızıstan", "ukrayna", "belarus", "polşa", "macarıstan",
    "bakı", "gəncə", "sumqayıt", "şuşa", "naxçıvan", "şəki", "lənkəran", "quba", "şamaxı",
    "qarabağ", "abşeron", "xəzər", "qafqaz", "avropa", "asiya", "amerika", "şərq", "qərb",
    "dövlət", "respublika", "hökumət", "parlament", "nazirlik", "komitə", "agentlik", "idarə",
    "məhkəmə", "bank", "fond", "mərkəz", "universitet", "akademiya", "institut", "məktəb",
    "teatr", "muzey", "kitabxana", "şirkət", "birlik", "təşkilat", "partiya", "komissiya",
    "prezident", "nazir", "səfir", "deputat", "general", "professor", "akademik", "doktor",
    "sultan", "şah", "xan", "kral", "imperator", "xəlifə", "əmir",
})


def _inflect_forms(word: str) -> set[str]:
    """Generate standard Azerbaijani inflected surface forms of a capitalized name token."""
    out = {word}
    if len(word) < 3:
        return out
    low = az_lower(word)
    lv = next((c for c in reversed(low) if c in VOWELS), "a")
    vf = low[-1] in VOWELS
    back = lv in BACK_VOWELS
    narrow = {"a": "ı", "ı": "ı", "e": "i", "ə": "i", "i": "i", "o": "u", "u": "u", "ö": "ü", "ü": "ü"}[lv]
    out.add(word + ("y" if vf else "") + ("a" if back else "ə"))           # dat
    out.add(word + ("n" if vf else "") + narrow + "n")                     # gen
    out.add(word + ("n" if vf else "") + narrow)                           # acc
    out.add(word + "d" + ("a" if back else "ə"))                           # loc
    out.add(word + "d" + ("an" if back else "ən"))                         # abl
    out.add(word + ("y" if vf else "") + ("la" if back else "lə"))         # com
    return out


def _strip_case_stem(word: str) -> str:
    """Conservatively strip genitive/dative/ablative/comitative suffix to recover base name."""
    for suf in ("nın", "nin", "nun", "nün", "dan", "dən", "yla", "ylə", "ın", "in", "un", "ün", "ya", "yə", "la", "lə"):
        if word.endswith(suf) and len(word) - len(suf) >= 4:
            return word[: -len(suf)]
    return word


class R1NoDateRedactor(Redactor):
    """R1np without the context-blind DATE rule (EMAIL, IBAN, CARD, PHONE, IDCARD, TAXNUM, FIN, oğlu/qızı PATRONYMIC)."""

    def __init__(self) -> None:
        self.name = "R1np_nodate"
        self.rules = [r for r in build_rules(strict=True, passport=False) if r["label"] != "DATE"]

    def redact(self, text: str) -> list[Span]:
        cands = []
        for r in self.rules:
            for m in r["re"].finditer(text):
                if r["validator"] is None or r["validator"](m):
                    cands.append((m.start(), m.end(), r["label"], r["priority"]))
        cands.sort(key=lambda c: (-(c[1] - c[0]), c[3], c[0]))
        taken: list[tuple[int, int]] = []
        out: list[Span] = []
        for s, e, lab, _ in cands:
            if any(s < b and a < e for a, b in taken):
                continue
            taken.append((s, e))
            out.append(Span(s, e, lab, 1.0))
        out.sort(key=lambda sp: sp.start)
        return out


class StructuralPostProcessor(Redactor):
    """Configurable structural template & document-coreference post-processor around a base Redactor."""

    def __init__(
        self,
        inner: Redactor,
        name: str,
        *,
        use_r1_nodate: bool = False,
        use_ini: bool = False,
        use_nasab: bool = False,
        use_kin_hon: bool = False,
        use_gen_author: bool = False,
        use_doc_prop: bool = False,
    ) -> None:
        self.inner = inner
        self.name = name
        self.r1 = R1NoDateRedactor() if use_r1_nodate else None
        self.use_ini = use_ini
        self.use_nasab = use_nasab
        self.use_kin_hon = use_kin_hon
        self.use_gen_author = use_gen_author
        self.use_doc_prop = use_doc_prop

    def redact(self, text: str) -> list[Span]:
        return self.redact_many([text])[0]

    def redact_many(self, texts: list[str]) -> list[list[Span]]:
        base_preds = self.inner.redact_many(texts)
        out_all: list[list[Span]] = []
        for text, spans in zip(texts, base_preds):
            cur = list(spans)
            if self.r1 is not None:
                cur.extend(self.r1.redact(text))

            def overlaps(a: int, b: int) -> bool:
                return any(a < s.end and s.start < b for s in cur)

            # T1: Initials adjacent to already-detected SURNAME (or GIVENNAME)
            if self.use_ini:
                extra_ini: list[Span] = []
                for sp in cur:
                    if sp.label in ("SURNAME", "GIVENNAME"):
                        m_pre = _PRE_INI_RE.search(text[: sp.start])
                        if m_pre:
                            a, b = m_pre.start(1), m_pre.end(1)
                            if not overlaps(a, b):
                                extra_ini.append(Span(a, b, "GIVENNAME_INITIAL", 1.0))
                        if sp.label == "SURNAME":
                            m_post = _POST_INI_RE.match(text[sp.end :])
                            if m_post:
                                a, b = sp.end + m_post.start(1), sp.end + m_post.end(1)
                                if not overlaps(a, b):
                                    extra_ini.append(Span(a, b, "GIVENNAME_INITIAL", 1.0))
                cur.extend(extra_ini)

            # T2: Arabic `ibn / bin / binti <CapName>` patronymic
            if self.use_nasab:
                for m in _NASAB_RE.finditer(text):
                    a, b = m.start(), m.end()
                    # Add even if partially overlapping `Abbas` so `ibn ` is covered too
                    cur.append(Span(a, b, "PATRONYMIC", 1.0))

            # T3: Unquoted `<CapSurname> qardaşları` and non-eponym `<CapGiven> xan/şah/paşa`
            if self.use_kin_hon:
                for m in _QARDASLARI_RE.finditer(text):
                    after = text[m.end() : m.end() + 4]
                    if any(q in after for q in ('"', "»", "”")):
                        continue
                    a, b = m.start(1), m.end(1)
                    if az_lower(m.group(1)) not in _NON_PERSON_CAPS and not overlaps(a, b):
                        cur.append(Span(a, b, "SURNAME", 0.9))
                for m in _POST_HON_RE.finditer(text):
                    after = text[m.end() : m.end() + 35]
                    if _EPONYM_AFTER_RE.match(after):
                        continue
                    a, b = m.start(1), m.end(1)
                    if az_lower(m.group(1)) not in _NON_PERSON_CAPS and not overlaps(a, b):
                        cur.append(Span(a, b, "GIVENNAME", 0.9))

            # T4: Genitive human author/composer before `"<Work>" <literary/musical genre noun>`
            if self.use_gen_author:
                for m in _GEN_AUTHOR_GENRE_RE.finditer(text):
                    author_phrase = m.group(1)
                    base_start = m.start(1)
                    parts = list(re.finditer(rf"[{UPPER}][{LOWER}]+", author_phrase))
                    if any(az_lower(p.group(0)) in _NON_PERSON_CAPS for p in parts):
                        continue
                    if len(parts) == 1:
                        a, b = base_start + parts[0].start(), base_start + parts[0].end()
                        if not overlaps(a, b):
                            cur.append(Span(a, b, "SURNAME", 0.9))
                    elif len(parts) == 2:
                        a1, b1 = base_start + parts[0].start(), base_start + parts[0].end()
                        a2, b2 = base_start + parts[1].start(), base_start + parts[1].end()
                        if not overlaps(a1, b1):
                            cur.append(Span(a1, b1, "GIVENNAME", 0.9))
                        if not overlaps(a2, b2):
                            cur.append(Span(a2, b2, "SURNAME", 0.9))

            # T5: Within-document person coreference propagation
            if self.use_doc_prop:
                confident_forms: dict[str, str] = {}  # surface -> label
                for sp in cur:
                    if sp.label in ("GIVENNAME", "SURNAME") and sp.score >= 0.55:
                        surf = text[sp.start : sp.end].strip()
                        if " " in surf or len(surf) < 4 or not surf[0].isupper():
                            continue
                        if az_lower(surf) in _NON_PERSON_CAPS:
                            continue
                        stem = _strip_case_stem(surf)
                        if az_lower(stem) in _NON_PERSON_CAPS or len(stem) < 4:
                            continue
                        for f in _inflect_forms(stem) | _inflect_forms(surf):
                            confident_forms.setdefault(f, sp.label)
                if confident_forms:
                    pat = re.compile(
                        r"(?<![\w«\"“'])(" + "|".join(re.escape(k) for k in sorted(confident_forms, key=len, reverse=True)) + r")(?!\w)",
                        re.U,
                    )
                    for m in pat.finditer(text):
                        a, b = m.start(1), m.end(1)
                        if overlaps(a, b):
                            continue
                        after = text[b : b + 40]
                        if _EPONYM_AFTER_RE.match(after):
                            continue
                        # Also skip if `<Name> <CapSurname> Mərkəzi/küçəsi/...` (2-word eponym!)
                        m_next = re.match(rf"^\s+[{UPPER}][{LOWER}]+(.*)$", after, re.S)
                        if m_next and _EPONYM_AFTER_RE.match(m_next.group(1)):
                            continue
                        cur.append(Span(a, b, confident_forms[m.group(1)], 0.85))

            cur.sort(key=lambda s: (s.start, s.end))
            out_all.append(cur)
        return out_all


def score_oogdev(docs: list[dict], preds: list[list[Span]], pii_labels: set[str]) -> tuple[dict, list[dict]]:
    person_labels = {"GIVENNAME", "SURNAME", "PATRONYMIC"}
    leaked = total = person_leaked = person_total = 0
    by_lab = Counter()
    np_mask = np_tot = free_mask = free_tot = dist_tot = dist_hit = 0
    dump = []
    for d, pr in zip(docs, preds):
        t = d["text"]
        ivs = union_intervals(pr)
        covered = [False] * len(t)
        for a, b in ivs:
            for k in range(a, b):
                covered[k] = True
        gold_pii = [False] * len(t)
        for s in d["spans"]:
            if s["label"] in pii_labels:
                for k in range(s["start"], s["end"]):
                    gold_pii[k] = True
                need = [k for k in range(s["start"], s["end"]) if not t[k].isspace()]
                total += 1
                is_p = s["label"] in person_labels
                if is_p:
                    person_total += 1
                if not all(covered[k] for k in need):
                    leaked += 1
                    if is_p:
                        person_leaked += 1
                    by_lab[s["label"]] += 1
                    dump.append({
                        "id": d["id"], "family": d["family"], "label": s["label"],
                        "surface": t[s["start"]:s["end"]],
                        "context": t[max(0, s["start"] - 55):s["end"] + 55].replace("\n", " "),
                    })
            elif s["label"].startswith("DISTRACTOR_"):
                need = [k for k in range(s["start"], s["end"]) if not t[k].isspace()]
                dist_tot += 1
                if need and sum(covered[k] for k in need) / len(need) >= 0.5:
                    dist_hit += 1
        for k, ch in enumerate(t):
            if ch.isspace() or gold_pii[k]:
                continue
            np_tot += 1
            np_mask += covered[k]
            if d["family"] in ("pii_free", "hard_negative"):
                free_tot += 1
                free_mask += covered[k]
    fp_spans = sum(len(pr) for d, pr in zip(docs, preds) if d["family"] in ("pii_free", "hard_negative"))
    words_free = sum(len(d["text"].split()) for d in docs if d["family"] in ("pii_free", "hard_negative"))
    return {
        "leaked": leaked, "total": total, "leak_pct": round(100 * leaked / max(1, total), 2),
        "person_leaked": person_leaked, "person_total": person_total,
        "person_leak_pct": round(100 * person_leaked / max(1, person_total), 2),
        "leaked_by_label": dict(by_lab),
        "nonpii_pct": round(100 * np_mask / max(1, np_tot), 2),
        "free_pct": round(100 * free_mask / max(1, free_tot), 2),
        "fp_per_1k": round(1000 * fp_spans / max(1, words_free), 2),
        "dist_pct": round(100 * dist_hit / max(1, dist_tot), 1),
    }, dump


def main() -> None:
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g5_dir = ROOT / "models/final/az-pii-gliner-v5/models/gliner-v5-s42"
    g5_th_path = ROOT / "models/final/az-pii-gliner-v5/gliner_v5_label_thresholds.json"
    m5_dir = ROOT / "models/final/az-pii-mdeberta-v5-out/models/mdeberta-v5-best"

    g5_th = json.loads(g5_th_path.read_text(encoding="utf-8"))["label_thresholds"]
    dev_path = ROOT / "data/oog_dev/texts.jsonl"
    dev_man = json.loads((ROOT / "reports/06_oog_dev_manifest.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(dev_path.read_bytes()).hexdigest() == dev_man["texts_jsonl_sha256"]

    docs = [json.loads(l) for l in dev_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    texts = [d["text"] for d in docs]
    pii_labels = set(dev_man["pii_labels"])

    t0 = time.time()
    print(f"Running G5 + M5 on {len(docs)} oog_dev texts (device={dev})...", flush=True)
    g5_raw_red = EU.load_redactor(g5_dir, kind="gliner", threshold=0.10, device=dev)
    g5_raw = g5_raw_red.redact_many(texts)
    del g5_raw_red
    if dev == "cuda":
        torch.cuda.empty_cache()

    m5_raw_red = EU.load_redactor(m5_dir, kind="token", min_prob=0.15, device=dev)
    m5_raw = m5_raw_red.redact_many(texts)

    # Also evaluate on gen2/val.jsonl to verify zero F1 regression / neutral budget!
    val_records = EU.read_jsonl(ROOT / "data/gen2/val.jsonl")
    val_texts = [r["text"] for r in val_records]
    m5_val_raw = m5_raw_red.redact_many(val_texts)
    del m5_raw_red
    if dev == "cuda":
        torch.cuda.empty_cache()

    g5_val_red = EU.load_redactor(g5_dir, kind="gliner", threshold=0.10, device=dev)
    g5_val_raw = g5_val_red.redact_many(val_texts)
    del g5_val_red
    if dev == "cuda":
        torch.cuda.empty_cache()

    print(f"Inference complete in {time.time() - t0:.1f}s", flush=True)

    class Precomputed(Redactor):
        def __init__(self, map_by_text: dict[str, list[Span]], keep_fn, name: str):
            self.map = map_by_text
            self.keep = keep_fn
            self.name = name

        def redact(self, t: str) -> list[Span]:
            return [s for s in self.map[t] if self.keep(s)]

        def redact_many(self, ts: list[str]) -> list[list[Span]]:
            return [self.redact(t) for t in ts]

    g_map = {t: s for t, s in zip(texts, g5_raw)}
    g_map.update({t: s for t, s in zip(val_texts, g5_val_raw)})
    m_map = {t: s for t, s in zip(texts, m5_raw)}
    m_map.update({t: s for t, s in zip(val_texts, m5_val_raw)})

    g5_tuned = Precomputed(g_map, lambda s: s.score >= g5_th.get(s.label, 0.4), "G5_tuned")
    g5_ge20 = Precomputed(g_map, lambda s: s.score >= 0.20, "G5_ge20")
    m5_50 = Precomputed(m_map, lambda s: s.score >= 0.50, "M5_50")

    u_tuned = Union([g5_tuned, m5_50], "G5_tuned+M5_50")
    u_ge20 = Union([g5_ge20, m5_50], "G5_ge20+M5_50")

    configs = [
        ("1. G5_tuned+M5_50 (base)", u_tuned, {}),
        ("2. + R1np_nodate + T1_ini", u_tuned, dict(use_r1_nodate=True, use_ini=True)),
        ("3. + T2_ibn", u_tuned, dict(use_r1_nodate=True, use_ini=True, use_nasab=True)),
        ("4. + T3_kin_hon", u_tuned, dict(use_r1_nodate=True, use_ini=True, use_nasab=True, use_kin_hon=True)),
        ("5. + T4_gen_author", u_tuned, dict(use_r1_nodate=True, use_ini=True, use_nasab=True, use_kin_hon=True, use_gen_author=True)),
        ("6. + T5_doc_prop (ALL on G5_tuned+M5_50)", u_tuned, dict(use_r1_nodate=True, use_ini=True, use_nasab=True, use_kin_hon=True, use_gen_author=True, use_doc_prop=True)),
        ("7. G5_ge20+M5_50 (base)", u_ge20, {}),
        ("8. G5_ge20+M5_50 + R1+T1+T2+T3+T4", u_ge20, dict(use_r1_nodate=True, use_ini=True, use_nasab=True, use_kin_hon=True, use_gen_author=True)),
        ("9. G5_ge20+M5_50 + ALL (+T5_doc_prop)", u_ge20, dict(use_r1_nodate=True, use_ini=True, use_nasab=True, use_kin_hon=True, use_gen_author=True, use_doc_prop=True)),
    ]

    print(
        f"\n{'Variant':42s} {'TotLeak(829)':>14s} {'PersLeak(814)':>15s} {'OOG50%(G+S)':>13s} "
        f"{'nonPII%':>8s} {'Free%':>7s} {'Dist%':>7s} {'ValFree%':>9s} {'LeakedByLabel'}"
    )
    summary_out = {}
    best_dump = []
    for label, base_u, kw in configs:
        red = StructuralPostProcessor(base_u, label, **kw) if kw else base_u
        pr_dev = red.redact_many(texts)
        m_strict, dump = score_oogdev(docs, pr_dev, pii_labels)
        m_oog50 = EU.eval_oog_records(docs, pr_dev, n_boot=1000)
        pr_val = red.redact_many(val_texts)
        m_val = EU.eval_gen2_records(val_records, pr_val)
        ci = m_oog50["bootstrap_ci"]["names_leak_rate_ci"]
        print(
            f"{label:42s} {m_strict['leaked']:4d} ({m_strict['leak_pct']:5.2f}%) "
            f"{m_strict['person_leaked']:4d} ({m_strict['person_leak_pct']:5.2f}%) "
            f"{100*m_oog50['names_leak_rate']:5.2f}%[≤{100*ci['hi']:.1f}%] "
            f"{m_strict['nonpii_pct']:7.2f}% {m_strict['free_pct']:6.2f}% {m_strict['dist_pct']:6.1f}% "
            f"{m_val['pii_free']['neutral_char_pct']:8.2f}% {m_strict['leaked_by_label']}",
            flush=True,
        )
        summary_out[label] = {"strict_oogdev": m_strict, "oog50_scorer": m_oog50, "gen2_val_pii_free": m_val["pii_free"]}
        if label.startswith("9."):
            best_dump = dump

    out_path = ROOT / "outputs" / "v5_template_ablation_oogdev.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"results": summary_out, "remaining_leaks_variant9": best_dump}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nRemaining leaks in Variant 9 ({len(best_dump)}):")
    for i, x in enumerate(best_dump, 1):
        print(f"  {i:2d}. [{x['family']} | {x['label']}] {x['surface']!r} <-- {x['context']!r}")


if __name__ == "__main__":
    main()
