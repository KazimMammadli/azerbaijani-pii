import numpy as np
import pytest

from leak_fixture import make_doc, make_page
from src.leak import align as A
from src.leak import score as S
from src.leak import stats as ST
from src.leak import tables as TB
from src.redact.base import Span


def run(parts, ocr, spans, T=0.7, page_no=1):
    doc = make_doc(parts)
    pg = doc["pages"][0]
    text = pg["text"] if ocr is None else ocr
    al = A.align_page(pg["text"], text, A.page_mentions(doc, page_no))
    recs, page = S.score_page(doc, page_no, text, al, spans, T)
    return doc, recs, page


def by_id(recs):
    return {r["mention_id"]: r for r in recs}


def test_status_at_boundaries():
    assert S.status_at(None, None, 0.7) == "ocr_lost"
    assert S.status_at(0.69, 1.0, 0.7) == "ocr_lost"
    assert S.status_at(0.70, 0.49, 0.7) == "leaked"
    assert S.status_at(0.70, 0.50, 0.7) == "redacted"
    assert S.status_at(1.0, 0.0, 0.7) == "leaked"


def test_coverage_counts_non_whitespace_characters_only():
    text = "ab  cd ef"
    assert S.coverage(text, [(0, 2)], 0, 9) == (2, 6)
    assert S.coverage(text, [(0, 9)], 0, 9) == (6, 6)
    assert S.coverage(text, [], 0, 9) == (0, 6)


def test_fifty_percent_rule():
    parts = ["x ", ("ABCDEFGHIJ", "FIN", {}), " y"]       # 10 characters at 2..12
    for covered, want in ((4, "leaked"), (5, "redacted"), (10, "redacted"), (0, "leaked")):
        spans = [Span(2, 2 + covered, "FIN")] if covered else []
        _, recs, _ = run(parts, None, spans)
        assert recs[0]["status"] == want, covered
        assert recs[0]["cover_frac"] == covered / 10


def test_status_redacted_leaked_lost_and_flags():
    parts = [("Əliyev", "SURNAME", {"has_diacritic": True}), " ", ("0J1C3D0", "FIN", {}), " ", ("Fidan", "GIVENNAME", {}), " Bakı"]
    ocr = "Aliyev 0Ј1С3D0 ###### Bakı"                    # diacritic dropped, look-alikes, given name destroyed
    spans = [Span(7, 14, "FIN")]
    _, recs, _ = run(parts, ocr, spans)
    r = recs
    assert [x["status"] for x in r] == ["leaked", "redacted", "ocr_lost"]
    assert r[0]["exact"] is False and r[0]["lookalike"] is False and r[0]["corruption"] == "diacritic_only"
    assert r[0]["has_diacritic"] is True
    assert r[1]["exact"] is False and r[1]["exact_folded"] is True and r[1]["lookalike"] is True and r[1]["corruption"] == "lookalike_only"
    assert r[1]["sim"] == 1.0 and r[1]["sim_raw"] < 1.0
    assert r[2]["sim"] is None or r[2]["sim"] < 0.7


def test_label_ok_uses_the_compatible_label_map():
    parts = [("B5EMQE4", "FIN", {}), " ", ("Vəli oğlu", "PATRONYMIC", {}), " ", ("Rəşad", "GIVENNAME", {})]
    spans = [Span(0, 7, "IDCARDNUM"), Span(8, 17, "GIVENNAME"), Span(18, 23, "CITY")]
    _, recs, _ = run(parts, None, spans)
    assert [r["status"] for r in recs] == ["redacted"] * 3
    assert [r["label_ok"] for r in recs] == [True, True, False]


def test_distractors_are_scored_but_flagged_as_distractors():
    parts = ["Tel ", ("+994 50 123 45 67", "TELEPHONENUM", {"group": "contact"}), " ofis ", ("+994 12 345 67 89", "TELEPHONENUM", {"kind": "distractor"})]
    spans = [Span(4, 21, "TELEPHONENUM"), Span(27, 44, "TELEPHONENUM")]
    _, recs, page = run(parts, None, spans)
    assert [(r["kind"], r["status"]) for r in recs] == [("pii", "redacted"), ("distractor", "redacted")]
    assert page["red_on_pii"] == 13 and page["red_on_distractor"] == 13 and page["red_neutral"] == 0


def test_over_redaction_accounting_neutral_pii_and_distractor():
    parts = ["Mən ", ("Fidan", "GIVENNAME", {}), " bu gün ", ("45,80 ₼", "MONEY", {"kind": "distractor"}), " ödədim."]
    text = "Mən Fidan bu gün 45,80 ₼ ödədim."
    spans = [Span(4, 9, "GIVENNAME"), Span(10, 16, "TIME"), Span(17, 22, "X"), Span(25, 31, "Y")]    # PII, neutral, distractor part, neutral
    _, recs, page = run(parts, None, spans)
    assert page["red_chars"] == 5 + 5 + 5 + 6 - 0
    assert page["red_on_pii"] == 5
    assert page["red_on_distractor"] == 5          # "45,80" inside the aligned "45,80 ₼"
    assert page["red_neutral"] == page["red_chars"] - 10
    assert page["n_neutral_spans"] == 2


def test_initials_redaction_counts_as_neutral():
    parts = [("Əliyev", "SURNAME", {}), " ", ("R", "GIVENNAME_INITIAL", {}), "."]
    _, recs, page = run(parts, None, [Span(0, 6, "SURNAME"), Span(7, 8, "GIVENNAME")])
    assert len(recs) == 1 and recs[0]["status"] == "redacted"
    assert page["red_neutral"] == 1


def test_children_diagnostics_for_address():
    parts = [("Bakı, ", "ADDRESS", {"group": "quasi"}), ]
    doc = make_doc([("Zirvə küçəsi 22, Sumqayıt", "ADDRESS", {"group": "quasi"})])
    pg = doc["pages"][0]
    addr = pg["entities"][0]
    kids = []
    for lab, t, off in (("STREET", "Zirvə küçəsi", 0), ("BUILDINGNUM", "22", 13), ("CITY", "Sumqayıt", 17)):
        kids.append({"mention_id": f"c{lab}", "label": lab, "text": t, "start": addr["start"] + off, "end": addr["start"] + off + len(t),
                     "is_pii": True, "kind": "pii", "group": "quasi", "surface": "base", "role": None, "has_diacritic": None,
                     "parent": addr["mention_id"], "top_level": False, "entity_id": "x", "person_id": None})
    pg["entities"] += kids
    text = pg["text"]
    al = A.align_page(text, text, A.page_mentions(doc, 1))
    recs, _ = S.score_page(doc, 1, text, al, [Span(0, 12, "STREET"), Span(17, 25, "CITY")], 0.7)
    ch = {c["label"]: c["status"] for c in recs[0]["children"]}
    assert ch == {"STREET": "redacted", "BUILDINGNUM": "leaked", "CITY": "redacted"}
    assert recs[0]["status"] == "redacted"            # 20 of 22 non-space characters covered


def test_corruption_classification():
    c = S.corruption
    assert c("Əliyev", "Əliyev")["cat"] == "exact"
    assert c("Əliyev", "Aliyev")["cat"] == "diacritic_only"
    assert c("Əliyev", "Әliyev") == {"cat": "lookalike_only", "flags": ["lookalike"], "lookalike_any": True}
    assert c("B5EMQE4", "B5EMQF4")["cat"] == "other_only"
    assert c("W01FY7R", "VO1FY7R")["flags"] == ["digit_letter", "other"] and c("W01FY7R", "VO1FY7R")["cat"] == "mixed"
    assert c("AA5033864", "АА5033864")["cat"] == "lookalike_only"
    assert c("AZE4107053", "AZE4107O53")["cat"] == "digit_letter_only"
    assert c("Fidan", "Fida")["cat"] == "other_only"


# ----------------------------------------------------------------------------------------- aggregation
def _sys(redactor, docs_spans, T=0.7):
    """Build a Sys from several one-page documents: [(parts, ocr or None, spans, doc_id)]."""
    mentions, pages = [], []
    for parts, ocr, spans, did in docs_spans:
        doc = make_doc(parts, doc_id=did)
        pg = doc["pages"][0]
        text = pg["text"] if ocr is None else ocr
        al = A.align_page(pg["text"], text, A.page_mentions(doc, 1))
        m, p = S.score_page(doc, 1, text, al, spans, T)
        mentions += m
        pages.append(p)
    return TB.Sys(redactor, "e", "C1", {}, mentions, pages)


def _corpus():
    # doc a: one leaked FIN and one redacted name -> leaking page; doc b: everything redacted; doc c: FIN lost; doc d: quasi only, leaked
    return [
        (["FİN ", ("B5EMQE4", "FIN", {}), " ", ("Rəşad", "GIVENNAME", {})], None, [Span(12, 17, "GIVENNAME")], "a"),
        (["FİN ", ("W2D5YRA", "FIN", {}), " ", ("Fidan", "GIVENNAME", {})], None, [Span(4, 11, "FIN"), Span(12, 17, "GIVENNAME")], "b"),
        (["FİN ", ("KKM6VU6", "FIN", {})], "FİN #######", [], "c"),
        (["Şəhər ", ("Bakı", "CITY", {"group": "quasi"})], None, [], "d"),
    ]


def test_page_level_leakage_and_denominators():
    s = _sys("Rx", _corpus())
    ctx = TB.Ctx(["a", "b", "c", "d"])
    nu, de = ctx.page_ratio(s, "dc", 0.7)
    assert nu.tolist() == [1, 0, 0, 0] and de.tolist() == [1, 1, 1, 0]       # d has no direct/contact mention
    nu, de = ctx.page_ratio(s, "dc", 0.7, upper=True)
    assert nu.tolist() == [1, 0, 1, 0]                                        # c counts when ocr_lost is treated as leaked
    nu, de = ctx.page_ratio(s, "quasi", 0.7)
    assert nu.tolist() == [0, 0, 0, 1] and de.tolist() == [0, 0, 0, 1]
    nu, de = ctx.page_ratio(s, "any", 0.7)
    assert nu.tolist() == [1, 0, 0, 1] and de.tolist() == [1, 1, 1, 1]


def test_recall_lost_and_threshold_variation():
    s = _sys("Rx", _corpus())
    ctx = TB.Ctx(["a", "b", "c", "d"])
    nu, de = TB.recall_nd(ctx, s, 0.7)
    assert nu.sum() == 3 and de.sum() == 5            # redacted: a-name, b-FIN, b-name ; present = 5 (c FIN lost)
    nu, de = TB.lost_nd(ctx, s, 0.7)
    assert nu.sum() == 1 and de.sum() == 6
    nu, de = TB.lost_nd(ctx, s, 0.0)                  # at T = 0 nothing with an alignment is lost
    assert nu.sum() <= 1
    nu, de = TB.leak_nd(ctx, s, 0.7)
    assert nu.sum() == 2


def test_statuses_can_be_recomputed_for_another_T_from_stored_fields():
    parts = [("ABCDEFGHIJ", "FIN", {})]
    s = _sys("Rx", [(parts, "ABCDEFGxxx", [], "a")])
    r = s.mentions[0]
    assert r["sim"] == pytest.approx(0.7)
    assert s.status(r, 0.7) == "leaked" and s.status(r, 0.75) == "ocr_lost" and s.status(r, 0.5) == "leaked"


def test_bootstrap_is_deterministic_and_brackets_the_point_estimate():
    num, den = np.array([1, 0, 0, 1, 1, 0, 0, 1.0]), np.ones(8)
    idx1, idx2 = ST.boot_indices(8), ST.boot_indices(8)
    assert (idx1 == idx2).all() and idx1.shape == (ST.N_BOOT, 8)
    p, lo, hi, n = ST.ratio_ci(num, den, idx1)
    assert p == 0.5 and lo <= p <= hi and 0 < lo and hi < 1 and n == 8
    assert ST.ratio_ci(num, den, idx1)[1:3] == (lo, hi)


def test_bootstrap_degenerate_and_paired_difference():
    idx = ST.boot_indices(6)
    one = np.ones(6)
    assert ST.ratio_ci(one, one, idx)[:3] == (1.0, 1.0, 1.0)
    a, b = np.array([1, 1, 1, 0, 1, 1.0]), np.array([0, 1, 0, 0, 1, 0.0])
    d, lo, hi = ST.paired_diff_ci(a, one, b, one, idx)
    assert d == pytest.approx(5 / 6 - 2 / 6) and lo <= d <= hi
    d0, lo0, hi0 = ST.paired_diff_ci(a, one, a, one, idx)
    assert (d0, lo0, hi0) == (0.0, 0.0, 0.0)           # identical systems: zero difference, zero-width CI


def test_paired_ci_is_narrower_than_independent_when_systems_are_correlated():
    rnd = np.random.default_rng(0)
    n = 60
    base = (rnd.random(n) < 0.5).astype(float)
    other = base.copy()
    other[:3] = 1 - other[:3]
    one = np.ones(n)
    idx = ST.boot_indices(n)
    d, lo, hi = ST.paired_diff_ci(base, one, other, one, idx)
    pa, la, ha, _ = ST.ratio_ci(base, one, idx)
    pb, lb, hb, _ = ST.ratio_ci(other, one, idx)
    assert (hi - lo) < (ha - la) + (hb - lb)
    # against a difference built from two INDEPENDENT index matrices the paired interval must be less than half as wide
    idx2 = ST.boot_indices(n, seed=ST.SEED + 1)
    indep = ST._ratio(base, one, idx) - ST._ratio(other, one, idx2)
    ilo, ihi = np.nanpercentile(indep, [2.5, 97.5])
    assert (hi - lo) < 0.5 * (ihi - ilo)


def test_formatting():
    assert ST.fmt_rate(0.5, 0.4, 0.6) == "50.0% [40.0, 60.0]"
    assert ST.fmt_diff(0.1, 0.05, 0.2).endswith("\u2020")
    assert ST.fmt_diff(0.1, 0.05, 0.2, mark="").endswith("]")
    assert not ST.fmt_diff(0.1, -0.05, 0.2).endswith("\u2020")


def test_two_page_document_page_level_denominator_and_numerator():
    # one document, two pages: page 1 leaks (FIN not redacted), page 2 is fully redacted
    d1 = make_doc(["FİN ", ("B5EMQE4", "FIN", {}), " ", ("Rəşad", "GIVENNAME", {})], doc_id="a")
    p2 = make_page(["FİN ", ("W2D5YRA", "FIN", {}), " ", ("Fidan", "GIVENNAME", {})], page_no=2)
    d1["pages"].append(p2)
    mentions, pages = [], []
    for page_no, spans in ((1, [Span(12, 17, "GIVENNAME")]), (2, [Span(4, 11, "FIN"), Span(12, 17, "GIVENNAME")])):
        text = next(p for p in d1["pages"] if p["page_no"] == page_no)["text"]
        al = A.align_page(text, text, A.page_mentions(d1, page_no))
        m, pg = S.score_page(d1, page_no, text, al, spans, 0.7)
        mentions += m
        pages.append(pg)
    s = TB.Sys("Rx", "e", "C1", {}, mentions, pages)
    ctx = TB.Ctx(["a"])
    nu, de = ctx.page_ratio(s, "dc", 0.7)
    assert (nu.tolist(), de.tolist()) == ([1.0], [2.0])


def test_readable_only_page_rate_and_unreadable_count():
    s = _sys("Rx", _corpus())
    ctx = TB.Ctx(["a", "b", "c", "d"])
    nu, de = ctx.page_ratio(s, "dc", 0.7)
    nr, dr = ctx.page_ratio(s, "dc", 0.7, readable=True)
    assert de.tolist() == [1, 1, 1, 0] and dr.tolist() == [1, 1, 0, 0]          # page c: its only direct mention is ocr_lost
    assert ctx.unreadable_pages(s, "dc", 0.7) == (3, 1)


def test_dropped_resamples_are_counted():
    ctx = TB.Ctx(["a", "b", "c", "d"])
    num, den = np.array([1.0, 0, 0, 0]), np.array([1.0, 0, 0, 0])      # only document a has a denominator
    k = ctx.dropped((num, den))
    assert 0 < k < ST.N_BOOT
    assert k == int((den[ctx.idx].sum(1) <= 0).sum())


def test_linear_ci_matches_paired_difference():
    idx = ST.boot_indices(8)
    a, b = np.array([1, 0, 1, 1, 0, 0, 1, 1.0]), np.array([0, 0, 1, 0, 0, 1, 0, 1.0])
    one = np.ones(8)
    assert ST.linear_ci([(1, a, one), (-1, b, one)], idx) == ST.paired_diff_ci(a, one, b, one, idx)


def test_patronymic_is_scored_by_the_fathers_name_child():
    doc = make_doc([("Nadir oğlundan", "PATRONYMIC", {})])
    pg = doc["pages"][0]
    par = pg["entities"][0]
    pg["entities"].append({"mention_id": "c1", "label": "GIVENNAME", "text": "Nadir", "start": 0, "end": 5, "is_pii": True, "kind": "pii",
                           "group": "direct", "surface": "base", "role": "patronymic_part", "has_diacritic": False,
                           "parent": par["mention_id"], "top_level": False, "entity_id": "x", "person_id": None})
    text = pg["text"]
    al = A.align_page(text, text, A.page_mentions(doc, 1))
    recs, _ = S.score_page(doc, 1, text, al, [Span(0, 5, "GIVENNAME")], 0.7)       # only the father's name is covered (5 of 13 characters)
    r = recs[0]
    assert r["cover_frac_whole"] == pytest.approx(5 / 13) and r["cover_frac"] == 1.0
    assert r["status"] == "redacted"


def test_page_cell_reports_unreadable_pages_instead_of_zero():
    from src.leak.report import pcell
    ctx = TB.Ctx(["a", "b", "c", "d"])
    s = _sys("Rx", _corpus())
    cell = pcell(ctx, s, 0.7)                      # 3 pages at risk, 1 unreadable (doc c)
    assert "readable-only" in cell and "1 of 3 pages unreadable" in cell
    lost = _sys("Rx", [(["FİN ", ("B5EMQE4", "FIN", {})], "#" * 11, [], "a"), (["FİN ", ("W2D5YRA", "FIN", {})], "#" * 11, [], "b")])
    ctx2 = TB.Ctx(["a", "b"])
    assert pcell(ctx2, lost, 0.7).startswith("n/a (unreadable: 2 of 2 pages)")
    from src.leak.report import rate_n
    assert rate_n(ctx2, TB.recall_nd(ctx2, lost, 0.7)) == "n/a (unreadable)"
