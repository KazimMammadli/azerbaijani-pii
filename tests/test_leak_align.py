import random

import numpy as np
from rapidfuzz.distance import Levenshtein

from leak_fixture import make_doc, make_page
from src.leak import align as A
from src.leak import validation as V


def test_sellers_cost_equals_brute_force_and_trace_gives_an_optimal_span():
    rnd = random.Random(0)
    for _ in range(400):
        s = "".join(rnd.choice("abc") for _ in range(rnd.randint(1, 6)))
        o = "".join(rnd.choice("abc ") for _ in range(rnd.randint(1, 14)))
        D = A.sellers_matrix(A._codes(s), A._codes(o))
        best = min(Levenshtein.distance(s, o[i:j]) for i in range(len(o) + 1) for j in range(i, len(o) + 1))
        assert D[len(s)].min() == best
        j = int(D[len(s)].argmin())
        st = A._trace_start(D, A._codes(s), A._codes(o), j)
        assert Levenshtein.distance(s, o[st:j]) == best


def test_find_spans_finds_every_occurrence_non_overlapping_best_first():
    sp = A.find_spans("Fidan", "Fidan x Fidan y Fidxn")
    assert [(a, b) for a, b, _ in sp][:2] == [(0, 5), (8, 13)]
    assert all(sim >= A.CAND_FLOOR for _, _, sim in sp)
    ivs = sorted((a, b) for a, b, _ in sp)
    assert all(b1 <= a2 for (a1, b1), (a2, b2) in zip(ivs, ivs[1:]))


def test_whitespace_is_neutral_for_matching():
    sp = A.find_spans("Əkrəm Rəsul oğlundan", "x Əkrəm Rəsul\noğlundan y")
    assert sp[0][2] == 1.0                       # newline == space: still an exact match
    assert (sp[0][0], sp[0][1]) == (2, 2 + len("Əkrəm Rəsul oğlundan"))


def _align(parts, ocr):
    doc = make_doc(parts)
    pg = doc["pages"][0]
    return doc, pg, A.align_page(pg["text"], ocr, A.page_mentions(doc, 1))


def test_exact_text_aligns_each_mention_to_its_own_span():
    doc, pg, al = _align(["Mən ", ("Fidan", "GIVENNAME", {}), " ", ("Ömərova", "SURNAME", {}), " Bakıda."], None or "Mən Fidan Ömərova Bakıda.")
    assert [(a.ocr_start, a.ocr_end, a.sim) for a in al] == [(4, 9, 1.0), (10, 17, 1.0)]


def test_lookalike_letters_do_not_cost_similarity_but_are_recorded():
    doc, pg, al = _align(["FİN: ", ("0J1C3D0", "FIN", {}), "."], "FİN: 0Ј1С3D0.")
    a = al[0]
    assert a.sim == 1.0 and a.sim_raw < 1.0
    assert (a.ocr_start, a.ocr_end) == (5, 12)


def test_same_name_three_times_is_assigned_one_to_one():
    parts = ["A ", ("Fidan", "GIVENNAME", {}), " b. C ", ("Fidan", "GIVENNAME", {}), " d. E ", ("Fidan", "GIVENNAME", {}), " f."]
    doc = make_doc(parts)
    text = doc["pages"][0]["text"]
    al = A.align_page(text, text, A.page_mentions(doc, 1))
    spans = [(a.ocr_start, a.ocr_end) for a in al]
    assert spans == [(a.gt_start, a.gt_end) for a in al]
    assert len(set(spans)) == 3


def test_two_occurrences_in_ocr_for_three_mentions_leaves_one_unaligned_and_none_shared():
    parts = ["A ", ("Fidan", "GIVENNAME", {}), " b. C ", ("Fidan", "GIVENNAME", {}), " d. E ", ("Fidan", "GIVENNAME", {}), " f."]
    doc = make_doc(parts)
    ocr = "A Fidan b. C Fidan d. E ##### f."          # the third occurrence is destroyed
    al = A.align_page(doc["pages"][0]["text"], ocr, A.page_mentions(doc, 1))
    ok = [a for a in al if a.aligned and a.sim >= 0.7]
    assert len(ok) == 2
    assert al[2].sim is None or al[2].sim < 0.7
    assert len({(a.ocr_start, a.ocr_end) for a in ok}) == 2


def test_context_assigns_repeated_strings_to_the_right_occurrence_after_reordering():
    parts = ["Doğum yeri: ", ("Quba", "CITY", {"group": "quasi"}), " .\nŞirkət ünvanı: ", ("Quba", "CITY", {"kind": "distractor"}), " ."]
    doc = make_doc(parts)
    pg = doc["pages"][0]
    ocr = "Şirkət ünvanı: Quba .\nDoğum yeri: Quba ."      # the two lines swapped
    al = A.align_page(pg["text"], ocr, A.page_mentions(doc, 1))
    assert ocr[al[0].ocr_start - 12:al[0].ocr_start] == "Doğum yeri: "
    assert ocr[:al[1].ocr_start] == "Şirkət ünvanı: "


def test_word_boundary_prefers_a_clean_standalone_occurrence():
    parts = ["Şəhər ", ("Bakı", "CITY", {}), " yaxşıdır."]
    doc = make_doc(parts)
    ocr = "Bakıxanov küçəsi. Şəhər Bakı yaxşıdır."
    al = A.align_page(doc["pages"][0]["text"], ocr, A.page_mentions(doc, 1))
    assert ocr[al[0].ocr_start:al[0].ocr_end] == "Bakı" and al[0].ocr_start == ocr.index("Şəhər Bakı") + 6


def test_unrelated_text_gives_no_alignment_above_floor():
    doc, pg, al = _align([("AZE4107053", "IDCARDNUM", {})], "Salam dünya, necəsən bu gün hava yaxşıdır")
    assert not al[0].aligned or al[0].sim < 0.5


def test_initials_are_not_aligned():
    doc = make_doc(["Əliyev ", ("R", "GIVENNAME_INITIAL", {}), ". ", ("Əliyev", "SURNAME", {})])
    ms = A.page_mentions(doc, 1)
    assert [e["label"] for e in ms] == ["SURNAME"]


def test_identity_alignment_for_c0():
    doc = make_doc(["x ", ("Fidan", "GIVENNAME", {}), " y"])
    al = A.identity_alignment(A.page_mentions(doc, 1))
    assert (al[0].ocr_start, al[0].ocr_end, al[0].sim, al[0].sim_raw) == (2, 7, 1.0, 1.0)


def test_many_repeated_strings_need_enough_candidates():
    parts = []
    for i in range(14):
        parts += [f"{i}. ay: ", ("384,81 ₼", "MONEY", {"kind": "distractor"}), "\n"]
    doc = make_doc(parts)
    text = doc["pages"][0]["text"]
    al = A.align_page(text, text, A.page_mentions(doc, 1))
    assert all(a.aligned and (a.ocr_start, a.ocr_end) == (a.gt_start, a.gt_end) for a in al)


def test_shuffled_page_keeps_true_spans_consistent():
    doc = make_doc(["Line one ", ("Fidan", "GIVENNAME", {}), "\nLine two ", ("Quba", "CITY", {}), "\nLine three"])
    pg = doc["pages"][0]
    ms = A.page_mentions(doc, 1)
    for seed in range(10):
        text, true = V.shuffled_page(pg["text"], ms, random.Random(seed))
        for e in ms:
            s, e_ = true[e["mention_id"]]
            assert text[s:e_] == e["text"]
        al = A.align_page(pg["text"], text, ms)
        assert [(a.ocr_start, a.ocr_end) for a in al] == [true[e["mention_id"]] for e in ms]


def test_child_alignment_is_confined_to_the_parent_span():
    ocr = "Bakı, Sahil küçəsi 12 ... Sahil küçəsi 99"
    parent = A.Aligned("m1", "ADDRESS", "pii", 0, 10, "x", 0, 21, 1.0, 1.0, 1.0, 1)
    hit = A.align_child("Sahil küçəsi", ocr, parent)
    assert hit and hit[0] == 6
    assert A.align_child("Sahil küçəsi", ocr, A.Aligned("m", "L", "pii", 0, 1, "x")) is None


def test_deleting_one_of_k_repeated_names_leaves_exactly_k_minus_one_present():
    for k in (2, 3, 5):
        for deleted in range(k):
            parts = []
            for i in range(k):
                parts += [f"Sətir {i}: ", ("Fidan", "GIVENNAME", {}), f" sonra {i}.\n"]
            doc = make_doc(parts)
            text = doc["pages"][0]["text"]
            lines = text.split("\n")
            lines[deleted] = f"Sətir {deleted}:  sonra {deleted}."          # the name is removed from its line
            ocr = "\n".join(lines)
            al = A.align_page(text, ocr, A.page_mentions(doc, 1))
            present = [a for a in al if a.aligned and a.sim >= 0.7]
            assert len(present) == k - 1, (k, deleted)
            assert len({(a.ocr_start, a.ocr_end) for a in present}) == k - 1
            assert al[deleted] not in present                              # context gives the surviving copies to their own mentions
