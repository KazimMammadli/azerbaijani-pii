import random
import string

import pytest

from src.generator import pii as G
from src.redact.base import R0, Span, union_intervals, validate_spans
from src.redact.compose import Homoglyph, Memo, Union
from src.redact.oracle import OracleRedactor
from src.redact.rules import RuleRedactor, iban_mod97_ok, luhn_ok

R1 = RuleRedactor(strict=True)
R1L = RuleRedactor(strict=False)


def found(text, red=R1):
    return [(text[s.start:s.end], s.label) for s in red.redact(text)]


def labels(text, red=R1):
    return {lab for _, lab in found(text, red)}


# --------------------------------------------------------------------------- validators
def test_luhn_and_mod97_validators():
    assert luhn_ok("4111111111111111") and not luhn_ok("4111111111111112")
    assert iban_mod97_ok("AZ21NABZ00000000137010001944")
    assert iban_mod97_ok("AZ21 NABZ 0000 0000 1370 1000 1944")
    assert not iban_mod97_ok("AZ22NABZ00000000137010001944")


# --------------------------------------------------------------------------- phone, email
@pytest.mark.parametrize("t", ["+994 50 123 45 67", "+994501234567", "050 123 45 67", "(012) 345 67 89", "+994 12 345 67 89",
                               "+994-50-123-45-67", "+994 50 123 45 67", "994501234567", "0501234567"])
def test_phone_formats(t):
    assert found(f"Tel: {t}, mail") == [(t, "TELEPHONENUM")]


def test_phone_negatives():
    assert found("kod 020488292453 sonu") == []                  # 12-digit code is not a phone
    assert found("1234567891") == [("1234567891", "TAXNUM")]    # 10 digits not starting with 0 is a VOEN, not a phone
    assert "TELEPHONENUM" not in labels("hesab 12345678901234567")


@pytest.mark.parametrize("t", ["fidan.omerova@example.net", "r.qurbetov@example.net", "info@zirronixbank.example", "a_b-c+d@x.co.uk"])
def test_email(t):
    assert found(f"e-poçt: {t}.") == [(t, "EMAIL")]


# --------------------------------------------------------------------------- card, IBAN
def test_card_needs_luhn_in_strict_mode():
    good, bad = "4111 1111 1111 1111", "4111 1111 1111 1112"
    assert found(f"kart {good} ok") == [(good, "CREDITCARDNUMBER")]
    assert found(f"kart {bad} ok") == []
    assert found(f"kart {bad} ok", R1L) == [(bad, "CREDITCARDNUMBER")]
    assert found("kart 4111111111111111") == [("4111111111111111", "CREDITCARDNUMBER")]
    assert found("kart 4111-1111-1111-1111") == [("4111-1111-1111-1111", "CREDITCARDNUMBER")]


def test_iban_mod97_spaced_and_compact_and_lenient():
    iban = "AZ21NABZ00000000137010001944"
    spaced = " ".join(iban[i:i + 4] for i in range(0, 28, 4))
    assert found(f"IBAN {iban};") == [(iban, "IBAN")]
    assert found(f"IBAN {spaced};") == [(spaced, "IBAN")]
    broken = "AZ22NABZ00000000137010001944"
    assert found(f"IBAN {broken}") == []
    assert found(f"IBAN {broken}", R1L) == [(broken, "IBAN")]
    assert found("IBAN AZ22NABZ0000000013701000194") == []        # too short


def test_iban_wins_over_card_inside_it():
    # a valid IBAN whose digit groups also contain a Luhn-valid 16-digit run must be one IBAN span
    rnd = random.Random(1)
    for _ in range(200):
        iban = G.gen_iban(rnd, "QXBA")
        for text in (iban, G.format_iban(iban, True)):
            assert found(f"x {text} y") == [(text, "IBAN")]


# --------------------------------------------------------------------------- identifiers
def test_fin_needs_digit_and_letter_and_standing_alone():
    assert found("FİN: B5EMQE4,") == [("B5EMQE4", "FIN")]
    assert found("FİN: 1234567") == []                  # digits only is not a FIN (and not a VOEN: 7 digits)
    assert found("HİLALOV") == []                      # letters only
    assert found("XB5EMQE4") == []                     # 8 characters: not standing alone
    assert found("b5emqe4") == []                      # lower case is not a FIN


def test_id_card_and_passport():
    assert found("ş/v: AZE1234567,") == [("AZE1234567", "IDCARDNUM")]
    assert found("ş/v: AA1234567,") == [("AA1234567", "IDCARDNUM")]
    assert found("pasport AZ12345678") == [("AZ12345678", "PASSPORTNUM")]
    assert found("pasport AZ 12345678") == [("AZ 12345678", "PASSPORTNUM")]
    assert found("AZE12345678") == []                  # 8 digits after AZE: not an ID card


def test_voen_is_ten_digits_standing_alone():
    assert found("VÖEN 1234567891.") == [("1234567891", "TAXNUM")]
    assert found("12345678912") == []
    assert found("123456789") == []


# --------------------------------------------------------------------------- patronymic, dates
@pytest.mark.parametrize("t", ["Vəli oğlu", "Aydın qızı", "Nadir oğlundan", "Yaşar qızına", "Şəmsi qızının", "Rəsul oğluna",
                               "Ağaverdi\noğlu", "Murtuz\n\noğlu", "Ali oglu"])
def test_patronymic(t):
    assert found(f"Əliyev Rəşad {t} bəy") == [(t, "PATRONYMIC")]


def test_patronymic_negatives():
    assert found("bu oğlu") == []                       # no capitalised name
    assert found("Mən qızıl satıram") == []              # 'qızıl' (gold) is not a patronymic


@pytest.mark.parametrize("t", ["05.03.2002", "5.3.2002", "9 dekabr 1986-cı il", "18 mart 1999-cu il", "1 may 2020", "2002-03-05",
                               "30.12.1999", "9 dekabr\n1986-cı il"])
def test_dates(t):
    assert found(f"doğum: {t}.") == [(t, "DATE")]


def test_date_validity():
    assert found("31.02.2020") == []
    assert found("32.01.2020") == []
    assert found("2020-13-01") == []


def test_date_rule_cannot_separate_birth_from_contract_date():
    # documented limitation: every valid date is redacted
    assert labels("müqavilə 22.06.2025 tarixində") == {"DATE"}


# --------------------------------------------------------------------------- generator-driven sanity (formats of src/generator/pii.py)
def test_every_generated_identifier_is_found_exactly():
    rnd = random.Random(7)
    for _ in range(300):
        cases = [(G.gen_fin(rnd), "FIN"), (G.gen_id_card(rnd), "IDCARDNUM"), (G.gen_passport(rnd), "PASSPORTNUM"),
                 (G.gen_voen(rnd), "TAXNUM"), (G.gen_card(rnd), "CREDITCARDNUMBER"), (G.gen_phone(rnd)[0], "TELEPHONENUM")]
        c = G.gen_card(rnd)
        cases.append((G.format_card(c, True), "CREDITCARDNUMBER"))
        ib = G.gen_iban(rnd, "WQMD")
        cases.append((G.format_iban(ib, bool(rnd.getrandbits(1))), "IBAN"))
        y, m, d = G.rand_date(rnd, 1960, 2008)
        for style in ("dot", "long"):
            cases.append((G.fmt_date(y, m, d, style), "DATE"))
        for text, lab in cases:
            assert found(f"qeyd: {text}, ")[:1] == [(text, lab)], (text, lab, found(f"qeyd: {text}, "))


def test_no_false_positives_on_distractor_shapes():
    rnd = random.Random(3)
    for _ in range(200):
        code12 = G.gen_code12(rnd)
        assert found(f"kod {code12}.") == []
        n = rnd.randint(1, 99999)
        assert found(f"məbləğ {n:,} ₼".replace(",", " ")) == []
    assert found("AR-2026/0552, ƏM-2025/0041") == []


# --------------------------------------------------------------------------- homoglyph variant and span invariants
def test_r1h_finds_what_r1_misses_after_look_alikes():
    t = "FİN: 0Ј1С300, ş/v: АА5033864"
    assert found(t) == []
    assert found(t, Homoglyph(R1, "R1h")) == [("0Ј1С300", "FIN"), ("АА5033864", "IDCARDNUM")]


def test_spans_are_valid_and_not_overlapping():
    rnd = random.Random(5)
    for _ in range(100):
        text = " ".join(rnd.choice([G.gen_fin(rnd), G.gen_phone(rnd)[0], "söz", G.gen_card(rnd), G.format_iban(G.gen_iban(rnd, "XQLN"), True)])
                        for _ in range(12))
        sp = R1.redact(text)
        validate_spans(text, sp)
        iv = [(s.start, s.end) for s in sp]
        assert all(a2 >= b1 for (a1, b1), (a2, b2) in zip(iv, iv[1:]))


def test_changelog_is_a_list_of_four_field_entries():
    from src.redact.rules import R1_CHANGELOG
    assert all(len(e) == 4 and all(isinstance(x, str) and x for x in e) for e in R1_CHANGELOG)


# --------------------------------------------------------------------------- compose
class _Fixed(R0):
    def __init__(self, spans, name="F"):
        self.spans, self.name = spans, name

    def redact(self, text):
        return list(self.spans)


def test_union_keeps_both_and_union_intervals_merge():
    u = Union([_Fixed([Span(0, 3, "A")]), _Fixed([Span(2, 6, "B"), Span(8, 9, "C")])], "U")
    sp = u.redact("0123456789")
    assert [s.label for s in sp] == ["A", "B", "C"]
    assert union_intervals(sp) == [(0, 6), (8, 9)]


def test_memo_computes_each_text_once():
    class Counter_(R0):
        n = 0
        def redact(self, text):
            Counter_.n += 1
            return []
    m = Memo(Counter_())
    m.redact_many(["a", "b", "a"])
    m.redact("a")
    assert Counter_.n == 2


def test_oracle_needs_alignment():
    o = OracleRedactor()
    assert o.needs_alignment
    with pytest.raises(TypeError):
        o.redact("x")
    assert o.spans_from_alignment([(1, 3, "FIN")]) == [Span(1, 3, "FIN", 1.0)]


def test_validate_spans_rejects_bad_offsets():
    with pytest.raises(ValueError):
        validate_spans("abc", [Span(2, 5, "X")])
    with pytest.raises(ValueError):
        validate_spans("abc", [Span(2, 2, "X")])


def test_build_without_v4_does_not_load_the_model():
    from src import redact
    reds = redact.build(["R0", "R1", "R1h", "R1l", "R_oracle"])
    assert set(reds) == {"R0", "R1", "R1h", "R1l", "R_oracle"}
    assert reds["R1h"].redact("0Ј1С300")[0].label == "FIN"
    with pytest.raises(ValueError):
        redact.build(["R9"])


def test_np_variant_has_no_passport_rule_and_keeps_every_other_rule():
    from src import redact
    r1np = RuleRedactor(strict=True, passport=False)
    assert r1np.name == "R1np"
    t = "pasport AZ12345678, ş/v AZE1234567, FİN B5EMQE4, tel +994501234567"
    assert found(t) == [("AZ12345678", "PASSPORTNUM"), ("AZE1234567", "IDCARDNUM"), ("B5EMQE4", "FIN"), ("+994501234567", "TELEPHONENUM")]
    assert found(t, r1np) == [("AZE1234567", "IDCARDNUM"), ("B5EMQE4", "FIN"), ("+994501234567", "TELEPHONENUM")]
    reds = redact.build(["R1np", "R1hnp"])
    assert [s.label for s in reds["R1hnp"].redact("FİN: 0Ј1С300 AZ12345678")] == ["FIN"]
