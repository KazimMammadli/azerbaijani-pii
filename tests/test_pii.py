import random
import re

from src.generator import pii

R = random.Random(7)


def test_iban_mod97_valid_and_detects_corruption():
    for _ in range(300):
        iban = pii.gen_iban(R, R.choice(pii.FICTIONAL_BANK_CODES))
        assert len(iban) == 28 and iban.startswith("AZ")
        assert re.fullmatch(r"AZ\d{2}[A-Z]{4}[A-Z0-9]{20}", iban)
        assert pii.iban_valid(iban)
        assert pii.iban_valid(pii.format_iban(iban, True))
        # flip one digit in the BBAN: checksum must fail
        i = 10
        bad = iban[:i] + str((int(iban[i]) + 1) % 10) + iban[i + 1:]
        assert not pii.iban_valid(bad)


def test_iban_known_reference_value():
    # public example from the IBAN registry documentation for AZ
    assert pii.iban_valid("AZ21NABZ00000000137010001944")


def test_luhn_valid_and_test_bin():
    for _ in range(300):
        c = pii.gen_card(R)
        assert len(c) == 16 and c.isdigit() and pii.luhn_valid(c)
        assert c[:6] in pii.TEST_BINS
        bad = c[:-1] + str((int(c[-1]) + 1) % 10)
        assert not pii.luhn_valid(bad)
    assert pii.luhn_valid("4111111111111111")


def test_identifier_formats():
    for _ in range(300):
        fin = pii.gen_fin(R)
        assert re.fullmatch(r"[A-Z0-9]{7}", fin) and re.search(r"[A-Z]", fin) and re.search(r"\d", fin)
        assert re.fullmatch(r"(AZE\d{7}|AA\d{7})", pii.gen_id_card(R))
        assert re.fullmatch(r"AZ\d{8}", pii.gen_passport(R))
        assert re.fullmatch(r"[1-9]\d{9}", pii.gen_voen(R))
        assert re.fullmatch(r"\d{12}", pii.gen_code12(R))


PHONE_RE = {
    "intl_spaced": r"\+994 \d{2} \d{3} \d{2} \d{2}",
    "national_spaced": r"0\d{2} \d{3} \d{2} \d{2}",
    "landline_paren": r"\(0\d{2}\) \d{3} \d{2} \d{2}",
    "intl_landline": r"\+994 \d{2} \d{3} \d{2} \d{2}",
    "intl_compact": r"\+994\d{9}",
}


def test_phone_formats():
    seen = set()
    for _ in range(300):
        text, fmt = pii.gen_phone(R)
        assert re.fullmatch(PHONE_RE[fmt], text), (fmt, text)
        seen.add(fmt)
    assert seen == set(PHONE_RE)


def test_email_uses_reserved_domains():
    for _ in range(100):
        e = pii.gen_email(R, "Rəşad", "Əliyev")
        assert re.fullmatch(r"[a-z0-9._]+@example\.(com|org|net)", e)
