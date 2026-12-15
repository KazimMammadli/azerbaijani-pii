import pytest

from src.generator import pii


@pytest.mark.parametrize("year,suffix", [(2026, "cı"), (1979, "cu"), (2014, "cü"), (2020, "ci"), (2000, "ci"),
                                         (2023, "cü"), (2025, "ci"), (2027, "ci"), (2028, "ci"), (1990, "cı"),
                                         (1988, "ci"), (1971, "ci"), (2010, "cu"), (2030, "cu"), (1940, "cı"),
                                         (1950, "ci"), (1960, "cı"), (1970, "ci"), (1980, "ci"), (1900, "cü")])
def test_year_ordinal_suffix(year, suffix):
    assert pii.ordinal_suffix(year) == suffix


@pytest.mark.parametrize("n,suffix", [(10, "u"), (20, "si"), (15, "i"), (5, "i"), (25, "i"), (1, "i"), (30, "u"),
                                      (2, "si"), (3, "ü"), (4, "ü"), (6, "sı"), (7, "si"), (8, "i"), (9, "u")])
def test_day_possessive_suffix(n, suffix):
    assert pii.possessive_suffix(n) == suffix


def test_long_date_uses_ordinal():
    assert pii.fmt_date(2026, 3, 5, "long") == "5 mart 2026-cı il"
    assert pii.fmt_date(1979, 12, 1, "long") == "1 dekabr 1979-cu il"
