import random

import pytest

from src.redact.homoglyph import (HOMOGLYPHS, LOOKALIKE_CHARS, count_combining, count_lookalikes, fold_homoglyphs,
                                  is_cyrillic_or_greek)


def test_map_is_one_to_one_characters():
    assert HOMOGLYPHS
    for k, v in HOMOGLYPHS.items():
        assert len(k) == 1 and len(v) == 1, (k, v)
        assert k != v


def test_fold_preserves_length_on_every_key_and_on_random_text():
    for k in HOMOGLYPHS:
        assert len(fold_homoglyphs(k)) == 1
    rnd = random.Random(0)
    pool = list(HOMOGLYPHS) + list("abcAZ09 .,\nəıöüşçğƏİÖÜŞÇĞ") + ["̧", "́", "İ", "ǝ"]
    for _ in range(300):
        s = "".join(rnd.choice(pool) for _ in range(rnd.randint(0, 60)))
        assert len(fold_homoglyphs(s)) == len(s)


def test_fold_examples_from_the_dev_ocr():
    assert fold_homoglyphs("0Ј1С300") == "0J1C300"          # a FIN as Tesseract read it
    assert fold_homoglyphs("ААВ469247") == "AAB469247"
    assert fold_homoglyphs("Әliyev") == "Əliyev"            # Cyrillic schwa -> Latin schwa
    assert fold_homoglyphs("ә") == "ə"
    assert fold_homoglyphs("Һəsən") == "Həsən"
    assert fold_homoglyphs("ǝ") == "ə"


def test_fold_is_idempotent_and_leaves_latin_and_azerbaijani_letters_alone():
    s = "Əliyev Rəşad Gülşən Şükürova İsmayıl Çingiz Ağa Ömər Ümid, 0123456789 AZE1234567"
    assert fold_homoglyphs(s) == s
    t = "Мәмmәd Аlиyev"
    assert fold_homoglyphs(fold_homoglyphs(t)) == fold_homoglyphs(t)


def test_all_values_are_latin_or_azerbaijani_letters_and_keys_are_not():
    for k, v in HOMOGLYPHS.items():
        assert not k.isascii()
        assert v.isascii() or v in "əƏ"


def test_combining_marks_are_not_folded_and_are_counted():
    s = "çа"          # c + combining cedilla + Cyrillic a
    f = fold_homoglyphs(s)
    assert len(f) == len(s) == 3
    assert f[1] == "̧"
    assert count_combining(s) == 1


def test_counters_and_block_test():
    assert count_lookalikes("АаB") == 2
    assert is_cyrillic_or_greek("и") and is_cyrillic_or_greek("Ω") and not is_cyrillic_or_greek("a")
    assert LOOKALIKE_CHARS >= {"А", "Ј", "ә", "Һ", "Α"}
