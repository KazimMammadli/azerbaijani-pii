"""Length-preserving folding of look-alike characters to Latin.

Why: OCR engines (Tesseract on the dev pages) emit Cyrillic letters that look like Latin ones (a FIN read as `0Ј1С300`,
the schwa as Cyrillic `ә`). A rule or a model that expects Latin letters is bypassed by them. The variants R1h, R3h, R4h
fold such characters before detection. The fold is a 1:1 character map, so every offset found on the folded text is
valid on the original text without a mapping table.

The map is written from visual similarity (Unicode "confusables" practice): identical or near-identical glyph pairs only.
Letters never map to digits (digit/letter confusions such as O/0 or l/1 are a different error type, kept separate for the
analysis) and diacritic Azerbaijani letters are never touched. Changelog:

* v0 was written from general knowledge of Cyrillic/Greek look-alikes.
* After looking at the character inventory of the dev OCR output (characters only, not PII results) the Cyrillic
  schwa pair (U+04D8, U+04D9) and the Cyrillic shha pair (U+04BA, U+04BB) were added; they are among the most frequent
  non-Latin characters Tesseract emits for Latin text. Cyrillic letters without a Latin look-alike (`и`, `л`, `п`, `д`,
  `г`, `т` in sans fonts, ...) are not folded: they are real mis-reads, not look-alikes.

Combining marks (U+0300 to U+036F, e.g. the cedilla U+0327 that Tesseract places after a Cyrillic letter) are NOT folded:
deleting one changes the text length, replacing it with a placeholder splits words for the model's whitespace tokenizer,
and composing a base letter with its mark (NFC) is not 1:1. They are left in place and counted in the report.
"""
from __future__ import annotations

# Cyrillic -> Latin
_CYR = {
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X",
    "У": "Y", "І": "I", "Ј": "J", "Ѕ": "S", "Ә": "Ə", "Һ": "H", "Ӏ": "I",
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "к": "k", "і": "i", "ј": "j", "ѕ": "s",
    "ә": "ə", "һ": "h", "ԁ": "d", "ԛ": "q", "ԝ": "w", "ӏ": "l",
}
# Greek -> Latin (small set of upper-case look-alikes and the lower-case letters that are near-identical)
_GRK = {
    "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P",
    "Τ": "T", "Υ": "Y", "Χ": "X",
    "ο": "o", "ν": "v", "ι": "i", "ρ": "p", "α": "a", "υ": "u", "κ": "k",
}
# Latin look-alikes of the schwa (turned e / reversed E)
_LAT = {"ǝ": "ə", "Ǝ": "Ə"}

HOMOGLYPHS: dict[str, str] = {**_CYR, **_GRK, **_LAT}
assert all(len(k) == 1 and len(v) == 1 for k, v in HOMOGLYPHS.items()), "the fold must be a 1:1 character map"
_TABLE = {ord(k): v for k, v in HOMOGLYPHS.items()}

# characters that count as "Cyrillic/Greek look-alike" for the analysis flag (the fold's keys, without the Latin ones)
LOOKALIKE_CHARS = frozenset(_CYR) | frozenset(_GRK) | frozenset(_LAT)
# anything in the Cyrillic and Greek blocks, whether folded or not
def is_cyrillic_or_greek(ch: str) -> bool:
    o = ord(ch)
    return 0x0370 <= o <= 0x03FF or 0x0400 <= o <= 0x052F


def fold_homoglyphs(text: str) -> str:
    out = text.translate(_TABLE)
    assert len(out) == len(text)
    return out


def count_lookalikes(text: str) -> int:
    return sum(1 for c in text if c in LOOKALIKE_CHARS)


def count_combining(text: str) -> int:
    return sum(1 for c in text if 0x0300 <= ord(c) <= 0x036F)
