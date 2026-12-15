"""Smoke test of LocalDoc/pii-ner-azerbaijani-v4 on hand-written sentences (not an evaluation)."""
import sys, glob, os
os.environ["HF_HUB_OFFLINE"] = "1"
path = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--LocalDoc--pii-ner-azerbaijani-v4/snapshots/*"))[0]
sys.path.append(path)
from pii_ner import PiiNer

def luhn_ok(s):
    d = [int(c) for c in s][::-1]
    return (sum(d[0::2]) + sum(sum(divmod(2 * x, 10)) for x in d[1::2])) % 10 == 0

def iban_ok(s):
    r = s[4:] + s[:4]
    return int("".join(str(int(c, 36)) for c in r)) % 97 == 1

CARD = "4111111111111111"
assert luhn_ok(CARD)
IBAN = "AZ21NABZ00000000137010001944"
print("IBAN mod97 valid:", iban_ok(IBAN))
S = [
 "Əliyev Rəşad şəxsi iş üzrə müraciət etdi.",
 "Müraciət edən: Gülşən Şükürova, Bakı şəhəri.",
 "Müraciət edən: ƏIiyev Rəşad, Bakı şəhəri.",
 "Müraciət edən: Aliyev Rashad, Baki seheri.",
 "Müraciət edən: Gulsen Sukurova, Baki seheri.",
 "Müraciət edən: Ə1iyev Rəşad.",
 "Vətəndaşın FİN kodu 5ARB7K2 olaraq qeyd edilib.",
 f"Hesab nömrəsi (IBAN): {IBAN}.",
 f"Kart nömrəsi {CARD[:4]} {CARD[4:8]} {CARD[8:12]} {CARD[12:]} və ya {CARD}.",
 "Əlaqə telefonu: +994 50 123 45 67, ev: 012 345 67 89.",
 "Rəşad Vəli oğlu Məmmədov və Nigar Aydın qızı Hüseynova razılaşdılar.",
 "Ünvan: Nizami küçəsi 45, Bakı.",
 "Şəxsiyyət vəsiqəsi AZE1234567, VÖEN 1234567891, pasport AA1234567.",
]
ner = PiiNer.from_pretrained(path)
for s in S:
    print("TXT:", s)
    for e in ner.predict(s):
        print("   ", e["label"], repr(e["text"]), round(float(e["score"]), 3))
