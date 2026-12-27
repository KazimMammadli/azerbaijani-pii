"""Label set, policies and constants of gen2."""
from __future__ import annotations

# Flat character-span labels written to `spans`.
import os

# Label set version. v5 (default) = the 18 labels of the first models. v6 adds TIME and AGE and widens DATE from
# birth dates to any calendar date. Set AZPII_LABELSET=v6 before importing src to train or score v8.
LABELSET = os.environ.get("AZPII_LABELSET", "v5")
assert LABELSET in ("v5", "v6"), LABELSET

LABELS = (
    "GIVENNAME", "SURNAME", "PATRONYMIC",
    "FIN", "IDCARDNUM", "PASSPORTNUM", "TAXNUM", "IBAN", "BANKACCOUNT", "CREDITCARDNUMBER",
    "TELEPHONENUM", "EMAIL", "DATE",
    "STREET", "BUILDINGNUM", "CITY", "POSTCODE", "VEHICLEPLATE",
)
if LABELSET == "v6":
    LABELS = LABELS + ("TIME", "AGE")
INITIAL_LABEL = "GIVENNAME_INITIAL"      # optional label (off by default, see POLICY)
CONTAINER_LABELS = ("ADDRESS",)          # optional container metadata, never part of `spans`

# Natural-language label names for GLiNER (the model sees these strings).
GLINER_NAMES = {
    "GIVENNAME": "given name",
    "SURNAME": "surname",
    "PATRONYMIC": "patronymic",
    "FIN": "FIN code",
    "IDCARDNUM": "ID card number",
    "PASSPORTNUM": "passport number",
    "TAXNUM": "tax identification number",
    "IBAN": "IBAN",
    "BANKACCOUNT": "bank account number",
    "CREDITCARDNUMBER": "credit card number",
    "TELEPHONENUM": "phone number",
    "EMAIL": "email address",
    "DATE": "date of birth",
    "STREET": "street",
    "BUILDINGNUM": "building number",
    "CITY": "city",
    "POSTCODE": "postal code",
    "VEHICLEPLATE": "vehicle plate number",
    INITIAL_LABEL: "name initial",
}
if LABELSET == "v6":
    GLINER_NAMES.update({"DATE": "date", "TIME": "time", "AGE": "age"})

# Policy text (copied into the data report; code below follows it).
POLICY = {
    "date": ("DATE is labelled only when it is a person's date of birth (any written form). Every other date "
             "(contract, statement, event, issue or expiry date of a document, delivery, visit) is a distractor "
             "labelled O. This matches the existing corpus, where only `birth_date` mentions are PII."),
    "owner": ("Identifiers and contact values (FIN, IDCARDNUM, PASSPORTNUM, TAXNUM, IBAN, BANKACCOUNT, "
              "CREDITCARDNUMBER, TELEPHONENUM, EMAIL, VEHICLEPLATE) are labelled whoever owns them, including "
              "companies. Names, birth dates and address parts (STREET, BUILDINGNUM, CITY, POSTCODE) are labelled "
              "only when they belong to a natural person; the same surface forms in an organisation's address are O."),
    "initials": ("Single-letter initials (`Ə.R. Məmmədov`, `F.Məmmədov`) are NOT part of any name span and are "
                 "labelled O by default; the surname after them is SURNAME. They are recorded in `initials`, and "
                 "can be exported as GIVENNAME_INITIAL with the `label_initials` option."),
    "patronymic": ("PATRONYMIC is the whole `Rəşid oğlu` / `Əli qızı` span including the case suffix. A bare "
                   "father's name under an `Ata adı` field is PATRONYMIC as well."),
    "address": ("STREET covers the street name and its type word (`Nizami küçəsi`, `Cavid pr.`), BUILDINGNUM the "
                "house/building number only (`12`, `12A`, `45/3`); flat numbers, district names (`Nəsimi rayonu`) "
                "and the word `şəhəri` are O. CITY is the city name. POSTCODE includes the `AZ` prefix."),
    "inflection": "A span includes its case suffix (`Əliyevə`, `Bakıda`, `Rəşid oğlunun`).",
    "org": "Organisation names, amounts, contract/order numbers, positions and product codes are O.",
}

ORG_ADDRESS_PII = False   # org addresses are distractors (see POLICY["owner"]); toggle for experiments

CASES = ("nom", "dat", "gen", "acc", "loc", "abl")
