# Labelling rules

The rules behind every labelled text in this project. When two rules seem to clash, the first one listed wins.

Every span is one of two kinds:
- **a label**: must be masked. Not masking it is a leak.
- **`OPT`**: may be masked or not. It counts neither as a leak nor as a false mask.

Anything else must stay visible. Masking it is a false mask.

## Labels: mark every such item, every time it appears

| Label | What to mark | Example |
|---|---|---|
| GIVENNAME, SURNAME | each name part of a real or possibly real person, alive or dead, separately; also short forms and pen names | `Elvin` `Əliyev`; `"Qüdsi" təxəllüsü` |
| PATRONYMIC | father's name with `oğlu` / `qızı`; Russian patronymics | `Rauf oğlu`, `İvanoviç` |
| GIVENNAME_INITIAL | each initial letter that stands for a person's name, without the dot | `M` and `F` in `M.F. Axundov` |
| TELEPHONENUM, EMAIL, IBAN, BANKACCOUNT, CREDITCARDNUMBER, VEHICLEPLATE | the whole value | `055 123 45 67` |
| FIN, IDCARDNUM, PASSPORTNUM, TAXNUM | personal code, ID card or driving licence (IDCARDNUM), passport, tax number (VÖEN), when the text says so or it clearly belongs to a person or a firm | `FİN 5H1K2T3` |
| STREET | street, avenue, lane or square name with its type word | `Nizami küçəsi`, `Xətai pr.` |
| BUILDINGNUM | number of a house, building, block, entrance, floor or **flat**, only the number | `12`, `45` in `bina 12, mənzil 45` |
| CITY | city, town, settlement or village, in Azerbaijan or abroad, every mention, any letter case | `Bakı`, `Mayami`, `culfa` |
| POSTCODE | postal code | `AZ1000` |
| DATE | a calendar date with at least a day and a month, or month and year; the year of a person's birth or death | `15 yanvar`, `03.05.2024`, `mart 2021`, `1990-cı il təvəllüdlü` |
| TIME | clock time | `14:30`, `saat 5-də`, `11-dən 13-ə` |
| AGE | the number of a person's age | `34` in `34 yaşında` |

## OPT

- district names with `rayonu` (`Nəsimi rayonu`), regions, historical states;
- a bare year that is not a person's birth or death year (`2019-cu ildə`), a month or weekday alone;
- characters of a book, film or play; prophets and mythical persons;
- a person's name inside the name of a school, palace, prize, book or film (`Heydər Əliyev Sarayı`);
- a city name inside the name of a hotel, club, firm, university or other institution (`Şirvan Palas`, `Bakı Dövlət Universiteti`);
- a document series written apart from its number (`seriyası AA`), the number of a microdistrict (`7-ci mikrorayon`), continents and seas;
- a code that looks exactly like a FİN (7 letters and digits), a VÖEN (10 digits) or a document number (`AA` + 7 digits, `AZE` + 8, `P` or `C` + 7),
  where the text says neither what it is nor whose.

## Not marked

- a code whose meaning the text gives and which is not personal: order, parcel, ticket, flight, contract, invoice, password, product, stand;
- countries, company names, products, prices, durations, quantities, percentages, scores;
- ordinary words with a capital letter (`Sərəncam`, `Fərman`, `Həyatı`), short service numbers (`955`, `102`).

## Borders

- The case suffix stays outside: `Gəncə`+də, `Əliyev`+in, `Nizami küçəsi`+ndə. Titles (`xanım`, `bəy`, `müəllim`, `dr.`) stay outside.
- A date ends before `-ci il`, before `ayı` and before the case suffix: `15 yanvar 1952`-ci ildə, `2023-cü ilin oktyabr`ında. `saat` stays outside a TIME.
- In a list of streets with one type word every name is its own STREET, the last one with the word: `Nizami`, `Füzuli küçələri`.
- Items never overlap. A street named after a person is only STREET.

## Unclear cases

- A father's name without `oğlu` / `qızı`, for example in a form or a full name of three parts, is PATRONYMIC.
- The name of a neighbourhood (`məhəllə`) is OPT.
- A city or district name inside the name of a branch, a training centre or another office (`Gəncə filialı`) is OPT.
- The name or age of an animal is OPT.
