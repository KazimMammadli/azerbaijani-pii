"""Compiled Azerbaijani name pools, normalization and the three-way name split.

HONESTY NOTE. The given names and surname stems below were compiled with a
large language model (LLM) from general knowledge. They were NOT verified against an official
register (and no open list of useful size exists, see reports/00_tooling_check.md).
Every entry carries source="compiled". A spot-check by a native speaker is pending.
Surnames are generated from stems with grammatical suffixes (-ov/-ova, -ev/-eva,
-yev/-yeva, -zade, -li, -oglu); the suffix set allowed for each stem is written
by hand next to the stem, it is not guessed.

Orthography. Every name carries `orthography`: "native" (Azerbaijani spelling), "russified"
(Russian-style Latin spelling of a native name, e.g. Lala, Madina) or "foreign" (European or Russian
names, e.g. Diana, Svetlana). Only "native" names enter the pools (both pools); the excluded ones
are listed in name_pools.json. The labels are an LLM judgment, not an authority.

The split of the surviving atoms into pools A/B is stratified by (gender, has_diacritic) for given
names and by has_diacritic for stems: inside each stratum atoms are sorted by
sha256(salt + normalized atom) and alternate A, B, A, ... so both pools contain both kinds in every
gender. The assignment depends only on the name lists, not on the global seed.

Collisions are checked on FULL inflected-form sets (all case forms, normalized), in both directions:
A, B and held-out CC0 forms are pairwise disjoint; names whose forms equal a word of the document
vocabulary (all string constants of content.py and lexicon.py) are dropped as well.

Three disjoint name sets (disjoint after `normalize`):
  * held-out CC0 names (data/names/az_names_cc0.csv): never used in any document;
  * pool A "docs": used for dev/test documents;
  * pool B "train2": reserved for stage-2 training data (only exported here).
A compiled name or stem is first dropped if it is not native, or if its normalized form, its
suffix-stripped form or any inflected form collides with a CC0 name or a vocabulary word.
"""
from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

DIACRITICS = set("əığşçöüƏİĞŞÇÖÜ")
_FOLD = str.maketrans({"ə": "e", "ı": "i", "ğ": "g", "ş": "s", "ç": "c", "ö": "o", "ü": "u"})
VOWELS = "aıoueəiöü"
CASES = ("dat", "gen", "acc", "loc", "abl")
SPLIT_SALT = "az-rag-name-split-v1:"


def normalize(s: str) -> str:
    """lowercase + ASCII-fold (ə->e ı->i ğ->g ş->s ç->c ö->o ü->u, İ->i)."""
    s = s.replace("İ", "i").replace("I", "ı").lower()
    return s.translate(_FOLD)


def has_diacritic(s: str) -> bool:
    return any(ch in DIACRITICS for ch in s)


def az_upper(s: str) -> str:
    return s.replace("i", "İ").replace("ı", "I").upper()


# ----------------------------------------------------------------- raw lists
_MALE = """
Sərvan Qabil Cəmal
Ayaz Azad Alan Amil Behruz Baxış Civan Cahid Cabir Elgün Elbrus Fazil Firudin Haqverdi Hafiz Kamal Mansur Murtuz Tahir Telman Teymur Vahid Vasif Yunis Zakir Ziyad Bayram Davud Nahid Natiq Namiq Nazim Novruz Rafiq Ramiz Ruslan Sabir Sahib Sahil Seymur Umud Adil Akif Alim Arif Aqil Altay Atilla Alxan Aslan Kamil Mahir Mehman Musa Nadir Nurlan Oqtay Osman
Rəşad Rəsul Rəhim Rövşən Rüfət Rəfael Rəşid Rəfiq Ruslan Ramiz Ramin Rauf Rahib Rafiq Rizvan Rüstəm Rəhman
Orxan Elvin Elmar Elmir Elşən Elməddin Elxan Elman Elbrus Emil Emrah Eyvaz Ehtiram Əkrəm Əfqan Əlövsət Əlvan Əkbər
Əhliman Əbülfəz Əbülfət Əmrah Əbdül Əlişir Əlimirzə Əlibala Əlinəsib Əlisəttar Əlinağı
Faiq Fərid Fərhad Fəxrəddin Fikrət Firudin Füzuli Fuad Ceyhun Cavid Cəmil Cəlal Cavanşir Çingiz Dilqəm Dünyamin Daşqın
Davud Dilavər Gündüz Gülağa Habil Hikmət Hafiz Hidayət Heydər Hilal Həsrət Hüsnü Hüseynqulu Həmzə Həşim
İlham İlqar İdris İsa İsrafil İsmət İsgəndər İntiqam İbadulla İnqilab İsfəndiyar İlyas İlkər İmran İnam
Kamal Kamran Kənan Kamil Kürşad Kərəm Qəhrəman Qüdrət Qadir Qəşəm Qılman Qədir Qəni Qiyas Mübariz Mirzə Mehman Mahir
Məhəmməd Mətləb Mənsur Müşfiq Mirsaid Murtuz Musa Müslüm Mətin Mikayıl Mirələm Mirəli Müzəffər Mərdan Mansur
Nadir Namiq Natiq Nəriman Nəcəf Nəsimi Nurlan Nurəddin Nizami Nahid Novruz Nəsib Nofəl Nəbi Nüsrət Nazim Nuru
Ofiq Oqtay Osman Paşa Pərviz Pənah Sabir Sahib Sərxan Səbuhi Səməd Sənan Seymur Sahil Şahin Şakir Şamil Şəmsi Şahmar
Şirin Şükür Şövqi Şahid Şəhriyar Şəfi Şahbaz Tahir Teymur Tərlan Telman Təbriz Tamerlan Tağı Turab Tunc Ülvi Umud Uğur
Vahid Vasif Vəli Yaşar Yavər Yunis Yəhya Zaur Zahid Zakir Zeynal Zülfü Ziyad Zəfər Cahangir Allahyar Aslan Atilla Azər
Altay Arif Asəf Aqil Alxan Alim Adil Afiq Ağalar Ağaverdi Akif Alməmməd Aydın Anar Arzuman Bəhram Bəxtiyar Babək Bəhruz
Bəşir Bilal Behbud Cabir Cümşüd Dəyanət Dəmir Dövlət Eldəniz Elgiz Elçin Elşad Elxan Eynulla Emin Fəzail Fəraməz
Firdovsi Fərman Gülməmməd Hacı Həbibulla Hüseynəli Hümbət Xaliq Xəyyam Xudaverdi Xəzər Xanlar Yadigar Yalçın Yusuf
Nemət Nəsrəddin Nüsrət Orxan Oruc Raşid Rəcəb Sərdar Səttar Sultan Səlim Sülhəddin Tapdıq Toğrul Toral
Ülfət Vilayət Vüsal Vəkil Vaqif Zərif Zirəddin Zülfəli Cəfər Cavanşir Çərkəz Dadaş Dilsuz Əziz Əfrasiyab
"""
_FEMALE = """
Ayna Alma Sevgi Mehri Ayan Sara
Diana Elina Karina Marina Nina Rima Tamara Zemfira Svetlana Liliya Ulviyya Aysel Sevda Lala Nazila Aysun Irada Aysen Madina Yasmin Fidan
Aygün Aynur Aytən Ayşən Aynurə Aysu Ayça Aytac Afət Afərin Aişə Arzu Almaz Aliyə Aidə Bahar Banu Bəsti Bənövşə
Billurə Cəmilə Cahan Çimnaz Çiçək Dilarə Dilbər Dürdanə Daniyə Elmira Esmira Ellada Emiliya Ədilə Əminə Əzizə Əfsanə
Fidan Fərəh Fatma Fəxriyyə Firəngiz Flora Gülnar Gülər Gülnarə Gülşən Gülay Gülüstan Gülbahar Gülarə Gülzar
Hicran Humay Həcər Hüsniyyə Həlimə İradə İlahə İlhamə İnarə Jalə Jasmin Kəmalə Kübra Lalə Leyli Lamiyə Lamiya
Mədinə Məhsəti Məryəm Mələk Məleykə Minarə Mirvari Nərgiz Nazlı Nazənin Nərmin Nailə Nübar Nərminə Nəzakət Nurlana
Nurəngiz Natəvan Nuranə Nəsrin Narıngül Nəzrin Pəri Pərvanə Pakizə Rəna Rəhimə Rəfiqə Rəxşəndə Rəsmiyyə Röya Roza
Sevil Sevinc Səbinə Səadət Səidə Səkinə Samirə Sənubər Simuzər Sürəyya Şəbnəm Şəfəq Şəfa Şəhnaz Şölə Şirin Şəlalə
Tahirə Təhminə Təmənna Ülkər Ümmügülsüm Ülviyyə Validə Vüsalə Vəfa Yasəmən Yeganə Zəminə Zərifə Zöhrə Zümrüd
Zərnigar Zibeydə Zülfiyyə Aydan Aynişan Ayşə Afaq Amalya Arifə Azadə Bəyaz Cövhər Çinarə Dəniz Dilşad
Elnarə Elnurə Fəridə Fəzilə Gövhərşad Gülçöhrə Hövsiyyə Həqiqət Xuraman Xəyalə Xanım Xumar Ləyaqət Lətifə
Mehparə Mahirə Məhbubə Məsmə Mədinə Mənzər Mətanət Nuriyyə Nurşən Nərimə Nigarə Ofelya Pəriyə Rübabə Rəvanə Rəbiyyə
Səfurə Səmayə Sənəm Sima Süsən Şahnaz Şəhrizad Şükufə Tamara Təranə Turanə Ülvüyyə Umayə Vəsilə Yaqut
Zeynəb Zəhra Zeyniyyə Zərrin Zakirə
"""

# stem -> allowed suffix tags. ov/ev add "y" after a vowel-final stem (Eli+yev).
# tags: ov, ev, zade, li, oglu
_STEMS = """
Cəmal:ov Sərvan:ov Yaqub:li
Adil:ov,li Akif:ov,li Alim:ov,li Arif:ov,li Aqil:ov,li Altay:ov Azad:ov,li Ayaz:ov,li Bilal:ov Civan:ov,li Cahid:ov,li Cabir:ov,li Davud:ov,li,zade Elman:ov,li Faiq:ov Habil:ov,li Hafiz:ov,li Kamil:ov,li Mansur:ov,li Nahid:ov,li Rafiq:ov,li Rahib:ov,li Ruslan:ov Sahil:ov,li Vahid:ov,li Yunis:ov,li Zahid:ov,li Ziyad:ov,li Telman:ov Teymur:ov,li Sabir:ov,li Salman:ov,li Tofan:ov,li Rasim:li Ramazan:ov,li Zahir:ov Valeh:li
Ağa:ev,zade Axund:ov,zade Allahyar:ov Aslan:ov,li Ələsgər:ov Atakişi:ev Babazadə Baba:ev Bağır:ov,li,zade Bəşir:ov,li
Behbud:ov Cabbar:ov,li Cavad:ov,zade Cəbrayıl:ov Cəlal:ov,li Cümşüd:ov Çələbi:ev Dəmir:ov,li,zade
Dağ:li Əbdül:ov Əfəndi:ev Əkbər:ov,li,zade Əlimərdan:ov Əmiraslan:ov Əmirxan:ov Fətəli:ev Fətullah:ov,zade Fərzəli:ev
Feyziyev Gülməmməd:ov Gəray:ev Hacı:ev Həbib:ov,li Hümbət:ov Hüseynqulu:ov Xəlil:ov Xəlilzadə Xudaverdi:ev Xəzər:li
Xanlar:ov Yadigar:ov Yalçın:ov Yaqub:ov Yusuf:ov,li,zade İlyas:ov İsfəndiyar:ov İsgəndər:ov,li,zade İdris:ov
Kamal:ov,li Kamran:ov Kərəm:ov Kərimli Kəngər:li Qədir:ov,li Qəhrəman:ov Qəni:ev Qasım:ov Qəşəm:ov Qiyas:ov
Qılınc:ov Qara:ev Qaraxan:ov Qənbər:ov Qəmbər:ov Mahmud:ov,li,zade Mahir:ov Məlik:ov,li,zade
Mirzə:ev Mirzəbala:ev Mikayıl:ov Mirələm:ov Mirəli:ev Mirhəsən:ov Mürsəl:ov Müseyib:ov Musa:ev,li Mustafa:ev
Mərdan:ov,li Mövlam:ov Murtuz:ov Muradxan:ov Nadir:ov,li Namiq:ov Nağı:ev Nəbi:ev Nəcəf:ov,li,zade Nəsir:ov,li
Nəsibli Nəzər:ov,li Nəzərəli:ev Nuri:ev Nuruzadə Novruz:ov,li Nağıyev Orucəli:ev Oqtay:ov Osman:ov,li,zade Ömər:ov,li
Paşa:ev,zade Pənah:ov,li Pərviz:ov Rəcəb:li Rəfi:ev Rəfiq:ov Rəhim:ov,li,zade Rəhimli Rəhman:ov,li Rəşid:ov,li Rəsul:ov
Rüstəm:ov,li,zade Rzaqulu:ev Rəmzi:ev Sabir:ov,li Sadıq:ov,li,zade Səbzəli:ev Sahib:ov Səlim:ov,li,zade Səttar:ov,zade
Səməd:ov,li,zade Sərdar:ov Sərxan:ov Sultan:ov,li,zade Seyid:ov Seyidov Şahbaz:ov,li Şahin:ov,li Şakir:ov Şamil:ov
Şəfi:ev Şıxəli:ev Şirin:ov,li Şükür:ov,li Tağı:ev Tahir:ov,li,zade Talıb:ov,li Tapdıq:ov Teymur:ov,li Telman:ov
Təbriz:li Tərlan:ov Turab:ov,li Ulduz:ov Umud:ov Vahid:ov,li,zade Vasif:ov Vilayət:ov Yəhya:ev Yunis:ov Zakir:ov
Zahid:ov,li Zeynal:ov,li,zade Zəfər:ov,li Ziyad:ov Zülfi:ov Zöhrab:ov Zərbəli:ev Əlisgər:ov Əlövsət:ov,li Ələddin:ov
Əlibəy:ov Əlişan:ov,li Əmrah:ov Əziz:ov Əhliman:ov Bəxtiyar:ov,li,zade Bəhram:ov Bilal:ov Dövlət:ov,li
Eldar:ov Elxan:ov,li Elmar:ov Eyvaz:ov,li Eyvazlı Fazil:ov,li Fərman:ov,li Firdovsi:ev Fuad:ov Gülalı:ev Həmzə:ev,li
Həşim:ov,li Hidayət:ov,li Hilal:ov Hikmət:ov,li Həsrət:ov Xaliq:ov,li Xəyyam:ov Xəlif:ov İlhamlı İlkər:ov İnam:ov
Kürşad:ov Mətin:ov Mənsur:ov,li Mübariz:ov Müslüm:ov,li Natiq:ov Nazim:ov,li Nofəl:ov Nüsrət:ov,li Rauf:ov Ramiz:ov
Rəfael:ov Sənan:ov Sahil:ov Şəmsi:ev Tamerlan:ov Uğur:lu Vüsal:ov Vəkil:ov,li Vaqif:ov Yavər:ov,li
Yaşar:ov,li Zaur:ov Yadulla:ev Yəhyali Cahangir:ov,li Cavanşir:ov Çingiz:ov Çobanzadə Çoban:ov Dağlı Dənizli
Gözəl:ov Gülabi:ev Həkim:ov,li,zade Hüseynalı Kərbəlayi:ev Qılman:ov Qurbət:ov Pirverdi:ev
Sarı:ev Sarıl:ov Sevdimalı:ev Soltan:ov Süleyman:li Şahsuvar:ov,li Şahverdi:ev,li Şərəfəddin:ov Tuncay:ev Vəliməmməd:ov
Yaqut:ov Zeynalabdin:ov Zülfüqar:li Aydın:ov,li Almaz:ov Aran:li Arzumanlı Araz:ov Atəşli Axtar:ov Ağasəlim:ov
Bəylər:ov Bayat:ov,li Babalı Bəhmən:ov Çaylı Dərya:ev Ələmdar:ov Fəxri:ev Gəncəli Hacıbala:ev Heybət:ov,li Xəlfə:ev
Kərim:ov İsmət:ov Qoçu:ev Məşədi:ev Mehdi:ev Nəriman:ov,li,zade Orxan:ov Paşalı Rəhimxan:ov Sadiq:ov
"""
# the line above intentionally contains a few duplicates / odd tokens; _parse_stems
# drops anything without a recognizable shape and the pool builder drops collisions.



# explicit exclusions: name -> orthography class (everything else is "native")
NON_NATIVE = {n: "foreign" for n in (
    "Diana Elina Karina Marina Nina Rima Tamara Zemfira Svetlana Liliya Ulviyya Roza Flora Jasmin Amalya Ellada "
    "Emiliya Elmira Esmira Ofelya Emil Ruslan Rəfael Atilla Telman Tamerlan Emrah Alan Yusuf Elbrus").split()}
NON_NATIVE.update({n: "russified" for n in (
    "Lala Madina Lamiya Aysen Aysun Nazila Irada Yasmin Elmar").split()})


def orthography(name: str) -> str:
    return NON_NATIVE.get(name, "native")


def _parse_given(raw: str, gender: str):
    out, seen = [], set()
    for tok in raw.split():
        if tok in seen:
            continue
        seen.add(tok)
        out.append((tok, gender))
    return out


def _parse_stems(raw: str):
    out = {}
    for tok in raw.split():
        if ":" in tok:
            stem, tags = tok.split(":")
            tags = tuple(t for t in tags.split(",") if t in ("ov", "ev", "zade", "li", "oglu"))
        else:
            tags, stem = (), tok
            for suf, tag in (("zadə", "zade"), ("yev", "ev"), ("yov", "ov"), ("ov", "ov"), ("ev", "ev"), ("lı", "li"),
                             ("li", "li"), ("lu", "li"), ("lü", "li")):
                if tok.endswith(suf) and len(tok) > len(suf) + 1:
                    stem, tags = tok[: -len(suf)], (tag,)
                    break
        if not tags:
            continue
        out[stem] = tuple(sorted(set(out.get(stem, ())) | set(tags)))
    return out


def last_vowel(w: str):
    for ch in reversed(w.lower()):
        if ch in VOWELS:
            return ch
    return "a"


def _harm_li(stem: str) -> str:
    return {"a": "lı", "ı": "lı", "o": "lu", "u": "lu", "e": "li", "ə": "li", "i": "li", "ö": "lü", "ü": "lü"}[last_vowel(stem)]


def surname_form(stem: str, tag: str, female: bool) -> str:
    """Grammatical surname built from a stem and a suffix tag."""
    vowel_final = stem[-1].lower() in VOWELS
    if tag in ("ov", "ev"):
        return stem + ("y" if vowel_final else "") + tag + ("a" if female else "")
    if tag == "zade":
        return stem + "zadə"
    if tag == "li":
        return stem + _harm_li(stem)
    if tag == "oglu":
        return stem + "oğlu"
    raise ValueError(tag)


SUFFIX_STRIP = ("yeva", "yova", "eva", "ova", "yev", "yov", "ev", "ov", "zadə", "oğlu", "lılar", "lilər", "ovlar",
                "evlər", "lı", "li", "lu", "lü", "ski", "skilər")


def strip_surname(norm_name: str) -> str:
    n = norm_name
    for suf in sorted({normalize(s) for s in SUFFIX_STRIP}, key=len, reverse=True):
        if n.endswith(suf) and len(n) > len(suf) + 1:
            return n[: -len(suf)]
    return n


def _suffix_variants(word: str, case: str) -> list:
    vf = word[-1].lower() in VOWELS
    if case == "dat":
        return [("y" if vf else "") + v for v in ("a", "ə")]
    if case in ("gen", "acc"):
        return [("n" if vf else "") + v + ("n" if case == "gen" else "") for v in ("ı", "i", "u", "ü")]
    if case == "loc":
        return ["da", "də"]
    return ["dan", "dən"]


def forms_of_word(word: str) -> set:
    """Normalized word plus its case-inflected forms under BOTH vowel-harmony classes (so that a collision is
    caught even where our harmony rule or an OCR a/ə confusion would put the other vowel)."""
    return {normalize(word)} | {normalize(word + suf) for c in CASES for suf in _suffix_variants(word, c)}


def given_forms(name: str) -> set:
    return forms_of_word(name)


def stem_forms(stem: str, tags) -> set:
    out = {normalize(stem)}
    for tag in tags:
        for fem in (False, True):
            out |= forms_of_word(surname_form(stem, tag, fem))
    return out


# ----------------------------------------------------------------- held-out CC0
def load_heldout(path: Path | str) -> dict:
    """{'given','surname_full','surname_stem','all' (normalized atoms), 'forms' (all inflected forms)}"""
    given, sfull, sstem = set(), set(), set()
    forms = set()
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            raw = r["name"].strip()
            n = normalize(raw)
            forms |= forms_of_word(raw)
            if r["type"] == "given":
                given.add(n)
            else:
                sfull.add(n)
                sstem.add(strip_surname(n))
    allset = given | sfull | sstem
    return {"given": given, "surname_full": sfull, "surname_stem": sstem, "all": allset, "forms": forms | allset}


# ----------------------------------------------------------------- pools
@dataclass(frozen=True)
class GivenName:
    name: str
    gender: str  # "m" / "f"
    pool: str
    orthography: str = "native"

    @property
    def diacritic(self) -> bool:
        return has_diacritic(self.name)


@dataclass(frozen=True)
class SurnameStem:
    stem: str
    tags: tuple
    pool: str
    orthography: str = "native"


def pool_hash(norm_atom: str) -> str:
    return hashlib.sha256((SPLIT_SALT + norm_atom).encode()).hexdigest()


def pool_of(norm_atom: str) -> str:
    """Plain hash-parity pool (kept for reference/tests; the real split is stratified, see build_pools)."""
    return "docs" if int(pool_hash(norm_atom), 16) % 2 == 0 else "train2"


@dataclass
class NamePools:
    docs_given: list
    docs_stems: list
    train2_given: list
    train2_stems: list
    heldout: dict
    dropped: dict

    def atoms(self, pool: str) -> set:
        g = self.docs_given if pool == "docs" else self.train2_given
        s = self.docs_stems if pool == "docs" else self.train2_stems
        return {normalize(x.name) for x in g} | {normalize(x.stem) for x in s}

    def forms(self, pool: str) -> set:
        g = self.docs_given if pool == "docs" else self.train2_given
        s = self.docs_stems if pool == "docs" else self.train2_stems
        out = set()
        for x in g:
            out |= given_forms(x.name)
        for x in s:
            out |= stem_forms(x.stem, x.tags)
        return out

    def surname_forms(self, pool: str):
        stems = self.docs_stems if pool == "docs" else self.train2_stems
        out = []
        for st in stems:
            for tag in st.tags:
                out.append((st, tag, False, surname_form(st.stem, tag, False)))
                if tag in ("ov", "ev"):
                    out.append((st, tag, True, surname_form(st.stem, tag, True)))
        return out


def _stratified(items, key, assigned: dict) -> None:
    """items: list of (atom_norm, group_key). Within each group, alternate A/B by sorted hash."""
    groups: dict = {}
    for atom, g in items:
        if atom in assigned:
            continue
        groups.setdefault(g, []).append(atom)
    for g in sorted(groups, key=str):
        atoms = sorted(set(groups[g]), key=pool_hash)
        for i, a in enumerate(atoms):
            assigned[a] = "docs" if i % 2 == 0 else "train2"


def build_pools(cc0_path: Path | str, vocab: set | None = None) -> NamePools:
    held = load_heldout(cc0_path)
    vocab = {normalize(w) for w in (vocab or set())}
    dropped = {"non_native": {}, "collision_cc0_or_vocab": [], "collision_between_pools": []}

    seen, given = set(), []
    for n, g in _parse_given(_MALE, "m") + _parse_given(_FEMALE, "f"):
        k = normalize(n)
        if k in seen:
            continue
        seen.add(k)
        given.append((n, g))
    stems = _parse_stems(_STEMS)

    kept_g = []
    for n, g in given:
        if orthography(n) != "native":
            dropped["non_native"][n] = orthography(n)
            continue
        f = given_forms(n)
        if (f & held["forms"]) or (f & vocab):
            dropped["collision_cc0_or_vocab"].append(n)
            continue
        kept_g.append((n, g))
    kept_s = []
    for stem, tags in sorted(stems.items()):
        if orthography(stem) != "native":
            dropped["non_native"][stem] = orthography(stem)
            continue
        f = stem_forms(stem, tags)
        k = normalize(stem)
        if (f & held["forms"]) or (f & vocab) or strip_surname(k) in held["all"]:
            dropped["collision_cc0_or_vocab"].append(stem)
            continue
        kept_s.append((stem, tags))

    # stratified split; a given name and a stem with the same normalized form land in the same pool
    assigned: dict = {}
    _stratified([(normalize(n), ("g", g, has_diacritic(n))) for n, g in kept_g], None, assigned)
    _stratified([(normalize(s), ("s", has_diacritic(s))) for s, _ in kept_s], None, assigned)
    dg = [GivenName(n, g, assigned[normalize(n)]) for n, g in kept_g]
    seen_s, ds = set(), []
    for s, t in kept_s:
        k = normalize(s)
        if k in seen_s:
            continue
        seen_s.add(k)
        ds.append(SurnameStem(s, t, assigned[k]))

    # inflected-form collisions between the two pools: drop from the docs pool
    b_forms = set()
    for x in dg:
        if x.pool == "train2":
            b_forms |= given_forms(x.name)
    for x in ds:
        if x.pool == "train2":
            b_forms |= stem_forms(x.stem, x.tags)
    keep_g, keep_s = [], []
    for x in dg:
        if x.pool == "docs" and (given_forms(x.name) & b_forms):
            dropped["collision_between_pools"].append(x.name)
        else:
            keep_g.append(x)
    for x in ds:
        if x.pool == "docs" and (stem_forms(x.stem, x.tags) & b_forms):
            dropped["collision_between_pools"].append(x.stem)
        else:
            keep_s.append(x)
    return NamePools(
        docs_given=[x for x in keep_g if x.pool == "docs"], docs_stems=[x for x in keep_s if x.pool == "docs"],
        train2_given=[x for x in keep_g if x.pool == "train2"], train2_stems=[x for x in keep_s if x.pool == "train2"],
        heldout=held, dropped=dropped)


def export_pools(p: NamePools) -> dict:
    def g(lst):
        return [{"name": x.name, "gender": x.gender, "diacritic": x.diacritic, "name_orthography": x.orthography,
                 "source": "compiled"} for x in lst]

    def s(lst):
        return [{"stem": x.stem, "suffix_tags": list(x.tags), "diacritic_stem": has_diacritic(x.stem),
                 "name_orthography": x.orthography, "source": "compiled"} for x in lst]

    return {
        "note": ("compiled with a large language model (LLM) from general knowledge, not verified against an official "
                 "register; native-speaker spot-check pending. name_orthography labels are LLM judgments. Pool split = per-stratum "
                 "alternation over sha256(salt + normalize(atom)) order, seed independent."),
        "normalization": "lowercase, i-dotted fold (İ->i), then ə->e ı->i ğ->g ş->s ç->c ö->o ü->u",
        "split_salt": SPLIT_SALT,
        "stratification": "given names by (gender, has_diacritic); surname stems by has_diacritic",
        "heldout_cc0_atoms": len(p.heldout["all"]),
        "dropped": {k: (dict(sorted(v.items())) if isinstance(v, dict) else sorted(v)) for k, v in p.dropped.items()},
        "pools": {
            "docs": {"given": g(p.docs_given), "surname_stems": s(p.docs_stems)},
            "train2": {"given": g(p.train2_given), "surname_stems": s(p.train2_stems)},
        },
    }


# ----------------------------------------------------------------- inflection
def inflect(word: str, case: str) -> str:
    """Azerbaijani case suffix by last-vowel harmony. Proper names only; the
    final k/q is kept (not softened), which is unverified for some names."""
    lv = last_vowel(word)
    vf = word[-1].lower() in VOWELS
    back = lv in "aıou"
    if case == "dat":
        return word + ("y" if vf else "") + ("a" if back else "ə")
    narrow = {"a": "ı", "ı": "ı", "e": "i", "ə": "i", "i": "i", "o": "u", "u": "u", "ö": "ü", "ü": "ü"}[lv]
    if case == "gen":
        return word + ("n" if vf else "") + narrow + "n"
    if case == "acc":
        return word + ("n" if vf else "") + narrow
    if case == "loc":
        return word + "d" + ("a" if back else "ə")
    if case == "abl":
        return word + "d" + ("an" if back else "ən")
    raise ValueError(case)


def inflect_oglu(word: str, case: str) -> str:
    """'oğlu' / 'qızı' (possessive 3sg) + case."""
    if word == "oğlu":
        return {"dat": "oğluna", "gen": "oğlunun", "acc": "oğlunu", "loc": "oğlunda", "abl": "oğlundan"}[case]
    if word == "qızı":
        return {"dat": "qızına", "gen": "qızının", "acc": "qızını", "loc": "qızında", "abl": "qızından"}[case]
    raise ValueError(word)
