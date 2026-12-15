"""Static word lists for values (cities, streets, districts, positions, domains, bank codes).

All entries are lint-checked at load time against the forbidden name forms (CC0 held-out and pool A) by
`namebank.NameBank.filter_words`; entries that collide are dropped, never silently kept.
"""
from __future__ import annotations

CITIES = [
    ("Bakı", 9), ("Gəncə", 2), ("Sumqayıt", 2), ("Mingəçevir", 1), ("Şəki", 1), ("Lənkəran", 1), ("Naxçıvan", 1),
    ("Şirvan", 1), ("Quba", 1), ("Qəbələ", 1), ("Zaqatala", 1), ("Xaçmaz", 1), ("Şamaxı", 1), ("Yevlax", 1),
    ("Naftalan", 1), ("Bərdə", 1), ("Salyan", 1), ("Masallı", 1), ("Göyçay", 1), ("Tovuz", 1), ("Qazax", 1),
    ("Xırdalan", 1), ("İmişli", 1), ("Ağdam", 1), ("Ağstafa", 1), ("Biləsuvar", 1), ("Cəlilabad", 1),
    ("Sabirabad", 1), ("Neftçala", 1), ("Kürdəmir", 1), ("Ağsu", 1), ("Hacıqabul", 1), ("Balakən", 1),
    ("Qusar", 1), ("Lerik", 1), ("İsmayıllı", 1), ("Goranboy", 1), ("Göygöl", 1), ("Saatlı", 1), ("Ucar", 1),
    ("Zərdab", 1), ("Siyəzən", 1), ("Astara", 1), ("Yardımlı", 1), ("Ordubad", 1), ("Culfa", 1), ("Şuşa", 1),
]
# street name words (no person names; person-based street names are generated from the split's name atoms)
STREET_WORDS = [
    "Gənclik", "Azadlıq", "Çinar", "Səfa", "Dəniz", "Bağlar", "Sahil", "Bahar", "Zirvə", "Günəşli", "Park", "Mərkəz",
    "Yeni Günəşli", "Dərnəgül", "Yasamal", "Tbilisi", "Şamaxı", "Kürdəxanı", "Mədən", "Neftçilər", "Əmək", "Sənaye",
    "Universitet", "Dostluq", "Birlik", "Qələbə", "28 May", "20 Yanvar", "8 Noyabr", "9 Mart", "Xan", "Dağ",
    "Sülh", "Çay", "Meşə", "Göl", "Bulaq", "Qala", "Körpü", "Səhhət", "Təbriz", "Moskva", "Lənkəran", "Gəncə",
    "Sumqayıt", "Bakı", "Nərgiz", "Lalə", "Yaşıl", "Aran", "Mir", "Vəfa", "Fəvvarə", "Təzəpir", "Şəhidlər",
    "Hökməli", "Çıraq", "Binə", "Xalqlar Dostluğu", "Tarixi", "Mehdiabad", "Ziya", "Qarabağ", "Şuşa", "Vüqar",
    "Ağ şəhər", "Nəriman", "Təhsil", "Elmlər", "Olimpiya", "Neapol", "Bəstəkar", "Rəssam", "Kinoşünas", "Aşıq",
]
STREET_TYPES = [("küçəsi", 12), ("prospekti", 3), ("yolu", 1), ("bulvarı", 1), ("küç.", 3), ("pr.", 1),
                ("meydanı", 1), ("döngəsi", 1), ("kəndi", 1)]
DISTRICTS = [  # person-derived toponyms are on purpose (hard negatives)
    "Nərimanov", "Nəsimi", "Nizami", "Xətai", "Səbail", "Yasamal", "Binəqədi", "Suraxanı", "Sabunçu", "Xəzər",
    "Qaradağ", "Pirallahı", "Kəpəz", "Abşeron", "Xızı", "Əzizbəyov", "Şərur", "Babək",
]
POSITIONS = [
    "mühasib", "baş mühasib", "mühəndis-proqramçı", "sistem administratoru", "satış meneceri", "marketinq mütəxəssisi",
    "kassir", "HR meneceri", "layihə meneceri", "texniki dəstək mütəxəssisi", "sürücü-ekspeditor", "hüquqşünas",
    "anbardar", "dizayner", "inzibatçı", "operator", "istehsalat ustası", "təchizat üzrə mütəxəssis", "katib-referent",
    "keyfiyyətə nəzarət mütəxəssisi", "direktor", "baş direktor", "icraçı direktor", "şöbə müdiri", "baş mütəxəssis",
    "həkim-terapevt", "tibb bacısı", "müəllim", "dosent", "kuryer", "təhlükəsizlik rəisi", "vəkil", "notarius",
    "ekspert", "auditor", "analitik", "data analitiki", "bank əməkdaşı", "kredit mütəxəssisi", "baş menecer",
]
DEPARTMENTS = ["Mühasibatlıq", "İT", "Satış", "Marketinq", "Maliyyə", "Kadrlar", "Layihələr", "Texniki dəstək",
               "Logistika", "Hüquq", "Anbar", "Dizayn", "İnzibati", "Müştəri xidməti", "İstehsalat", "Təchizat",
               "Keyfiyyət", "Təhlükəsizlik", "Xarici əlaqələr", "Plan-büdcə"]
ORG_TAILS = ["Texno", "İnşaat", "Logistika", "Ticarət", "Servis", "Konsalt", "Qrup", "Sistemləri", "Aqro", "Print",
             "Media", "Enerji", "Trans", "Holding", "Market", "Dizayn", "Təminat", "Sığorta", "Tibb", "Kommunikasiya",
             "Plast", "Metal", "Elektrik", "Turizm", "Əczaçılıq"]
LEGAL_FORMS = [("MMC", 8), ("QSC", 1), ("ASC", 1), ("Açıq Səhmdar Cəmiyyəti", 0.3)]
EMAIL_DOMAINS = [("gmail.com", 55), ("mail.ru", 14), ("yahoo.com", 6), ("outlook.com", 5), ("hotmail.com", 4),
                 ("box.az", 6), ("yandex.ru", 4), ("inbox.ru", 2), ("icloud.com", 2), ("live.com", 1), ("bk.ru", 1)]
ORG_TLDS = [("az", 6), ("com", 3), ("org", 0.5), ("com.az", 1.5), ("net", 0.3)]
ORG_MAIL_USERS = ["info", "office", "hr", "contact", "sekretar", "sales", "support", "muhasib", "kadrlar", "admin",
                  "satis", "xidmet", "mail", "ofis"]
# 4-letter IBAN bank codes. VERIFIED in the repo notes: NABZ (reports/00_tooling_check.md, scripts/00_pii_smoke.py,
# mod-97 valid example), PAHA / AIIB / IBAZ (named in reports/05b_full_label_prereg.md A1 as seen in BIC
# directories; the rule "IBAN bank code = BIC prefix" is an inference). The others are written from memory of BIC
# directories and are UNVERIFIED.
BANK_CODES_VERIFIED = ["NABZ", "PAHA", "AIIB", "IBAZ"]
BANK_CODES_UNVERIFIED = ["ACAB", "BRES", "TCZB", "UBAZ", "AZKB", "RZBA", "EXPB", "XALQ", "MGBK", "TUBA", "AGBK", "BAKU"]
BANK_CODE_WEIGHTS = {"NABZ": 6, "PAHA": 18, "AIIB": 18, "IBAZ": 18}
MOBILE_PREFIXES = ["10", "50", "51", "55", "60", "70", "77", "99"]
MOBILE_WEIGHTS = [1, 8, 5, 5, 1, 6, 3, 3]
LANDLINE_AREAS = [("12", 6), ("18", 1), ("22", 1), ("24", 0.4), ("36", 0.4), ("25", 0.3), ("20", 0.3)]
MONTHS = ["yanvar", "fevral", "mart", "aprel", "may", "iyun", "iyul", "avqust", "sentyabr", "oktyabr", "noyabr", "dekabr"]
MONTHS_GEN = ["yanvarın", "fevralın", "martın", "aprelin", "mayın", "iyunun", "iyulun", "avqustun", "sentyabrın",
              "oktyabrın", "noyabrın", "dekabrın"]
PLATE_REGIONS = ["10", "10", "10", "90", "90", "99", "77", "77", "01", "02", "03", "20", "25", "30", "35", "40", "50",
                 "60", "65", "70", "75", "80", "85", "12", "13"]
PLATE_LETTERS = "ABCDEFGHJKLMNPQRSTUVXYZ"
