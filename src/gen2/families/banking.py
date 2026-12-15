"""Banking & payment families: account_statement, payment_order, invoice."""
from __future__ import annotations

from ..template import Template

TEMPLATES: list[Template] = [
    # ===================================================================== account_statement
    Template(
        id="stmt_train_table",
        family="account_statement",
        split="train",
        layout="table",
        decl={"p": "person", "b": "bank", "tp": "person", "c_row": "org"},
        text=(
            "HESAB ÜZRƏ ÇIXARIŞ — {doc.refnum}\n"
            "Bank: {b.name} | VÖEN: {b.voen} | BIC: {b.bic} | MFO: {b.mfo}\n"
            "Bankın ünvanı: {b.addr} | Çağrı mərkəzi: {b.phone}\n"
            "Hesab sahibi: {p.sfp} | FİN: {p.fin} | Ş/V: {p.id} | Ünvan: {p.addr}\n"
            "IBAN: {p.iban:group2} | Köhnə hesab: {p.acct} | Kart: {p.card:masked}\n"
            "Dövr: {doc.date:dot} – {doc.date2:dot}\n"
            "------------------------------------------------------------------------\n"
            "№ | Tarix | Qarşı tərəf / Təyinat | Məbləğ\n"
            "[[rep:3..5:tp,c_row]]"
            "{rep_i} | {doc.date:dot} | [[alt]]{tp.full} ({tp.iban:compact})[[|]]{c_row.name} (VÖEN {c_row.voen})[[/alt]] | {doc.money}\n"
            "[[/rep]]"
            "------------------------------------------------------------------------\n"
            "Yekun qalıq: {doc.money2} | Elektron təsdiq: {doc.qr}"
        ),
    ),
    Template(
        id="stmt_train_ocr",
        family="account_statement",
        split="train",
        layout="ocr_like",
        decl={"p": "person", "b": "bank"},
        text=(
            "{b.name}     MÜŞTƏRİ HESAB HESABATI ({doc.refnum})\n"
            "MÜXBİR HESAB: {b.corr:compact}   SWIFT: {b.bic}   VÖEN: {b.voen}\n"
            "MÜŞTƏRİ    : {p.full:up}   FİN: {p.fin}   TEL: {p.phone}\n"
            "KART        : {p.card:group4} (maska: {p.card:masked})   IBAN: {p.iban:compact}\n"
            "ƏMƏLİYYATLAR ({doc.date:dot} - {doc.date2:dot}):\n"
            "[[rep:2..4:c_row]]"
            "  {rep_i}) {doc.date:dot}  Köçürmə -> {c_row.name}  {c_row.iban:compact}  {doc.money}\n"
            "[[/rep]]"
            "BİRBAŞA ƏLAQƏ: {p.email}   MƏSUL İCRAÇI: {p.ini1}   Səhifə 1/1"
        ),
    ),
    Template(
        id="stmt_val_table",
        family="account_statement",
        split="val",
        layout="table",
        decl={"p": "person", "b": "bank", "tp": "person"},
        text=(
            "BANK HESAB HƏRƏKƏTİ CƏDVƏLİ № {doc.refnum}\n"
            "Xidmətçi bank: {b.name} (BIC {b.bic}, VÖEN {b.voen}, yer {b.addr})\n"
            "Müştəri: {p.sf} | FİN {p.fin} | IBAN {p.iban:group4} | Hesab {p.acct}\n"
            "Bağlı kart: {p.card:masked} | E-mail: {p.email}\n"
            "[[rep:3..4:tp]]"
            "[{rep_i}] {doc.date:iso} :: {tp.ini2} ({tp.iban:compact}) :: {doc.money}\n"
            "[[/rep]]"
            "Son balans: {doc.money2} | Kod: {doc.qr}"
        ),
    ),

    # ===================================================================== payment_order
    Template(
        id="pay_train_formal",
        family="payment_order",
        split="train",
        layout="formal",
        decl={"p": "person", "c": "org", "b": "bank", "b2": "bank"},
        text=(
            "ÖDƏNİŞ TAPŞIRIĞI {doc.order}\n"
            "Tarix: {doc.date:dot}                     Məbləğ: {doc.money}\n"
            "------------------------------------------------------------------------\n"
            "ÖDƏYİCİ: {p.sfp} | FİN: {p.fin} | VÖEN (fərdi): {p.voen}\n"
            "Ödəyicinin IBAN-ı: {p.iban:compact} | Ünvan: {p.addr} | Tel: {p.phone}\n"
            "Ödəyicinin bankı: {b.name} | SWIFT: {b.bic} | Bank kodu: {b.mfo} | Korr.: {b.corr:compact}\n"
            "------------------------------------------------------------------------\n"
            "BENEFİSİAR: {c.name} | Vergi №: {c.voen}\n"
            "Alan tərəfin IBAN-ı: {c.iban:group4} | Bankı: {b2.name} (BIC: {b2.bic}, VÖEN: {b2.voen})\n"
            "Ödənişin təyinatı: {doc.contract} saylı müqavilə üzrə ödəniş ({doc.law}).\n"
            "İcraçı: {p.ini2} | Təsdiq: {doc.qr}"
        ),
    ),
    Template(
        id="pay_train_form",
        family="payment_order",
        split="train",
        layout="form",
        decl={"c": "org", "c2": "org", "b": "bank"},
        text=(
            "BANK ÖDƏNİŞ SƏNƏDİ № {doc.order} ({doc.date:iso})\n"
            "Göndərən şirkət: {c.name}\n"
            "Göndərən VÖEN: {c.voen} | Göndərən IBAN: {c.iban:compact}\n"
            "Göndərən bank: {b.name} (BIC {b.bic}, MFO {b.mfo}, VÖEN {b.voen})\n"
            "Qəbul edən şirkət: {c2.name}\n"
            "Qəbul edən VÖEN: {c2.voen} | Qəbul edən IBAN: {c2.iban:compact}\n"
            "Qəbul edən bankın ünvanı: {b.addr}\n"
            "Köçürülən vəsait: {doc.money} | Əsas: {doc.invoice} faktura ödənişi."
        ),
    ),
    Template(
        id="pay_val_formal",
        family="payment_order",
        split="val",
        layout="formal",
        decl={"p": "person", "c": "org", "b": "bank"},
        text=(
            "PUL KÖÇÜRMƏ SƏNƏDİ № {doc.order} | {doc.date:dot}\n"
            "Ödəyən: {p.sf} | VÖEN: {p.voen} | IBAN: {p.iban:group4} | Tel: {p.mobile}\n"
            "Bank: {b.name} (BIC {b.bic}, MFO {b.mfo}, VÖEN {b.voen})\n"
            "Alıcı: {c.name} | VÖEN: {c.voen} | IBAN: {c.iban:compact} | Ünvan: {c.addr}\n"
            "Məbləğ: {doc.money} | Qeyd: {doc.contract} üzrə hesablaşma | İmza: {p.ini1}."
        ),
    ),

    # ===================================================================== invoice
    Template(
        id="inv_train_table",
        family="invoice",
        split="train",
        layout="table",
        decl={"c": "org", "p": "person", "d": "person"},
        text=(
            "ELEKTRON QAİMƏ-FAKTURA {doc.invoice}\n"
            "Tərtib tarixi: {doc.date:dot}\n"
            "Satıcı: {c.name} | VÖEN: {c.voen} | Hüquqi ünvan: {c.addr}\n"
            "Satıcının bank hesabı: {c.iban:group4} | Tel: {c.landline} | E-poçt: {c.email}\n"
            "Alıcı: {p.sfp} | Fərdi VÖEN: {p.voen} | FİN: {p.fin}\n"
            "Alıcının ünvanı: {p.addr} | Poçt: {p.zip} | Tel: {p.mobile}\n"
            "------------------------------------------------------------------------\n"
            "Sıra | Xidmət / Malın adı | Məbləğ\n"
            "[[rep:2..4]]"
            "{rep_i} | {doc.item} | {doc.money}\n"
            "[[/rep]]"
            "------------------------------------------------------------------------\n"
            "ƏDV ({doc.percent}) daxil cəmi: {doc.money2}\n"
            "Təhvil verdi: {d.ini2} ({c.name}) | Təhvil aldı: {p.full}"
        ),
    ),
    Template(
        id="inv_train_formal",
        family="invoice",
        split="train",
        layout="formal",
        decl={"c": "org", "c2": "org", "d": "person"},
        text=(
            "HESAB-FAKTURA {doc.invoice} — {doc.date:long}\n"
            "Təchizatçı: {c.name} (VÖEN: {c.voen}, IBAN: {c.iban:compact}, ünvan: {c.addr}, tel: {c.phone}).\n"
            "Sifarişçi: {c2.name} (VÖEN: {c2.voen}, IBAN: {c2.iban:compact}, ünvan: {c2.addr}, e-poçt: {c2.email}).\n"
            "Müqavilə {doc.contract} əsasında göstərilmiş xidmətlər:\n"
            "[[rep:2..3]]"
            " - Bənd {rep_i}: {doc.item} — {doc.money}\n"
            "[[/rep]]"
            "Ödəniləcək yekun məbləğ: {doc.money2} (ödəmə müddəti: {doc.date2:dot}).\n"
            "Baş mühasib: {d.sfp} (imza: {d.ini1})."
        ),
    ),
    Template(
        id="inv_val_email",
        family="invoice",
        split="val",
        layout="email",
        decl={"c": "org", "p": "person", "d": "person"},
        text=(
            "Kimdən: {c.email}\n"
            "Kimə: {p.email}\n"
            "Mövzu: Ödəniş qaiməsi № {doc.invoice} ({doc.date:iso})\n\n"
            "Hörmətli {p.sf},\n"
            "{c.name} (VÖEN {c.voen}, IBAN {c.iban:compact}, {c.addr}) adından {doc.item} üzrə "
            "qaiməni təqdim edirik. Alıcı məlumatları: VÖEN {p.voen}, FİN {p.fin}, {p.addr}.\n"
            "Cəmi ödəniş: {doc.money2}. Məsul əməkdaş: {d.ini2} ({c.landline})."
        ),
    ),
]
