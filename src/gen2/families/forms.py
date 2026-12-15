"""Filled form / questionnaire family (`filled_form`)."""
from __future__ import annotations

from ..template import Template

TEMPLATES: list[Template] = [
    Template(
        id="form_train_blanks",
        family="filled_form",
        split="train",
        layout="form",
        decl={"p": "person", "p2": "person:fam=p", "c": "org"},
        text=(
            "MÜŞTƏRİ ANKETİ VƏ SORĞU VƏRƏQİ ({doc.refnum})\n"
            "Təşkilat: {c.name} | VÖEN: {c.voen} | Ofis: {c.addr}\n"
            "------------------------------------------------------------------------\n"
            "Soyadı, adı, atasının adı : _{p.sfp:up}_\n"
            "Doğum tarixi / Doğum yeri  : _{p.birth:dot}_ / _{p.birthplace}_\n"
            "FİN kodu / Şəxsiyyət vəs.  : _{p.fin}_ / _{p.id}_\n"
            "Xarici pasport nömrəsi     : _{p.passport}_\n"
            "Yaşayış ünvanı             : _{p.addr}_\n"
            "Poçt indeksi               : _{p.zip}_\n"
            "Mobil / Şəhər telefonu     : _{p.mobile}_ / _{p.landline}_\n"
            "Elektron poçt              : _{p.email}_\n"
            "Bank hesabı (IBAN)         : _{p.iban:group4}_\n"
            "Ödəniş kartı               : _{p.card:group4}_ (maska: {p.card:masked})\n"
            "Avtomobil dövlət nişanı    : _{p.plate}_\n"
            "Təcili əlaqə şəxsi         : _{p2.full}_ (tel: _{p2.phone}_)\n"
            "Doldurulma tarixi: {doc.date:dot} | İmza: {p.ini2}"
        ),
    ),
    Template(
        id="form_train_ocr",
        family="filled_form",
        split="train",
        layout="ocr_like",
        decl={"p": "person", "c": "org"},
        text=(
            "QEYDİYYAT FORMASI {doc.refnum}          [TARİX: {doc.date:dot}]\n"
            "QƏBUL EDƏN: {c.name}   VÖEN: {c.voen}   TEL: {c.phone}\n"
            "SOYAD: {p.surname:up}     AD: {p.given:up}     ATA ADI: {p.father:up}\n"
            "FİN: {p.fin}     VƏSİQƏ: {p.id}     PASPORT: {p.passport}\n"
            "TƏVƏLLÜD: {p.birth:dot}     ŞƏHƏR: {p.birthplace}\n"
            "ÜNVAN: {p.addr}     İNDEKS: {p.zip}\n"
            "ƏLAQƏ: {p.phone}     E-MAIL: {p.email}     MAŞIN: {p.plate}\n"
            "KART: {p.card:compact}     IBAN: {p.iban:compact}     KOD: {doc.qr}\n"
            "TƏSDİQ: {p.ini1}"
        ),
    ),
    Template(
        id="form_val_blanks",
        family="filled_form",
        split="val",
        layout="form",
        decl={"p": "person", "p2": "person:fam=p"},
        text=(
            "ŞƏXSİ MƏLUMAT ANKETİ — {doc.refnum} ({doc.date:iso})\n"
            "Tam adı: {p.sfp}\n"
            "Doğum günü: {p.birth:slash} | Anadan olduğu şəhər: {p.birthplace}\n"
            "FİN: {p.fin} | Vəsiqə: {p.id} | Pasport: {p.passport}\n"
            "Faktiki ünvan: {p.addr} | Poçt: {p.zip}\n"
            "Telefonlar: {p.mobile}, {p.landline} | Poçt: {p.email}\n"
            "Bank IBAN: {p.iban:compact} | Kart: {p.card:dash4} | Nömrə nişanı: {p.plate}\n"
            "Yaxın qohum: {p2.full} ({p2.phone}) | İmza: {p.ini2}"
        ),
    ),
]
