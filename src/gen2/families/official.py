"""Official & HR families: power_of_attorney, application, reference_letter, hr_order."""
from __future__ import annotations

from ..template import Template

TEMPLATES: list[Template] = [
    # ===================================================================== power_of_attorney
    Template(
        id="poa_train_formal",
        family="power_of_attorney",
        split="train",
        layout="formal",
        decl={"p": "person", "p2": "person:fam=p", "c": "org"},
        text=(
            "ETİBARNAMƏ {doc.refnum}\n"
            "{p.city} şəhəri                                     {doc.date:long}\n\n"
            "Mən, {p.sfp} ({p.birth:dot} təvəllüdlü, doğum yeri: {p.birthplace}, FİN: {p.fin}, "
            "vəsiqə: {p.id}, pasport: {p.passport}, ünvan: {p.addr}, poçt: {p.zip}, tel: {p.phone}),\n"
            "nümayəndə təyin etdiyim şəxs {p2.sfp:dat} (təvəllüd: {p2.birth:dot}, FİN: {p2.fin}, "
            "vəsiqə: {p2.id}, yaşayış yeri: {p2.addr}, mobil: {p2.mobile}, e-poçt: {p2.email}) "
            "aşağıdakı səlahiyyətləri verirəm:\n"
            "[[opt:0.5]]- {p.plate} dövlət qeydiyyat nişanlı avtomobilin idarə edilməsi;\n[[/opt]]"
            "- {doc.poa_scope}.\n"
            "Təsdiq edən ofis: {c.name} (VÖEN {c.voen}, ünvan: {c.addr}).\n"
            "Etibarnamə {doc.date2:dot} tarixinədək qüvvədədir. Səlahiyyət verən: {p.ini2}."
        ),
    ),
    Template(
        id="poa_train_prose",
        family="power_of_attorney",
        split="train",
        layout="prose",
        decl={"p": "person", "p2": "person"},
        text=(
            "Xüsusi səlahiyyətlərin həvalə edilməsi barədə sənəd ({doc.refnum}, {doc.date:dot}).\n"
            "{p.birthplace:abl} olan və hazırda {p.street:loc} ({p.city}, ev {p.bldg}) yaşayan {p.full} "
            "(FİN {p.fin}, pasport {p.passport}, doğum günü {p.birth:text}) bütün məsuliyyəti dərk edərək "
            "{p2.full:acc} (FİN {p2.fin}, vəsiqə {p2.id}, ünvan {p2.addr}, telefon {p2.phone}) "
            "öz nümayəndəsi təyin edir. Səlahiyyət dairəsi: {doc.poa_scope}. "
            "Sənəd {doc.date2:dot} tarixinə qədər qüvvəsini saxlayır ({p.ini1})."
        ),
    ),
    Template(
        id="poa_val_formal",
        family="power_of_attorney",
        split="val",
        layout="formal",
        decl={"p": "person", "p2": "person"},
        text=(
            "NOTARİAL TƏSDİQLİ VƏKALƏTNAMƏ № {doc.refnum} ({doc.date:iso})\n"
            "Səlahiyyət verən: {p.sfp} | FİN: {p.fin} | Pasport: {p.passport} | Doğum: {p.birth:dot} | Yer: {p.addr}\n"
            "Nümayəndə təyin edilən şəxs: {p2.full:acc} ({p2.sfp}, FİN: {p2.fin}, vəsiqə: {p2.id}, tel: {p2.phone}, yer: {p2.addr}).\n"
            "Səlahiyyət: {doc.poa_scope}. Avto nişan: {p.plate}.\n"
            "Bitmə vaxtı: {doc.date2:iso}. İmza: {p.ini2}."
        ),
    ),

    # ===================================================================== application
    Template(
        id="app_train_formal",
        family="application",
        split="train",
        layout="formal",
        decl={"p": "person", "d": "person", "c": "org"},
        text=(
            "{c.name:gen} rəhbəri {d.full:dat}\n"
            "Ünvan: {c.addr}\n"
            "Müraciət edən: {p.sfp}\n"
            "FİN: {p.fin} | Şəxsiyyət vəsiqəsi: {p.id} | Doğum tarixi: {p.birth:dot}\n"
            "Yaşayış ünvanı: {p.addr} | Poçt: {p.zip}\n"
            "Əlaqə: {p.phone} | E-poçt: {p.email}\n\n"
            "                         Ə R İ Z Ə\n"
            "Hörmətli {d.given},\n"
            "Xahiş edirəm ki, {doc.app_subject} məsələsi ilə bağlı müraciətimə baxılsın. "
            "[[opt:0.5]]Ödənişin {p.iban:compact} hesabına yönəldilməsini rica edirəm.\n[[/opt]]"
            "Qoşma: şəxsiyyət vəsiqəsinin surəti ({doc.refnum}).\n"
            "Tarix: {doc.date:dot}                        İmza: {p.ini2}"
        ),
    ),
    Template(
        id="app_train_email",
        family="application",
        split="train",
        layout="email",
        decl={"p": "person", "d": "person", "c": "org"},
        text=(
            "Kimdən: {p.email}\n"
            "Kimə: {c.email}\n"
            "Mövzu: Müraciət — {doc.app_subject}\n\n"
            "Salam hörmətli {d.ini2},\n"
            "Mən, {p.full} (FİN {p.fin}, vəsiqə {p.id}, doğum {p.birth:dot}), {c.name:dat} "
            "({c.addr}) müraciət edərək {doc.app_subject} barədə qərar verilməsini xahiş edirəm.\n"
            "Cavab məktubunu {p.addr} ünvanına və ya {p.mobile} nömrəsinə yönləndirə bilərsiniz.\n"
            "Hörmətlə, {p.surname} {p.given} ({doc.date:dot})."
        ),
    ),
    Template(
        id="app_train_chat",
        family="application",
        split="train",
        layout="chat",
        decl={"p": "person", "c": "org"},
        text=(
            "[11:30] İstifadəçi ({p.full:low}): Salam, {c.name} elektron qəbuluna müraciət göndərmək istəyirdim.\n"
            "[11:31] Operator ({c.landline}): Buyurun, məqsəd və şəxsi məlumatları qeyd edin.\n"
            "[11:33] İstifadəçi: Mövzu {doc.app_subject}. FİN {p.fin}, vəsiqə {p.id}, doğum {p.birth:dot}, "
            "ünvan {p.addr}, poçt {p.zip}, mobil {p.mobile}, mail {p.email}. Müraciət kodu {doc.refnum}, tarix {doc.date:dot}."
        ),
    ),
    Template(
        id="app_val_formal",
        family="application",
        split="val",
        layout="formal",
        decl={"p": "person", "d": "person", "c": "org"},
        text=(
            "Ünvanlanan təşkilat: {c.name} ({c.addr}) — Direktor {d.sf:dat}\n"
            "Ərizəçi: {p.sfp} | Təvəllüd: {p.birth:dot} | FİN: {p.fin} | Vəsiqə: {p.id}\n"
            "Yaşayış yeri: {p.addr} | Telefon: {p.phone} | E-mail: {p.email}\n"
            "XAHİŞNAMƏ ({doc.refnum}, {doc.date:iso})\n"
            "Müraciətimin mövzusu: {doc.app_subject}. Nəzərə almağınızı xahiş edirəm.\n"
            "İmza: {p.ini1}."
        ),
    ),

    # ===================================================================== reference_letter
    Template(
        id="ref_train_formal",
        family="reference_letter",
        split="train",
        layout="formal",
        decl={"p": "person", "d": "person", "c": "org"},
        text=(
            "{c.name} — RƏSMİ BLANK\n"
            "VÖEN: {c.voen} | Ünvan: {c.addr} | Tel: {c.landline} | E-poçt: {c.email}\n"
            "Çıxış: {doc.refnum} | Tarix: {doc.date:long}\n\n"
            "                         A R A Y I Ş\n"
            "Verilir {p.sfp:dat} (doğum tarixi: {p.birth:dot}, FİN: {p.fin}, şəxsiyyət vəsiqəsi: {p.id}, "
            "qeydiyyat ünvanı: {p.addr}) ona görə ki, o, həqiqətən {doc.date:dot} tarixindən etibarən "
            "{c.name:loc} {doc.dept} şöbəsində {doc.pos} vəzifəsində çalışır.\n"
            "Orta aylıq əməkhaqqı {doc.salary} təşkil edir.\n"
            "Arayış {doc.cert_purpose} verilir.\n"
            "Direktor: {d.ini2} ({d.full}) | Yoxlama kodu: {doc.qr}"
        ),
    ),
    Template(
        id="ref_train_prose",
        family="reference_letter",
        split="train",
        layout="prose",
        decl={"p": "person", "d": "person", "c": "org"},
        text=(
            "İş yerindən təsdiqedici sənəd ({doc.refnum}, {doc.date:dot}).\n"
            "{c.name} (VÖEN {c.voen}, yerləşdiyi ünvan {c.addr}, telefon {c.phone}) təsdiq edir ki, "
            "{p.full} (FİN {p.fin}, {p.birth:text} təvəllüdlü, vəsiqə {p.id}) şirkətin {doc.dept} bölməsində "
            "{doc.pos} kimi əmək fəaliyyəti göstərir və aylıq {doc.salary} gəlir əldə edir. "
            "Əməkdaşın yaşayış ünvanı {p.city:loc} ({p.street} {p.bldg}), telefonu {p.mobile}. "
            "Sənəd {doc.cert_purpose} təqdim olunmuşdur. İmza: {d.sf} ({d.ini1})."
        ),
    ),
    Template(
        id="ref_val_formal",
        family="reference_letter",
        split="val",
        layout="formal",
        decl={"p": "person", "d": "person", "c": "org"},
        text=(
            "İŞ YERİ HAQQINDA TƏSDİQNAMƏ № {doc.refnum} | {doc.date:iso}\n"
            "Təşkilat: {c.name} | VÖEN {c.voen} | {c.addr} | {c.phone}\n"
            "İşçi: {p.sfp} | Təvəllüd: {p.birth:dot} | FİN: {p.fin} | Sənəd: {p.id}\n"
            "Ev ünvanı: {p.addr} | Telefon: {p.phone}\n"
            "Tutduğu vəzifə: {doc.pos} ({doc.dept}), aylıq qazanc: {doc.salary}.\n"
            "Təqdimat yeri: {doc.cert_purpose}. Rəhbər: {d.ini2} | QR: {doc.qr}."
        ),
    ),

    # ===================================================================== hr_order
    Template(
        id="hr_train_formal",
        family="hr_order",
        split="train",
        layout="formal",
        decl={"c": "org", "d": "person", "p": "person"},
        text=(
            "{c.name} — KADR ƏMRİ {doc.order}\n"
            "{c.city} şəhəri                                     {doc.date:long}\n"
            "VÖEN: {c.voen} | Hüquqi ünvan: {c.addr}\n\n"
            "{doc.law} rəhbər tutularaq,\n"
            "ƏMR EDİRƏM:\n"
            "1. {p.sfp} (FİN: {p.fin}, şəxsiyyət vəsiqəsi: {p.id}, təvəllüd: {p.birth:dot}, ünvan: {p.addr}) "
            "{doc.date2:dot} tarixindən {doc.dept} şöbəsinin {doc.pos} vəzifəsinə təyin edilsin.\n"
            "2. Vəzifə maaşı {doc.salary} məbləğində müəyyən edilsin və {p.iban:compact} hesabına ödənsin.\n"
            "3. Əmrin icrasına nəzarət {d.full:dat} həvalə olunsun.\n"
            "Direktor: {d.ini2} | İmza: {d.ini1} | Tanış oldu: {p.ini2}"
        ),
    ),
    Template(
        id="hr_train_multi",
        family="hr_order",
        split="train",
        layout="table",
        decl={"c": "org", "d": "person"},
        text=(
            "ŞTAT TƏYİNATI ÜZRƏ ÜMUMİ ƏMR {doc.order} ({doc.date:dot})\n"
            "Müəssisə: {c.name} | VÖEN: {c.voen} | Ünvan: {c.addr} | Tel: {c.phone}\n"
            "Əsas: {doc.law}\n"
            "[[rep:2..3:emp]]"
            "{rep_i}. {emp.sfp} (FİN {emp.fin}, sənəd {emp.id}, doğum {emp.birth:dot}, tel {emp.mobile}) — "
            "{doc.dept}, {doc.pos}, əməkhaqqı {doc.salary}.\n"
            "[[/rep]]"
            "Təsdiq edən rəhbər: {d.sfp} ({d.ini2})."
        ),
    ),
    Template(
        id="hr_val_formal",
        family="hr_order",
        split="val",
        layout="formal",
        decl={"c": "org", "d": "person", "p": "person"},
        text=(
            "KADR TƏYİNATI SƏRƏNCAMI № {doc.order} | {doc.date:iso}\n"
            "Qurum: {c.name} (VÖEN {c.voen}, {c.addr})\n"
            "Qərar: {p.sfp} (FİN {p.fin}, vəsiqə {p.id}, təvəllüd {p.birth:dot}, yer {p.addr}, tel {p.phone}) "
            "{doc.date2:dot} tarixdən {doc.pos} ştatına keçirilir; ödəniş {doc.salary}, hesab {p.iban:group4}.\n"
            "Əsaslandırma: {doc.law}. İmza: {d.ini2} ({d.full})."
        ),
    ),
]
