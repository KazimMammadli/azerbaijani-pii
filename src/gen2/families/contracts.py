"""Contract & agreement families: employment_contract, loan_agreement, rental_agreement, insurance_policy."""
from __future__ import annotations

from ..template import Template

TEMPLATES: list[Template] = [
    # ===================================================================== employment_contract
    Template(
        id="emp_contract_train_formal",
        family="employment_contract",
        split="train",
        layout="formal",
        decl={"p": "person", "d": "person", "c": "org"},
        text=(
            "ƏMƏK MÜQAVİLƏSİ {doc.contract}\n"
            "{c.city} şəhəri                                     Tarix: {doc.date:dot}\n\n"
            "Bir tərəfdən {c.name} (VÖEN: {c.voen}, hüquqi ünvan: {c.addr}, rəhbər: {d.ini2}),\n"
            "digər tərəfdən vətəndaş {p.sfp} (FİN: {p.fin}, şəxsiyyət vəsiqəsi: {p.id},\n"
            "təvəllüd: {p.birth:dot}, doğum yeri: {p.birthplace}, qeydiyyat ünvanı: {p.addr},\n"
            "poçt indeksi: {p.zip}, əlaqə: {p.phone}, e-poçt: {p.email}) arasında aşağıdakı şərtlərlə bağlanır:\n"
            "1. İşçi {p.full} {doc.dept} şöbəsinə {doc.pos} vəzifəsinə qəbul edilir.\n"
            "2. Aylıq əməkhaqqı {doc.salary} məbləğində müəyyən olunur, əmək haqqı {p.iban:compact} hesabına köçürülür.\n"
            "3. İş rejimi: {doc.schedule}. Əsaslandırma: {doc.law}.\n"
            "[[opt:0.6]]4. Sınaq müddəti {doc.date2:dot} tarixinədək qüvvədədir.\n[[/opt]]"
            "İşəgötürən: {c.name} | Tel: {c.landline} | IBAN: {c.iban:group4}\n"
            "İmza (İşçi): {p.ini2}             İmza (Rəhbər): {d.full}"
        ),
    ),
    Template(
        id="emp_contract_train_prose",
        family="employment_contract",
        split="train",
        layout="prose",
        decl={"p": "person", "d": "person", "c": "org"},
        text=(
            "İşə qəbul barədə ikitərəfli saziş ({doc.contract}, {doc.date:long}).\n"
            "Müəssisə {c.name} (VÖEN {c.voen}, {c.addr}, korporativ poçt {c.email}) adından çıxış edən "
            "{d.sfp} işə qəbul edilən {p.full:dat} {doc.pos} ştatı üzrə iş yeri təqdim edir. "
            "Namizəd {p.surname:gen} təqdim etdiyi sənədlərə əsasən {p.birth:text} tarixində {p.birthplace:loc} "
            "anadan olmuşdur; şəxsiyyət vəsiqəsi {p.id}, FİN kodu {p.fin}, mobil nömrəsi {p.phone}.\n"
            "Müqavilə {p.street:loc} ({p.city}, ev {p.bldg}) yaşayan əməkdaşa aylıq {doc.salary} ödənişi "
            "nəzərdə tutur və məbləğ {p.iban:group2} kart-hesabına yönəldilir. "
            "Əlaqədar direktor {d.ini1} ilə razılaşdırılmışdır."
        ),
    ),
    Template(
        id="emp_contract_val_form",
        family="employment_contract",
        split="val",
        layout="form",
        decl={"p": "person", "d": "person", "c": "org"},
        text=(
            "KADR MÜQAVİLƏ VƏRƏQİ № {doc.order}\n"
            "Bağlanma günü: {doc.date:iso} | Bitmə müddəti: {doc.date2:iso}\n"
            "İşverən qurum: {c.name} | Vergi kodu: {c.voen}\n"
            "Ofis koordinatları: {c.addr} | Çağrı xətti: {c.phone}\n"
            "Təmsilçi rəhbər: {d.sf}\n"
            "Əməkdaş S.A.A.: {p.sfp}\n"
            "Doğulduğu gün: {p.birth:slash} | Doğulduğu şəhər: {p.birthplace}\n"
            "Vəsiqə seriyası: {p.id} | Fərdi kod: {p.fin}\n"
            "Faktiki ünvan: {p.addr} | İndeks: {p.zip}\n"
            "Maaş hesabı: {p.iban:compact} | Mobil: {p.mobile} | Elektron ünvan: {p.email}\n"
            "Təyin olunduğu bölmə: {doc.dept} — {doc.pos}, məvacib {doc.salary}.\n"
            "Təsdiq edən tərəflər: {p.ini2} / {d.ini2}."
        ),
    ),

    # ===================================================================== loan_agreement
    Template(
        id="loan_train_formal",
        family="loan_agreement",
        split="train",
        layout="formal",
        decl={"p": "person", "p2": "person:fam=p", "b": "bank"},
        text=(
            "KREDİT MÜQAVİLƏSİ {doc.contract} — {doc.date:dot}\n"
            "Kreditor: {b.name} (VÖEN: {b.voen}, BIC: {b.bic}, MFO: {b.mfo}, ünvan: {b.addr}, müxbir hesab: {b.corr:compact}).\n"
            "Borcalan: {p.sfp}, doğum tarixi: {p.birth:dot}, FİN: {p.fin}, şəxsiyyət vəsiqəsi: {p.id},\n"
            "yaşayış ünvanı: {p.addr}, poçt: {p.zip}, əlaqə telefonu: {p.phone}, e-poçt: {p.email}.\n"
            "Kreditin növü: {doc.loan_purpose}. Məbləğ: {doc.money}, illik faiz: {doc.percent}, müddət: {doc.term}.\n"
            "Vəsaitin köçürüldüyü kart: {p.card:group4} (maskalanmış istinad: {p.card:masked}) və ya {p.iban:group4}.\n"
            "[[opt:0.65]]Zamin: {p2.full}, FİN {p2.fin}, tel. {p2.mobile}, ünvan {p2.city}, {p2.street} {p2.bldg}.\n[[/opt]]"
            "Son ödəniş tarixi: {doc.date2:dot}. Borcalanın imzası: {p.ini2}."
        ),
    ),
    Template(
        id="loan_train_prose",
        family="loan_agreement",
        split="train",
        layout="prose",
        decl={"p": "person", "b": "bank"},
        text=(
            "Kredit şərtləri haqqında bildiriş ({doc.contract}, {doc.date:long}).\n"
            "{b.name} (kod {b.bic}, bank VÖEN-i {b.voen}, tel. {b.landline}) vətəndaş {p.full:dat} "
            "({p.birth:text} təvəllüdlü, FİN {p.fin}, pasport/vəsiqə {p.id}) {doc.money} məbləğində "
            "{doc.loan_purpose} ayırmışdır. Kredit {doc.percent} dərəcəsi ilə {doc.term} müddətinə verilir.\n"
            "Müştərinin {p.street:loc} yerləşən ünvanına ({p.city}, ev {p.bldg}) və {p.email} poçtuna cədvəl göndərilib. "
            "Ödəniş kartı {p.card:dash4}, əlavə hesab {p.acct}, zəng üçün {p.mobile}."
        ),
    ),
    Template(
        id="loan_train_chat",
        family="loan_agreement",
        split="train",
        layout="chat",
        decl={"p": "person", "b": "bank"},
        text=(
            "[16:20] Müştəri xidməti ({b.name}, {b.phone}): Salam {p.given:nocaps}! {doc.contract} saylı müraciətiniz hazırdır.\n"
            "[16:21] {p.full:low}: Təşəkkür, {doc.money} məbləğində {doc.loan_purpose} nə vaxt aktivləşir?\n"
            "[16:22] Müştəri xidməti: Bu gün. FİN {p.fin}, vəsiqə {p.id}, təvəllüd {p.birth:dot} təsdiqlənib. "
            "Ödəniş {p.card:group4} kartına və {p.iban:compact} hesabına yönəlir ({doc.percent}, {doc.term}). "
            "Sənədlər {p.email} və {p.addr} ünvanına yollandı (VÖEN {b.voen}, BIC {b.bic})."
        ),
    ),
    Template(
        id="loan_val_chat",
        family="loan_agreement",
        split="val",
        layout="chat",
        decl={"p": "person", "b": "bank"},
        text=(
            "[10:12] Kassa ({b.name}, VÖEN {b.voen}): Hörmətli {p.sfp}, borc vərəqiniz {doc.contract} rəsmiləşdi.\n"
            "[10:14] Müştəri ({p.ini2}): Şərtləri yazardınız?\n"
            "[10:15] Kassa: Məbləğ {doc.money}, {doc.percent}, müddət {doc.term} ({doc.date:dot} – {doc.date2:dot}). "
            "Qeydiyyat: FİN {p.fin}, vəsiqə {p.id}, təvəllüd {p.birth:iso}, ünvan {p.addr}, tel. {p.phone}, mail {p.email}. "
            "Kart {p.card:compact}, maska {p.card:masked}, bank BIC {b.bic}, filial {b.addr}."
        ),
    ),

    # ===================================================================== rental_agreement
    Template(
        id="rental_train_formal",
        family="rental_agreement",
        split="train",
        layout="formal",
        decl={"p": "person", "p2": "person"},
        text=(
            "YAŞAYIŞ SAHƏSİNİN İCARƏ MÜQAVİLƏSİ {doc.contract}\n"
            "{p.city} şəhəri, {doc.date:dot}\n"
            "Bir tərəfdən əmlak sahibi (İcarəyə verən) {p.sfp} (doğum: {p.birth:dot}, FİN: {p.fin}, "
            "vəsiqə: {p.id}, tel: {p.phone}, e-poçt: {p.email}),\n"
            "digər tərəfdən İcarəçi {p2.sfp} (doğum: {p2.birth:dot}, FİN: {p2.fin}, pasport: {p2.passport}, "
            "tel: {p2.mobile}, ünvan: {p2.addr}) aşağıdakıları razılaşdırırlar:\n"
            "1. İcarə obyekti: {p.addr} (poçt kodu {p.zip}) ünvanında yerləşən mənzil.\n"
            "2. Aylıq icarə haqqı {doc.money}, depozit {doc.deposit}, ödəniş {p.iban:group4} hesabına edilir.\n"
            "3. Qüvvədə olma müddəti: {doc.date:dot} – {doc.date2:dot}. "
            "[[opt:0.5]]Həyətə giriş icazəsi olan avtomobil: {p2.plate}.\n[[/opt]]"
            "İcarəyə verən: {p.ini2} | İcarəçi: {p2.ini1}"
        ),
    ),
    Template(
        id="rental_train_prose",
        family="rental_agreement",
        split="train",
        layout="prose",
        decl={"p": "person", "p2": "person"},
        text=(
            "Mənzil kirayəsi barədə razılaşma ({doc.contract}, {doc.date:long}).\n"
            "Kirayə verən {p.full} (FİN {p.fin}, tel. {p.phone}) özünə məxsus {p.street:loc} ({p.city}, ev {p.bldg}) "
            "yerləşən yaşayış sahəsini {p2.full:dat} (vəsiqə {p2.id}, FİN {p2.fin}, doğum {p2.birth:dot}) "
            "{doc.term} müddətinə təhvil verir. Aylıq ödəniş {doc.money} olmaqla {p.card:group4} kartına "
            "köçürülür. Kirayəçi {p2.surname:gen} nəqliyyat nömrəsi {p2.plate}, əlaqə telefonu {p2.mobile}, "
            "poçtu {p2.email}. Sənəd {doc.date2:dot} tarixinədək etibarlıdır."
        ),
    ),
    Template(
        id="rental_val_prose",
        family="rental_agreement",
        split="val",
        layout="prose",
        decl={"p": "person", "p2": "person"},
        text=(
            "Əmlak kirayə aktı {doc.contract} ({doc.date:iso}). "
            "{p.birthplace:abl} olan mülk sahibi {p.sf} (FİN {p.fin}, sənəd {p.id}, təvəllüd {p.birth:dot}, telefon {p.phone}) "
            "{p.street:loc} ({p.city}, ev {p.bldg}) yerləşən mənzili {p2.full:dat} (FİN {p2.fin}, pasport {p2.passport}, "
            "mail {p2.email}, tel. {p2.mobile}) təhvil verir. "
            "İcarə haqqı {doc.money} və girov {doc.deposit} {p.full:gen} {p.iban:compact} hesabına ödənilir. "
            "Müddət sonu: {doc.date2:iso}. İmzalar: {p.ini2} / {p2.ini2}."
        ),
    ),

    # ===================================================================== insurance_policy
    Template(
        id="ins_train_formal",
        family="insurance_policy",
        split="train",
        layout="formal",
        decl={"p": "person", "c": "org"},
        text=(
            "SIĞORTA ŞƏHADƏTNAMƏSİ {doc.policy}\n"
            "Sığortaçı: {c.name} (VÖEN: {c.voen}, ünvan: {c.addr}, qaynar xətt: {c.phone}, sayt: {c.site}).\n"
            "Sığortalı: {p.sfp}, doğum tarixi: {p.birth:dot}, FİN: {p.fin}, şəxsiyyət vəsiqəsi: {p.id},\n"
            "ünvan: {p.addr}, poçt indeksi: {p.zip}, telefon: {p.phone}, e-poçt: {p.email}.\n"
            "Sığorta obyekti: Dövlət qeydiyyat nişanı {p.plate} olan minik avtomobili.\n"
            "Sığorta haqqı: {doc.premium} | Sığorta məbləği: {doc.money}.\n"
            "Qüvvədə olma dövrü: {doc.date:dot} - {doc.date2:dot}. Hüquqi əsas: {doc.law}.\n"
            "Ödəniş hesabı: {c.iban:compact} | Yoxlama kodu: {doc.qr} | Sığortalı: {p.ini2}."
        ),
    ),
    Template(
        id="ins_train_ocr",
        family="insurance_policy",
        split="train",
        layout="ocr_like",
        decl={"p": "person", "c": "org"},
        text=(
            "POLİS № {doc.policy}        TARİX: {doc.date:dot}\n"
            "SIĞORTA ŞİRKƏTİ : {c.name}     VÖEN: {c.voen}\n"
            "ÜNVAN           : {c.addr}     TEL: {c.landline}\n"
            "SIĞORTA OLUNAN  : {p.sf:up}    FİN: {p.fin}\n"
            "TƏVƏLLÜD        : {p.birth:dot}    PASPORT/VƏSİQƏ: {p.passport}\n"
            "YAŞAYIŞ ÜNVANI  : {p.addr}\n"
            "NƏQLİYYAT NİŞANI: {p.plate}    MOBİL: {p.mobile}\n"
            "SIĞORTA HAQQI   : {doc.premium}    TƏMİNAT: {doc.money}\n"
            "BİTMƏ TARİXİ    : {doc.date2:dot}    QR: {doc.qr}\n"
            "Səhifə 1/1"
        ),
    ),
    Template(
        id="ins_val_ocr",
        family="insurance_policy",
        split="val",
        layout="ocr_like",
        decl={"p": "person", "c": "org"},
        text=(
            "İCBARİ SIĞORTA QEYDİYYATI   {doc.policy}\n"
            "QURUM: {c.name}   VÖEN: {c.voen}   OFİS: {c.addr}   E-MAIL: {c.email}\n"
            "MÜQAVİLƏ SAHİBİ: {p.sfp}   DOĞUM GÜNÜ: {p.birth:iso}   FİN: {p.fin}\n"
            "VƏSİQƏ: {p.id}   PASPORT: {p.passport}   TELEFON: {p.phone}\n"
            "QEYDİYYAT ÜNVANI: {p.addr}   İNDEKS: {p.zip}\n"
            "AVTOMOBİL DÖVLƏT NİŞANI: {p.plate}\n"
            "MÜKAFAT: {doc.premium}   LİMİT: {doc.money}   DÖVR: {doc.date:dot} - {doc.date2:dot}\n"
            "TƏSDİQ: {p.ini1}"
        ),
    ),
]
