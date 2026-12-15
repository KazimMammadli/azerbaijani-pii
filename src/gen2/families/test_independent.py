"""Clean-room independent test templates (`split="test"`) for all 13 gen2 families."""
from __future__ import annotations

from ..template import Template

TEMPLATES: list[Template] = [
    # ------------------------------------------------------------------
    # 1. employment_contract (formal, prose)
    # ------------------------------------------------------------------
    Template(
        id="emp_contract_test_formal",
        family="employment_contract",
        split="test",
        layout="formal",
        decl={"c": "org", "p": "person", "p2": "person", "b": "bank"},
        text=(
            "ƏMƏK MÜQAVİLƏSİ\n"
            "Müqavilə: {doc.contract} | Tarix: {doc.date:long}\n"
            "Bağlanma yeri: {c.city}\n\n"
            "Bir tərəfdən {c.name:gen} (VÖEN: {c.voen}, hüquqi ünvan: {c.addr}, "
            "əlaqə telefonu: {c.landline}) adından çıxış edən direktor {p2.full} "
            "(bundan sonra \"İşəgötürən\"), digər tərəfdən isə {p.birthplace:loc} anadan olmuş, "
            "{p.birth:dot} təvəllüdlü vətəndaş {p.sfp} (FİN: {p.fin}, şəxsiyyət vəsiqəsi: {p.id}, "
            "yaşayış ünvanı: {p.addr}, telefon: {p.phone}, e-poçt: {p.email}) "
            "(bundan sonra \"İşçi\") {doc.law} rəhbər tutularaq aşağıdakı şərtlərlə razılığa gəldilər:\n\n"
            "1. İşçi {doc.dept} struktur bölməsinə {doc.pos} vəzifəsinə qəbul edilir.\n"
            "2. Əmək haqqı aylıq {doc.salary} məbləğində müəyyən edilir və {b.name:loc} "
            "(BIC: {b.bic}) açılmış {p.iban} hesabına köçürülür.\n"
            "3. İş qrafiki: {doc.schedule}.\n"
            "[[opt:0.65]]4. Sınaq müddəti {doc.date2:dot} tarixinədək qüvvədədir.\n[[/opt]]"
            "\nTərəflərin imzaları:\n"
            "İşəgötürən: {p2.ini2}    İşçi: {p.ini2}\n"
        ),
    ),
    Template(
        id="emp_contract_test_prose",
        family="employment_contract",
        split="test",
        layout="prose",
        decl={"c": "org", "p": "person", "p2": "person"},
        text=(
            "BİLDİRİŞ VƏ ƏLAVƏ RAZILAŞMA\n"
            "Sənəd kodu: {doc.refnum} | Tarix: {doc.date:text}\n\n"
            "{c.name:abl} bildirilir ki, {doc.contract} nömrəli əmək müqaviləsi əsasında "
            "{p.sfp:dat} aid əmək şəraiti yenilənmişdir. "
            "FİN kodu {p.fin}, ümumvətəndaş pasportu {p.passport:plain} olan əməkdaş hazırda "
            "{p.city:loc}, {p.street:loc}, bina {p.bldg} ({p.zip}) ünvanında qeydiyyatdadır. "
            "Yeni ştat cədvəlinə əsasən {doc.pos:gen} aylıq vəzifə maaşı {doc.salary} həcmində "
            "təsdiqlənmişdir. Əlavə məlumat üçün {c.email} ünvanına yaza bilərsiniz.\n\n"
            "Kadrlar şöbəsinin rəisi: {p2.ini1}\n"
        ),
    ),

    # ------------------------------------------------------------------
    # 2. loan_agreement (formal, table)
    # ------------------------------------------------------------------
    Template(
        id="loan_agr_test_formal",
        family="loan_agreement",
        split="test",
        layout="formal",
        decl={"b": "bank", "p": "person", "p2": "person:fam=p"},
        text=(
            "KREDİT MÜQAVİLƏSİ\n"
            "Müqavilə: {doc.contract} | İmza tarixi: {doc.date:dot}\n\n"
            "Kreditor: {b.name} (VÖEN: {b.voen}, BIC: {b.bic}, MFO: {b.mfo}, "
            "ünvan: {b.addr})\n"
            "Borcalan: {p.sfp:dat} (FİN: {p.fin}, Ş/V: {p.id:plain}, doğum tarixi: {p.birth:slash}, "
            "ünvan: {p.addr}, mobil: {p.mobile}, e-poçt: {p.email}) "
            "aşağıdakı şərtlərlə kredit ayrılır:\n\n"
            "- Kreditin məqsədi: {doc.loan_purpose}\n"
            "- Əsas məbləğ: {doc.money} | İllik faiz dərəcəsi: {doc.percent}\n"
            "- Müddət: {doc.term} | Bitmə tarixi: {doc.date_end:dot}\n"
            "- Borcalanın hesab rekvizitləri: IBAN {p.iban:group4}, hesab {p.acct}, "
            "ödəniş kartı {p.card:dash4}\n"
            "[[opt:0.7]]Zamin qismində çıxış edən {p2.full:gen} (FİN: {p2.fin}, əlaqə: {p2.phone}) "
            "öhdəliyin icrasına birgə cavabdehlik daşıyır.\n[[/opt]]"
        ),
    ),
    Template(
        id="loan_agr_test_table",
        family="loan_agreement",
        split="test",
        layout="table",
        decl={"b": "bank", "p": "person"},
        text=(
            "KREDİT DOSYESİ VƏ ÖDƏNİŞ QRAFİKİ\n"
            "Sənəd: {doc.contract} | Tarix: {doc.date:iso}\n"
            "Bank: {b.name} | Müxbir hesab: {b.corr} | Bank IBAN: {b.iban}\n"
            "------------------------------------------------------------------\n"
            "Borcalan (S.A.)      | {p.sf}\n"
            "Ata adı              | {p.father}\n"
            "Doğum tarixi / yeri  | {p.birth:iso} / {p.birthplace}\n"
            "FİN                  | {p.fin}\n"
            "Kredit hesabı        | {p.acct}\n"
            "Bağlı kart (maskalı) | {p.card:masked}\n"
            "Əsas kart            | {p.card:group4}\n"
            "Məbləğ / Faiz        | {doc.money} / {doc.percent}\n"
            "------------------------------------------------------------------\n"
            "Ay № | Ödəniş tarixi    | Ödəniş məbləği\n"
            "[[rep:2..3]]"
            "{rep_i}    | {doc.date2:dot}   | {doc.money2}\n"
            "[[/rep]]"
        ),
    ),

    # ------------------------------------------------------------------
    # 3. rental_agreement (formal, chat)
    # ------------------------------------------------------------------
    Template(
        id="rental_agr_test_formal",
        family="rental_agreement",
        split="test",
        layout="formal",
        decl={"p": "person", "p2": "person"},
        text=(
            "DAŞINMAZ ƏMLAKIN İCARƏ MÜQAVİLƏSİ\n"
            "Müqavilə: {doc.contract} | {p.city:loc} şəhərində {doc.date:textcap} tarixində tərtib edilib\n\n"
            "İcarəyə verən {p.sfp:abl} (FİN: {p.fin}, pasport: {p.passport}, "
            "doğum tarixi: {p.birth:dot_il}) ibarət birinci tərəf, "
            "icarəçi {p2.sfp:acc} (Ş/V: {p2.id}, FİN: {p2.fin}, "
            "telefon: {p2.mobile}, e-poçt: {p2.email}) əmlakdan istifadəyə buraxır.\n\n"
            "İcarə obyekti: {p.street:loc}, bina {p.bldg}, indeks {p.zip}.\n"
            "Aylıq icarə haqqı: {doc.money} | Depozit: {doc.deposit}\n"
            "Müqavilənin bitmə tarixi: {doc.date_end:dot}\n"
            "Ödəniş ünvanı: IBAN {p.iban}, kart {p.card:compact}.\n"
        ),
    ),
    Template(
        id="rental_agr_test_chat",
        family="rental_agreement",
        split="test",
        layout="chat",
        decl={"p": "person", "p2": "person"},
        text=(
            "--- İcarə sənədləşməsi üzrə yazışma ---\n"
            "[09:42] {p2.full}: Salam {p.given}, mənzilə baxdıq, şərtlər uyğundur. "
            "Müqaviləni {doc.date:slash} tarixindən başladaq?\n"
            "[09:45] {p.given}: Salam! Bəli, olar. Ünvan dəqiq olaraq {p.street:loc}, "
            "ev {p.bldg}, {p.zip} gedir. Aylıq {doc.money} olacaq.\n"
            "[09:48] {p2.full}: Mənim məlumatlarım: FİN {p2.fin}, doğum tarixi {p2.birth:short}, "
            "nömrəm {p2.phone}. Həyətdə parkovka üçün maşın nömrəm {p2.plate}.\n"
            "[09:51] {p.given}: Qeyd etdim. Depoziti bu IBAN-a {p.iban:dash4} göndərə bilərsiniz "
            "(kartın sonu {p.card:masked}). Soyadım {p.surname}, əlaqə nömrəm {p.mobile}.\n"
        ),
    ),

    # ------------------------------------------------------------------
    # 4. insurance_policy (form, ocr_like)
    # ------------------------------------------------------------------
    Template(
        id="ins_policy_test_form",
        family="insurance_policy",
        split="test",
        layout="form",
        decl={"c": "org", "p": "person"},
        text=(
            "SIĞORTA ŞƏHADƏTNAMƏSİ\n"
            "Polis: {doc.policy}\n"
            "Verilmə tarixi: {doc.date:dot} | Bitmə tarixi: {doc.expiry:dot}\n"
            "Sığortaçı: {c.name}\n"
            "Sığortaçı VÖEN: {c.voen} | Telefon: {c.landline}\n"
            "Sığortaçı ünvanı: {c.addr}\n"
            "----------------------------------------\n"
            "Sığortalı (S.A.A.): {p.sfp}\n"
            "Doğum tarixi: {p.birth:dot}\n"
            "FİN kodu: {p.fin}\n"
            "Şəxsiyyət vəsiqəsi: {p.id}\n"
            "Ünvan: {p.addr}\n"
            "Əlaqə nömrəsi: {p.phone}\n"
            "E-poçt: {p.email}\n"
            "Nəqliyyat vasitəsinin dövlət qeydiyyat nişanı: {p.plate}\n"
            "Sığorta haqqı: {doc.premium} | Sığorta məbləği: {doc.money}\n"
            "Hüquqi əsas: {doc.law}\n"
            "Yoxlama kodu: {doc.qr}\n"
        ),
    ),
    Template(
        id="ins_policy_test_ocr",
        family="insurance_policy",
        split="test",
        layout="ocr_like",
        decl={"c": "org", "p": "person"},
        text=(
            "SIĞORTA POLİSİ // SKAN SURƏT\n"
            "POLİS {doc.policy}   TARİX {doc.date:dash} - {doc.date_end:dash}\n"
            "ŞİRKƏT: {c.name:up}   VÖEN {c.voen}\n"
            "SIĞORTALANAN: {p.full:up}\n"
            "FİN: {p.fin:up}   PASPORT: {p.passport:up}\n"
            "ÜNVAN: {p.city:up}, {p.street}, BİNA {p.bldg}\n"
            "TEL: {p.phone}   AVTO NÖMRƏ: {p.plate:plain}\n"
            "ÖDƏNİŞ: {doc.premium}\n"
        ),
    ),

    # ------------------------------------------------------------------
    # 5. account_statement (table, email)
    # ------------------------------------------------------------------
    Template(
        id="acct_stmt_test_table",
        family="account_statement",
        split="test",
        layout="table",
        decl={"b": "bank", "p": "person"},
        text=(
            "BANK HESABINDAN ÇIXARIŞ\n"
            "Bank: {b.name} | BIC: {b.bic} | MFO: {b.mfo} | Müxbir IBAN: {b.corr}\n"
            "Hesab sahibi: {p.sfp:gen} | FİN: {p.fin}\n"
            "IBAN: {p.iban:group4} | Hesab №: {p.acct}\n"
            "Bağlı kart: {p.card:masked} | Ünvan: {p.addr}\n"
            "Dövr: {doc.date:dot} — {doc.date2:dot}\n"
            "====================================================================\n"
            "Sənəd        | Tarix      | Qarşı tərəf                  | VÖEN       | Məbləğ\n"
            "[[rep:2..4:o2]]"
            "{doc.refnum} | {doc.date:short} | {o2.name} | {o2.voen} | {doc.money}\n"
            "[[/rep]]"
            "====================================================================\n"
            "Yekun qalıq: {doc.money2}\n"
        ),
    ),
    Template(
        id="acct_stmt_test_email",
        family="account_statement",
        split="test",
        layout="email",
        decl={"b": "bank", "p": "person"},
        text=(
            "Kimdən: {b.email}\n"
            "Kimə: {p.email}\n"
            "Mövzu: {doc.date:long} tarixinə elektron hesab çıxarışı\n\n"
            "Hörmətli {p.given} {p.surname},\n\n"
            "{b.name:abl} bildirilir ki, Sizin {p.iban:compact} nömrəli IBAN və {p.acct} "
            "nömrəli cari hesabınız (bağlı kart: {p.card:masked}) üzrə aylıq çıxarış hazırdır. "
            "Hesabat dövrü üzrə dövriyyə {doc.money} təşkil etmişdir.\n\n"
            "Suallarınız üçün {b.landline} nömrəsi və ya {b.site} portalı vasitəsilə əlaqə saxlayın.\n"
        ),
    ),

    # ------------------------------------------------------------------
    # 6. payment_order (formal, table)
    # ------------------------------------------------------------------
    Template(
        id="pay_order_test_formal",
        family="payment_order",
        split="test",
        layout="formal",
        decl={"c": "org", "b": "bank", "c2": "org", "b2": "bank", "p": "person"},
        text=(
            "ÖDƏNİŞ TAPŞIRIĞI\n"
            "Sənəd: {doc.refnum} | Tarix: {doc.date:dot}\n\n"
            "Ödəyici: {c.name:abl} (VÖEN: {c.voen})\n"
            "Ödəyicinin IBAN-ı: {c.iban} | Hesab: {c.acct}\n"
            "Ödəyici bank: {b.name}, BIC {b.bic}, MFO {b.mfo}, müxbir hesab {b.corr}\n\n"
            "Alan tərəf: {c2.name:dat} (VÖEN: {c2.voen})\n"
            "Alanın IBAN-ı: {c2.iban:group2} | Hesab: {c2.acct}\n"
            "Alan bank: {b2.name}, BIC {b2.bic}\n\n"
            "Məbləğ: {doc.money}\n"
            "Ödənişin təyinatı: {doc.invoice} saylı hesab-faktura üzrə ödəniş\n"
            "Səlahiyyətli şəxs ({doc.pos}): {p.ini2}\n"
        ),
    ),
    Template(
        id="pay_order_test_table",
        family="payment_order",
        split="test",
        layout="table",
        decl={"b": "bank", "p": "person", "p2": "person"},
        text=(
            "FƏRDİ KÖÇÜRMƏ QƏBZİ\n"
            "Əməliyyat: {doc.refnum} | Tarix: {doc.date:iso} | Bank: {b.name}\n"
            "--------------------------------------------------\n"
            "Göndərən       | {p.full} (FİN: {p.fin})\n"
            "Göndərən IBAN  | {p.iban}\n"
            "Göndərən kart  | {p.card:group4}\n"
            "Əlaqə telefonu | {p.phone}\n"
            "Alan           | {p2.sf}\n"
            "Alan hesab     | {p2.acct}\n"
            "Alan IBAN      | {p2.iban:dash4}\n"
            "Alan kart      | {p2.card:masked}\n"
            "Məbləğ         | {doc.money}\n"
            "Təsdiq kodu    | {doc.qr}\n"
        ),
    ),

    # ------------------------------------------------------------------
    # 7. invoice (table, email)
    # ------------------------------------------------------------------
    Template(
        id="invoice_test_table",
        family="invoice",
        split="test",
        layout="table",
        decl={"c": "org", "c2": "org", "b": "bank", "p": "person"},
        text=(
            "HESAB-FAKTURA\n"
            "Faktura: {doc.invoice} | Tarix: {doc.date:dot}\n\n"
            "Satıcı: {c.name} | VÖEN: {c.voen} | Ünvan: {c.addr}\n"
            "Satıcı əlaqə: {c.phone}, {c.email}\n"
            "Satıcı bank rekvizitləri: {b.name}, BIC {b.bic}, IBAN {c.iban}, hesab {c.acct}\n"
            "Alıcı: {c2.name} | VÖEN: {c2.voen} | Ünvan: {c2.addr} | IBAN: {c2.iban}\n\n"
            "Sıra | Xidmət / Malın adı                 | Məbləğ\n"
            "[[rep:2..3]]"
            "{rep_i}    | {doc.item} | {doc.money}\n"
            "[[/rep]]"
            "Cəmi ödəniləcək məbləğ: {doc.money2}\n"
            "Təhvil verən: {p.ini1} (Nəqliyyat: {p.plate})\n"
        ),
    ),
    Template(
        id="invoice_test_email",
        family="invoice",
        split="test",
        layout="email",
        decl={"c": "org", "b": "bank", "p": "person"},
        text=(
            "Kimdən: {c.email}\n"
            "Kimə: {p.email}\n"
            "Mövzu: {doc.invoice} saylı faktura üzrə ödəniş məlumatı\n\n"
            "Hörmətli {p.given} {p.surname},\n"
            "{doc.date:text} tarixli {doc.contract} müqaviləsi çərçivəsində hazırlanmış "
            "{doc.invoice} nömrəli faktura {p.full:dat} təqdim olunur. Ödəniləcək yekun məbləğ {doc.money} təşkil edir.\n\n"
            "Ödəniş üçün {c.name:gen} bank rekvizitləri:\n"
            "VÖEN: {c.voen}\n"
            "Bank: {b.name} (MFO: {b.mfo})\n"
            "IBAN: {c.iban:group4}\n"
            "Əlaqə telefonunuz ({p.phone}) üzrə bildiriş göndərilmişdir.\n"
            "Ətraflı məlumat: {c.site}\n"
        ),
    ),

    # ------------------------------------------------------------------
    # 8. power_of_attorney (formal, prose)
    # ------------------------------------------------------------------
    Template(
        id="poa_test_formal",
        family="power_of_attorney",
        split="test",
        layout="formal",
        decl={"p": "person", "p2": "person"},
        text=(
            "ETİBARNAMƏ\n"
            "Qeydiyyat: {doc.refnum} | Tarix: {doc.date:long} | {p.city:loc}\n\n"
            "Mən, {p.birthplace:loc} anadan olmuş, {p.birth:dot} təvəllüdlü {p.sfp} "
            "(Ş/V: {p.id}, FİN: {p.fin}, ünvan: {p.addr}), öz adımdan çıxış etmək üçün "
            "{p2.birth:dot} təvəllüdlü {p2.sfp:dat} (pasport: {p2.passport}, FİN: {p2.fin}, "
            "ünvan: {p2.addr}, mobil telefon: {p2.mobile}) "
            "{doc.poa_scope} səlahiyyətini etibar edirəm.\n"
            "[[opt:0.6]]Etibarnamə həmçinin {p.plate} dövlət qeydiyyat nişanlı nəqliyyat vasitəsinə şamil edilir.\n[[/opt]]"
            "Etibarnamə {doc.date_end:dot} tarixinədək qüvvədədir.\n"
        ),
    ),
    Template(
        id="poa_test_prose",
        family="power_of_attorney",
        split="test",
        layout="prose",
        decl={"c": "org", "p": "person", "b": "bank"},
        text=(
            "TƏMSİLÇİLİK BARƏDƏ ETİBARNAMƏ\n"
            "Sənəd: {doc.refnum} | Verilmə tarixi: {doc.date:dot} | Qüvvədədir: {doc.expiry:dot}\n\n"
            "{c.name} (VÖEN: {c.voen}, yerləşdiyi ünvan: {c.addr}, telefon: {c.landline}) "
            "əməkdaşı {p.full:acc} ({p.father:gen} övladı, FİN: {p.fin}, şəxsiyyət vəsiqəsi: {p.id:plain}, "
            "telefon: {p.phone}, e-poçt: {p.email}) {b.name:loc} ({b.iban}) "
            "{doc.poa_scope} işlərinin aparılması üçün rəsmi nümayəndə təyin edir.\n"
        ),
    ),

    # ------------------------------------------------------------------
    # 9. application (formal, chat)
    # ------------------------------------------------------------------
    Template(
        id="app_test_formal",
        family="application",
        split="test",
        layout="formal",
        decl={"c": "org", "p": "person", "p2": "person"},
        text=(
            "{c.name:gen}\n"
            "{doc.pos} {p2.full:dat}\n"
            "Vətəndaş {p.sfp:abl}\n"
            "(FİN: {p.fin}, Ş/V: {p.id}, ünvan: {p.addr},\n"
            "telefon: {p.mobile}, e-poçt: {p.email})\n\n"
            "ƏRİZƏ\n\n"
            "Sizdən {doc.app_subject} məsələsinə baxılmasını və müvafiq qərar qəbul edilməsini xahiş edirəm.\n\n"
            "Tarix: {doc.date:dot}    İmza: {p.ini1}\n"
        ),
    ),
    Template(
        id="app_test_chat",
        family="application",
        split="test",
        layout="chat",
        decl={"c": "org", "p": "person"},
        text=(
            "[Daxili müraciət kanalı — {c.name} / {doc.dept}]\n"
            "[14:05] {p.given} {p.surname}: Salam, {doc.app_subject} ilə bağlı müraciət göndərirəm.\n"
            "[14:06] {p.given} {p.surname}: Qeydiyyat üçün məlumatlarım: FİN {p.fin}, "
            "doğum tarixi {p.birth:dot}, telefon {p.phone}, poçt {p.email}.\n"
            "[14:08] {p.given} {p.surname}: Hazırda {p.city:abl} gəlirəm, sənədləri "
            "{p.street:dat}, bina {p.bldg} ünvanına yaxınlaşdıracağam.\n"
            "[14:11] Operator: Müraciətiniz {doc.refnum} nömrəsi ilə qeydə alındı.\n"
        ),
    ),

    # ------------------------------------------------------------------
    # 10. reference_letter (formal, ocr_like)
    # ------------------------------------------------------------------
    Template(
        id="ref_letter_test_formal",
        family="reference_letter",
        split="test",
        layout="formal",
        decl={"c": "org", "p": "person", "p2": "person"},
        text=(
            "ARAYIŞ\n"
            "Sənəd: {doc.refnum} | Tarix: {doc.date:dot}\n\n"
            "Verilir {p.sfp} (doğum tarixi: {p.birth:dot}, FİN: {p.fin}, Ş/V: {p.id}) "
            "haqqında ona görə ki, o, həqiqətən {c.name:loc} (VÖEN: {c.voen}, "
            "ünvan: {c.addr}, tel: {c.landline}) {doc.dept} şöbəsində {doc.pos} "
            "vəzifəsində çalışır (təsdiq hüququ {doc.pos:loc} saxlanılır). Onun orta aylıq əmək haqqı {doc.salary} təşkil edir.\n\n"
            "Arayış {doc.cert_purpose} verilir.\n\n"
            "Rəhbər: {p2.ini2}    Yoxlama kodu: {doc.qr}\n"
        ),
    ),
    Template(
        id="ref_letter_test_ocr",
        family="reference_letter",
        split="test",
        layout="ocr_like",
        decl={"b": "bank", "p": "person"},
        text=(
            "BANK ARAYIŞI (SKAN SURƏT)\n"
            "REF {doc.refnum}   TARİX {doc.date:slash}\n"
            "BANK: {b.name:up}   VOEN: {b.voen}   BIC: {b.bic}\n"
            "MÜŞTƏRİ: {p.full:up}   ATA ADI: {p.father}\n"
            "FİN: {p.fin:up}   PASPORT: {p.passport}\n"
            "ÜNVAN: {p.city}, {p.street}, {p.bldg}, {p.zip}\n"
            "IBAN: {p.iban:compact}   HESAB: {p.acct}\n"
            "MƏQSƏD: {doc.cert_purpose}\n"
            "MƏSUL ŞƏXS: {p.ini1}\n"
        ),
    ),

    # ------------------------------------------------------------------
    # 11. hr_order (formal, prose)
    # ------------------------------------------------------------------
    Template(
        id="hr_order_test_formal",
        family="hr_order",
        split="test",
        layout="formal",
        decl={"c": "org", "p": "person", "p2": "person"},
        text=(
            "{c.name} (VÖEN: {c.voen})\n"
            "KADRLAR ÜZRƏ ƏMR\n"
            "Əmr: {doc.order} | Tarix: {doc.date:long} | {p.city:loc}\n\n"
            "{doc.law} və {doc.protocol} nömrəli iclasın qərarına əsasən:\n"
            "1. {p.sfp} (FİN: {p.fin}, doğum tarixi: {p.birth:dot}) {doc.date2:dot} tarixindən "
            "{doc.dept} bölməsinə {doc.pos} vəzifəsinə təyin edilsin.\n"
            "2. Vəzifə maaşı ştat cədvəlinə uyğun olaraq {doc.salary} müəyyən edilsin.\n\n"
            "Direktor: {p2.ini2}\n"
        ),
    ),
    Template(
        id="hr_order_test_prose",
        family="hr_order",
        split="test",
        layout="prose",
        decl={"c": "org", "p": "person", "p2": "person"},
        text=(
            "ƏMRDƏN ÇIXARIŞ\n"
            "Sənəd: {doc.order} | Tarix: {doc.date:text}\n\n"
            "{c.name:gen} rəhbəri {p2.sf} tərəfindən imzalanmış əmrə müvafiq olaraq, "
            "{doc.law} əsasında əməkdaş {p.sfp:acc} (Ş/V: {p.id:plain}, "
            "FİN: {p.fin}, əlaqə: {p.phone}, {p.email}, ünvan: {p.addr}) "
            "tutduğu {doc.pos:abl} ({doc.dept}) azad edir və son haqq-hesab ödənişini təsdiqləyir.\n"
        ),
    ),

    # ------------------------------------------------------------------
    # 12. filled_form (form, ocr_like)
    # ------------------------------------------------------------------
    Template(
        id="filled_form_test_form",
        family="filled_form",
        split="test",
        layout="form",
        decl={"b": "bank", "p": "person"},
        text=(
            "MÜŞTƏRİ QEYDİYYAT ANKETİ\n"
            "Tarix: {doc.date:dot} | Təsdiq kodu: {doc.qr}\n"
            "Xidmət göstərən bank: {b.name}\n"
            "----------------------------------------------\n"
            "Soyad: {p.surname}\n"
            "Ad: {p.given}\n"
            "Ata adı: {p.father}\n"
            "Doğum tarixi: {p.birth:dot}\n"
            "Doğum yeri: {p.birthplace}\n"
            "FİN: {p.fin}\n"
            "Şəxsiyyət vəsiqəsi: {p.id}\n"
            "Pasport nömrəsi: {p.passport}\n"
            "Fərdi VÖEN: {p.voen}\n"
            "Şəhər: {p.city}\n"
            "Küçə: {p.street}\n"
            "Ev / bina: {p.bldg}\n"
            "Poçt indeksi: {p.zip}\n"
            "Rayon: {p.district}\n"
            "Mobil telefon: {p.mobile}\n"
            "E-poçt ünvanı: {p.email}\n"
            "IBAN: {p.iban}\n"
            "Bank hesabı: {p.acct}\n"
            "Kart nömrəsi: {p.card}\n"
            "Avtomobil dövlət nişanı: {p.plate}\n"
        ),
    ),
    Template(
        id="filled_form_test_ocr",
        family="filled_form",
        split="test",
        layout="ocr_like",
        decl={"c": "org", "p": "person"},
        text=(
            "QEYDİYYAT VƏRƏQƏSİ // {doc.protocol}\n"
            "QURUM: {c.name:up}   TARİX: {doc.date:dot}\n"
            "MÜRACIƏTÇI: {p.sfp:up}\n"
            "DOGUM: {p.birth:dash}   FIN: {p.fin:up}\n"
            "SV: {p.id:plain}   PASPORT: {p.passport:plain}\n"
            "AVTO: {p.plate:plain}   TEL: {p.phone:mob}   EMAIL: {p.email:low}\n"
            "KART: {p.card:dash4} (MASKALI: {p.card:masked})   IBAN: {p.iban:compact}\n"
            "UNVAN: {p.addr}\n"
        ),
    ),

    # ------------------------------------------------------------------
    # 13. pii_free (formal, table, email — 0 PII spans)
    # ------------------------------------------------------------------
    Template(
        id="pii_free_test_formal",
        family="pii_free",
        split="test",
        layout="formal",
        pii_free=True,
        decl={"c": "org", "b": "bank"},
        text=(
            "QƏRAR VƏ TARİF BİLDİRİŞİ\n"
            "Protokol: {doc.protocol} | Əmr: {doc.order} | Tarix: {doc.date:long}\n\n"
            "{c.name:gen} (hüquqi ünvan: {c.addr}, {c.district}) idarə heyətinin qərarı və "
            "{doc.law} tələblərinə uyğun olaraq {doc.dept} üzrə yeni xidmət şərtləri "
            "{doc.date2:dot} tarixindən qüvvəyə minir.\n\n"
            "{b.name:loc} (BIC: {b.bic}, MFO: {b.mfo}, portal: {b.site}) göstərilən əməliyyatlar üzrə "
            "baza komissiyası {doc.percent}, minimum məbləğ {doc.money}, maksimum limit isə "
            "{doc.money2} səviyyəsində müəyyən edilmişdir. Müddət: {doc.term}. "
            "Məsul şəxs ({doc.pos:dat}) üçün yoxlama kodu: {doc.qr}.\n"
        ),
    ),
    Template(
        id="pii_free_test_table",
        family="pii_free",
        split="test",
        layout="table",
        pii_free=True,
        decl={"c": "org", "c2": "org", "b": "bank", "p": "person"},
        text=(
            "TƏCHİZAT VƏ BANK XİDMƏTİ TARİFLƏRİ CƏDVƏLİ\n"
            "Sənəd: {doc.refnum} | Müqavilə: {doc.contract} | Faktura: {doc.invoice}\n"
            "Tarix: {doc.date:iso}\n"
            "Təchizatçı: {c.name} ({c.addr})\n"
            "Sifarişçi: {c2.name}\n"
            "Xidmət bankı: {b.name} (BIC: {b.bic}, MFO: {b.mfo}) | Tərəfdaş bank: {p.bankname}\n"
            "Nümunə maskalı kart formatı: {p.card:masked}\n"
            "----------------------------------------------------------------\n"
            "№ | Xidmət kateqoriyası                | Məbləğ      | Dərəcə\n"
            "[[rep:2..4]]"
            "{rep_i} | {doc.item} | {doc.money} | {doc.percent}\n"
            "[[/rep]]"
            "----------------------------------------------------------------\n"
            "Əsas: {doc.law}\n"
        ),
    ),
    Template(
        id="pii_free_test_email",
        family="pii_free",
        split="test",
        layout="email",
        pii_free=True,
        decl={"c": "org", "b": "bank"},
        text=(
            "Mövzu: {doc.refnum} saylı sistem yeniləməsi və iş rejimi barədə məlumat\n\n"
            "{c.name:abl} {b.name:dat} göndərilən texniki bildirişə əsasən, "
            "{c.city:loc}, {c.street:loc}, bina {c.bldg} ({c.zip}) ünvanında yerləşən "
            "baş ofisdə {doc.date:text} — {doc.expiry:dot} tarixləri arasında profilaktik işlər aparılacaqdır.\n\n"
            "İş qrafiki: {doc.schedule} | Bölmə: {doc.dept}\n"
            "Baxılan iş: {doc.case} | Polis şablonu: {doc.policy}\n"
            "Planlaşdırılan büdcə: {doc.money} | Kod: {doc.qr}\n"
            "Rəsmi saytlar: {c.site} və {b.site}\n"
        ),
    ),
]
