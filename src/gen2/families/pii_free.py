"""PII-free & hard-negative-rich templates (0 PII spans; ~20% corpus share)."""
from __future__ import annotations

from ..template import Template

TEMPLATES: list[Template] = [
    Template(
        id="free_train_normative",
        family="pii_free",
        split="train",
        layout="formal",
        pii_free=True,
        decl={"c": "org", "b": "bank"},
        text=(
            "{c.name} — DAXİLİ TARİF VƏ REQLAMENT CƏDVƏLİ ({doc.protocol})\n"
            "Təsdiq tarixi: {doc.date:long} | Qüvvəyə minmə: {doc.date2:dot}\n"
            "Hüquqi yer: {c.addr} | Veb-portal: {c.site}\n"
            "1. {doc.law} tələblərinə uyğun olaraq {doc.dept} bölməsi üzrə xidmət haqqı {doc.money} "
            "və ya illik {doc.percent} həddində müəyyən edilir.\n"
            "2. Hesablaşmalar {b.name} (BIC: {b.bic}, MFO: {b.mfo}, yerləşmə: {b.addr}) vasitəsilə aparılır.\n"
            "3. Müştəri kartları çıxarışlarda yalnız maskalanmış şəkildə ({p.card:masked}) əks etdirilir.\n"
            "4. {c.district} rayonu üzrə qeydiyyat əmri {doc.order} qüvvədədir.\n"
            "Nəzarət kodu: {doc.qr} | Məsul vəzifə: {doc.pos}"
        ),
    ),
    Template(
        id="free_train_memo",
        family="pii_free",
        split="train",
        layout="prose",
        pii_free=True,
        decl={"c": "org", "c2": "org", "b": "bank"},
        text=(
            "İcraçı bildiriş ({doc.refnum}, {doc.date:dot}).\n"
            "{c.name} ({c.addr}) ilə {c2.name} ({c2.addr}) arasında bağlanmış {doc.contract} saylı "
            "çərçivə razılaşmasına əsasən, {doc.dept} şöbəsinin təchizat planı {doc.money} büdcə ilə "
            "təsdiqlənmişdir. Bank əməliyyatları {b.name} (SWIFT {b.bic}, MFO {b.mfo}) üzərindən "
            "{doc.term} müddətində icra olunur. Əsas istinad: {doc.law}. "
            "Sənədin elektron yoxlama nişanı {doc.qr}, maskalanmış kart qeydi {p.card:masked}, "
            "bölmə rəhbəri vəzifəsi: {doc.pos}."
        ),
    ),
    Template(
        id="free_val_notice",
        family="pii_free",
        split="val",
        layout="form",
        pii_free=True,
        decl={"c": "org", "b": "bank"},
        text=(
            "MÜƏSSİSƏ ELANI № {doc.protocol} | {doc.date:iso}\n"
            "Qurum: {c.name} | Yerləşmə: {c.addr} | Sayt: {c.site}\n"
            "Xidmət bankı: {b.name} | BIC {b.bic} | MFO {b.mfo}\n"
            "İstiqamət: {doc.dept} — {doc.pos}\n"
            "Planlaşdırılan məbləğ: {doc.money} ({doc.percent}, {doc.term})\n"
            "Normativ istinad: {doc.law} | Kart nümunəsi: {p.card:masked} | Kod: {doc.qr}"
        ),
    ),
]
