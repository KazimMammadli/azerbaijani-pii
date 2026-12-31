# Sample: 30 labelled texts

Thirty short Azerbaijani messages and documents with their labels and the output of the current system (v8), to show what the task
looks like. **This is not the test set**; the reported results come from [`reports/17_oog_test5.md`](../../reports/17_oog_test5.md).

- All persons, numbers and addresses are invented; any match with a real one is a coincidence.
- The texts were written by LLMs. An LLM labelled them by the rules in [`docs/LABELLING.md`](../../docs/LABELLING.md) before v8 was run
  on them. No human checked the labels.
- The texts share no 8-word sequence with the training data.
- Licence: CC BY 4.0.

| Texts | Personal-data items | Left visible | Texts without personal data | Of them masked by mistake |
|---:|---:|---:|---:|---:|
| 30 | 127 | 3 | 12 | 0 |

The three items left visible are an IBAN (s05), a postcode (s29) and a floor number (s30). Three ordinary words were masked by
mistake: `xalaoglu` and `dayidi` in s09 and `Binanın` in s30.

[`sample.jsonl`](sample.jsonl) holds one text per line: `{"id", "kind", "text", "spans": [{"start", "end", "label"}]}`. Reproduce the counts:

```bash
python scripts/evaluate.py --model model --data data/sample/sample.jsonl
```

## s01, message: no personal data

```text
Liftdə 8 nəfərdən çox getmək olmaz, yük həddi 630 kq-dır. Plakatda yazılıb.
```

v8 output: unchanged.

## s02, message: no personal data

```text
Bəyəndim təlimatçını, çox səbirlidir. amma 2 gün gecikdi deyə dərs qısa oldu
```

v8 output: unchanged.

## s03, message: 1 item

```text
salam, 50 azn ödəniş etdim kartdan 4169 7388 2051 6643. dekret yoxdu, çek gəlmədi nədənsə
```

v8 output:

```text
salam, 50 azn ödəniş etdim kartdan [CREDITCARDNUMBER]. dekret yoxdu, çek gəlmədi nədənsə
```

## s04, message: 3 items

```text
kim alır? tər kərəviz, 100 kq. çox ucuz verirəm, 0,90 kq. nömrə 050 331 82 09, Qobustan, Əhməd
```

v8 output:

```text
kim alır? tər kərəviz, 100 kq. çox ucuz verirəm, 0,90 kq. nömrə [TELEPHONENUM], [CITY], [GIVENNAME]
```

## s05, message: 3 items, 1 left visible

```text
pul kocurdum IBAN AZ63UBAZ22150019441234567890-a, 45 manat. maşın nömrəsi 99-DN-302 ile gəlirəm götürməyə, 18:30 ola bilər.
```

v8 output:

```text
pul kocurdum IBAN AZ63UBAZ22150019441234567890-a, 45 manat. maşın nömrəsi [VEHICLEPLATE] ile gəlirəm götürməyə, [TIME] ola bilər.
```

## s06, message: 2 items

```text
brat Sabirabadda Oqtay hekim siniri cixardi kanala lekarstva qoydu cemi 120 manat tutdu srochno get onun yanina eli cox yunguldu
```

v8 output:

```text
brat [CITY] [GIVENNAME] hekim siniri cixardi kanala lekarstva qoydu cemi 120 manat tutdu srochno get onun yanina eli cox yunguldu
```

## s07, message: no personal data

```text
Dərslər pulsuz sınaq dərsi ilə başlayır, 1 saat. Sonra paketə qərar verirsiniz. Qrup 8 nəfərdən ibarətdir, ünvan bizim ofisdədir.
```

v8 output: unchanged.

## s08, message: 5 items

```text
bəy, mən Fərid Hüseynov, Mingəçevir Nizami 18. dolabın qapısı əyri qurulub, menteşə şurupları boşdur. usta nə vaxt gəlir düzəltməyə?
```

v8 output:

```text
bəy, mən [GIVENNAME] [SURNAME], [CITY] [STREET] [BUILDINGNUM] dolabın qapısı əyri qurulub, menteşə şurupları boşdur. usta nə vaxt gəlir düzəltməyə?
```

## s09, message: 4 items

```text
xalaoglu Balakenden cixan axsam reysine 2 yesik quru xurma verdim surucu Zakir dayidi nomresi 070 618 42 59 seher saat 06:40 da avtovagzalda qarsila gotur
```

v8 output:

```text
[SURNAME] [CITY] cixan axsam reysine 2 yesik quru xurma verdim surucu [GIVENNAME] [SURNAME] nomresi [TELEPHONENUM] seher saat [TIME] da avtovagzalda qarsila gotur
```

## s10, message: 3 items

```text
salam Elnur bey vizitkalarin son maketini maket@qafqazprint.example.com adresine gonderdim CMYK rejimindedi kesim payi 3 mm qoymusam bugun saat 17:40 kimi capdan cixar?
```

v8 output:

```text
salam [GIVENNAME] bey vizitkalarin son maketini [EMAIL] adresine gonderdim CMYK rejimindedi kesim payi 3 mm qoymusam bugun saat [TIME] kimi capdan cixar?
```

## s11, message: 2 items

```text
Hormetli valideyn, "Cirtdan" oyun merkezinde 2089-cu abunelik uzre 145.00 AZN ayliq borcunuz qeyde alinib. Son odeme tarixi: 18.02.2026. Sual ucun: info@cirtdan-oyun.example.com
```

v8 output:

```text
Hormetli valideyn, "Cirtdan" oyun merkezinde 2089-cu abunelik uzre 145.00 AZN ayliq borcunuz qeyde alinib. Son odeme tarixi: [DATE]. Sual ucun: [EMAIL]
```

## s12, message: 1 item

```text
Salam usta, kafenin 25 masası üçün şəffaf akril QR menyu altlığı fiyatını hesabladınızmı? Alt hissəsinə Biləcəri şöbəmizin sifariş nömrəsini (070-264-91-38) də lazerlə oymaq lazımdır, tamam mı?
```

v8 output:

```text
Salam usta, kafenin 25 masası üçün şəffaf akril QR menyu altlığı fiyatını hesabladınızmı? Alt hissəsinə [CITY] şöbəmizin sifariş nömrəsini [TELEPHONENUM]) də lazerlə oymaq lazımdır, tamam mı?
```

## s13, message: 3 items

```text
Salam, sərgi stendimiz üçün çap etdiyiniz 50 ədəd boyun lentli beydzik və buklet qutusunu gətirəcək kuryerin adını yazardınız. Mən qonaq pasportum P09184627 ilə 2-ci pavilyonda qeydiyyatdayam, adım Marek Kowalski.
```

v8 output:

```text
Salam, sərgi stendimiz üçün çap etdiyiniz 50 ədəd boyun lentli beydzik və buklet qutusunu gətirəcək kuryerin adını yazardınız. Mən qonaq pasportum [PASSPORTNUM] ilə 2-ci pavilyonda qeydiyyatdayam, adım [GIVENNAME] [SURNAME].
```

## s14, message: no personal data

```text
Genişformatlı dəzgah №2 üzrə növbə qeydi: qırmızı və sarı (M/Y) boya kartricləri 1000 ml-lik yeni partiya ilə yeniləndi, çap başlığının nozzl testində kəsinti yoxdur, plotter kəsici bıçağı 45 dərəcəlik ucluqla (kod CB-45) əvəzləndi. Orta boya sərfi: 14 ml/kv.m.
```

v8 output: unchanged.

## s15, message: no personal data

```text
- Yataq otağı №2 üçün sifariş edilən döşək üzləri təhvil alındı?
- Hə, 20 dəst 60x120 sm ölçüdə pambıq üz və 20 ədəd hipoallergen yastıq anbara qoyuldu.
- Qiymətdə artım olmadı ki?
- Yox, topdan güzəştlə hər dəsti 19.50 manatdan hesabladılar, cəmi 390 manat etdi.
```

v8 output: unchanged.

## s16, message: no personal data

```text
Metodiki şöbə üçün təchizat sifarişi (kod KT-29): "Academic Vocabulary in Use" iş dəftəri — 25 nüsxə, B2 səviyyəli dinləmə materialları dəsti — 6 qutu, silinən lövhə markeri (qara və göy) — 40 ədəd, optik cavab vərəqi blankı — 500 ədəd. Təsdiqlənmiş büdcə: 315 AZN.
```

v8 output: unchanged.

## s17, message: no personal data

```text
"Balaca Rəssam və Gil" dərnəyinə qeydiyyat açıqdır! Paketə 12 praktiki məşğələ, dulusçuluq gili ilə fiqur hazırlama, akvarel texnikası və qoruyucu önlük daxildir. Qrup tutumu maksimum 8 nəfərdir. Paket qiyməti 110 AZN, bir ailədən iki uşaq qoşulduqda ikinci paketə 20% endirim hesablanır. Tarif şifri: RG-09.
```

v8 output: unchanged.

## s18, message: no personal data

```text
Şəhərlərarası və beynəlxalq reyslərdə baqaj daşıma qaydası (tarif BQ-04): ölçüləri 60x40x20 sm-dən və çəkisi 20 kq-dan çox olmayan 1 ədəd çamadan gediş haqqına daxildir. Hər əlavə baqaj vahidi üçün (30 kq-dək) marşrut məsafəsinə görə 4.00–7.50 AZN yük qəbzi rəsmiləşdirilir. Avtomatik saxlama dolabçasının qiyməti 3.00 AZN-dir.
```

v8 output: unchanged.

## s19, message: no personal data

```text
Sorğu #5920: Şəffaf orqşüşə üzərinə birbaşa UV çap vurduqda arxadan işıq qoşulanda rənglər solğun qalmır?
Cavab: İşıqlı panellər üçün üçqat çap rejimi (CMYK + ağ boya qatı + CMYK) tətbiq olunur ki, gecə işıqlanmasında da rəng doyğunluğu itməsin.
Sorğu #5920: Dəzgahın maksimum lövhə ölçüsü və qiyməti necədir?
Cavab: İşçi masa 200x300 sm qəbul edir, ağ altlıqlı UV çapın 1 kvadratmetri 42 AZN-dir.
```

v8 output: unchanged.

## s20, message: no personal data

```text
Bilet #7140: Səviyyə təyinetmə testi neçə sualdan ibarətdir və danışıq bacarığı necə ölçülür?
Cavab: Onlayn qrammatika və lüğət bloku 50 test sualından ibarətdir, dərhal sonra isə müəllimlə 10 dəqiqəlik şifahi müsahibə aparılır.
Bilet #7140: A2 pilləsindən B1 səviyyəsini tam bitirmək neçə dərs çəkir?
Cavab: Standart proqram üzrə hər pillə 48 akademik saat davam edir və növbəti mərhələyə keçid üçün yekun testdən minimum 70% toplamaq tələb olunur.
```

v8 output: unchanged.

## s21, document: 9 items

```text
KASSA MƏDAXİL ORDERİ № 218
Qəbul edildi: Nüsrət Kamal oğlu Əhmədovdan (mənzil 33)
Təyinat: ortaq xərclər üzrə ödəniş, avqust–oktyabr aylar
Məbləğ: 74,70 manat
Ödəniş: IBAN AZ82AIIB33800019441234510002 hesabına köçürmə
Tarix: 04.10.2025
Kassir: E. Quliyeva
Əlavə: ödəyənin e-poçtu nusret.ehmedov@example.com
```

v8 output:

```text
KASSA MƏDAXİL ORDERİ № 218
Qəbul edildi: [GIVENNAME] [PATRONYMIC] [SURNAME] (mənzil [BUILDINGNUM])
Təyinat: ortaq xərclər üzrə ödəniş, avqust–oktyabr aylar
Məbləğ: 74,70 manat
Ödəniş: IBAN [IBAN] hesabına köçürmə
Tarix: [DATE]
Kassir: [GIVENNAME_INITIAL]. [SURNAME]
Əlavə: ödəyənin e-poçtu [EMAIL]
```

## s22, document: 16 items

```text
ƏRİZƏ
Direktor C. Ağayevə
Mən, Rövşən Şahin oğlu Qasımov (FİN 8LP4X2A, ş/v AZE 11204657), 25 yaşım var, Mingəçevir şəhəri, Heydər Əliyev prospekti 71, mənzil 12 ünvanında yaşayıram. Tibbi arayışımın müddəti bitdiyinə görə imtahanı 2 həftə təxirə salmağınızı xahiş edirəm. Yeni arayışı 20.05.2025-ci ilə qədər təqdim edəcəm.
Telefon: +994 51 640 29 17
İmza: R. Qasımov
```

v8 output:

```text
ƏRİZƏ
Direktor [GIVENNAME_INITIAL]. [SURNAME]
Mən, [GIVENNAME] [PATRONYMIC] [SURNAME] (FİN [FIN], ş/v [IDCARDNUM]), [AGE] yaşım var, [CITY] şəhəri, [STREET] [BUILDINGNUM], mənzil [BUILDINGNUM] ünvanında yaşayıram. Tibbi arayışımın müddəti bitdiyinə görə imtahanı 2 həftə təxirə salmağınızı xahiş edirəm. Yeni arayışı [DATE]-ci ilə qədər təqdim edəcəm.
Telefon: [TELEPHONENUM]
İmza: [GIVENNAME_INITIAL]. [SURNAME]
```

## s23, document: 13 items

```text
HESAB-FAKTURA № 2025-0412
Satıcı: "Dəniz Ərzaq" MMC (VÖEN 1706113840)
Alıcı: Sevil Ənvər qızı Quluzadə, FİN 4JH9T2L
Ünvan: Salyan şəhəri, Mirzə Fətəli küçəsi 20
Təhvil tarixi: 29.07.2025
Mallar: yağ (ayçiçək) 5 l — 8 ədəd, 11,20; düyü 25 kq — 3 çuval, 52,00; çay (qara) 500 q — 20 paket, 4,30
Cəmi: 331,60 manat
Hesab: IBAN AZ16BRES38010019441207450001
Sifarişi qəbul etdi: V. Seyidov, tel. 051 480 27 56
```

v8 output:

```text
HESAB-FAKTURA № 2025-0412
Satıcı: "Dəniz Ərzaq" MMC (VÖEN [TAXNUM])
Alıcı: [PATRONYMIC] [SURNAME], FİN [FIN]
Ünvan: [CITY] şəhəri, [STREET] [BUILDINGNUM]
Təhvil tarixi: [DATE]
Mallar: yağ (ayçiçək) 5 l — 8 ədəd, 11,20; düyü 25 kq — 3 çuval, 52,00; çay (qara) 500 q — 20 paket, 4,30
Cəmi: 331,60 manat
Hesab: IBAN [IBAN]
Sifarişi qəbul etdi: [GIVENNAME_INITIAL]. [SURNAME], tel. [TELEPHONENUM]
```

## s24, document: 12 items

```text
VETERİNARİYA ARAYIŞI № 3392
Bu arayış onu təsdiq edir ki, Elvin Mübariz oğlu Rzayevə məxsus, "Maks" adlı 4 yaşlı alman çoban itinə (çip nömrəsi 981020004557316) 11.04.2025-ci il tarixində quduzluğa qarşı peyvənd vurulmuşdur. Peyvənd seriyası: B-7741. Növbəti peyvənd 11.04.2026-cı ildə tələb olunur.
Sahibin ünvanı: Şirvan şəhəri, Nizami küçəsi 9, AZ 5000
Telefon: +994 50 227 83 14
Həkim: R. Cəfərli, vet. lisenziya № 118
```

v8 output:

```text
VETERİNARİYA ARAYIŞI № 3392
Bu arayış onu təsdiq edir ki, [GIVENNAME] [PATRONYMIC] [SURNAME] məxsus, "[GIVENNAME]" adlı [AGE] yaşlı alman çoban itinə (çip nömrəsi 981020004557316) [DATE]-ci il tarixində quduzluğa qarşı peyvənd vurulmuşdur. Peyvənd seriyası: B-7741. Növbəti peyvənd [DATE]-cı ildə tələb olunur.
Sahibin ünvanı: [CITY] şəhəri, [STREET] [BUILDINGNUM], [POSTCODE]
Telefon: [TELEPHONENUM]
Həkim: [GIVENNAME_INITIAL]. [SURNAME], vet. lisenziya № 118
```

## s25, document: no personal data

```text
TƏMİR İŞLƏRİNİN SMETASI
Obyekt: giriş qapısı və pilləkən meydançaları
İşlər:
1. Köhnə rənginin təmizlənməsi — 48 kv.m — 3,50 manat/kv.m
2. Divarların şpaklyovkası — 48 kv.m — 6,20 manat/kv.m
3. Su əsaslı boya, 2 qat — 48 kv.m — 4,80 manat/kv.m
4. Qapı pərdəsinin yenilənməsi — 1 ədəd — 120 manat
5. Pilləkən məhəccərinin rənglənməsi — 36 metr — 2,50 manat/m
Material xərci ayrıca hesablanır.
Ümumi iş haqqı: 786,20 manat
İşin müddəti: 9 iş günü
```

v8 output: unchanged.

## s26, document: no personal data

```text
Məktəbəqədər hazırlıq bölməsi üzrə müşahidə vərəqinin doldurulma qaydası (təlimat MB-11). Hər uşağın inkişafı üç istiqamətdə qiymətləndirilir: xırda motorika (qayçı ilə kəsmə, muncuq düzmə, kontur ştrixləmə), fonematik qavrama (hecalara bölmə, ritmik təqlid) və sosial davranış (növbə gözləmə, komanda oyununa qoşulma). Maksimum göstərici 30 baldır: 24–30 bal tam mənimsəmə sayılır, 16–23 bal əlavə məşq tələb edir, 15 baldan aşağı nəticədə fərdi dəstək planı açılır.
```

v8 output: unchanged.

## s27, document: 11 items

```text
Kimdən: aydan.muradova@example.com
Mövzu: Radio reklam çarxının yayım qrafiki (müştəri şifri #AD-912)

Hörmətli Pərviz bəy, Cəlilabad şəhəri, Heybətli küçəsi, ev 21 ünvanındakı yeni mebel mağazanızın açılışı üçün səsləndirilən 25 saniyəlik audio çarx montajdan çıxdı. Yayım 01.06.2026 tarixindən başlayaraq səhər pik vaxtlarında (saat 08:20 və 09:15 blokları) gündə 4 çıxışla 10 gün davam edəcək. Ümumi paket büdcəsi 620 AZN təşkil edir.
Muradova Aydan, tel: +994 50 713 84 62
```

v8 output:

```text
Kimdən: [EMAIL]
Mövzu: Radio reklam çarxının yayım qrafiki (müştəri şifri #AD-912)

Hörmətli [SURNAME] bəy, [CITY] şəhəri, [STREET], ev [BUILDINGNUM] ünvanındakı yeni mebel mağazanızın açılışı üçün səsləndirilən 25 saniyəlik audio çarx montajdan çıxdı. Yayım [DATE] tarixindən başlayaraq səhər pik vaxtlarında (saat [TIME] və [TIME] blokları) gündə 4 çıxışla 10 gün davam edəcək. Ümumi paket büdcəsi 620 AZN təşkil edir.
[SURNAME] [GIVENNAME], tel: [TELEPHONENUM]
```

## s28, document: 9 items

```text
Kimdən: rufana.ibadova@example.com
Mövzu: Xəstəliklə əlaqədar imtahan vaxtının keçirilməsi (namizəd № 88419)

Hörmətli İmtahan Komissiyası, 22.05.2026 tarixində saat 10:00-a təyin edilmiş C1 səviyyəli ingilis dili imtahanında kəskin bronxit diaqnozu ilə stasionar müalicəyə alındığım üçün iştirak edə bilməyəcəyəm. Yardımlı şəhəri, Dağətəyi küçəsi, ev 11 ünvanındakı poliklinikadan verilmiş möhürlü arayışın skan surətini əlavə edirəm. Ödənilmiş rüsumumun növbəti sessiyaya saxlanılmasını xahiş edirəm.
İbadova Rüfanə, tel: 050-693-18-47
```

v8 output:

```text
Kimdən: [EMAIL]
Mövzu: Xəstəliklə əlaqədar imtahan vaxtının keçirilməsi (namizəd № 88419)

Hörmətli İmtahan Komissiyası, [DATE] tarixində saat [TIME]-a təyin edilmiş C1 səviyyəli ingilis dili imtahanında kəskin bronxit diaqnozu ilə stasionar müalicəyə alındığım üçün iştirak edə bilməyəcəyəm. [CITY] şəhəri, [STREET], ev [BUILDINGNUM] ünvanındakı poliklinikadan verilmiş möhürlü arayışın skan surətini əlavə edirəm. Ödənilmiş rüsumumun növbəti sessiyaya saxlanılmasını xahiş edirəm.
[SURNAME] [GIVENNAME], tel: [TELEPHONENUM]
```

## s29, document: 11 items, 1 left visible

```text
Rayon Gigiyena və Epidemiologiya Mərkəzinin laboratoriyasına
Məktub № ÇX-118

"Bənövşə" Uşaq Oyun Evi bildirir ki, İsmayıllı şəhəri, Bağbanlar küçəsi, ev 19 (indeks AZ3100) ünvanındakı mətbəx bölməmizdə yeni əks-osmos su təmizləmə qurğusu (model RO-600) quraşdırılmışdır. İçməli su nümunəsinin kimyəvi və bakterioloji analizinin götürülməsi üçün 19.03.2026 tarixində saat 10:30-da nümayəndə göndərilməsini xahiş edirik. Müayinə rüsumu (95 AZN) müəssisənin VÖEN 1408273951 hesabı üzərindən ödənilmişdir.
Məsul şəxs: H.Q.Babayev, tel: (020) 285-43-19
```

v8 output:

```text
Rayon Gigiyena və Epidemiologiya Mərkəzinin laboratoriyasına
Məktub № ÇX-118

"Bənövşə" Uşaq Oyun Evi bildirir ki, [CITY] şəhəri, [STREET], ev [BUILDINGNUM] (indeks AZ3100) ünvanındakı mətbəx bölməmizdə yeni əks-osmos su təmizləmə qurğusu (model RO-600) quraşdırılmışdır. İçməli su nümunəsinin kimyəvi və bakterioloji analizinin götürülməsi üçün [DATE] tarixində saat [TIME]-da nümayəndə göndərilməsini xahiş edirik. Müayinə rüsumu (95 AZN) müəssisənin VÖEN [TAXNUM] hesabı üzərindən ödənilmişdir.
Məsul şəxs: [GIVENNAME_INITIAL].[GIVENNAME_INITIAL].[SURNAME], tel: [TELEPHONENUM]
```

## s30, document: 19 items, 1 left visible

```text
BİLDİRİŞ
Binanın dam örtüyünün təmiri ilə bağlı
Hörmətli sakinlər!
22.09.2025-ci il tarixindən 10.10.2025-ci ilə qədər Şamaxı şəhəri, Məmməd Əmin Rəsulzadə küçəsi 8 ünvanındakı binanın dam örtüyünün təmiri aparılacaq. İşlər saat 09:00-dan 18:00-dək həyata keçiriləcək. Bu müddətdə 5-ci mərtəbə sakinləri pəncərə və balkon qapılarını bağlı saxlamalıdırlar. Təmir zamanı yaranan toz və səs-küy üçün üzr istəyirik.
Xüsusilə nəzərinizə çatdırırıq ki, həyətdə dayanmış avtomobillər təhlükə yaradır. 36-KL-928 və 14-XS-306 qeydiyyat nömrəli avtomobillərin sahiblərindən xahiş olunur ki, onları başqa yerə keçirsinlər.
İşləri yerinə yetirən təşkilat: "Dam Usta" MMC, VÖEN 4501283097.
Sual və təkliflər üçün: Elmir Cümşüd oğlu Allahverdiyev, 055 829 14 06.
Ələvə olaraq xatırladırıq ki, təmir müddətində binanın arxa girişi buğa və yarpaqlarla dolu ola bilər; sakinlərdən xüsusi ehtiyatlı olmaq xahiş edilir. Uşaq və ya yaşlı qonaqları olan ailələr üçün ön girişdən istifadə tövsiyə olunur. Təmirin başa çatmasından sonra damda su keçirməz membran yoxlanılacaq, 2 illik zəmanət sənədi bina komitəsində saxlanılacaq və istəyən sakin üçün surti verilməsi mümkün olacaq. Texniki şərtlər və iş cədvəli ilə tanış olmaq istəyənlər komitə ofisinə hər həftə çərşənbə günü saat 18:00–19:00 arası yanaşa bilərlər. Bundan əlavə, təmir zamanı yaranan hər hansı zərər (zədələnmiş balkon şüşəsi, çirklənmiş avtomobil) barədə ətrafı akt tutulacaq.
Komitə sədri: S. Hacızadə
```

v8 output:

```text
BİLDİRİŞ
[CITY] dam örtüyünün təmiri ilə bağlı
Hörmətli sakinlər!
[DATE]-ci il tarixindən [DATE]-ci ilə qədər [CITY] şəhəri, [STREET] [BUILDINGNUM] ünvanındakı binanın dam örtüyünün təmiri aparılacaq. İşlər saat [TIME] [TIME] həyata keçiriləcək. Bu müddətdə 5-ci mərtəbə sakinləri pəncərə və balkon qapılarını bağlı saxlamalıdırlar. Təmir zamanı yaranan toz və səs-küy üçün üzr istəyirik.
Xüsusilə nəzərinizə çatdırırıq ki, həyətdə dayanmış avtomobillər təhlükə yaradır. [VEHICLEPLATE] və [VEHICLEPLATE] qeydiyyat nömrəli avtomobillərin sahiblərindən xahiş olunur ki, onları başqa yerə keçirsinlər.
İşləri yerinə yetirən təşkilat: "Dam Usta" MMC, VÖEN [TAXNUM]
Sual və təkliflər üçün: [PATRONYMIC] [SURNAME], [TELEPHONENUM]
Ələvə olaraq xatırladırıq ki, təmir müddətində binanın arxa girişi buğa və yarpaqlarla dolu ola bilər; sakinlərdən xüsusi ehtiyatlı olmaq xahiş edilir. Uşaq və ya yaşlı qonaqları olan ailələr üçün ön girişdən istifadə tövsiyə olunur. Təmirin başa çatmasından sonra damda su keçirməz membran yoxlanılacaq, 2 illik zəmanət sənədi bina komitəsində saxlanılacaq və istəyən sakin üçün surti verilməsi mümkün olacaq. Texniki şərtlər və iş cədvəli ilə tanış olmaq istəyənlər komitə ofisinə hər həftə çərşənbə günü saat [TIME]–[TIME] arası yanaşa bilərlər. Bundan əlavə, təmir zamanı yaranan hər hansı zərər (zədələnmiş balkon şüşəsi, çirklənmiş avtomobil) barədə ətrafı akt tutulacaq.
Komitə sədri: [GIVENNAME_INITIAL]. [SURNAME]
```
