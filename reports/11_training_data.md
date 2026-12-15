# Training Data Report (final round)

Codes used below (`v2` to `v5` = training rounds) are explained in [`reports/README.md`](README.md).

## 1. Overview

The v5 PII training dataset (`data/gen2_v5/`) expands the Azerbaijani PII redaction corpus with broad Azerbaijani and international person-name coverage, realistic news, biographical, historical, and foreign-name contexts, and explicit hard-negative families (eponyms, titles, common words, and person-free prose). All 42,289 rows of `data/gen2_v3/train_v3.jsonl` are preserved unchanged byte-for-byte and merged with 32,500 newly generated v5 rows (74,789 total rows), shuffled deterministically with fixed seed `20261214`.

`data/gen2_v5/train_gliner_v5.jsonl` is identical to `data/gen2_v5/train_v5.jsonl` (same rows, same order, identical SHA-256 digest `d52777b2bab40d651c6d92bc838121c5bd0eecce8bce68720b593e7521a6637f`), including all hard-negative families.

## 2. Dataset Counts

### 2.1 Rows per v5 Family

| Family | Rows | Description |
|---|---:|---|
| `v5_news_public` | 6,000 | Officials and public figures with titles, heavy case suffixes, and optional press-office contacts |
| `v5_news_people` | 5,000 | Athletes, artists, teachers, doctors, scientists, business people, bylines, quotes, initials, and capitalised common-word given names |
| `v5_bio` | 4,000 | Encyclopedic biographies with full birth dates (`DATE`), bare years/death dates (`O`), original-script parentheticals, and reference lines |
| `v5_historical` | 3,000 | Historical rulers with ordinals outside spans, honorifics, Arabic nasab, single-name figures, and religious/mythological figures (no phones/e-mails) |
| `v5_foreign` | 3,000 | Foreign persons in Azerbaijani press spelling with case suffixes, European particles outside `SURNAME`, East Asian order, and Russian patronymics |
| `v5_hardneg_eponym` | 4,000 | Person-free texts containing eponyms (streets, metro stations, organisations, works, awards) recorded as `hard_negatives` |
| `v5_mixed_person_eponym` | 3,000 | Person mentions and eponyms together in the same text |
| `v5_commonword` | 1,500 | Lower-case common words that are also given names, used as ordinary words (`commonword` hard negatives, no spans) |
| `v5_pii_free` | 3,000 | Encyclopedic and news prose without person mentions (weather, economy, geography, science, sport tables) |
| **Total new v5 rows** | **32,500** | |
| **Preserved v3 rows** | **42,289** | Unchanged byte-for-byte from `data/gen2_v3/train_v3.jsonl` |
| **Total v5 dataset** | **74,789** | |

### 2.2 Label Counts

| Label | New v5 Rows | Full v5 Dataset (v3 + v5) |
|---|---:|---:|
| `SURNAME` | 49,497 | 91,526 |
| `GIVENNAME` | 39,086 | 74,263 |
| `PATRONYMIC` | 1,147 | 13,288 |
| `DATE` | 1,375 | 13,828 |
| `TELEPHONENUM` | 1,022 | 25,585 |
| `EMAIL` | 1,011 | 12,613 |
| `TAXNUM` | 0 | 21,702 |
| `CITY` | 0 | 20,559 |
| `IBAN` | 0 | 18,635 |
| `FIN` | 0 | 16,851 |
| `STREET` | 0 | 14,785 |
| `BUILDINGNUM` | 0 | 13,293 |
| `IDCARDNUM` | 0 | 12,498 |
| `POSTCODE` | 0 | 8,791 |
| `PASSPORTNUM` | 0 | 7,891 |
| `CREDITCARDNUMBER` | 0 | 7,827 |
| `VEHICLEPLATE` | 0 | 4,156 |
| `BANKACCOUNT` | 0 | 1,868 |

### 2.3 Key Distribution Metrics (from `scripts/11_check_dataset.py`)

- Total name spans in new v5 rows: `89,730`
- Unique base given names used: `4,104` (surface forms: `5,256`)
- Unique base surnames used: `5,432` (surface forms: `19,955`)
- Inflected name spans: `41.5%`
- Foreign name spans: `34.3%`
- Public-figure name spans: `23.7%`
- Unmatched name spans: `0.2%`
- Top single name string share: `0.16%`
- Case distribution across 32,500 new rows: `orig`: `27,938` (`86.0%`), `upper`: `2,555` (`7.9%`), `lower`: `2,007` (`6.2%`)
- `v5_news_public` rows with a `title` hard negative: `91.3%`
- News rows (`v5_news_public` + `v5_news_people`) with phone or e-mail: `12.5%`
- Rows with initials in `v5_news_people` + `v5_bio`: `1,665`
- `v5_bio` rows with full birth `DATE`: `1,375`

## 3. Name Resources (`data/names_v5/`)

Fetched and merged by `scripts/11_fetch_names.py` (with raw Wikidata SPARQL JSON responses cached under `data/names_v5/raw/` for offline reproducibility). Full provenance and licence notes are recorded in `data/names_v5/SOURCES.md`.

| File | Rows | Sources |
|---|---:|---|
| `az_given.csv` | 1,624 | Hand-curated common Azerbaijani names, existing repo pools (`name_pools.json`, `az_names_cc0.csv`, `wikidata_az.csv`), Wikidata Azerbaijani humans (CC0) |
| `az_surnames.csv` | 1,750 | Hand-curated common Azerbaijani surnames, existing repo pools, Wikidata Azerbaijani humans (CC0), morphological Azerbaijani surname derivations |
| `foreign_given.csv` | 7,690 | Hand-curated international names in Azerbaijani press spelling, Wikidata given names and notable world humans with Azerbaijani labels (CC0) |
| `foreign_surnames.csv` | 4,024 | Hand-curated international surnames in Azerbaijani press spelling, Wikidata notable world humans with Azerbaijani labels (CC0) |
| `public_figures.csv` | 8,763 | Hand-curated Azerbaijani and international public/historical figures, Wikidata humans with `az.wikipedia.org` articles (labels and structured facts only, CC0) |
| `eponyms.csv` | 793 | Hand-authored Azerbaijani and international eponyms across `person_toponym`, `person_org`, `person_work`, and `person_award` |

## 4. Example Rows (10 per Family)

Spans are marked `[[text|LABEL]]` and hard negatives are marked `{{text|neg}}`. Line breaks inside multi-line rows are shown as ` / `.

### `v5_bio`

1. (`v5-v5_bio-003210`) Ə.İ.[[Atabalayov|SURNAME]] (1872–1932) — Azərbaycan Respublikası elminin nümayəndəsi, futbolçu. Onun dilçilik sahəsindəki xidmətləri geniş tanınır. [[Əbdülsəməd|GIVENNAME]] [[Atabalayova|SURNAME]] həsr olunmuş elmi konfrans keçirilib.
2. (`v5-v5_bio-002096`) Tərcümeyi-hal: [[Bahadur|GIVENNAME]] [[Əbdülsəmədovun|SURNAME]] doğum tarixi [[09.03.1907|DATE]], doğulduğu yer Mingəçevir şəhəridir. Tədqiqatçılar [[Bahadur|GIVENNAME]] [[Əbdülsəmədovu|SURNAME]] dövrünün aparıcı hüquqşünasi kimi qiymətləndirirlər. Ölkənin elmi və mədəni həyatında mühüm rol oynayıb.
3. (`v5-v5_bio-000489`) [[Kübra|GIVENNAME]] [[Borçalı|SURNAME]] 1854-ci ildə Qazax şəhərində dünyaya gəlib. Peşəkar fəaliyyətini fizika istiqamətində quraraq ölkənin elmi və mədəni həyatında mühüm rol oynayıb. 7 dekabr 1922-ci ildə dünyasını dəyişib.
4. (`v5-v5_bio-002631`) [[Nağı|GIVENNAME]] [[Məşədiyev|SURNAME]] — Azərbaycan Respublikası jurnalisti. Elmi fəaliyyətində [[Məşədiyevdən|SURNAME]] bəhrələnən tədqiqatçılar riyaziyyat üzrə yeni istiqamətlər açıblar. Müxtəlif illərdə aparıcı ali məktəblərdə pedaqoji fəaliyyətlə məşğul olub.
5. (`v5-v5_bio-002808`) Tərcümeyi-hal: [[Lala|GIVENNAME]] [[Lemişin|SURNAME]] doğum tarixi [[22.05.1948|DATE]], doğulduğu yer Bakı şəhəridir. Tədqiqatçılar [[Lala|GIVENNAME]] [[Lemişi|SURNAME]] dövrünün aparıcı rəssami kimi qiymətləndirirlər. Beynəlxalq simpozium və konqreslərdə məruzələrlə çıxış edib.
6. (`v5-v5_bio-001220`) [[Aleksandr|GIVENNAME]] [[Suvorov|SURNAME]] [[18.02.1730|DATE]] tarixində Sankt-Peterburq şəhərində anadan olub. O, iqtisadiyyat üzrə tanınmış ictimai xadim kimi ölkənin elmi və mədəni həyatında mühüm rol oynayıb. 1800-ci ildə vəfat edib.
7. (`v5-v5_bio-000085`) [[Turan|GIVENNAME]] [[Mirzəyev|SURNAME]] ([[27 oktyabr 1979-cu il|DATE]], Naxçıvan) — Azərbaycan Respublikası ictimai xadimidir. [[Mirzəyev|SURNAME]] tarix sahəsində ölkənin elmi və mədəni həyatında mühüm rol oynayıb.
8. (`v5-v5_bio-000758`) Ə. M.[[Ulutürk|SURNAME]] (1974) — Azərbaycan Respublikası elminin nümayəndəsi, bioloq. Onun tarix sahəsindəki xidmətləri geniş tanınır. [[Əli Nuri|GIVENNAME]] [[Ulutürkə|SURNAME]] həsr olunmuş elmi konfrans keçirilib.
9. (`v5-v5_bio-001469`) Tərcümeyi-hal: [[Yuliya|GIVENNAME]] [[Osepyanın|SURNAME]] doğum tarixi [[5 fevral 1917-ci il|DATE]], doğulduğu yer Qəbələ şəhəridir. Tədqiqatçılar [[Yuliya|GIVENNAME]] [[Osepyanı|SURNAME]] dövrünün aparıcı fotoqrafi kimi qiymətləndirirlər. Milli məktəbin formalaşmasına əhəmiyyətli töhfələr verib.
10. (`v5-v5_bio-003856`) K.[[Sandberq|SURNAME]] (1878–1967) — Birləşmiş Ştatlar elminin nümayəndəsi, ictimai xadim. Onun tibb sahəsindəki xidmətləri geniş tanınır. [[Karl|GIVENNAME]] [[Sandberqə|SURNAME]] həsr olunmuş elmi konfrans keçirilib.

### `v5_commonword`

1. (`v5-v5_commonword-000305`) Bayram ərəfəsində şəhərin mərkəzi meydanları təzə {{gül|commonword}} kompozisiyaları ilə bəzədilib. Mütəxəssislər bu tendensiyanın qarşıdakı aylarda da davam edəcəyini bildirirlər.
2. (`v5-v5_commonword-001378`) İqlim sammitində qəbul edilən öhdəliklər ekoloqlarda {{ümid|commonword}} yaradıb. Digər məlumatda bildirilir ki, Mineral sular və termal bulaqlar əsrlərdir {{şəfa|commonword}} mənbəyi kimi tanınır. Tədbirdə iştirak edən ekspertlər praktiki tövsiyələrini bölüşüblər.
3. (`v5-v5_commonword-000756`) Qısa qeyd: Bayram ərəfəsində şəhərin mərkəzi meydanları təzə {{gül|commonword}} kompozisiyaları ilə bəzədilib. Digər məlumatda bildirilir ki, Müzakirə zamanı tərəflər öz mövqelərini {{aydın|commonword}} və konkret ifadə ediblər.
4. (`v5-v5_commonword-000638`) Həftəsonu {{azad|commonword}} vaxtını kitab oxumaqla və parkda gəzməklə keçirmək faydalıdır. Statistik göstəricilər son illərdə müsbət dinamikanın formalaşdığını təsdiqləyir.
5. (`v5-v5_commonword-000154`) Yeni müalicə metodları xəstələr üçün ciddi {{ümid|commonword}} mənbəyinə çevrilib. Digər məlumatda bildirilir ki, Həftəsonu {{azad|commonword}} vaxtını kitab oxumaqla və parkda gəzməklə keçirmək faydalıdır. İctimai rəydə bu məsələ ətrafında fəal müzakirələr aparılır.
6. (`v5-v5_commonword-000294`) Astronomiya dərslərində {{ulduz|commonword}} sistemlərinin quruluşu ətraflı öyrənilir. Eyni zamanda Dastanın son hissəsi qəhrəmanların {{vüsal|commonword}} səhnəsi ilə tamamlanır.
7. (`v5-v5_commonword-000898`) Bağbanlar yaz aylarında {{gül|commonword}} ləklərinin suvarılmasına xüsusi diqqət yetirirlər. Statistik göstəricilər son illərdə müsbət dinamikanın formalaşdığını təsdiqləyir.
8. (`v5-v5_commonword-000193`) Səhər saatlarında hava {{aydın|commonword}} və küləksiz olacaq, yağıntı gözlənilmir. Dastanın son hissəsi qəhrəmanların {{vüsal|commonword}} səhnəsi ilə tamamlanır. Tədbirdə iştirak edən ekspertlər praktiki tövsiyələrini bölüşüblər.
9. (`v5-v5_commonword-001149`) Komanda gərgin keçən final oyununda inamlı {{qələbə|commonword}} qazanaraq kuboku əldə edib. Bu yanaşma həm regional, həm də beynəlxalq səviyyədə maraq doğurub.
10. (`v5-v5_commonword-000600`) Limanda {{dəniz|commonword}} nəqliyyatı ilə daşınan yüklərin həcmi on faiz artıb. Digər məlumatda bildirilir ki, Sanatoriyada reabilitasiya proqramı pasiyentlərin {{şəfa|commonword}} prosesini sürətləndirir. Yerli qurumlar bu istiqamətdə əlavə tədbirlərin görülməsini planlaşdırır.

### `v5_foreign`

1. (`v5-v5_foreign-002811`) Moskva konfransında [[Aram|GIVENNAME]] [[Dmitriyeviç|PATRONYMIC]] [[Mixalkov|SURNAME]] əsas məruzə ilə çıxış edib. Müzakirələrdə [[Mixalkova|SURNAME]] bir sıra suallar ünvanlanıb. Ekspertlər razılaşmanı strateji tərəfdaşlıq baxımından mühüm addım sayırlar.
2. (`v5-v5_foreign-000339`) Moskva konfransında [[Valeri|GIVENNAME]] [[Leonardoviç|PATRONYMIC]] [[Çebışev|SURNAME]] əsas məruzə ilə çıxış edib. Müzakirələrdə [[Çebışevə|SURNAME]] bir sıra suallar ünvanlanıb. Səfər proqramı çərçivəsində bir sıra sənədlərin imzalanması nəzərdə tutulur.
3. (`v5-v5_foreign-000868`) İran İslam Respublikası {{kansleri|title}} [[Ququş|GIVENNAME]] [[Ənsarifərdlə|SURNAME]] keçirilən görüşdə İtaliya nümayəndəsi [[Corca|GIVENNAME]] [[Bove|SURNAME]] vurğulayıb ki, iqlim dəyişikliyi ilə mübarizə üzrə maliyyə mexanizmləri yenilənməlidir. Məsələ ilə bağlı yaradılmış komissiya yaxın həftələrdə hesabat təqdim edəcək.
4. (`v5-v5_foreign-000345`) Fransa üzrə ekspert [[Pyer Lui|GIVENNAME]] [[Mopertyui|SURNAME]] Lion şəhərində keçirilən seminarda turizm axınının bərpası üçün birbaşa aviareyslərin sayı artırılır. Onun həmkarı [[Paul|GIVENNAME]] [[Milqromdan|SURNAME]] alınan şərhlər də hesabata daxil edilib.
5. (`v5-v5_foreign-001010`) Macarıstan parlamentində [[Martin|GIVENNAME]] [[Bretueytin|SURNAME]] təqdim etdiyi qanun layihəsi müzakirə olunub. [[Bretueyt|SURNAME]] qeyd edib ki, kiçik və orta sahibkarlığa güzəştli kredit dəstəyi davam etdiriləcək.
6. (`v5-v5_foreign-001391`) Koreya Respublikası nümayəndə heyətinə başçılıq edən [[Jung|SURNAME]] [[Min Ho|GIVENNAME]] Busan forumunda çıxış edib. [[Jung|SURNAME]] [[Min Ho|GIVENNAME]] bağlı açıqlamada qeyd olunub ki, kənd təsərrüfatı məhsullarının ixracı üçün yeni logistika mərkəzləri qurulur.
7. (`v5-v5_foreign-001376`) İllik hesabat tədbirində [[Əbülqasim|GIVENNAME]] [[Mirzəxani|SURNAME]] və [[Ço|SURNAME]] [[Hyuna|GIVENNAME]] Təbriz şəhərində birgə saziş imzalayıblar. [[Çoyla|SURNAME]] aparılan danışıqlar uğurla başa çatıb. Regional mediada bu görüş geniş rezonans doğurub.
8. (`v5-v5_foreign-000584`) Moskva konfransında [[Kliment|GIVENNAME]] [[Mixayloviç|PATRONYMIC]] [[Qlinka|SURNAME]] əsas məruzə ilə çıxış edib. Müzakirələrdə [[Qlinkaya|SURNAME]] bir sıra suallar ünvanlanıb. Danışıqların növbəti mərhələsi gələn ay davam etdiriləcək.
9. (`v5-v5_foreign-000216`) Gürcüstan {{Prezidenti|title}} [[Tamar|GIVENNAME]] [[Çavçavadzeylə|SURNAME]] keçirilən görüşdə ABŞ nümayəndəsi [[İggi|GIVENNAME]] [[Viqner|SURNAME]] qeyd edib ki, iki ölkə arasında ticarət dövriyyəsinin artırılması əsas prioritetdir. Səfər proqramı çərçivəsində bir sıra sənədlərin imzalanması nəzərdə tutulur.
10. (`v5-v5_foreign-002408`) İran parlamentində [[Kimya|GIVENNAME]] [[Ağdaşlının|SURNAME]] təqdim etdiyi qanun layihəsi müzakirə olunub. [[Ağdaşlı|SURNAME]] diqqətə çatdırıb ki, regional əməkdaşlıq formatlarının effektivliyi daha da yüksəldilməlidir.

### `v5_hardneg_eponym`

1. (`v5-v5_hardneg_eponym-002826`) Bu il {{Pulitser mükafatı|person_award}} üzrə namizədlərin siyahısı komissiya tərəfindən açıqlanıb. Digər tərəfdən, {{Rasim Ocaqov adına Orta Məktəb|person_org}} mütəxəssisləri yeni laboratoriya avadanlıqlarını sınaqdan keçiriblər. Səlahiyyətli orqanlar prosesin gedişini daimi nəzarətdə saxlayır.
2. (`v5-v5_hardneg_eponym-000781`) Turistlər üçün hazırlanan yeni bələdçi xəritəsində {{Şah İsmayıl Xətai prospekti|person_toponym}} əsas məkanlar sırasındadır. Bundan əlavə, Həftəsonu {{Allahverdi Bağırov meydanı|person_toponym}} ərazisində kitab yarmarkası və açıq hava sərgisi təşkil ediləcək. Mütəxəssislər bu tendensiyanın qarşıdakı aylarda da davam edəcəyini bildirirlər.
3. (`v5-v5_hardneg_eponym-002292`) Şəhər icra strukturu {{Adil İsgəndərov meydanı|person_toponym}} yaxınlığında yeni yaşıllıq zolağının salınacağını açıqlayıb. Eyni zamanda {{Qurban Pirimov adına İncəsənət Məktəbi|person_org}} tərəfindən təşkil olunan sərgi ayın sonuna qədər ziyarətçilər üçün açıq olacaq.
4. (`v5-v5_hardneg_eponym-002008`) Yeni velosiped yolu layihəsinin birinci mərhələsi {{İsmayıl Şıxlı meydanı|person_toponym}} hissəsini əhatə edir. Digər tərəfdən, {{Santyago Bernabeu stadionu|person_org}} rəhbərliyi texniki bazanın yenilənməsi üzrə tender elan edib. {{Rotşild fondu|person_org}} fondunda saxlanılan nadir nəşrlərin rəqəmsallaşdırılması davam etdirilir.
5. (`v5-v5_hardneg_eponym-003813`) Bu həftə {{Ələsgər Ələkbərov adına Orta Məktəb|person_org}} səhnəsində klassik musiqi axşamı təqdim olunacaq.
6. (`v5-v5_hardneg_eponym-001182`) {{Nərimanov adına Orta Məktəb|person_org}} mütəxəssisləri yeni laboratoriya avadanlıqlarını sınaqdan keçiriblər. Araşdırmanın nəticələri ixtisaslaşmış elmi jurnalda dərc edilib.
7. (`v5-v5_hardneg_eponym-000813`) İctimai nəqliyyatın yeni marşrut xətti {{Polad Həşimov küçəsi|person_toponym}} üzərindən keçərək mərkəzə birləşir. Həmçinin {{Albert Aqarunov parkı|person_toponym}} boyunca yeni piyada zolaqları və işıqlandırma dirəkləri quraşdırılıb.
8. (`v5-v5_hardneg_eponym-002920`) Rəsmi elan: {{Nigar Rəfibəyli meydanı|person_toponym}} istiqamətində yeraltı piyada keçidində əsaslı təmir başa çatıb.
9. (`v5-v5_hardneg_eponym-003351`) İctimai nəqliyyat məlumatı: Yeni velosiped yolu layihəsinin birinci mərhələsi {{İlyas Əfəndiyev prospekti|person_toponym}} hissəsini əhatə edir. Bundan əlavə, {{Qara Qarayev adına Azərbaycan Dövlət Kamera Orkestri|person_org}} tərəfindən təşkil olunan sərgi ayın sonuna qədər ziyarətçilər üçün açıq olacaq. {{Xəqani prospekti|person_toponym}} ərazisində yol örtüyünün yenilənməsi işləri yekunlaşmaq üzrədir. İctimai rəydə bu məsələ ətrafında fəal müzakirələr aparılır.
10. (`v5-v5_hardneg_eponym-002375`) {{Hacıbəyli təqaüdü|person_award}} elm, mədəniyyət və ictimai fəaliyyət sahəsində yüksək nailiyyətlərə görə verilir. Bundan əlavə, {{Şeyx Məhəmməd Xiyabani meydanı|person_toponym}} ərazisində yol örtüyünün yenilənməsi işləri yekunlaşmaq üzrədir. Mövzu ilə bağlı geniş hesabat növbəti həftə ictimaiyyətə təqdim olunacaq.

### `v5_historical`

1. (`v5-v5_historical-000143`) XVIII əsrin görkəmli ziyalısı {{Seyid|title}} [[Dəmir|GIVENNAME]] [[Krivotsyuk|SURNAME]] Sumqayıt mühitində fəaliyyət göstərərək tərəfindən mühüm ticarət yollarının təhlükəsizliyi təmin olunub. Bu ənənə sonrakı yüzilliklərdə də davam etdirilib.
2. (`v5-v5_historical-001310`) Arxiv materiallarında [[Lala|GIVENNAME]] {{bəy|title}} haqqında geniş məlumat verilir. [[Lalanın|GIVENNAME]] dövründə mərkəzi hakimiyyət möhkəmləndirilib və yeni inzibati islahatlar aparılıb. Bu ənənə sonrakı yüzilliklərdə də davam etdirilib.
3. (`v5-v5_historical-000619`) Tarixi mənbələrdə [[Xosrovda|GIVENNAME]] surəti qəhrəmanlıq obrazı kimi təqdim olunur. Tədqiqatçılar [[Xosrovun|GIVENNAME]] obrazını Seul folklor ənənəsi ilə müqayisə edirlər. Müxtəlif arxivlərdə bu fəaliyyətə aid nadir fərmanlar saxlanılır.
4. (`v5-v5_historical-002505`) XVII əsrin görkəmli ziyalısı {{Molla|title}} [[Elsa|GIVENNAME]] [[Puyol|SURNAME]] Madrid mühitində fəaliyyət göstərərək tərəfindən mühüm ticarət yollarının təhlükəsizliyi təmin olunub. Bu irs sonrakı nəsillər üçün əsas istinad mənbəyinə çevrilib.
5. (`v5-v5_historical-000042`) Şərq mənbələrində [[Yakov|GIVENNAME]] {{şah|title}} haqqında geniş məlumat verilir. [[Yakovun|GIVENNAME]] tərəfindən mühüm ticarət yollarının təhlükəsizliyi təmin olunub. Müxtəlif arxivlərdə bu fəaliyyətə aid nadir fərmanlar saxlanılır.
6. (`v5-v5_historical-002803`) Şərq mənbələrində [[Sokrat|GIVENNAME]] yaradıcılığı və tarixi rolu XVIII əsr kontekstində təhlil edilir. [[Sokrat|GIVENNAME]] bağlı araşdırmalarda qeyd olunur ki, hakimiyyəti illərində elm və mədəniyyət xadimlərinə geniş himayə göstərilib. Mənbələrdə onun diplomatiya və elm sahəsindəki təşəbbüsləri qeyd olunur.
7. (`v5-v5_historical-001099`) Tarixi mənbələrdə böyük mütəfəkkir [[İbn Sinaya|SURNAME]] fəlsəfə və elm sahəsində əvəzsiz irs qoyub. Sarayında şairlər, alimlər və memarlar toplaşaraq böyük əsərlər yaradıblar. Tarixşünaslıqda bu mərhələ dönüş nöqtəsi kimi qiymətləndirilir.
8. (`v5-v5_historical-001056`) Naxçıvan salnaməsində qeyd olunur ki, [[Məzahir|GIVENNAME]] [[Zahidovun|SURNAME]] dövründə hərbi yürüşlərdən sonra strateji qalaların bərpasına əmr verib. Sonrakı nəsillər [[Zahidovu|SURNAME]] böyük ehtiramla yad ediblər. Bu irs sonrakı nəsillər üçün əsas istinad mənbəyinə çevrilib.
9. (`v5-v5_historical-002851`) XIX əsrdə [[Sevil|GIVENNAME]] [[Təhməzliylə|SURNAME]] [[Sesil|GIVENNAME]] [[Rodsun|SURNAME]] yazışmaları arxivlərdə qorunub saxlanılır. [[Təhməzlinin|SURNAME]] qonşu dövlətlərlə diplomatik yazışmalar aparıb və sülh müqaviləsi bağlayıb. Tarixşünaslıqda bu mərhələ dönüş nöqtəsi kimi qiymətləndirilir.
10. (`v5-v5_historical-001811`) Dövrün xronikalarında {{Mirzə|title}} [[Visente Blasko|GIVENNAME]] [[İbanyesə|SURNAME]] aid fərman və məktublar aşkar edilib. Vergi sistemini tənzimləyərək şəhər sənətkarlığının inkişafına təkan verib. Araşdırmaçılar bu şəxsiyyətin rolunu yüksək dəyərləndirirlər.

### `v5_mixed_person_eponym`

1. (`v5-v5_mixed_person_eponym-001436`) Zirvə toplantısı çərçivəsində qeyd olunub ki, bu məkan görkəmli rəssam [[Ələkrəm|GIVENNAME]] [[Rüstəmzadənin|SURNAME]] şərəfinə adlandırılıb. Bu həftə {{Adil İsgəndərov adına Mədəniyyət Mərkəzi|person_org}} səhnəsində klassik musiqi axşamı təqdim olunacaq.
2. (`v5-v5_mixed_person_eponym-002150`) Bu gün mərasim {{Hüseyn Cavid parkı|person_toponym}} ərazisində təşkil olunub. İştirakçılar [[Nürəddin|GIVENNAME]] [[Soltanovun|SURNAME]] həyat yoluna dair sənədli filmi izləyiblər. Mövzu ilə bağlı geniş hesabat növbəti həftə ictimaiyyətə təqdim olunacaq.
3. (`v5-v5_mixed_person_eponym-000482`) İctimai nəqliyyatın yeni marşrut xətti {{Cabbarlı prospekti|person_toponym}} üzərindən keçərək mərkəzə birləşir. Layihə çərçivəsində [[Cəfər|GIVENNAME]] [[Cabbarlıdan|SURNAME]] bəhs edən yeni nəşr təqdim edilib. Tədbirdə iştirak edən ekspertlər praktiki tövsiyələrini bölüşüblər.
4. (`v5-v5_mixed_person_eponym-000703`) Şəhər icra strukturu {{Aslanov prospekti|person_toponym}} yaxınlığında yeni yaşıllıq zolağının salınacağını açıqlayıb. Layihə çərçivəsində [[Arif|GIVENNAME]] [[Aslanovdan|SURNAME]] bəhs edən yeni nəşr təqdim edilib. Statistik göstəricilər son illərdə müsbət dinamikanın formalaşdığını təsdiqləyir.
5. (`v5-v5_mixed_person_eponym-002302`) Mətbuat konfransında [[Arif|GIVENNAME]] [[Aslanovla|SURNAME]] bağlı konfrans {{Aslanov parkı|person_toponym}} çərçivəsində baş tutub. Yerli qurumlar bu istiqamətdə əlavə tədbirlərin görülməsini planlaşdırır.
6. (`v5-v5_mixed_person_eponym-002402`) Son iclasda qeyd olunub ki, bu məkan görkəmli ictimai xadim [[Nazim|GIVENNAME]] [[Rzanın|SURNAME]] şərəfinə adlandırılıb. {{Rəsul Rza küçəsi|person_toponym}} boyunca yeni piyada zolaqları və işıqlandırma dirəkləri quraşdırılıb.
7. (`v5-v5_mixed_person_eponym-002500`) Dövlət televiziyasına müsahibədə qeyd olunub ki, bu məkan görkəmli ictimai xadim [[Haybatulla|GIVENNAME]] [[Axundzadənin|SURNAME]] şərəfinə adlandırılıb. {{Axundzadə meydanı|person_toponym}} ərazisində yol örtüyünün yenilənməsi işləri yekunlaşmaq üzrədir.
8. (`v5-v5_mixed_person_eponym-002289`) Şəhər icra strukturu {{Sabir Rüstəmxanlı bağı|person_toponym}} yaxınlığında yeni yaşıllıq zolağının salınacağını açıqlayıb. Layihə çərçivəsində [[Sabir|GIVENNAME]] [[Rüstəmxanlıdan|SURNAME]] bəhs edən yeni nəşr təqdim edilib. Səlahiyyətli orqanlar prosesin gedişini daimi nəzarətdə saxlayır.
9. (`v5-v5_mixed_person_eponym-000867`) {{Babək prospekti|person_toponym}} ətrafında kommunal xətlərin təmiri ilə bağlı hərəkət sxemi müvəqqəti dəyişdirilib. Layihə çərçivəsində [[Babəkdən|GIVENNAME]] bəhs edən yeni nəşr təqdim edilib. Tədbirdə iştirak edən ekspertlər praktiki tövsiyələrini bölüşüblər.
10. (`v5-v5_mixed_person_eponym-002121`) İkitərəfli görüş zamanı tanınmış kimyaçı [[Bəybala|GIVENNAME]] [[Osmanlıya|SURNAME]] həsr olunan sərgi {{Bünyadov parkı|person_toponym}} binasında açılıb. Ziyarətçilər [[Osmanlının|SURNAME]] əlyazmaları ilə tanış olublar. Tədbirdə iştirak edən ekspertlər praktiki tövsiyələrini bölüşüblər.

### `v5_news_people`

1. (`v5-v5_news_people-001062`) Müzakirə panelində alim [[Aydın|GIVENNAME]] [[Ayşadlının|SURNAME]], tarixçi [[Sabrina|GIVENNAME]] [[Alboretonun|SURNAME]] və [[Gəncə|GIVENNAME]] [[Allahşükürzadənin|SURNAME]] məruzələri dinlənilib. İclasda [[Alboretoya|SURNAME]] yeni tədqiqat qrantı ayrılıb.
2. (`v5-v5_news_people-001554`) Rəsmi səfər çərçivəsində rejissor Q. [[Abramenkonun|SURNAME]] tərəfindən hazırlanan yeni proqram təqdim olunub. Mərasimdə Ə.B.[[Əliquliyevlə|SURNAME]] də öz fikirlərini bölüşüb.
3. (`v5-v5_news_people-004042`) Münsiflər heyəti [[Raziyyə|GIVENNAME]] [[Alıyevanı|SURNAME]] ilin ən fəal mütəxəssisi seçib. [[Raziyyə|GIVENNAME]] [[Alıyeva|SURNAME]] [[Allahverdi qızına|PATRONYMIC]] Naxçıvan şəhərində xatirə medalı təqdim olunub.
4. (`v5-v5_news_people-001322`) Şəki festivalında ictimai xadim [[Əjdər|GIVENNAME]] [[Xanbabayevlə|SURNAME]] yanaşı [[Təhmasib|GIVENNAME]] [[Xanbabayevin|SURNAME]] tələbələri də çıxış ediblər. Jurnalistlər [[Xanbabayevdən|SURNAME]] gələcək yaradıcılıq planları barədə müsahibə alıblar.
5. (`v5-v5_news_people-003695`) Şuşa şəhərində fəaliyyət göstərən memar [[Kristina|GIVENNAME]] [[Antivarinin|SURNAME]] yeni layihəsi böyük maraqla qarşılanıb. [[Antivariylə|SURNAME]] görüşən oxuculara o bildirib: "Bu nəticə uzunmüddətli hazırlıq prosesinin bəhrəsidir."
6. (`v5-v5_news_people-003391`) Diplomatik mənbələrin məlumatına görə, Sumqayıt şəhərində tanınmış tədqiqatçı [[Aydın|GIVENNAME]] [[Saqdeyev|SURNAME]] gənc istedadlar üçün təlim proqramına rəhbərlik edəcək. Tədbirdə [[Saqdeyevin|SURNAME]] həmkarı [[İbad|GIVENNAME]] [[Anarovla|SURNAME]] birlikdə yeni layihəni təqdim edib.
7. (`v5-v5_news_people-003640`) Mükafatlandırma mərasimində [[Vazeh|GIVENNAME]] [[Arifevə|SURNAME]] fəxri diplom təqdim olunub. Xatırladaq ki, [[Arifevin|SURNAME]] əsərləri Mingəçevir sərgisində nümayiş etdirilib. Tədbirdə [[Kəngər|GIVENNAME]] [[Alışovanı|SURNAME]] da xüsusi təşəkkürnamə ilə təltif ediblər.
8. (`v5-v5_news_people-000518`) Nazirlər Kabinetinin toplantısında idmançı L.[[Karranı|SURNAME]] tərəfindən hazırlanan yeni proqram təqdim olunub. Mərasimdə Ə.[[Ağahüseynoğlunu|SURNAME]] də öz fikirlərini bölüşüb.
9. (`v5-v5_news_people-004410`) Sumqayıt festivalında güləşçi [[Ləman|GIVENNAME]] [[Tərtərliylə|SURNAME]] yanaşı [[Əbdül Müin|GIVENNAME]] [[Mirqasımovun|SURNAME]] tələbələri də çıxış ediblər. Jurnalistlər [[Tərtərlidən|SURNAME]] gələcək yaradıcılıq planları barədə müsahibə alıblar. Tel.: [[(012) 505 60 20|TELEPHONENUM]].
10. (`v5-v5_news_people-004374`) Müəllif: [[Nuridə|GIVENNAME]] [[Səmədzadə|SURNAME]] / Gəncə şəhərində keçirilən yarışda [[Miskinli|GIVENNAME]] [[Alqayıtova|SURNAME]] xüsusi mükafat verilib. Müsahibəsində [[Alqayıtovdan|SURNAME]] sitat gətirilərək bildirilib: "Bu nəticə uzunmüddətli hazırlıq prosesinin bəhrəsidir." / Elektron ünvan: [[admin@ofis.az|EMAIL]].

### `v5_news_public`

1. (`v5-v5_news_public-003605`) Bu gün keçirilən iclasda [[Qəhrəman|GIVENNAME]] [[Abdulhəmidova|SURNAME]] yeni səlahiyyətlərin verilməsi məsələsi səsə qoyulub. Azərbaycan Respublikası {{deputatı|title}} [[Sevil|GIVENNAME]] [[Əsədullayevadan|SURNAME]] gələn təbrik məktubunda vurğulanıb ki, kiçik və orta sahibkarlığa güzəştli kredit dəstəyi davam etdiriləcək. Görüşün sonunda tərəflər birgə bəyannamə imzalayıblar.
2. (`v5-v5_news_public-000565`) Yayılan açıqlamaya əsasən, keçirilən iclasda [[Sevinj|GIVENNAME]] [[Babaxanovaya|SURNAME]] yeni səlahiyyətlərin verilməsi məsələsi səsə qoyulub. Azərbaycan Respublikası {{baş naziri|title}} [[Məleykə|GIVENNAME]] [[Abbaszadədən|SURNAME]] gələn təbrik məktubunda vurğulanıb ki, dövlət xidmətlərinin tam elektronlaşdırılması üzrə mərhələli plan icra olunur. Qəbul edilən qərarların icrasına nəzarət mexanizmi müəyyənləşdirilib.
3. (`v5-v5_news_public-001194`) Müsahibə — Azərbaycan Respublikası {{kansleri|title}} [[Bəhruz|GIVENNAME]] [[Əhmədovla|SURNAME]] söhbət: / Sual: Yeni razılaşmalar hansı sahələri əhatə edir? / Cavab: Dövlət xidmətlərinin tam elektronlaşdırılması üzrə mərhələli plan icra olunur. Bu prosesdə [[Xanımana|GIVENNAME]] [[Əlibəylinin|SURNAME]] dəstəyi xüsusi rol oynayır.
4. (`v5-v5_news_public-002632`) Rəsmi sərəncama əsasən, [[Avqust|GIVENNAME]] [[Maskanyiyə|SURNAME]] Oslo üzrə yeni komissiyaya rəhbərlik həvalə edilib. Təqdimat mərasimində {{xarici işlər naziri|title}} [[Nabat|GIVENNAME]] [[Nikitinanın|SURNAME]] tapşırıqları diqqətə çatdırılıb. Regional mediada bu görüş geniş rezonans doğurub.
5. (`v5-v5_news_public-003685`) Rəsmi məlumata görə, keçirilən iclasda [[Sevinc|GIVENNAME]] [[İnşinaya|SURNAME]] yeni səlahiyyətlərin verilməsi məsələsi səsə qoyulub. Azərbaycan {{lideri|title}} [[Seyidağa|GIVENNAME]] [[Ceyladan|SURNAME]] gələn təbrik məktubunda vurğulanıb ki, mədəni əlaqələrin möhkəmləndirilməsi qarşılıqlı anlaşmanı gücləndirir. Qəbul edilən qərarların icrasına nəzarət mexanizmi müəyyənləşdirilib. / Tel.: [[+994-77-706-98-50|TELEPHONENUM]].
6. (`v5-v5_news_public-001211`) Azərbaycan {{səfiri|title}} [[Mark|GIVENNAME]] [[Afadlıdan|SURNAME]] daxil olan rəsmi müraciət parlament komitəsində müzakirəyə çıxarılıb. Məsələyə münasibət bildirən {{mer|title}} [[Məhbubə|GIVENNAME]] [[Sarabskayanın|SURNAME]] aparatı açıqlayıb ki, sərhəd-keçid məntəqələrində elektron gömrük prosedurları sadələşdiriləcək.
7. (`v5-v5_news_public-005502`) XÜSUSİ BƏYANAT: MƏŞHƏD — Müsahibə — İran {{meri|title}} [[Əbülhəsən|GIVENNAME]] [[Şiraziylə|SURNAME]] söhbət: / Sual: Yeni razılaşmalar hansı sahələri əhatə edir? / Cavab: Kiçik və orta sahibkarlığa güzəştli kredit dəstəyi davam etdiriləcək. Bu prosesdə [[Alı|GIVENNAME]] [[Əliyevin|SURNAME]] dəstəyi xüsusi rol oynayır.
8. (`v5-v5_news_public-003017`) Yayılan açıqlamaya əsasən, [[Pon|SURNAME]] [[Cun Honun|GIVENNAME]] rəhbərlik etdiyi nümayəndə heyəti İnçon şəhərinə səfər edib. Səfər çərçivəsində {{xarici işlər naziri|title}} [[Salome|GIVENNAME]] [[Giorgadzeylə|SURNAME]] danışıqlar aparılıb və [[Giorgadzeyə|SURNAME]] xatirə hədiyyəsi təqdim olunub. Tədbirdə diplomatik korpusun nümayəndələri və ekspertlər iştirak ediblər.
9. (`v5-v5_news_public-001512`) Parlamentin plenar iclasında keçirilən iclasda [[Benni|GIVENNAME]] [[Mitraya|SURNAME]] yeni səlahiyyətlərin verilməsi məsələsi səsə qoyulub. Çin Xalq Respublikası {{meri|title}} [[Ay|SURNAME]] [[Syandan|GIVENNAME]] gələn təbrik məktubunda vurğulanıb ki, turizm axınının bərpası üçün birbaşa aviareyslərin sayı artırılır. Danışıqların növbəti mərhələsi gələn ay davam etdiriləcək.
10. (`v5-v5_news_public-000729`) Müsahibə — Azərbaycan {{naziri|title}} [[Vəli|GIVENNAME]] [[Hüseynovla|SURNAME]] söhbət: / Sual: Yeni razılaşmalar hansı sahələri əhatə edir? / Cavab: Kənd təsərrüfatı məhsullarının ixracı üçün yeni logistika mərkəzləri qurulur. Bu prosesdə [[Petra|GIVENNAME]] [[Lüterin|SURNAME]] dəstəyi xüsusi rol oynayır.

### `v5_pii_free`

1. (`v5-v5_pii_free-001027`) Paytaxtda şimal-qərb küləyinin sürəti saniyədə 8–12 metr təşkil edəcək. Qeyd olunur ki, atmosfer təzyiqi normadan yüksək olaraq 765 millimetr civə sütunu təşkil edəcək. Eyni zamanda qərb bölgələrində qısamüddətli leysan xarakterli yağış yağacağı ehtimal olunur. Həftənin ortasından etibarən cənub küləyi əsəcək və temperatur 3 dərəcə yüksələcək. Mövzu ilə bağlı geniş hesabat növbəti həftə ictimaiyyətə təqdim olunacaq.
2. (`v5-v5_pii_free-000073`) Regional hesabat: Yeni kompozit materiallar aviasiya və maşınqayırma sənayesində tətbiq olunur. Geoloji kəşfiyyat işləri nəticəsində yeni mineral yataqları xəritələşdirilib. Eyni zamanda kvant rabitə şəbəkələrinin təhlükəsizlik protokolları üzrə təcrübələr uğurla başa çatıb.
3. (`v5-v5_pii_free-000996`) Ölkədə fəaliyyət göstərən sənaye zonalarında yeni istehsal müəssisələri işə salınıb. Pərakəndə ticarət dövriyyəsində nağdsız ödənişlərin payı sürətlə artır. Eyni zamanda bank sektorunun ümumi aktivləri ötən ilin müvafiq dövrü ilə müqayisədə 11 faiz böyüyüb. İxrac əməliyyatlarında kənd təsərrüfatı və kimya sənayesi məhsulları üstünlük təşkil edir.
4. (`v5-v5_pii_free-001951`) Meşə zolaqlarının bərpası torpaq eroziyasının qarşısını almağa kömək edir. Qeyd olunur ki, subtropik iqlim qurşağı cənub bölgələrində sitrus bağçılığının inkişafına imkan verir.
5. (`v5-v5_pii_free-000997`) Mövsüm ərzində ən az qol buraxan müdafiə xətti qonaq komandaya məxsusdur. Qeyd olunur ki, basketbol birinciliyində pley-off mərhələsinin təqvimi federasiya tərəfindən təsdiqlənib. Turun mərkəzi qarşılaşması 2:1 hesabı ilə meydan sahiblərinin üstünlüyü ilə başa çatıb. Növbəti turun oyunları şənbə və bazar günləri dörd fərqli stadionda keçiriləcək.
6. (`v5-v5_pii_free-002717`) Pərakəndə ticarət dövriyyəsində nağdsız ödənişlərin payı sürətlə artır. Enerji səmərəliliyi layihələrinə ayrılan kapital qoyuluşları genişləndirilib. Qeyd olunur ki, ilin ilk yarısında qeyri-neft sektorunda istehsal həcmi 6,4 faiz artıb. Səlahiyyətli orqanlar prosesin gedişini daimi nəzarətdə saxlayır.
7. (`v5-v5_pii_free-001250`) Texniki xülasə: Tədqiqat mərkəzlərində süni intellekt modellərinin enerji sərfiyyatının azaldılması öyrənilir. Eyni zamanda peyk təsvirlərinin analizi kənd təsərrüfatı sahələrinin monitorinqini dəqiqləşdirir. Qeyd olunur ki, kvant rabitə şəbəkələrinin təhlükəsizlik protokolları üzrə təcrübələr uğurla başa çatıb. Eyni zamanda günəş enerjisinin elektrik enerjisinə çevrilməsi üzrə yeni fotoelementlər sınaqdan keçirilib.
8. (`v5-v5_pii_free-001664`) Dövlət büdcəsinin gəlirləri proqnoz göstəricilərini 4,2 faiz üstələyib. Qeyd olunur ki, enerji səmərəliliyi layihələrinə ayrılan kapital qoyuluşları genişləndirilib.
9. (`v5-v5_pii_free-002835`) Subtropik iqlim qurşağı cənub bölgələrində sitrus bağçılığının inkişafına imkan verir. Qeyd olunur ki, düzənlik ərazilərdə suvarma kanallarının yenidən qurulması məhsuldarlığı artırır. Mövzu ilə bağlı geniş hesabat növbəti həftə ictimaiyyətə təqdim olunacaq.
10. (`v5-v5_pii_free-000854`) Paytaxtda şimal-qərb küləyinin sürəti saniyədə 8–12 metr təşkil edəcək. Paralel olaraq nisbi rütubət gecə 70–80 faiz, gündüz 45–55 faiz civarında proqnozlaşdırılır.

## 5. Acceptance Check Output

```text
{
 "csv_rows": {
  "az_given.csv": 1624,
  "az_surnames.csv": 1750,
  "foreign_given.csv": 7690,
  "foreign_surnames.csv": 4024,
  "public_figures.csv": 8763,
  "eponyms.csv": 793
 },
 "v3_rows": 42289,
 "new_rows": 32500,
 "new_rows_by_family": {
  "v5_bio": 4000,
  "v5_commonword": 1500,
  "v5_foreign": 3000,
  "v5_hardneg_eponym": 4000,
  "v5_historical": 3000,
  "v5_mixed_person_eponym": 3000,
  "v5_news_people": 5000,
  "v5_news_public": 6000,
  "v5_pii_free": 3000
 },
 "name_spans": 89730,
 "unique_given": 4104,
 "unique_surname": 5432,
 "inflected_pct": 41.5,
 "foreign_pct": 34.3,
 "public_figure_spans_pct": 23.7,
 "unmatched_name_pct": 0.2,
 "top_name_string_pct": 0.16,
 "case_rows": {
  "orig": 27938,
  "upper": 2555,
  "lower": 2007
 },
 "news_public_rows_with_title_pct": 91.3,
 "news_rows_with_phone_or_email_pct": 12.5,
 "initial_rows": 1665,
 "bio_date_rows": 1375,
 "skeletons": {
  "v5_pii_free": {
   "distinct": 2964,
   "top_pct": 0.1
  },
  "v5_news_public": {
   "distinct": 5394,
   "top_pct": 0.27
  },
  "v5_hardneg_eponym": {
   "distinct": 3452,
   "top_pct": 0.6
  },
  "v5_mixed_person_eponym": {
   "distinct": 2268,
   "top_pct": 0.23
  },
  "v5_news_people": {
   "distinct": 3182,
   "top_pct": 0.72
  },
  "v5_bio": {
   "distinct": 3848,
   "top_pct": 0.1
  },
  "v5_commonword": {
   "distinct": 1249,
   "top_pct": 0.6
  },
  "v5_foreign": {
   "distinct": 2325,
   "top_pct": 1.2
  },
  "v5_historical": {
   "distinct": 2756,
   "top_pct": 0.13
  }
 },
 "contamination": {
  "oog": {
   "docs": 36,
   "max_overlap": 0.0,
   "rows_over_threshold": 0,
   "exact_copies": 0
  },
  "oog_dev": {
   "docs": 143,
   "max_overlap": 0.0,
   "rows_over_threshold": 0,
   "exact_copies": 0
  },
  "gen2_test": {
   "docs": 800,
   "max_overlap": 0.0,
   "rows_over_threshold": 0,
   "exact_copies": 0
  },
  "gen2_val": {
   "docs": 800,
   "max_overlap": 0.0,
   "rows_over_threshold": 0,
   "exact_copies": 0
  },
  "synth_docs": {
   "docs": 200,
   "max_overlap": 0.0,
   "rows_over_threshold": 0,
   "exact_copies": 0
  }
 }
}

ALL CHECKS PASSED
```

## 6. Known Limits

- **Name-pool overlap with `data/gen2/test.jsonl`:** By design, v5 incorporates all name pools including previously held-out and dropped atoms, so `data/gen2/test.jsonl` is no longer an unseen-name test after v5.
- **Compositional templates vs. natural prose:** While every family exceeds 1,200 distinct sentence skeletons (top skeleton <= 1.2%), the generated Azerbaijani prose is compositional rather than human-authored journalism; occasional semantic mismatches between a sampled public figure's real era/country and a generic template slot (e.g., a generic title or city) can occur in synthetic news/historical rows.
- **Wikidata surname query:** The `wd_surnames_az` SPARQL query returned a malformed control character in Wikidata's JSON response and was skipped; `az_surnames.csv` (1,750 rows) and `foreign_surnames.csv` (4,024 rows) were populated instead from `wd_az_humans`, `wd_world_humans_1`, `wd_world_humans_2`, existing local pools, curated lists, and Azerbaijani morphological derivations.
- **Possessive forms:** Possessive name inflections are excluded per specification; only nominative, dative, genitive, accusative, locative, ablative, and comitative forms are generated.
- **Model evaluation:** Not measured (this task covers training data generation only; no ML models were trained or evaluated).
