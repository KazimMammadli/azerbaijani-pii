# 04 name-origin probe

Date: 2026-12-09. Purpose: check whether the 29% of given-name and surname mentions that LocalDoc v4 (R3) leaves unredacted on the dev documents is a corpus artifact (names generated as root + suffix, formulaic templates) rather than a property of the model. This is a probe, not a benchmark: 158 neutral sentences per source (12 fresh templates written for this probe, not taken from the generator), each with one person name (given name + surname, case suffix and the -ova/-eva feminine forms from the project's own helpers) drawn from three disjoint sources: **CC0** (held-out real given names from `data/names/az_names_cc0.csv` plus a hand-written list of real common surnames, written by the coding model from general knowledge and not verified against a register), **A** (pool A "docs", the dev/test document names) and **B** (pool B "train2"). The sources are matched name by name on gender and diacritic status, use the same templates, cases and surname-slot types, and the instances are paired. No model was used to choose names; one seeded draw. Nothing from the dev or test documents was used. Systems: R3 (v4, all labels count as redaction), R2 (az-ner, PER only). R1np has no name rule and is not included. `scripts/05_name_origin_probe.py`, tests `tests/test_name_probe_design.py`.

## Result

1. **v4 does recall real names better than the generated ones, so part of the dev miss is a name-origin effect, but only part.** Given-name recall of R3: CC0 89% [83, 94], A 77% [68, 84], B 82% [74, 89]. Paired CC0 - A: +12.0 pp [+3.8, +20.9] (CI excludes 0); CC0 - B +7.0 pp [-2.5, +15.8]; B - A +5.1 pp [-5.1, +15.8] (CIs include 0). Both names redacted: CC0 82% [75, 88], A 68% [59, 75], B 76% [68, 84]. Surname recall 92% / 86% / 91% (the CIs overlap; CC0 - A +6.3 pp [-5.2, +18.6]). Without the 20 instances whose CC0 name is an English/ASCII transliteration (and their partners) the given-name gap is +8.7 pp [0.0, +18.0].
2. **v4 still misses real names.** 11% of the CC0 given names and 8% of the CC0 surnames are not redacted in simple sentences; 18% of the CC0 instances lose at least one of the two names ("both" 82%). So the corpus does not explain the whole gap, and names that v4 misses exist outside the generator's vocabulary.
3. **The surname-first order hurts v4**, which the documents use often ("Yaqublu Əkrəm"): both names redacted for A 75% [66, 84] given-name first against 46% [33, 60] surname-first (CC0 85% against 72%; section 6; n = 39 surname-first instances per source). Case-inflected names are not recalled worse than nominative ones (section 5).
4. **az-ner (R2) is near the ceiling on all three sources:** given name 100% (CC0), 97% (A), 97% (B); paired CC0 - A +3.2 pp [+0.6, +7.0] and CC0 - B +2.5 pp [+0.6, +5.1] (a small real-name advantage), B - A +0.6 pp [-2.5, +4.4]. On the 100 A instances whose given name does not occur as a PER token in az-ner's training file it still recalls 95% [89, 99] (section 7). The share of seen given names is similar in the three sources (31, 29 and 34 of 79), so the CC0 advantage is not explained by az-ner having seen the CC0 names more often.

## What this shows and what it does not

* **Shows:** with the same neutral template, generated names (pool A) are harder for v4 than real ones by roughly 8-12 pp on the given name (CC0 - A), and the difference between A and B (both generated) is not significant. So a recall figure from the generated names is pessimistic for v4 compared with real names, and the dev miss rate of 29% should not be quoted as v4's miss rate on real names. For az-ner the effect is small (3 pp).
* **Does not show:** (a) that the dev gap is explained: even for A names in neutral sentences v4 misses 23% of the given names and 32% of the pairs, and the dev documents differ from these sentences (layout, all caps, name order, repeated names, many other entities); the probe does not isolate the template or context effect. (b) That real names are generally easier: CC0 are Wikidata/popular names (frequent and possibly famous, possibly in v4's training data, which is unknown), the hand-written surnames are the most common real ones, so "real" is confounded with "frequent" and with "possibly seen in training". (c) Anything about rare real names, foreign names or names in other scripts. (d) A clean estimate for az-ner: the CC0 names come from Wikidata and az-ner was trained on Wikipedia text; the exact-token check (section 7) only covers the nominative given name. (e) Any statistical power for the surname alone (30 surname slots, repeated across instances; the surname CI resamples slots) or for the small cells of sections 5 and 6 (n = 39 to 119 instances, 79 independent given names).
* **Design limits:** pools A and B hold more diacritic names than the CC0 list, so the strata were cut to the smallest source and 11 female non-diacritic CC0 names were dropped by a seeded random draw (listed in section 1). 10 of the 79 CC0 names (Elchin, Rashad, ...) are English/ASCII transliterations, not the standard Azerbaijani orthography; they are kept in the main numbers and removed in section 4. Gender labels of the CC0 names are the coding model's judgement (they only decide the -ov/-ova form).

<!-- GENERATED:BEGIN (scripts/05_name_origin_probe.py; do not edit by hand) -->

### 1. Design and checks

| source | instances | distinct given names | with a diacritic letter | female | surname slots | surname-first instances | given names seen as PER in az-ner training data |
|---|---|---|---|---|---|---|---|
| CC0 | 158 | 79 | 29 | 23 | 30 | 39 | 31 |
| A | 158 | 79 | 29 | 23 | 30 | 39 | 29 |
| B | 158 | 79 | 29 | 23 | 30 | 39 | 34 |

Seed 20261204; 158 instances per source, 12 templates (13 or 14 instances each), 79 given names x 2 instances, 30 surname slots (27 -ov/-ev, 2 -li, 1 -zadə). CC0 given names: the 90 entries of `data/names/az_names_cc0.csv` of type `given` that are not foreign (excluded: Adam, Alina, Corc, Lusiano, Oleq, Olqa, Raul, Tatyana, Vasilyev); pools A and B have fewer non-diacritic names than the CC0 list, so every (gender, diacritic) stratum was cut to the smallest of the three sources by a seeded random draw, which removed 11 CC0 names (Aygun, Aysel, Gunel, Leyla, Mehriban, Nigar, Nilay, Raya, Tarana, Vusala, Zeynab) and left 79. 10 of the remaining CC0 names are English/ASCII transliterations (Elchin, Elshan, Gunay, Huseyn, Ilgar, Konul, Mahammad, Pervin, Rashad, Vugar), kept in the primary set and removed in the sensitivity table. The CC0 surnames are the coding model's hand-written list (first 30 usable of 57 candidates; written from general knowledge, not verified against a register; candidates dropped because a form collides with a pool A or B surname form: Rəhimov, Sultanov, Bağırov, Nağıyev, Salmanov, Zeynalov, Ağayev, Babayev, Nəbiyev).

Disjointness of the sampled atoms after `normalize` (ASCII + case fold): given names CC0 & A = 0, CC0 & B = 0, A & B = 0; surname stems CC0 & A = 0, CC0 & B = 0, A & B = 0.

Templates (name slot `{N}`; case of the name; order):

1. {N} bu həftə yeni layihəyə rəhbərlik etməyə başlayıb. [nom, GS]
2. Toplantıda {N} təklifi geniş müzakirə olundu. [gen, GS]
3. Müdir {N} əlavə məzuniyyət vermək barədə qərar qəbul etdi. [dat, GS]
4. Komissiya dünən {N} dinlədi. [acc, GS]
5. Bu barədə daha ətraflı məlumat {N} qalıb. [loc, GS]
6. Sənədin surətini {N} almışam. [abl, GS]
7. Görüş mart ayının əvvəlində {N} ilə keçiriləcək. [nom, GS]
8. Dünən axşam {N} mənə zəng edib və yeni cədvəli göndərib. [nom, GS]
9. Şikayət ərizəsini {N} yazıb və komissiyaya təqdim edib. [nom, SG]
10. Yoxlama zamanı {N} tərəfindən təqdim olunan hesabat qəbul edildi. [nom, SG]
11. Siyahıda {N} adı birinci sırada yazılıb. [gen, SG]
12. Mən {N} yaxşı tanıyıram, çünki illərlə eyni sinifdə oxumuşuq. [acc, GS]

Example instances (k = 0, 1, 8 of each source):

* CC0: Abikaz Əliyev bu həftə yeni layihəyə rəhbərlik etməyə başlayıb.
* CC0: Toplantıda Abikaz Məmmədovun təklifi geniş müzakirə olundu.
* CC0: Şikayət ərizəsini Abdullayev Aqşin yazıb və komissiyaya təqdim edib.
* A: Firdovsi Natiqov bu həftə yeni layihəyə rəhbərlik etməyə başlayıb.
* A: Toplantıda Firdovsi Şakirovun təklifi geniş müzakirə olundu.
* A: Şikayət ərizəsini Əlibəyov Daşqın yazıb və komissiyaya təqdim edib.
* B: Kamal Dəmirov bu həftə yeni layihəyə rəhbərlik etməyə başlayıb.
* B: Toplantıda Kamal Muradxanovun təklifi geniş müzakirə olundu.
* B: Şikayət ərizəsini Həsrətov Mirələm yazıb və komissiyaya təqdim edib.

### 2. Recall per source

Share of name mentions whose redaction covers >= 50% of the word, % [95% CI] (n = instances). Given name / both / any: bootstrap over the 79 given-name clusters; surname: over the 30 surname slots.

| system | source | given name | surname | both | at least one |
|---|---|---|---|---|---|
| R3 | CC0 | 89% [83, 94] (n=158) | 92% [85, 98] (n=158) | 82% [75, 88] (n=158) | 99% [98, 100] (n=158) |
| R3 | A | 77% [68, 84] (n=158) | 86% [75, 95] (n=158) | 68% [59, 75] (n=158) | 95% [91, 98] (n=158) |
| R3 | B | 82% [74, 89] (n=158) | 91% [82, 99] (n=158) | 76% [68, 84] (n=158) | 97% [94, 99] (n=158) |
| R2 | CC0 | 100% [100, 100] (n=158) | 100% [100, 100] (n=158) | 100% [100, 100] (n=158) | 100% [100, 100] (n=158) |
| R2 | A | 97% [93, 99] (n=158) | 98% [96, 100] (n=158) | 97% [93, 99] (n=158) | 98% [95, 100] (n=158) |
| R2 | B | 97% [95, 99] (n=158) | 98% [96, 100] (n=158) | 97% [95, 99] (n=158) | 98% [96, 100] (n=158) |
| R2 + R3 (union, analysis) | CC0 | 100% [100, 100] (n=158) | 100% [100, 100] (n=158) | 100% [100, 100] (n=158) | 100% [100, 100] (n=158) |
| R2 + R3 (union, analysis) | A | 98% [95, 100] (n=158) | 99% [98, 100] (n=158) | 98% [95, 100] (n=158) | 99% [98, 100] (n=158) |
| R2 + R3 (union, analysis) | B | 98% [96, 100] (n=158) | 99% [98, 100] (n=158) | 98% [96, 100] (n=158) | 99% [98, 100] (n=158) |

### 3. Paired differences between sources (recall, percentage points)

Instance k of one source is paired with instance k of the other (same template, case, gender and diacritic stratum, same surname slot type); the bootstrap resamples the paired units. A positive CC0 - A means real names are recalled better than the project's generated names.

| system | contrast | given name | surname | both | at least one |
|---|---|---|---|---|---|
| R3 | CC0 - A | +12.0 pp [+3.8, +20.9]† | +6.3 pp [-5.2, +18.6] | +13.9 pp [+5.1, +22.8]† | +4.4 pp [+1.3, +7.6]† |
| R3 | CC0 - B | +7.0 pp [-2.5, +15.8] | +1.3 pp [-9.6, +12.9] | +5.7 pp [-4.4, +15.2] | +2.5 pp [+0.0, +5.7] |
| R3 | B - A | +5.1 pp [-5.1, +15.8] | +5.1 pp [-3.1, +15.4] | +8.2 pp [-1.9, +19.6] | +1.9 pp [-2.5, +6.3] |
| R2 | CC0 - A | +3.2 pp [+0.6, +7.0]† | +1.9 pp [+0.0, +3.9] | +3.2 pp [+0.6, +7.0]† | +1.9 pp [+0.0, +5.1] |
| R2 | CC0 - B | +2.5 pp [+0.6, +5.1]† | +1.9 pp [+0.0, +4.0] | +2.5 pp [+0.6, +5.1]† | +1.9 pp [+0.0, +3.8] |
| R2 | B - A | +0.6 pp [-2.5, +4.4] | +0.0 pp [-2.5, +2.5] | +0.6 pp [-2.5, +4.4] | +0.0 pp [-2.5, +3.2] |
| R2 + R3 (union, analysis) | CC0 - A | +1.9 pp [+0.0, +5.1] | +0.6 pp [+0.0, +1.9] | +1.9 pp [+0.0, +5.1] | +0.6 pp [+0.0, +1.9] |
| R2 + R3 (union, analysis) | CC0 - B | +1.9 pp [+0.0, +4.4] | +0.6 pp [+0.0, +1.9] | +1.9 pp [+0.0, +4.4] | +0.6 pp [+0.0, +1.9] |
| R2 + R3 (union, analysis) | B - A | +0.0 pp [-3.2, +3.8] | +0.0 pp [-1.9, +1.9] | +0.0 pp [-3.2, +3.8] | +0.0 pp [-1.9, +1.9] |

### 4. Sensitivity: CC0 without the transliterated spellings

The same instances minus the pairs whose CC0 given name is an ASCII transliteration (the A and B partners of those pairs are dropped as well).

| system | source | instances | given name | both |
|---|---|---|---|---|
| R3 | CC0 | 138 | 88% [82, 95] (n=138) | 81% [74, 88] (n=138) |
| R3 | A | 138 | 80% [71, 87] (n=138) | 70% [61, 78] (n=138) |
| R3 | B | 138 | 82% [73, 90] (n=138) | 76% [67, 85] (n=138) |
| R3 | CC0 - A (given name) | 138 | +8.7 pp [+0.0, +18.0] |  |
| R2 | CC0 | 138 | 100% [100, 100] (n=138) | 100% [100, 100] (n=138) |
| R2 | A | 138 | 96% [92, 99] (n=138) | 96% [92, 99] (n=138) |
| R2 | B | 138 | 97% [94, 99] (n=138) | 97% [94, 99] (n=138) |
| R2 | CC0 - A (given name) | 138 | +3.6 pp [+0.7, +7.7]† |  |
| R2 + R3 (union, analysis) | CC0 | 138 | 100% [100, 100] (n=138) | 100% [100, 100] (n=138) |
| R2 + R3 (union, analysis) | A | 138 | 98% [94, 100] (n=138) | 98% [94, 100] (n=138) |
| R2 + R3 (union, analysis) | B | 138 | 98% [95, 100] (n=138) | 98% [95, 100] (n=138) |
| R2 + R3 (union, analysis) | CC0 - A (given name) | 138 | +2.2 pp [+0.0, +5.9] |  |

### 5. Given-name recall: nominative vs case-inflected name

| system | source | nominative (n instances = 66) | inflected (n instances = 92) |
|---|---|---|---|
| R3 | CC0 | 92% [84, 99] (n=66) | 86% [78, 93] (n=92) |
| R3 | A | 77% [63, 89] (n=66) | 76% [66, 86] (n=92) |
| R3 | B | 77% [65, 90] (n=66) | 85% [75, 93] (n=92) |
| R2 | CC0 | 100% [100, 100] (n=66) | 100% [100, 100] (n=92) |
| R2 | A | 94% [86, 100] (n=66) | 99% [96, 100] (n=92) |
| R2 | B | 98% [95, 100] (n=66) | 97% [93, 100] (n=92) |
| R2 + R3 (union, analysis) | CC0 | 100% [100, 100] (n=66) | 100% [100, 100] (n=92) |
| R2 + R3 (union, analysis) | A | 95% [88, 100] (n=66) | 100% [100, 100] (n=92) |
| R2 + R3 (union, analysis) | B | 98% [95, 100] (n=66) | 98% [94, 100] (n=92) |

### 6. Both names redacted: given-name-first vs surname-first order

| system | source | given first | surname first |
|---|---|---|---|
| R3 | CC0 | 85% [78, 92] (n=119) | 72% [56, 86] (n=39) |
| R3 | A | 75% [66, 84] (n=119) | 46% [33, 60] (n=39) |
| R3 | B | 83% [74, 92] (n=119) | 54% [37, 72] (n=39) |
| R2 | CC0 | 100% [100, 100] (n=119) | 100% [100, 100] (n=39) |
| R2 | A | 99% [97, 100] (n=119) | 90% [77, 100] (n=39) |
| R2 | B | 97% [94, 100] (n=119) | 97% [91, 100] (n=39) |
| R2 + R3 (union, analysis) | CC0 | 100% [100, 100] (n=119) | 100% [100, 100] (n=39) |
| R2 + R3 (union, analysis) | A | 100% [100, 100] (n=119) | 92% [80, 100] (n=39) |
| R2 + R3 (union, analysis) | B | 98% [96, 100] (n=119) | 97% [91, 100] (n=39) |

### 7. Given-name recall by whether the exact name token occurs as PER in az-ner's training file

R2 only (R3 was trained on other data). Instances, not names. A bootstrap CI of 100% [100, 100] is degenerate: no instance of the row failed.

| system | source | seen: instances | seen: recall | not seen: instances | not seen: recall |
|---|---|---|---|---|---|
| R2 | CC0 | 62 | 100% [100, 100] (n=62) | 96 | 100% [100, 100] (n=96) |
| R2 | A | 58 | 100% [100, 100] (n=58) | 100 | 95% [89, 99] (n=100) |
| R2 | B | 68 | 99% [95, 100] (n=68) | 90 | 97% [93, 100] (n=90) |

### 8. Run

474 distinct sentences (158 per source), run time 8s including model loading; v4 = LocalDoc/pii-ner-azerbaijani-v4 with its post-processing (all labels count as redaction), R2 = az-ner PER spans (sentence segmentation, fp16 GPU). `scripts/05_name_origin_probe.py`.

<!-- GENERATED:END -->
