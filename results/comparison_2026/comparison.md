# Comparison of Şikayetvar complaints, 1 January 2026–15 December 2026

Three groups are compared. Participation is Kuveyt Türk, Türkiye Finans, and Albaraka Türk counted together, so a participation rate is the share among all participation complaints and Kuveyt Türk has more weight. Private is İş Bankası. Public is VakıfBank. December on every time chart is 1–15 December only.

Outcome is coded from `removed` and `resolve_status_code`. A removed complaint is withdrawn. Code 1 is resolved. Code 3 is unresolved, which means the customer says it was not resolved. Code 4 is pending. Code 2 is other. Pending is its own state and is not read as a failure. Withdrawn is its own state and is not read as resolved. The stored `is_resolved` label is not used. Satisfaction is the ordinal score from 1 to 5. The summaries below report the median and the share at each score.

## Outcome shares

Chart: `results/comparison_2026/charts/step03_outcome_shares.png`

The denominator is each bank type's own row count. Pending is the largest share in every group: participation 50.8% (2,727 of 5,371), İş Bankası 57.7% (5,954 of 10,324), and VakıfBank 46.6% (6,788 of 14,566).

The resolved share is participation 10.6% (570 of 5,371), İş Bankası 3.6% (375 of 10,324), and VakıfBank 16.6% (2,422 of 14,566). The unresolved share is participation 28.1% (1,508 of 5,371), İş Bankası 33.4% (3,446 of 10,324), and VakıfBank 27.0% (3,932 of 14,566).

Withdrawn is participation 9.0% (482 of 5,371), İş Bankası 4.8% (493 of 10,324), and VakıfBank 8.6% (1,255 of 14,566). Other is participation 1.6% (84 of 5,371), İş Bankası 0.5% (56 of 10,324), and VakıfBank 1.2% (169 of 14,566).

A chi-square test on the counts finds that the mix differs by bank type (chi-square = 1336.3, df = 8, p < 0.001, n = 30,261). The smallest expected count is 54.8. The gap that the stacked bars show is the resolved share: VakıfBank, then participation, then İş Bankası. Pending remains the majority outcome in all three, and it is not counted as unresolved.

## Monthly outcome path

Chart: `results/comparison_2026/charts/step04_outcome_by_month.png`

Each point is the percentage within that bank type in that month. `year_month` is a category in the model: January is the reference month, and February through December are separate indicators. December's indicator is the partial month. There is no straight numeric line for month.

In January the resolved share is participation 9.3% (66 of 706), İş Bankası 5.3% (55 of 1,032), and VakıfBank 15.0% (243 of 1,618). In November, the last full month, it is participation 11.8% (36 of 305), İş Bankası 3.5% (28 of 809), and VakıfBank 17.5% (181 of 1,033). In 1–15 December it is participation 6.9% (13 of 189), İş Bankası 1.5% (11 of 736), and VakıfBank 8.3% (47 of 569).

Pending in January is participation 53.7% (379 of 706), İş Bankası 51.6% (532 of 1,032), and VakıfBank 44.9% (726 of 1,618). Pending in November is participation 53.1% (162 of 305), İş Bankası 60.3% (488 of 809), and VakıfBank 50.0% (516 of 1,033).

The likelihood-ratio test of the bank-type by month interaction is 105.4 on 88 df, p 0.099, n = 30,261. At the 5% level, the test does not reject a shared monthly shift on top of the bank-type differences. The chart still shows VakıfBank's resolved share above İş Bankası's in the months quoted above.

## Satisfaction median

Chart: `results/comparison_2026/charts/step05_satisfaction_median.png`

The median is computed inside one outcome at a time. Pending rows have no score and are not in this comparison. Withdrawn rows are not pooled into the median.

Resolved: Participation 5 (scored n=570 of 570; no score 0.0%); İş Bankası 5 (scored n=375 of 375; no score 0.0%); VakıfBank 5 (scored n=2,422 of 2,422; no score 0.0%).

Unresolved: Participation 1 (scored n=1,508 of 1,508; no score 0.0%); İş Bankası 1 (scored n=3,446 of 3,446; no score 0.0%); VakıfBank 1 (scored n=3,932 of 3,932; no score 0.0%).

The median is 5 for every bank type among resolved complaints and 1 for every bank type among unresolved complaints. The missing-score share in these two outcomes is 0%. Kruskal-Wallis tests on the ordinal scores give Resolved: H = 9.16, df = 2, p 0.010; Unresolved: H = 17.02, df = 2, p < 0.001. For resolved and unresolved, the p-value is below 0.05 while the median is the same in every bank type, so the rank test is picking up the mix of adjacent scores. That mix is in the next section.

## Satisfaction score distribution

Chart: `results/comparison_2026/charts/step06_satisfaction_distribution.png`

The denominator of each bar is the scored rows in that bank type and that outcome.

Among resolved complaints, score 5 is participation 82.1% (468 of 570), İş Bankası 82.1% (308 of 375), and VakıfBank 86.3% (2,089 of 2,422). Score 4 is participation 17.9% (102 of 570), İş Bankası 17.9% (67 of 375), and VakıfBank 13.7% (333 of 2,422). Scores 1, 2, and 3 are 0% of scored resolved rows.

Among unresolved complaints, score 1 is participation 96.6% (1,457 of 1,508), İş Bankası 98.3% (3,389 of 3,446), and VakıfBank 97.2% (3,820 of 3,932). Score 2 is participation 3.4% (51 of 1,508), İş Bankası 1.7% (57 of 3,446), and VakıfBank 2.8% (112 of 3,932). Scores 3, 4, and 5 are 0% of scored unresolved rows.

## Topic families

Chart: `results/comparison_2026/charts/step07_topic_family_shares.png`

Only rows with text are used. Bank-specific product and category names are mapped to four families. A complaint is counted in every family it matches, so the percentages are not parts of one 100% bar. The dictionary is `data/analysis/topic_family_map.csv`.

- Card and fees: participation 19.4% (946 of 4,883); İş Bankası 40.1% (3,943 of 9,823); VakıfBank 48.3% (6,421 of 13,305).
- Loan: participation 3.8% (186 of 4,883); İş Bankası 8.2% (802 of 9,823); VakıfBank 19.6% (2,607 of 13,305).
- Service channel: participation 34.3% (1,674 of 4,883); İş Bankası 37.1% (3,646 of 9,823); VakıfBank 48.5% (6,449 of 13,305).
- Account movement: participation 14.5% (709 of 4,883); İş Bankası 14.4% (1,416 of 9,823); VakıfBank 16.6% (2,213 of 13,305).

Participation 1,104 of 4,883 text rows match two or more families, and 2,170 have no stored name; İş Bankası 2,708 of 9,823 text rows match two or more families, and 2,417 have no stored name; VakıfBank 5,412 of 13,305 text rows match two or more families, and 192 have no stored name. Rows with no stored name stay in the denominator, so they lower the percentages. The chi-square test on the family-hit counts is chi-square = 719.4, df = 6, p < 0.001, hit n = 31,012. The counts are not a partition of complaints, because one complaint can contribute to more than one family. Hits can occur only in months where a name was stored.

## Topic families over time

Chart: `results/comparison_2026/charts/step08_topic_families_by_month.png`

The denominator is the text rows in that bank type and month. The lines join the months. They are not a fitted slope, and December is 1–15 December only. Bank-months with no stored product or category name, where the monthly line breaks: Participation: 2026-09, 2026-10, 2026-11, 2026-12; İş Bankası: 2026-10, 2026-11. The saved match rate in those months is 0% because the fields are empty. That is not a measurement of the complaint text. İş Bankası 2026-12 has 3 text rows with a stored name out of 729, so that month is drawn and sits near zero. VakıfBank collection names continue through December. Its brand tags are blank from September, so the service-channel line falls while the collection-based families stay on the chart.

- Card and fees in January: participation 23.4% (146 of 625); İş Bankası 49.7% (470 of 946); VakıfBank 43.0% (633 of 1,472).
- Loan in January: participation 4.2% (26 of 625); İş Bankası 11.4% (108 of 946); VakıfBank 19.8% (291 of 1,472).
- Service channel in January: participation 47.0% (294 of 625); İş Bankası 49.2% (465 of 946); VakıfBank 69.7% (1,026 of 1,472).
- Account movement in January: participation 16.0% (100 of 625); İş Bankası 21.0% (199 of 946); VakıfBank 17.6% (259 of 1,472).

January is the month in which all three groups have stored names. The family rules are the same ones used for the overall shares.

## Replies

Chart: `results/comparison_2026/charts/step09_replies.png`

İş Bankası is omitted because the file stores one reply. The participation figures pool Kuveyt Türk, Türkiye Finans, and Albaraka Türk. A reply matches when its first stored reply equals the modal reply of its own operator. Hours are the median from `datetime_created` to the earliest reply timestamp.

- Participation: template share 87.9% (3,626 of 4,124 replies); median hours 16.6 (n=4,124).
- VakıfBank: template share 64.5% (8,465 of 13,119 replies); median hours 0.003 (n=13,119).

The template text counted as dominant:

**Kuveyt Türk** (90.5% of 2,851 replies):

> Değerli Müşterimiz, Tarafımıza iletmiş olduğunuz talebiniz kayıt altına alınmıştır. En kısa süre içerisinde iletişim bilgilerinizden sizinle görüşme sağlanacaktır. Görüş, öneri ve talepleriniz için Müşteri Memnuniyeti Merkezimizle görüşebilirsiniz. Kuveyt Türk Katılım Bankası tüm bankacılık işlemlerinizde, internet ve telefon bankacılığı, şubeleri ve müşteri hizmetleri ile her zaman yanınızdadır.

**Türkiye Finans** (95.4% of 710 replies):

> Değerli Müşterimiz, Öncelikle Bankamıza iletmiş olduğunuz talebiniz için teşekkür ederiz. Sizlerden gelen her türlü görüş ve önerilerinizi önemsiyor ve sizlere daha iyi hizmet sunabilmek için değerlendiriyoruz. Bildiriminiz ilgili birimlerimize iletilmiştir. En kısa sürede sonuçlandırılarak tarafınıza bilgi verilecektir. Bizimle irtibata geçtiğiniz için teşekkür eder, iyi günler dileriz. Saygılarımızla Türkiye Finans Katılım Bankası A.Ş. Müşteri Çözüm Merkezi Servisi

**Albaraka Türk** (65.5% of 563 replies):

> Merhaba, Bildiriminiz, Bankamız Müşteri Şikayet Yönetimi Servisi tarafından değerlendirmeye alınmıştır. Gerekli incelemeler yapıldıktan sonra, netice hakkında tarafınıza en kısa süre içerisinde bilgi verilecektir. Albaraka Türk Katılım Bankası A.Ş. Müşteri Şikayet Yönetimi Servisi

**VakifBank** (64.5% of 13,119 replies):

> Sayın Müşterimiz, ilettiğiniz başvurunuz Bankamızın inceleme ekiplerine iletilmiştir. Bankamız ürün ve hizmetleri ile ilgili şikayet, öneri ve taleplerinizi İnternet Bankacılığı ve Mobil Bankacılıkta yer alan Bize Yazın bölümünden ve Şubelerimizden de iletebilirsiniz. Saygılarımızla. VakıfBank Müşteri Memnuniyeti


## Leading product topics

Chart: `results/comparison_2026/charts/step11_top_product_topics.png`

The product is a term stored on the complaint. Kredi Kartı, Banka Kartı, Sağlam Kart, Maximum Kart, Worldcard, Nakit Avans, and POS are the same product, so they are counted as Kredi Kartı. İhtiyaç Kredisi is Kredi. Vadesiz Hesap is Hesap. Para Yatırma, EFT, Maaş, Ek Hesap, and Kazandıran Tarife keep their own terms. The denominator is the complaints that have a product name.

- Participation: Kredi Kartı 38.2% (947 of 2,479). Next are Hesap (11.6%) and Kredi (7.5%).
- İş Bankası: Kredi Kartı 54.5% (3,526 of 6,472). Next are Kredi (11.8%) and Hesap (6.8%).
- VakıfBank: Kredi Kartı 40.3% (5,236 of 13,001). Next are Kredi (16.3%) and Kazandıran Tarife (9.1%).

## Complaint themes

Chart: `results/comparison_2026/charts/step12_complaint_themes.png`

The theme is the service channel on the tag. Tags for the same channel are one theme: müşteri hizmetleri includes the representative and the call center, and mobil bankacılık includes the mobile app. A complaint can carry more than one channel.

- Participation: Müşteri hizmetleri 22.7% (1,108 of 4,883 text complaints). Next is Mobil bankacılık (16.3%).
- İş Bankası: Şube 14.9% (1,467 of 9,823 text complaints). Next is Müşteri hizmetleri (10.3%).
- VakıfBank: Müşteri hizmetleri 35.9% (4,774 of 13,305 text complaints). Next is Mobil bankacılık (13.0%).

## Leading products over the months

Chart: `results/comparison_2026/charts/step13_topics_by_month.png`

Each panel follows that bank type's three leading products. The line breaks when a month has fewer than 30 named products. December is 1–15 December only. In January the leading product is Participation Kredi Kartı 39.2% (147 of 375), İş Bankası Kredi Kartı 52.0% (465 of 894), and VakıfBank Kredi Kartı 38.6% (565 of 1,463).

## Outcomes inside the leading products

Chart: `results/comparison_2026/charts/step14_topic_outcomes.png`

- Participation, Kredi Kartı: pending 52.1% (493 of 947), unresolved 32.5% (308), resolved 13.5% (128).
- İş Bankası, Kredi Kartı: pending 56.1% (1,979 of 3,526), unresolved 39.9% (1,407), resolved 3.5% (124).
- VakıfBank, Kredi Kartı: pending 52.2% (2,732 of 5,236), unresolved 33.5% (1,755), resolved 13.4% (703).

Pending inside these products is an open case. It is not counted as unresolved.

## What each bank type should improve

The notes below use the charts above. They name the largest product, the largest complaint theme, and the pending and unresolved shares inside the leading product.

### Participation

The leading product is Kredi Kartı (38.2% of named products, 947 of 2,479). Hesap and Kredi follow. The leading complaint theme is Müşteri hizmetleri (22.7% of text complaints, 1,108 of 4,883), followed by Mobil bankacılık. Inside Kredi Kartı, 52.1% are pending (493 of 947) and 32.5% are unresolved (308). Resolved is 13.5% (128).

Improve Kredi Kartı, Hesap, and Kredi, and the Müşteri hizmetleri path (Mobil bankacılık is the next theme). The first stored reply arrives at a median of 16.6 hours, and 87.9% of the 4,124 replies match that operator's own template. A reply that names the product or the service channel matches the complaints that are actually on file.

### İş Bankası

The leading product is Kredi Kartı (54.5% of named products, 3,526 of 6,472). Kredi and Hesap follow. The leading complaint theme is Şube (14.9% of text complaints, 1,467 of 9,823), followed by Müşteri hizmetleri. Inside Kredi Kartı, 56.1% are pending (1,979 of 3,526) and 39.9% are unresolved (1,407). Resolved is 3.5% (124).

Improve Kredi Kartı, Kredi, and Hesap, and branch contact (Şube is the leading theme; Müşteri hizmetleri is next). The file stores one İş Bankası reply, so the reply practice is not part of this note. The cases to work first are those products and the branch contact.

### VakıfBank

The leading product is Kredi Kartı (40.3% of named products, 5,236 of 13,001). Kredi and Kazandıran Tarife follow. The leading complaint theme is Müşteri hizmetleri (35.9% of text complaints, 4,774 of 13,305), followed by Mobil bankacılık. Inside Kredi Kartı, 52.2% are pending (2,732 of 5,236) and 33.5% are unresolved (1,755). Resolved is 13.4% (703).

Improve Kredi Kartı, Kredi, and the Müşteri hizmetleri channel. Kazandıran Tarife is a separate case: resolved is 44.2% (524 of 1,185) and pending is 31.4% (372). The first stored reply arrives at a median of 0.003 hours, and 64.5% of the 13,119 replies use one template. The recorded reply is already close to the complaint time. The cases to work are Kredi Kartı, Kredi, Kazandıran Tarife, and the Müşteri hizmetleri channel.

## Decision page

Chart: `results/comparison_2026/charts/step15_decision_page.png`

The page puts the group size, each outcome, the leading product, the leading channel, the median reply hours, and the template share in one table. Pending is not removed and code 4, an open case. Unresolved is not removed and code 3: the customer says it was not resolved. Resolved is not removed and code 1. Withdrawn is removed, and it is not resolved. Other is code 2, or not removed and no code. İş Bankası reply cells are omitted because the file stores one reply.

## Participation banks' own replies

Chart: `results/comparison_2026/charts/step16_participation_operator_replies.png`

These three banks stay inside the participation group. Each share uses that bank's own replies. A match is the first stored reply equal to that bank's own most common reply. Hours are the median.

- Kuveyt Türk: template share 90.5% (2,580 of 2,851); median hours 15.2 (n=2,851).

> Değerli Müşterimiz, Tarafımıza iletmiş olduğunuz talebiniz kayıt altına alınmıştır. En kısa süre içerisinde iletişim bilgilerinizden sizinle görüşme sağlanacaktır. Görüş, öneri ve talepleriniz için Müşteri Memnuniyeti Merkezimizle görüşebilirsiniz. Kuveyt Türk Katılım Bankası tüm bankacılık işlemlerinizde, internet ve telefon bankacılığı, şubeleri ve müşteri hizmetleri ile her zaman yanınızdadır.

- Türkiye Finans: template share 95.4% (677 of 710); median hours 18.1 (n=710).

> Değerli Müşterimiz, Öncelikle Bankamıza iletmiş olduğunuz talebiniz için teşekkür ederiz. Sizlerden gelen her türlü görüş ve önerilerinizi önemsiyor ve sizlere daha iyi hizmet sunabilmek için değerlendiriyoruz. Bildiriminiz ilgili birimlerimize iletilmiştir. En kısa sürede sonuçlandırılarak tarafınıza bilgi verilecektir. Bizimle irtibata geçtiğiniz için teşekkür eder, iyi günler dileriz. Saygılarımızla Türkiye Finans Katılım Bankası A.Ş. Müşteri Çözüm Merkezi Servisi

- Albaraka Türk: template share 65.5% (369 of 563); median hours 19.9 (n=563).

> Merhaba, Bildiriminiz, Bankamız Müşteri Şikayet Yönetimi Servisi tarafından değerlendirmeye alınmıştır. Gerekli incelemeler yapıldıktan sonra, netice hakkında tarafınıza en kısa süre içerisinde bilgi verilecektir. Albaraka Türk Katılım Bankası A.Ş. Müşteri Şikayet Yönetimi Servisi


## Names inside Kredi Kartı

Chart: `results/comparison_2026/charts/step17_card_composition.png`

The bars are stored collection names counted inside the one product Kredi Kartı. They are not extra topics.

- Participation (Kredi Kartı n=947): Kredi Kartı 362; Sağlam Kart 295; Banka Kartı 130; Pos 48; Harcama İtirazı 32; Troy Kart 22.
- İş Bankası (Kredi Kartı n=3,526): Maximum Kart 1,469; Kredi Kartı 1,249; Harcama İtirazı 144; Maxipuan 133; Black Kart 119; Banka Kartı 105.
- VakıfBank (Kredi Kartı n=5,236): Kredi Kartı 2,442; Worldcard 783; Platinum 576; Gold Kart 365; Banka Kartı 256; Pos 203.

## Work queue

Chart: `results/comparison_2026/charts/step18_work_queue.png`

The pending queue is ranked by the pending count. The unresolved queue is ranked by the unresolved count. The two counts are not added.

- Pending, Participation: Kredi Kartı 493.
- Pending, İş Bankası: Kredi Kartı 1,979.
- Pending, VakıfBank: Kredi Kartı 2,732.
- Unresolved, Participation: Kredi Kartı 308.
- Unresolved, İş Bankası: Kredi Kartı 1,407.
- Unresolved, VakıfBank: Kredi Kartı 1,755.
