# Participation banks: own reply template and median hours

**Chart:** `results/comparison_2026/charts/step16_participation_operator_replies.png`

## Question
What share of each participation bank's replies is its own standard text, and how many hours until the first reply?

## Parameters
- Figure size: 12 by 7.4 inches, 150 dpi, white background.
- Left panel: template share. Right panel: median hours.
- The three banks are Kuveyt Türk, Türkiye Finans, and Albaraka Türk.

## Axes
- X-axis: the participation bank, with its reply count.
- Left y-axis: percentage of that bank's replies.
- Right y-axis: median hours.

## Colors
- Kuveyt Türk: #0072B2
- Türkiye Finans: #56B4E9
- Albaraka Türk: #332288
These shades mark the operator inside participation. They are not a new bank-type comparison.

## Filter
Stored replies of the three participation operators. İş Bankası and VakıfBank are off this chart.

## Denominator
That operator's own stored replies.

## Statistic
Template share and median hours. No mean.

## Source columns
`operator`, `company_reply`, `company_reply_dates`, and `datetime_created`, through `step09_templates.csv`.

## How the result was obtained
The step 9 table already identified each operator's modal first reply. This step keeps the participation operators and draws each one.

## Reading
- Kuveyt Türk: template share 90.5% (2,580 of 2,851); median hours 15.2 (n=2,851).

> Değerli Müşterimiz, Tarafımıza iletmiş olduğunuz talebiniz kayıt altına alınmıştır. En kısa süre içerisinde iletişim bilgilerinizden sizinle görüşme sağlanacaktır. Görüş, öneri ve talepleriniz için Müşteri Memnuniyeti Merkezimizle görüşebilirsiniz. Kuveyt Türk Katılım Bankası tüm bankacılık işlemlerinizde, internet ve telefon bankacılığı, şubeleri ve müşteri hizmetleri ile her zaman yanınızdadır.

- Türkiye Finans: template share 95.4% (677 of 710); median hours 18.1 (n=710).

> Değerli Müşterimiz, Öncelikle Bankamıza iletmiş olduğunuz talebiniz için teşekkür ederiz. Sizlerden gelen her türlü görüş ve önerilerinizi önemsiyor ve sizlere daha iyi hizmet sunabilmek için değerlendiriyoruz. Bildiriminiz ilgili birimlerimize iletilmiştir. En kısa sürede sonuçlandırılarak tarafınıza bilgi verilecektir. Bizimle irtibata geçtiğiniz için teşekkür eder, iyi günler dileriz. Saygılarımızla Türkiye Finans Katılım Bankası A.Ş. Müşteri Çözüm Merkezi Servisi

- Albaraka Türk: template share 65.5% (369 of 563); median hours 19.9 (n=563).

> Merhaba, Bildiriminiz, Bankamız Müşteri Şikayet Yönetimi Servisi tarafından değerlendirmeye alınmıştır. Gerekli incelemeler yapıldıktan sonra, netice hakkında tarafınıza en kısa süre içerisinde bilgi verilecektir. Albaraka Türk Katılım Bankası A.Ş. Müşteri Şikayet Yönetimi Servisi


The participation rate on the other charts still pools these replies. This chart shows the template each bank actually sends.
