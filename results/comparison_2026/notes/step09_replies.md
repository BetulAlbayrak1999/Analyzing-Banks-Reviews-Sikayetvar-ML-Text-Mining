# Reply templates and time to the first reply

**Chart:** `results/comparison_2026/charts/step09_replies.png`

## Question
Among stored bank replies, what share is the bank's dominant template, and what is the median number of hours from the complaint timestamp to the first reply?

## Parameters
- Figure size: 12 by 7 inches, 150 dpi, white background.
- Two panels, with two bars in each. The left panel is the template share. The right panel is the median hours.
- Each bar is labeled with the reply count.
- İş Bankası is not drawn. The private file has one stored reply.
- No mean line is drawn. The hours panel is the median.

## Axes
- X-axis: bank type (participation and VakıfBank).
- Left y-axis: percentage of replies.
- Right y-axis: median hours from the complaint timestamp to the first reply.

## Colors
- Participation: #0072B2
- Public (VakıfBank): #009E73

## Filter
Participation and VakıfBank rows with a non-empty `company_reply`. İş Bankası is excluded after checking that it has one stored reply.

## Denominator
Replies, not all complaints. The participation denominator is every participation reply together, so Kuveyt Türk contributes more replies than Türkiye Finans or Albaraka Türk.

## Statistic
Template share: a reply matches when its first stored reply text equals the modal first-reply text of its own operator. The participation percentage is the volume-weighted share of those matches. Hours: the median of (earliest `company_reply_dates` timestamp minus `datetime_created`), in hours.

## Source columns
`company_reply`, `company_reply_dates`, `datetime_created`, `operator`, and `bank_type`. The first stored reply is the text before `|||`, with whitespace collapsed. The first reply time is the earliest parsed timestamp in `company_reply_dates`.

## How the result was obtained
The dominant template is defined inside each operator because the three participation banks do not use one common sentence. The chart still has one participation bar: matches and hours are pooled across Kuveyt Türk, Türkiye Finans, and Albaraka Türk. The template text counted as dominant is quoted below.

## Reading
- Participation: template share 87.9% (3,626 of 4,124 replies). Median hours 16.6 (n=4,124). 0 replies have a timestamp before the complaint timestamp. Leaving them out does not change the median.
- VakıfBank: template share 64.5% (8,465 of 13,119 replies). Median hours 0.003 (n=13,119). 12 replies have a timestamp before the complaint timestamp. Leaving them out does not change the median.

VakıfBank's median gap is a fraction of an hour, so the stored reply is timestamped at nearly the same moment as the complaint. The participation median is many hours. That comparison uses the median because the hour distribution is skewed.

The within-operator template shares sit inside the one participation figure. They are not separate comparison groups.

### Kuveyt Türk

Replies: 2,851. Matches: 2,580 (90.5%). Within-operator median hours: 15.2.

> Değerli Müşterimiz, Tarafımıza iletmiş olduğunuz talebiniz kayıt altına alınmıştır. En kısa süre içerisinde iletişim bilgilerinizden sizinle görüşme sağlanacaktır. Görüş, öneri ve talepleriniz için Müşteri Memnuniyeti Merkezimizle görüşebilirsiniz. Kuveyt Türk Katılım Bankası tüm bankacılık işlemlerinizde, internet ve telefon bankacılığı, şubeleri ve müşteri hizmetleri ile her zaman yanınızdadır.

### Türkiye Finans

Replies: 710. Matches: 677 (95.4%). Within-operator median hours: 18.1.

> Değerli Müşterimiz, Öncelikle Bankamıza iletmiş olduğunuz talebiniz için teşekkür ederiz. Sizlerden gelen her türlü görüş ve önerilerinizi önemsiyor ve sizlere daha iyi hizmet sunabilmek için değerlendiriyoruz. Bildiriminiz ilgili birimlerimize iletilmiştir. En kısa sürede sonuçlandırılarak tarafınıza bilgi verilecektir. Bizimle irtibata geçtiğiniz için teşekkür eder, iyi günler dileriz. Saygılarımızla Türkiye Finans Katılım Bankası A.Ş. Müşteri Çözüm Merkezi Servisi

### Albaraka Türk

Replies: 563. Matches: 369 (65.5%). Within-operator median hours: 19.9.

> Merhaba, Bildiriminiz, Bankamız Müşteri Şikayet Yönetimi Servisi tarafından değerlendirmeye alınmıştır. Gerekli incelemeler yapıldıktan sonra, netice hakkında tarafınıza en kısa süre içerisinde bilgi verilecektir. Albaraka Türk Katılım Bankası A.Ş. Müşteri Şikayet Yönetimi Servisi

### VakifBank

Replies: 13,119. Matches: 8,465 (64.5%). Within-operator median hours: 0.003.

> Sayın Müşterimiz, ilettiğiniz başvurunuz Bankamızın inceleme ekiplerine iletilmiştir. Bankamız ürün ve hizmetleri ile ilgili şikayet, öneri ve taleplerinizi İnternet Bankacılığı ve Mobil Bankacılıkta yer alan Bize Yazın bölümünden ve Şubelerimizden de iletebilirsiniz. Saygılarımızla. VakıfBank Müşteri Memnuniyeti
