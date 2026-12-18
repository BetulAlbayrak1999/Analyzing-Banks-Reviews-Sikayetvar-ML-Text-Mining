# Top complaint theme by bank type

**Chart:** `results/comparison_2026/charts/step12_complaint_themes.png`

## Question
Which theme do members attach most often to complaints in each bank type?

## Parameters
- Figure size: 12 by 7 inches, 150 dpi, white background.
- One panel per bank type. The five most common themes are shown, longest bar at the top.
- The panel title names the top theme and the text-row count.

## Axes
- Y-axis: service channel. Tags for the same channel are one bar.
- X-axis: percentage of text complaints in that bank type.

## Colors
Each panel uses that bank type's color.
- Participation: #0072B2
- Private (İş Bankası): #E69F00
- Public (VakıfBank): #009E73

## Filter
Rows with text. Tags for the same channel count once on a complaint. Vague tags (müşteri, iletişim, kampanya) and tags that are only a number are not a channel and are not ranked.

## Denominator
All text rows in the bank type, including rows with no theme tag.

## Statistic
Percentage of text complaints that carry the theme, with the count on the bar.

## Source columns
`brand_tags`, split on `|`, plus `has_text` and `bank_type`. This is the tag the member attached. It is not a reading of the complaint wording, and it is not the product name in `collection`.

## How the result was obtained
Each brand tag is folded, then assigned to a channel by an exact dictionary. Müşteri hizmetleri, müşteri temsilcisi, and çağrı merkezi are one theme. Mobil bankacılık, mobil uygulama, mobil, and mobil şube are one theme. ATM and bankamatik are one theme. İnternet bankacılığı and internet şubesi are one theme. Şube and telefon stay their own channels. A tag with no channel stays itself. The five largest counts in each bank type are drawn.

## Reading
- Participation: Müşteri hizmetleri is first, 22.7% (1,108 of 4,883 text complaints).
- İş Bankası: Şube is first, 14.9% (1,467 of 9,823 text complaints).
- VakıfBank: Müşteri hizmetleri is first, 35.9% (4,774 of 13,305 text complaints).

Participation and VakıfBank complaints are most often tagged as customer service. İş Bankası complaints are most often tagged as the branch. A complaint can sit in more than one of these bars.
