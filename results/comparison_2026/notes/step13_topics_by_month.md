# Leading products over the months

**Chart:** `results/comparison_2026/charts/step13_topics_by_month.png`

## Question
Do the three most common product topics keep their place through the year, inside each bank type?

## Parameters
- Figure size: 12 by 7 inches, 150 dpi, white background.
- One panel per bank type. Three lines, one for each of that bank type's three leading products from step 11.
- A month is not drawn when fewer than 30 complaints in that bank-month name a product. The line breaks there.
- `2026-12*` is shaded. December is 1–15 December only.
- The line joins months. It is not a fitted slope.

## Axes
- X-axis: month.
- Y-axis: percentage of that month's named-product complaints.

## Colors
The color is the product's rank inside that panel, the same rank order in every panel.
- Rank 1: #332288
- Rank 2: #D55E00
- Rank 3: #009E73
The panel title is the bank type.

## Filter
Text rows whose `collection` is a real product name. The three products are the top three from the full-window ranking.

## Denominator
Named-product complaints in that bank type and that month. Months below 30 named products are stored in the table and left off the line.

## Statistic
Monthly percentage. `year_month` is a category on the axis, not a numeric trend.

## Source columns
`collection`, `year_month`, `has_text`, and `bank_type`.

## How the result was obtained
The three products are fixed from the full-year ranking, then counted again inside each month. The percentage is that count divided by the named-product rows in the bank-month.

## Reading
In January, participation's leading products are Kredi Kartı 39.2% (147 of 375), Hesap 9.6% (36 of 375), and Kredi 6.9% (26 of 375). İş Bankası's are Kredi Kartı 52.0% (465 of 894), Kredi 11.7% (105 of 894), and Hesap 5.8% (52 of 894). VakıfBank's are Kredi Kartı 38.6% (565 of 1,463), Kredi 16.1% (235 of 1,463), and Kazandıran Tarife 4.6% (68 of 1,463).

The line is omitted for: Participation 2026-09; Participation 2026-10; Participation 2026-11; Participation 2026-12; İş Bankası 2026-09; İş Bankası 2026-10; İş Bankası 2026-11; İş Bankası 2026-12. Those months do not have enough stored product names to support a percentage. VakıfBank's product names continue through the partial December window.
