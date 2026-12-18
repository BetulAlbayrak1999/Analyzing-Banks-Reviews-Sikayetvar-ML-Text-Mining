# Top product topic by bank type

**Chart:** `results/comparison_2026/charts/step11_top_product_topics.png`

## Question
Which product term is the most common complaint topic inside each bank type?

## Parameters
- Figure size: 12 by 7 inches, 150 dpi, white background.
- One panel per bank type. The bars are the six largest product terms, longest bar at the top.
- The panel title names the top product and the number of complaints that have a product name.
- Method on the chart: a brand is counted under the product term already used for that product. No new label is added.

## Axes
- Y-axis: product term from the bank categories. Every card name and card operation is Kredi Kartı.
- X-axis: percentage of complaints that name a product, inside that bank type.

## Colors
Each panel uses that bank type's color.
- Participation: #0072B2
- Private (İş Bankası): #E69F00
- Public (VakıfBank): #009E73

## Filter
Rows with text. A row counts only when `collection` is a real product name. Blank and `$undefined` are excluded.

## Denominator
Complaints in that bank type that name a product. The title also shows how many text rows that is, out of all text rows.

## Statistic
Percentage and count. The rank is the order of those counts.

## Source columns
`collection`, `has_text`, and `bank_type`. The complaint text is not searched. The label is a term that already appears in `collection`.

## How the result was obtained
Each collection name is folded. Banka Kartı, Sağlam Kart, Maximum Kart, Worldcard, Platinum, Nakit Avans, Harcama İtirazı, card points, NFC, and POS are counted as Kredi Kartı, because they are the same card product. A leftover name that is itself a card is also Kredi Kartı. Sim Kart Bloke is not a card. Loan names such as İhtiyaç Kredisi are Kredi. Account names such as Vadesiz Hesap are Hesap. Para Yatırma, Para Çekme, EFT, Havale, FAST, Maaş, Ek Hesap, and Kazandıran Tarife keep the term stored on the card. The six largest counts in each bank type are drawn.

## Reading
- Participation: Kredi Kartı is first, 38.2% (947 of 2,479 complaints that name a product).
- İş Bankası: Kredi Kartı is first, 54.5% (3,526 of 6,472 complaints that name a product).
- VakıfBank: Kredi Kartı is first, 40.3% (5,236 of 13,001 complaints that name a product).

There is one card bar, Kredi Kartı. A debit-card name is not a second topic, and a card operation is not a second topic. Blank names are a data gap, not a product of their own.
