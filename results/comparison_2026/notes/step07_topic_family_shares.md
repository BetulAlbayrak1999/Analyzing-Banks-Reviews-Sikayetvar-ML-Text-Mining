# Topic-family shares

**Chart:** `results/comparison_2026/charts/step07_topic_family_shares.png`

## Question
Among complaints that still have text, how common is each shared product family in the three bank types?

## Parameters
- Figure size: 12 by 7 inches, 150 dpi, white background.
- Grouped bars. Each family has one bar per bank type.
- The bar label is the percentage and the count of matching text rows.
- A complaint can match more than one family, so the percentages in a bank type can sum to more than 100. This is not a 100% stacked chart.

## Axes
- X-axis: topic family.
- Y-axis: percentage of text rows in the bank type.

## Colors
The series is the bank type.
- Participation: #0072B2
- Private (İş Bankası): #E69F00
- Public (VakıfBank): #009E73

## Filter
Rows with `has_text` only. Withdrawn rows have empty text, so they are out. The complaint body is not searched.

## Denominator
Text rows of that bank type. Participation text n = 4,883, İş Bankası 9,823, VakıfBank 13,305.

## Statistic
Percentage of text rows that match the family. The chi-square test uses the family-hit counts. Because one complaint can add a count to more than one family, those counts are not a partition of complaints.

## Source columns
`collection`, the category name in `source_listing` when it starts with `kategori:`, and `brand_tags` split on `|`. Names are matched exactly after a case fold. The dictionary is `data/analysis/topic_family_map.csv`.

## How the result was obtained
Bank-specific product and category names are mapped into four families.

- Card and fees: card products, card fees, card points, cash advance, chargeback, POS, NFC, and the VakıfBank fee tariff Kazandıran Tarife.
- Loan: loan products, including faizsiz kredi. Ek hesap (overdraft) is coded here. Kredi Kartı is not coded here.
- Service channel: branch, ATM, mobile, internet, phone, call center, courier, and access updates such as password or SIM block. Vague tags such as müşteri, iletişim, and kampanya are not mapped.
- Account movement: account products and money-movement categories (deposit, withdrawal, EFT, havale, FAST, virman, SWIFT), including salary-account names.

Insurance, precious metal, foreign exchange, investment instruments that are not accounts, bills, tax payments, the rental safe, and Sky Limit are left unmapped. A complaint is counted once in each family it matches.

Chi-square = 719.4, df = 6, p < 0.001, family-hit n = 31,012. The smallest expected count is 407.5.

## Reading
- Card and fees: participation 19.4% (946 of 4,883); İş Bankası 40.1% (3,943 of 9,823); VakıfBank 48.3% (6,421 of 13,305).
- Loan: participation 3.8% (186 of 4,883); İş Bankası 8.2% (802 of 9,823); VakıfBank 19.6% (2,607 of 13,305).
- Service channel: participation 34.3% (1,674 of 4,883); İş Bankası 37.1% (3,646 of 9,823); VakıfBank 48.5% (6,449 of 13,305).
- Account movement: participation 14.5% (709 of 4,883); İş Bankası 14.4% (1,416 of 9,823); VakıfBank 16.6% (2,213 of 13,305).

Participation: 1,104 of 4,883 text rows match two or more families; 2,472 match none; 2,170 have no stored product or category name. İş Bankası: 2,708 of 9,823 text rows match two or more families; 2,724 match none; 2,417 have no stored product or category name. VakıfBank: 5,412 of 13,305 text rows match two or more families; 1,027 match none; 192 have no stored product or category name. Rows with no stored name stay in the denominator. They are concentrated in September–December for participation and in October–December for İş Bankası, when those fields were not filled. They lower the family percentages. They are not a text measurement that the family is absent. The chi-square test on the hit counts finds that the family mix differs by bank type (chi-square = 719.4, df = 6, p < 0.001). The test treats each family hit as a count, so it does not describe a set of complaints that sit in only one family. The hit counts themselves only exist in months where a name was stored.
