# Stored names inside Kredi Kartı

**Chart:** `results/comparison_2026/charts/step17_card_composition.png`

## Question
Which stored collection names make up the single product Kredi Kartı in each bank group?

## Parameters
- Figure size: 12 by 7 inches, 150 dpi, white background.
- One panel per bank group. Six names, largest count at the top.
- The title gives the full Kredi Kartı count.

## Axes
- Y-axis: the collection name as stored, before it was counted under Kredi Kartı.
- X-axis: count of text complaints with that name. Not a percentage of all products.

## Colors
Each panel uses that bank group's color.
- Participation: #0072B2
- Private (İş Bankası): #E69F00
- Public (VakıfBank): #009E73

## Filter
Text rows whose collection name is mapped to Kredi Kartı by the step 11 rule.

## Denominator
The Kredi Kartı count in that bank group, shown in the panel title. The six bars are the largest parts and do not have to sum to that total.

## Statistic
Count.

## Source columns
`collection`, `has_text`, and `bank_type`.

## How the result was obtained
`assign_topic` from step 11 marks the card rows. The original collection spelling is kept as the bar label. The count is checked against the Kredi Kartı count in `step11_top_products.csv`.

## Reading
- Participation (Kredi Kartı n=947): Kredi Kartı 362; Sağlam Kart 295; Banka Kartı 130; Pos 48; Harcama İtirazı 32; Troy Kart 22.
- İş Bankası (Kredi Kartı n=3,526): Maximum Kart 1,469; Kredi Kartı 1,249; Harcama İtirazı 144; Maxipuan 133; Black Kart 119; Banka Kartı 105.
- VakıfBank (Kredi Kartı n=5,236): Kredi Kartı 2,442; Worldcard 783; Platinum 576; Gold Kart 365; Banka Kartı 256; Pos 203.

A debit-card name on this chart is still part of Kredi Kartı. It is not a second product topic.
