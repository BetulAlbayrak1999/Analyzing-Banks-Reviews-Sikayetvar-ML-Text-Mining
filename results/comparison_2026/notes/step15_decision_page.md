# Decision page

**Chart:** `results/comparison_2026/charts/step15_decision_page.png`

## Question
What should each bank group see first: volume, each outcome, the leading product, the leading channel, and the reply facts?

## Parameters
- Figure size: 13.5 by 8.2 inches, 150 dpi, white background.
- One cell per bank group and variable. The cell is the percentage with the count, or the count, or the median hours.
- This page reads the saved tables of steps 3, 9, 11, and 12. It does not recode a row.

## Axes
The page is a table. Columns are the three bank groups. Rows are the variables defined below.

## Colors
The header is dark gray. Body cells are white. Outcome colors are not reused here, because each cell already names its variable.

## Filter
The filters are the ones already applied in the source tables. İş Bankası has one stored reply, so the two reply rows say omitted.

## Denominator
Complaints: all rows in the group. Outcomes: the group's own row count. Top product: complaints that name a product. Top channel: text rows. Replies: stored replies in that group.

## Statistic
Count, within-group percentage, or median hours. No mean.

## Source columns
`bank_type`, `outcome`, `collection`, `brand_tags`, `company_reply`, `company_reply_dates`, and `datetime_created`, through the saved tables.

## How the result was obtained
- Complaints: Participation 5,371; İş Bankası 10,324; VakıfBank 14,566. Rows dated 1 Jan–15 Dec 2026.
- Resolved: Participation 10.6% (570 of 5,371); İş Bankası 3.6% (375 of 10,324); VakıfBank 16.6% (2,422 of 14,566). Resolved: not removed, code 1.
- Unresolved: Participation 28.1% (1,508 of 5,371); İş Bankası 33.4% (3,446 of 10,324); VakıfBank 27.0% (3,932 of 14,566). Unresolved: not removed, code 3. The customer says it was not resolved.
- Pending: Participation 50.8% (2,727 of 5,371); İş Bankası 57.7% (5,954 of 10,324); VakıfBank 46.6% (6,788 of 14,566). Pending: not removed, code 4. Open case, not a failure.
- Withdrawn: Participation 9.0% (482 of 5,371); İş Bankası 4.8% (493 of 10,324); VakıfBank 8.6% (1,255 of 14,566). Withdrawn: removed is true. Own state, not resolved.
- Other: Participation 1.6% (84 of 5,371); İş Bankası 0.5% (56 of 10,324); VakıfBank 1.2% (169 of 14,566). Other: code 2, or not removed and no code.
- Top product: Participation Kredi Kartı 38.2% (947 of 2,479 named); İş Bankası Kredi Kartı 54.5% (3,526 of 6,472 named); VakıfBank Kredi Kartı 40.3% (5,236 of 13,001 named). Kredi Kartı share of complaints that name a product. Card brands and card operations are this one term.
- Top channel: Participation Müşteri hizmetleri 22.7% (1,108 of 4,883 text); İş Bankası Şube 14.9% (1,467 of 9,823 text); VakıfBank Müşteri hizmetleri 35.9% (4,774 of 13,305 text). Most common service-channel tag, as a percentage of text complaints.
- Median hours: Participation 16.6 h (n=4,124); İş Bankası Omitted (1 stored reply); VakıfBank 0.003 h (n=13,119). Median hours from the complaint to the first stored reply. Not the mean.
- Template share: Participation 87.9% (3,626 of 4,124); İş Bankası Omitted (1 stored reply); VakıfBank 64.5% (8,465 of 13,119). First stored reply equals that operator's own most common reply. Participation pools its operators.

## Reading
Pending stays an open case. Withdrawn is not added to resolved. The reply rows do not invent an İş Bankası median.
