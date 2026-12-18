# Outcome shares by bank type

**Chart:** `results/comparison_2026/charts/step03_outcome_shares.png`

## Question
Does the mix of outcomes differ across the three bank types?

## Parameters
- Figure size: 12 by 7 inches, 150 dpi, white background.
- One 100% stacked bar per bank type. Segments are ordered resolved, unresolved, pending, withdrawn, other from bottom to top.
- Each segment is labeled with its percentage and its count. Thin segments are labeled just to the right of the bar.

## Axes
- X-axis: bank type, with the group size under the label.
- Y-axis: percentage within the bank type. The axis runs from 0 to 100.

## Colors
The series is the outcome.
- Resolved: #009E73
- Unresolved: #D55E00
- Pending: #56B4E9
- Withdrawn: #CC79A7
- Other: #999999

## Filter
Every row. Pending stays pending. Withdrawn stays withdrawn.

## Denominator
The bank type's own row count. Participation 5,371, İş Bankası 10,324, VakıfBank 14,566. The participation percentage is the share among all participation complaints together.

## Statistic
The chart shows the within-group percentage. The chi-square test uses the counts, not the percentages.

## Source columns
`bank_type` and `outcome`. Outcome was coded from `removed` and `resolve_status_code`.

## How the result was obtained
For each bank type, the count of each outcome is divided by that bank type's row count. A chi-square test of independence is then applied to the 3 by 5 table of counts.

Chi-square = 1336.3, df = 8, p < 0.001, n = 30,261. The smallest expected count is 54.8.

## Reading
Pending is the largest share in every group: participation 50.8% (2,727 of 5,371), İş Bankası 57.7% (5,954 of 10,324), and VakıfBank 46.6% (6,788 of 14,566). Pending is code 4. It is not a failure and it is not counted as unresolved.

The resolved share is participation 10.6% (570 of 5,371), İş Bankası 3.6% (375 of 10,324), and VakıfBank 16.6% (2,422 of 14,566). Unresolved, which is the customer saying the complaint was not resolved, is participation 28.1% (1,508 of 5,371), İş Bankası 33.4% (3,446 of 10,324), and VakıfBank 27.0% (3,932 of 14,566).

Withdrawn, the member taking the text down, is participation 9.0% (482 of 5,371), İş Bankası 4.8% (493 of 10,324), and VakıfBank 8.6% (1,255 of 14,566). Those rows are not counted as resolved. Other, mostly status code 2, is participation 1.6% (84 of 5,371), İş Bankası 0.5% (56 of 10,324), and VakıfBank 1.2% (169 of 14,566).

The chi-square test on the counts finds that the outcome mix differs by bank type (chi-square = 1336.3, df = 8, p < 0.001). The visible gap is the resolved share: VakıfBank is higher than participation, and participation is higher than İş Bankası, while pending is the majority outcome in all three.
