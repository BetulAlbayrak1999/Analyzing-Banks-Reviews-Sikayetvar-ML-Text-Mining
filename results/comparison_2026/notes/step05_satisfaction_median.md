# Satisfaction median and missing scores

**Chart:** `results/comparison_2026/charts/step05_satisfaction_median.png`

## Question
Within resolved complaints, and separately within unresolved complaints, does the median satisfaction score differ by bank type, and how often is the score missing?

## Parameters
- Figure size: 12 by 7 inches, 150 dpi, white background.
- Two panels. The first panel plots the median as a point. It does not plot a mean, and no mean line is drawn.
- The second panel is the percentage of rows with no score.
- Point labels on the median panel include the median and the scored count.

## Axes
- Both x-axes: bank type.
- Left y-axis: median score on the 1–5 scale. Ticks are 1, 2, 3, 4, and 5.
- Right y-axis: percentage of rows with no score. The axis runs from 0 to 100.

## Colors
The series is the outcome, not the bank type.
- Resolved: #009E73
- Unresolved: #D55E00

## Filter
Resolved rows and, separately, unresolved rows. Pending rows are excluded; in this table every pending row has no score. Withdrawn rows are excluded from the median and from the missingness panel.

## Denominator
For the median, the scored rows inside that one outcome and bank type. For the missingness percentage, all rows in that outcome and bank type, scored or not.

## Statistic
Median of the ordinal 1–5 score. The three bank types are compared with a Kruskal-Wallis test on the scores within that one outcome. The mean is not used, and ANOVA is not used. The Kruskal-Wallis test uses the rank distribution, so it can detect a shift even when the median is the same.

## Source columns
`satisfaction` (the 1–5 score), `outcome`, and `bank_type`. `satisfaction_score` (the 0–100 field) is not used. `is_resolved` is not used.

## How the result was obtained
Scores are read from `satisfaction` and kept as 1, 2, 3, 4, or 5. Empty scores are missing. The median is the ordinary median of the scored rows. Kruskal-Wallis is run separately on resolved scores and on unresolved scores, with the three bank types as the groups. Ties are left for the test's tie correction.

Withdrawn rows are excluded from both panels. 2,230 of 2,230 withdrawn rows have a score of 4 or 5, so pooling them would pull the median up.

- Resolved: H = 9.16, df = 2, p 0.010, scored n = participation 570, İş Bankası 375, VakıfBank 2,422.
- Unresolved: H = 17.02, df = 2, p < 0.001, scored n = participation 1,508, İş Bankası 3,446, VakıfBank 3,932.

## Reading
Among resolved complaints the median is Participation 5 (scored n=570); İş Bankası 5 (scored n=375); VakıfBank 5 (scored n=2,422). Among unresolved complaints the median is Participation 1 (scored n=1,508); İş Bankası 1 (scored n=3,446); VakıfBank 1 (scored n=3,932). The median does not separate the bank types: resolved complaints sit at the top of the scale and unresolved complaints sit at the bottom in every group.

The share with no score is Participation 0.0% (0 of 570); İş Bankası 0.0% (0 of 375); VakıfBank 0.0% (0 of 2,422) among resolved rows, and Participation 0.0% (0 of 1,508); İş Bankası 0.0% (0 of 3,446); VakıfBank 0.0% (0 of 3,932) among unresolved rows. Pending rows are not in this chart because they have no score. Withdrawn rows are not pooled into the median.

The Kruskal-Wallis results are in the list above. A small p-value with the same median means the ranks differ (more 4s versus 5s, or more 1s versus 2s), not that the median itself differs. The score mix is shown in the next chart.
