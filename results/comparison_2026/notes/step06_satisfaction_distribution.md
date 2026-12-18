# Satisfaction score distribution

**Chart:** `results/comparison_2026/charts/step06_satisfaction_distribution.png`

## Question
Among scored complaints, how is the 1–5 score distributed within resolved, and separately within unresolved?

## Parameters
- Figure size: 12 by 7 inches, 150 dpi, white background.
- Two 100% stacked bars panels, one for resolved and one for unresolved.
- Segments are scores 1 through 5 from bottom to top. A segment is labeled with its percentage and its count when it has a visible share. A zero share has no bar and is not labeled on the stack.
- No mean is computed and no mean line is drawn.

## Axes
- X-axis: bank type. The label includes the scored count, which is the denominator of that bar.
- Y-axis: percentage of scored rows. The axis runs from 0 to 100.

## Colors
The series is the score, not the bank type and not the outcome. Score colors:
- 1: #332288
- 2: #88CCEE
- 3: #DDCC77
- 4: #AA4499
- 5: #117733
Bank type is identified by the x-axis label. The panel title identifies the outcome.

## Filter
Resolved rows in the left panel. Unresolved rows in the right panel. Pending and withdrawn rows are excluded. Rows with no score are excluded from the denominator.

## Denominator
Scored rows in that bank type and that outcome.

## Statistic
Share of each score from 1 to 5 among scored rows.

## Source columns
`satisfaction`, `outcome`, and `bank_type`.

## How the result was obtained
Within one outcome and one bank type, each score's count is divided by the number of rows that have a score. The five shares sum to 100% of scored rows.

## Reading
Resolved complaints are scores 4 and 5. The share at 5 is Participation 82.1% (468 of 570); İş Bankası 82.1% (308 of 375); VakıfBank 86.3% (2,089 of 2,422). The share at 4 is Participation 17.9% (102 of 570); İş Bankası 17.9% (67 of 375); VakıfBank 13.7% (333 of 2,422). Scores 1, 2, and 3 are 0% of scored resolved rows in every bank type.

Unresolved complaints are scores 1 and 2. The share at 1 is Participation 96.6% (1,457 of 1,508); İş Bankası 98.3% (3,389 of 3,446); VakıfBank 97.2% (3,820 of 3,932). The share at 2 is Participation 3.4% (51 of 1,508); İş Bankası 1.7% (57 of 3,446); VakıfBank 2.8% (112 of 3,932). Scores 3, 4, and 5 are 0% of scored unresolved rows in every bank type.

The medians in the previous chart are therefore 5 for resolved and 1 for unresolved in every bank type. The difference between bank types, where there is one, is the mix of 4 versus 5 among resolved rows and of 1 versus 2 among unresolved rows, not a different median.
