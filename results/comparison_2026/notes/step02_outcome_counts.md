# Outcome counts by bank type

**Chart:** `results/comparison_2026/charts/step02_outcome_counts.png`

## Question
After the outcome rules are applied, how many complaints fall in each outcome inside each bank type?

## Parameters
- Figure size: 12 by 7 inches, 150 dpi, white background.
- Grouped bars. The title and the y-axis are counts, not rates.
- The groups are unequal on purpose. No rate and no equal sample is used on this chart.

## Axes
- X-axis: bank type, with the group size under the label.
- Y-axis: count of complaints.

## Colors
The series is the outcome, so the outcome colors are used.
- Resolved: #009E73
- Unresolved: #D55E00
- Pending: #56B4E9
- Withdrawn: #CC79A7
- Other: #999999

## Filter
Every row in `data/analysis/complaints_2026.csv`. `is_resolved` is not used.

## Denominator
There is no percentage. Each bar is a count. The group sizes are the bank-type row counts: participation 5,371, İş Bankası 10,324, VakıfBank 14,566.

## Statistic
Count of rows in each outcome within each bank type.

## Source columns
`removed` and `resolve_status_code`. A row is withdrawn when `removed` is True or TRUE. Otherwise code 1 is resolved, code 3 is unresolved, code 4 is pending, and code 2 or a non-removed row with no code is other. The categories are mutually exclusive and cover every row.

## How the result was obtained
The outcome field was added to the analysis table and the table was saved again. Pending (code 4) is its own state. It is not coded as unresolved. Withdrawn rows have an empty complaint text and an empty status code. They stay withdrawn. They are not folded into resolved, even though the card still shows a solved badge and a score of 4 or 5.

## Reading
The counts follow the unequal group sizes, so VakıfBank's bars are taller because that file has more complaints, not because a rate is higher.

- Participation (n=5,371): Resolved 570; Unresolved 1,508; Pending 2,727; Withdrawn 482; Other 84.
- İş Bankası (n=10,324): Resolved 375; Unresolved 3,446; Pending 5,954; Withdrawn 493; Other 56.
- VakıfBank (n=14,566): Resolved 2,422; Unresolved 3,932; Pending 6,788; Withdrawn 1,255; Other 169.

Pending is the largest count in every bank type. That is a count of code 4, not a count of failures. The resolved count is much smaller for İş Bankası than for VakıfBank. The chart is a coding check against those unequal sizes. Shares are in the next step.
