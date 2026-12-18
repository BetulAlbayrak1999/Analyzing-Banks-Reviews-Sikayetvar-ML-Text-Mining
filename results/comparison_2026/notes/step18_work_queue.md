# Work queue by product

**Chart:** `results/comparison_2026/charts/step18_work_queue.png`

## Question
Which product holds the most open cases, and which product holds the most cases the customer says were not resolved?

## Parameters
- Figure size: 12.5 by 8.2 inches, 150 dpi, white background.
- Top row: five products with the largest pending count. Bottom row: five products with the largest unresolved count.
- One panel per bank group.

## Axes
- Y-axis: product term. Kredi Kartı is the one card term.
- X-axis: count of complaints in that one outcome.

## Colors
- Pending: #56B4E9
- Unresolved: #D55E00
The color is the outcome, not the bank group.

## Filter
Text rows with a stored product name. Pending and unresolved are drawn in separate rows.

## Denominator
There is no share on this chart. The length is the count, so a bank can see the size of the queue.

## Statistic
Count. Products are ordered by that count. Pending and unresolved are not summed.

## Source columns
`collection`, `outcome`, `has_text`, and `bank_type`. Outcome was coded from `removed` and `resolve_status_code`.

## How the result was obtained
The step 11 product rule assigns the collection name. Pending rows and unresolved rows are counted separately and each list keeps its top five.

## Reading
- Pending, Participation: Kredi Kartı 493.
- Pending, İş Bankası: Kredi Kartı 1,979.
- Pending, VakıfBank: Kredi Kartı 2,732.
- Unresolved, Participation: Kredi Kartı 308.
- Unresolved, İş Bankası: Kredi Kartı 1,407.
- Unresolved, VakıfBank: Kredi Kartı 1,755.

Resolved, withdrawn, and other are defined in the chart method and are not part of either queue.
