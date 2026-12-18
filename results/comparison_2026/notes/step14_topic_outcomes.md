# Outcomes inside the leading products

**Chart:** `results/comparison_2026/charts/step14_topic_outcomes.png`

## Question
Among complaints that name a bank type's leading products, what share is pending, unresolved, or resolved?

## Parameters
- Figure size: 12 by 7 inches, 150 dpi, white background.
- One panel per bank type. Three stacked bars, the three leading products from step 11.
- The y-axis runs from 0 to 100. Segments of at least 8 percentage points are labeled with the percentage.
- Pending is kept as pending. It is not drawn as unresolved.

## Axes
- X-axis: product name, with the product's complaint count.
- Y-axis: percentage within that product.

## Colors
The series is the outcome.
- Resolved: #009E73
- Unresolved: #D55E00
- Pending: #56B4E9
- Withdrawn: #CC79A7
- Other: #999999

## Filter
Text rows whose product name is one of that bank type's three leading products.

## Denominator
Text complaints with that product name in that bank type.

## Statistic
Within-product percentage. The counts are on the axis label and in the saved table.

## Source columns
`collection`, `outcome`, `has_text`, and `bank_type`. Outcome was coded from `removed` and `resolve_status_code`.

## How the result was obtained
The three products come from the step 11 ranking. Inside each product, each outcome's count is divided by that product's row count.

## Reading
- Participation, Kredi Kartı: pending 52.1% (493 of 947), unresolved 32.5% (308 of 947), resolved 13.5% (128 of 947).
- İş Bankası, Kredi Kartı: pending 56.1% (1,979 of 3,526), unresolved 39.9% (1,407 of 3,526), resolved 3.5% (124 of 3,526).
- VakıfBank, Kredi Kartı: pending 52.2% (2,732 of 5,236), unresolved 33.5% (1,755 of 5,236), resolved 13.4% (703 of 5,236).

In every leading product, pending is the largest slice and unresolved is the next large slice. Resolved is the small slice at the bottom of the bar. The service gap these complaints point to is the open and unresolved card and account cases, not a lack of a score.
