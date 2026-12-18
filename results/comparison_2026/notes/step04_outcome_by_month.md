# Monthly outcome shares

**Chart:** `results/comparison_2026/charts/step04_outcome_by_month.png`

## Question
Does the outcome mix move differently across months for the three bank types?

## Parameters
- Figure size: 12 by 7 inches, 150 dpi, white background.
- One small line chart per outcome. Each line joins the monthly percentage for one bank type.
- The line is a path through the months. It is not a fitted numeric slope, and no mean line is drawn.
- `2026-12*` is shaded and starred. December is 1–15 December only.

## Axes
- X-axis: `year_month`, treated as a category. The labels are 2026-01 through 2026-12*.
- Y-axis: percentage within that bank type in that month. The axis runs from 0 to 100.

## Colors
The series is the bank type.
- Participation: #0072B2
- Private (İş Bankası): #E69F00
- Public (VakıfBank): #009E73
The legend gives the group size across the whole window.

## Filter
Every complaint. Outcomes stay as coded: pending is not recoded as unresolved, and withdrawn is not recoded as resolved.

## Denominator
The number of complaints in that bank type in that month. The legend n is the bank type's total over all months.

## Statistic
Within bank-month percentage. The test is a likelihood-ratio comparison of two multinomial logit models, not a test on a straight month score.

## Source columns
`bank_type`, `year_month`, and `outcome`.

## How the result was obtained
The percentage is the outcome count divided by the bank-month row count. The model is a multinomial logit of outcome on bank type, month, and their interaction. `year_month` is entered as 11 month indicators (February through December), with January as the reference month. Participation is the reference bank type. Resolved (code 0) is the reference outcome. December's indicator is the partial month, not a point on a numeric line. There is no single slope for month.

The reduced model has bank type and month. The full model adds the bank-type by month interaction. The likelihood-ratio statistic is 105.4 on 88 df, p 0.099, n = 30,261. Both models converged (lbfgs for the reduced model, lbfgs for the full model). Log-likelihood, reduced -34874.7; full -34822.0.

## Reading
Pending is the largest share in every bank-month. In every month, including the partial December window, VakıfBank's resolved share is higher than İş Bankası's. In January the resolved share is participation 9.3% (66 of 706), İş Bankası 5.3% (55 of 1,032), and VakıfBank 15.0% (243 of 1,618). In November, the last full month, it is participation 11.8% (36 of 305), İş Bankası 3.5% (28 of 809), and VakıfBank 17.5% (181 of 1,033). December, which covers 1–15 December only, is participation 6.9% (13 of 189), İş Bankası 1.5% (11 of 736), and VakıfBank 8.3% (47 of 569).

The interaction test does not reject a shared monthly shift at the 5% level (likelihood-ratio = 105.4, df = 88, p 0.099). The bank-type gaps are compatible with one common month-to-month pattern. December is one category in that test. It covers 1–15 December only, so the category is the mix in that half-month, not a full-month volume.
