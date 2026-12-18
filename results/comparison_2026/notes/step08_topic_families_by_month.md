# Topic families by month

**Chart:** `results/comparison_2026/charts/step08_topic_families_by_month.png`

## Question
Does each family's share of text complaints move across the year in the same way for the three bank types?

## Parameters
- Figure size: 12 by 7 inches, 150 dpi, white background.
- One line chart per family. One line per bank type.
- The line joins the monthly percentages. It is not a fitted slope, and month is not treated as a numeric score.
- `2026-12*` is shaded and starred. December is 1–15 December only.
- The line breaks in a bank-month where no text row has a collection name, a brand tag, or a `kategori:` listing. The saved table still records a match rate of 0% there. The chart omits the point so the empty field is not read as a measured disappearance of the family.
- The legend n is the bank type's text rows over the whole window.

## Axes
- X-axis: `year_month`.
- Y-axis: percentage of text rows in that bank type in that month.

## Colors
The series is the bank type.
- Participation: #0072B2
- Private (İş Bankası): #E69F00
- Public (VakıfBank): #009E73

## Filter
Rows with `has_text`. The same name dictionary as step 7. A complaint is counted in every family it matches, so the four panels are not shares of a single partition.

## Denominator
Text rows in that bank type and that month.

## Statistic
Percentage of that bank-month's text rows.

## Source columns
`bank_type`, `year_month`, `has_text`, and the family flags built from `collection`, `source_listing`, and `brand_tags` with `data/analysis/topic_family_map.csv`.

## How the result was obtained
For each bank type and month, the family count among text rows is divided by the number of text rows in that bank-month. The dictionary is not refit. No numeric trend is estimated.

## Reading
The late-year breaks are empty name fields. Participation text rows have no collection name, no brand tag, and no listing category in September, October, November, and December. İş Bankası text rows are in the same position in October, November, and December; September still has listing categories, so that month stays on the chart. VakıfBank collection names continue through December. VakıfBank brand tags are blank from September, so the service-channel line, which is carried by those tags, falls while card, loan, and account names in `collection` remain.

January is the cross-section in which all three groups have stored names. November is not used as a like-for-like comparison: participation and İş Bankası have nothing to match in that month. December is a partial month on top of that gap. The sentences below give January in full and November only to show the blank-field result.

- Card and fees, January: participation 23.4% (146 of 625); İş Bankası 49.7% (470 of 946); VakıfBank 43.0% (633 of 1,472). November: participation 0.0% (0 of 287); İş Bankası 0.0% (0 of 790); VakıfBank 50.6% (500 of 989). In January, Card and fees is highest for İş Bankası at 49.7% (470 of 946) and lowest for Participation at 23.4% (146 of 625).
- Loan, January: participation 4.2% (26 of 625); İş Bankası 11.4% (108 of 946); VakıfBank 19.8% (291 of 1,472). November: participation 0.0% (0 of 287); İş Bankası 0.0% (0 of 790); VakıfBank 16.7% (165 of 989). In January, Loan is highest for VakıfBank at 19.8% (291 of 1,472) and lowest for Participation at 4.2% (26 of 625).
- Service channel, January: participation 47.0% (294 of 625); İş Bankası 49.2% (465 of 946); VakıfBank 69.7% (1,026 of 1,472). November: participation 0.0% (0 of 287); İş Bankası 0.0% (0 of 790); VakıfBank 1.2% (12 of 989). In January, Service channel is highest for VakıfBank at 69.7% (1,026 of 1,472) and lowest for Participation at 47.0% (294 of 625).
- Account movement, January: participation 16.0% (100 of 625); İş Bankası 21.0% (199 of 946); VakıfBank 17.6% (259 of 1,472). November: participation 0.0% (0 of 287); İş Bankası 0.0% (0 of 790); VakıfBank 13.8% (136 of 989). In January, Account movement is highest for İş Bankası at 21.0% (199 of 946) and lowest for Participation at 16.0% (100 of 625).

The January ranking uses months in which the name fields are filled. The November figures for participation and İş Bankası are match rates against blank fields, so they are not read as a change in the complaint mix. A complaint can sit in more than one panel. December remains a partial month.
