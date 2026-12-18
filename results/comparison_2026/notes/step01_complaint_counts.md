# Complaint counts by bank type and month

**Chart:** `results/comparison_2026/charts/step01_complaint_counts.png`

## Question
How large is each comparison group, and how do the monthly complaint counts move from January through 15 December 2026?

## Parameters
- Figure size: 12 by 7 inches, 150 dpi, white background.
- Two panels. The left panel is a bar for each bank type. The right panel is a line for each bank type.
- The line joins the monthly counts. It is not a fitted slope.

## Axes
- Left x-axis: bank type (participation, İş Bankası, VakıfBank).
- Left y-axis: count of complaints.
- Right x-axis: month (`year_month`). `2026-12*` is 1–15 December only.
- Right y-axis: count of complaints in that month. This is a count, not a percentage.

## Colors
- Participation: #0072B2
- Private (İş Bankası): #E69F00
- Public (VakıfBank): #009E73

## Filter
All rows in the three source files. No equal-sized sample is drawn. The window is 2026-01-01 through 2026-12-15.

## Denominator
There is no percentage on this chart. The left-hand labels are the group sizes. The right-hand legend repeats those group sizes. Each line point is the number of complaints in that bank type and month.

## Statistic
Count.

## Source columns
`operator` is kept as the source label and is not a comparison group. `bank_type` is added: VakıfBank is public, İş Bankası is private, and Kuveyt Türk, Türkiye Finans, and Albaraka Türk are participation. `date` is parsed with a mixed parser and stored as YYYY-MM-DD before `year_month` is taken. `has_text` is true when `full_text` is non-empty. The chart itself uses `bank_type` and `year_month`.

## How the result was obtained
İş Bankası dates are mixed: 6,918 older rows use M/D/YYYY and 3,406 rows use YYYY-MM-DD. The mixed parser was checked against an explicit M/D/YYYY parse for slash dates and an explicit YYYY-MM-DD parse for dash dates. The saved `date` column is YYYY-MM-DD only. Row counts, unique ids, operator counts, and the date range were checked against the source figures before this chart was saved.

## Reading
The table has 30,261 complaints and 30,261 distinct ids. Public VakıfBank has 14,566 complaints, private İş Bankası has 10,324, and the participation group has 5,371. Participation is one group: Kuveyt Türk (3,936), Türkiye Finans (798), Albaraka Türk (637). Kuveyt Türk contributes most of that group, so later participation rates are volume-weighted. Dates run from 2026-01-01 to 2026-12-15. December is a partial month, so the December point is not a full-month volume.
