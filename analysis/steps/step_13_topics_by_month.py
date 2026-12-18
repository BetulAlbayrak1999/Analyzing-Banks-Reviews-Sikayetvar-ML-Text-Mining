# -*- coding: utf-8 -*-
"""Step 13. Monthly path of each bank type's three leading product topics.

The lines use the same product ranking as step 11. A month with fewer than
30 named products is not drawn, because the percentage would be a handful of rows.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
from step_11_top_product_topics import named_products, ranking

TOP_N = 3
MIN_NAMED = 30
LINE_COLORS = ["#332288", "#D55E00", "#009E73"]


def monthly_table(named: pd.DataFrame, tops: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for bank in common.BANK_ORDER:
        bank_rows = named.loc[named["bank_type"].eq(bank)]
        leaders = tops.loc[tops["bank_type"].eq(bank) & tops["rank"].le(TOP_N)]
        for month in common.MONTHS:
            month_rows = bank_rows.loc[bank_rows["year_month"].eq(month)]
            labeled = month_rows.loc[month_rows["topic"].ne("")]
            named_n = int(len(labeled))
            text_n = int(len(month_rows))
            drawn = named_n >= MIN_NAMED
            for _, leader in leaders.iterrows():
                count = int(labeled["topic"].eq(leader["topic"]).sum()) if named_n else 0
                rows.append(
                    {
                        "bank_type": bank,
                        "year_month": month,
                        "topic": leader["topic"],
                        "surface": leader["surface"],
                        "rank": int(leader["rank"]),
                        "count": count,
                        "percentage": 100 * count / named_n if named_n else np.nan,
                        "named_n": named_n,
                        "text_n": text_n,
                        "drawn": drawn,
                        "december_partial": month == "2026-12",
                    }
                )
    return pd.DataFrame(rows)


def draw(monthly: pd.DataFrame) -> Path:
    fig, axes = common.new_figure(1, 3)
    ymax = float(monthly.loc[monthly["drawn"], "percentage"].max())
    for ax, bank in zip(axes, common.BANK_ORDER):
        subset = monthly.loc[monthly["bank_type"].eq(bank)]
        for rank in range(1, TOP_N + 1):
            series = subset.loc[subset["rank"].eq(rank)].set_index("year_month")
            surface = series["surface"].iloc[0]
            y = [
                float(series.loc[month, "percentage"])
                if bool(series.loc[month, "drawn"])
                else np.nan
                for month in common.MONTHS
            ]
            ax.plot(
                range(12),
                y,
                color=LINE_COLORS[rank - 1],
                marker="o",
                markersize=3.4,
                linewidth=1.6,
                label=f"{rank}. {surface}",
            )
        common.mark_partial_december(ax)
        ax.set_xlim(-0.4, 11.4)
        ax.set_ylim(0, max(40, ymax * 1.15))
        ax.set_title(common.BANK_LABELS[bank])
        ax.set_ylabel("Percentage of named products that month")
        ax.set_xlabel("Month (* = 1–15 Dec)")
        ax.set_xticks(range(12), common.month_tick_labels(), rotation=45, ha="right")
        ax.legend(loc="upper right", fontsize=7.5)
        common.style_axis(ax)
    fig.suptitle(
        "The three leading products through the year. A break means fewer than 30 named products.",
        fontsize=12,
    )
    common.add_method(
        fig,
        "Same product terms as the ranking chart. The three lines are that bank's full-year top three, "
        "recounted each month as a percentage of named products. The line joins the months. It is not a fitted slope. "
        "Colors mark rank inside the panel. December is 1–15 December only.",
    )
    return common.save_chart(fig, "step13_topics_by_month")


def main() -> None:
    df = common.load_complaints()
    common.require_outcome(df)
    named = named_products(df)
    tops = ranking(named)
    monthly = monthly_table(named, tops)
    common.write_table(monthly, "step13_topics_by_month.csv")
    chart = draw(monthly)

    def january(bank: str, rank: int) -> str:
        row = monthly.loc[
            monthly["bank_type"].eq(bank)
            & monthly["rank"].eq(rank)
            & monthly["year_month"].eq("2026-01")
        ].iloc[0]
        return (
            f"{row['surface']} {row['percentage']:.1f}% "
            f"({common.format_int(row['count'])} of {common.format_int(row['named_n'])})"
        )

    skipped = (
        monthly.loc[~monthly["drawn"], ["bank_type", "year_month"]]
        .drop_duplicates()
        .sort_values(["bank_type", "year_month"])
    )
    skipped_bits = [
        f"{common.BANK_LABELS[row.bank_type]} {row.year_month}"
        for row in skipped.itertuples(index=False)
    ]
    note = f"""
# Leading products over the months

**Chart:** `{chart.relative_to(common.ROOT).as_posix()}`

## Question
Do the three most common product topics keep their place through the year, inside each bank type?

## Parameters
- Figure size: 12 by 7 inches, 150 dpi, white background.
- One panel per bank type. Three lines, one for each of that bank type's three leading products from step 11.
- A month is not drawn when fewer than {MIN_NAMED} complaints in that bank-month name a product. The line breaks there.
- `2026-12*` is shaded. December is 1–15 December only.
- The line joins months. It is not a fitted slope.

## Axes
- X-axis: month.
- Y-axis: percentage of that month's named-product complaints.

## Colors
The color is the product's rank inside that panel, the same rank order in every panel.
- Rank 1: #332288
- Rank 2: #D55E00
- Rank 3: #009E73
The panel title is the bank type.

## Filter
Text rows whose `collection` is a real product name. The three products are the top three from the full-window ranking.

## Denominator
Named-product complaints in that bank type and that month. Months below {MIN_NAMED} named products are stored in the table and left off the line.

## Statistic
Monthly percentage. `year_month` is a category on the axis, not a numeric trend.

## Source columns
`collection`, `year_month`, `has_text`, and `bank_type`.

## How the result was obtained
The three products are fixed from the full-year ranking, then counted again inside each month. The percentage is that count divided by the named-product rows in the bank-month.

## Reading
In January, participation's leading products are {january('participation', 1)}, {january('participation', 2)}, and {january('participation', 3)}. İş Bankası's are {january('private', 1)}, {january('private', 2)}, and {january('private', 3)}. VakıfBank's are {january('public', 1)}, {january('public', 2)}, and {january('public', 3)}.

The line is omitted for: {'; '.join(skipped_bits)}. Those months do not have enough stored product names to support a percentage. VakıfBank's product names continue through the partial December window.
"""
    common.write_note("step13_topics_by_month", note)
    print(f"saved {chart}")


if __name__ == "__main__":
    main()
