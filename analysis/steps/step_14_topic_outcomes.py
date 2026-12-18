# -*- coding: utf-8 -*-
"""Step 14. Outcome mix inside each bank type's three leading products.

Pending stays pending. The chart shows where those product complaints stand.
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


def outcome_table(named: pd.DataFrame, tops: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for bank in common.BANK_ORDER:
        leaders = tops.loc[tops["bank_type"].eq(bank) & tops["rank"].le(TOP_N)]
        bank_rows = named.loc[named["bank_type"].eq(bank)]
        for _, leader in leaders.iterrows():
            subset = bank_rows.loc[bank_rows["topic"].eq(leader["topic"])]
            topic_n = int(len(subset))
            for outcome in common.OUTCOME_ORDER:
                count = int(subset["outcome"].eq(outcome).sum())
                rows.append(
                    {
                        "bank_type": bank,
                        "topic": leader["topic"],
                        "surface": leader["surface"],
                        "rank": int(leader["rank"]),
                        "outcome": outcome,
                        "count": count,
                        "percentage": 100 * count / topic_n if topic_n else np.nan,
                        "topic_n": topic_n,
                    }
                )
    return pd.DataFrame(rows)


def draw(table: pd.DataFrame) -> Path:
    fig, axes = common.new_figure(1, 3)
    for ax, bank in zip(axes, common.BANK_ORDER):
        subset = table.loc[table["bank_type"].eq(bank)]
        products = (
            subset.loc[subset["outcome"].eq("pending")]
            .sort_values("rank")
        )
        labels = [
            f"{row.surface}\n(n={common.format_int(row.topic_n)})"
            for row in products.itertuples(index=False)
        ]
        x = np.arange(len(labels))
        bottoms = np.zeros(len(labels))
        for outcome in common.OUTCOME_ORDER:
            heights = []
            for rank in products["rank"]:
                row = subset.loc[
                    subset["rank"].eq(rank) & subset["outcome"].eq(outcome)
                ].iloc[0]
                heights.append(float(row["percentage"]))
            heights_arr = np.array(heights)
            bars = ax.bar(
                x,
                heights_arr,
                bottom=bottoms,
                color=common.OUTCOME_COLORS[outcome],
                width=0.7,
                edgecolor="white",
                linewidth=0.4,
                label=common.OUTCOME_LABELS[outcome],
            )
            for bar, bottom, height in zip(bars, bottoms, heights):
                if height < 8:
                    continue
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bottom + height / 2,
                    f"{height:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=common.text_color_for(common.OUTCOME_COLORS[outcome]),
                )
            bottoms = bottoms + heights_arr
        ax.set_xticks(x, labels)
        ax.set_ylim(0, 100)
        ax.set_ylabel("Percentage within that product")
        ax.set_xlabel("Leading product")
        ax.set_title(common.BANK_LABELS[bank])
        common.style_axis(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False)
    fig.suptitle(
        "Inside the leading products, most complaints are still pending or unresolved\n"
        "Method: outcome mix inside each top product term, from removed and resolve_status_code only. "
        "Pending is an open case. The number under the name is the complaint count.",
        fontsize=11,
    )
    return common.save_chart(fig, "step14_topic_outcomes")


def main() -> None:
    df = common.load_complaints()
    common.require_outcome(df)
    named = named_products(df)
    tops = ranking(named)
    table = outcome_table(named, tops)
    sums = table.groupby(["bank_type", "rank"])["percentage"].sum()
    if not np.allclose(sums.to_numpy(), 100):
        raise SystemExit("Outcome shares inside a product do not sum to 100.")
    common.write_table(table, "step14_topic_outcomes.csv")
    chart = draw(table)
    lines = []
    for bank in common.BANK_ORDER:
        top = table.loc[table["bank_type"].eq(bank) & table["rank"].eq(1)]
        surface = top["surface"].iloc[0]
        topic_n = int(top["topic_n"].iloc[0])

        def share(outcome: str) -> str:
            row = top.loc[top["outcome"].eq(outcome)].iloc[0]
            return f"{row['percentage']:.1f}% ({common.format_int(row['count'])} of {common.format_int(topic_n)})"

        lines.append(
            f"- {common.BANK_LABELS[bank]}, {surface}: pending {share('pending')}, "
            f"unresolved {share('unresolved')}, resolved {share('resolved')}."
        )
    note = f"""
# Outcomes inside the leading products

**Chart:** `{chart.relative_to(common.ROOT).as_posix()}`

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
{chr(10).join(lines)}

In every leading product, pending is the largest slice and unresolved is the next large slice. Resolved is the small slice at the bottom of the bar. The service gap these complaints point to is the open and unresolved card and account cases, not a lack of a score.
"""
    common.write_note("step14_topic_outcomes", note)
    print(f"saved {chart}")


if __name__ == "__main__":
    main()
