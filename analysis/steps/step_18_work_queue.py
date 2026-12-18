# -*- coding: utf-8 -*-
"""Step 18. Work queue: products ranked by pending count, then by unresolved count.

Pending and unresolved stay separate. They are not added into one failure rate.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
from step_11_top_product_topics import assign_topic, topic_surface

TOP_N = 5
QUEUES = ("pending", "unresolved")


def queue_table(df: pd.DataFrame) -> pd.DataFrame:
    text = df.loc[df["has_text"]].copy()
    raw = text["collection"].astype(str).str.strip()
    folded = raw.map(common.fold_name)
    text["topic"] = folded.map(assign_topic)
    text["surface"] = [
        topic_surface(topic, surface)
        for topic, surface in zip(text["topic"].tolist(), raw.tolist())
    ]
    text = text.loc[text["topic"].ne("")].copy()
    rows = []
    for bank in common.BANK_ORDER:
        subset = text.loc[text["bank_type"].eq(bank)]
        surface_of = (
            subset.groupby("topic")["surface"]
            .agg(lambda values: values.value_counts().index[0])
            .to_dict()
        )
        for outcome in QUEUES:
            counts = (
                subset.loc[subset["outcome"].eq(outcome), "topic"]
                .value_counts()
            )
            for rank, (topic, count) in enumerate(counts.head(TOP_N).items(), start=1):
                rows.append(
                    {
                        "bank_type": bank,
                        "queue": outcome,
                        "topic": topic,
                        "surface": surface_of[topic],
                        "rank": rank,
                        "count": int(count),
                    }
                )
    return pd.DataFrame(rows)


def draw(table: pd.DataFrame) -> Path:
    fig, axes = common.new_figure(2, 3, figsize=(12.5, 8.2))
    for row_i, outcome in enumerate(QUEUES):
        for col_i, bank in enumerate(common.BANK_ORDER):
            ax = axes[row_i, col_i]
            subset = table.loc[
                table["bank_type"].eq(bank) & table["queue"].eq(outcome)
            ].sort_values("rank")
            labels = subset["surface"].tolist()
            heights = subset["count"].astype(int).tolist()
            positions = list(range(len(labels)))
            bars = ax.barh(
                positions,
                heights,
                color=common.OUTCOME_COLORS[outcome],
                height=0.7,
            )
            ax.set_yticks(positions, labels)
            ax.invert_yaxis()
            ax.set_xlabel("Count of complaints")
            ax.set_xlim(0, max(heights) * 1.32)
            ax.set_title(
                f"{common.BANK_LABELS[bank]}\n"
                f"{common.OUTCOME_LABELS[outcome]} queue"
            )
            for bar, height in zip(bars, heights):
                ax.text(
                    height,
                    bar.get_y() + bar.get_height() / 2,
                    f"  {common.format_int(height)}",
                    va="center",
                    ha="left",
                    fontsize=8,
                )
            common.style_axis(ax, ygrid=False)
            ax.xaxis.grid(True, linestyle="--", linewidth=0.5, color="#D0D0D0")
    fig.suptitle(
        "Work queue by product. Pending is open. Unresolved means the customer says it was not resolved.",
        fontsize=12,
    )
    common.add_method(
        fig,
        "Text complaints that name a product, using the same product terms as the product chart. "
        "The top row ranks products by the pending count: not removed and resolve_status_code 4. Pending is an open case, not a failure. "
        "The bottom row ranks products by the unresolved count: not removed and code 3, the customer says it was not resolved. "
        "The two counts are not added together. "
        "Resolved = not removed and code 1. Withdrawn = removed is true. Other = code 2, or not removed and no code. "
        "Those three states are not in this queue.",
        y=-0.08,
    )
    return common.save_chart(fig, "step18_work_queue")


def main() -> None:
    df = common.load_complaints()
    common.require_outcome(df)
    table = queue_table(df)
    if table["surface"].isin(["$undefined", ""]).any():
        raise SystemExit("A queue row has no product name.")
    if table.duplicated(["bank_type", "queue", "surface"]).any():
        raise SystemExit("Two products share one label in the same queue.")
    common.write_table(table, "step18_work_queue.csv")
    chart = draw(table)
    lines = []
    for outcome in QUEUES:
        for bank in common.BANK_ORDER:
            top = table.loc[
                table["bank_type"].eq(bank)
                & table["queue"].eq(outcome)
                & table["rank"].eq(1)
            ].iloc[0]
            lines.append(
                f"- {common.OUTCOME_LABELS[outcome]}, {common.BANK_LABELS[bank]}: "
                f"{top['surface']} {common.format_int(top['count'])}."
            )
    note = f"""
# Work queue by product

**Chart:** `{chart.relative_to(common.ROOT).as_posix()}`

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
{chr(10).join(lines)}

Resolved, withdrawn, and other are defined in the chart method and are not part of either queue.
"""
    common.write_note("step18_work_queue", note)
    print(table.loc[table["rank"].eq(1), ["bank_type", "queue", "surface", "count"]].to_string(index=False))
    print(f"saved {chart}")


if __name__ == "__main__":
    main()
