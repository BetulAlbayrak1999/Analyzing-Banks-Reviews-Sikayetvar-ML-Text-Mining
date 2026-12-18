# -*- coding: utf-8 -*-
"""Step 6. Share of scores 1–5 among scored rows, within one outcome."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common

FOCUS = ["resolved", "unresolved"]
SCORES = [1, 2, 3, 4, 5]


def distribution_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for outcome in FOCUS:
        for bank in common.BANK_ORDER:
            subset = df.loc[
                df["outcome"].eq(outcome) & df["bank_type"].eq(bank),
                "satisfaction",
            ]
            scored = subset.dropna()
            scored_n = int(scored.shape[0])
            for score in SCORES:
                count = int(scored.eq(score).sum())
                rows.append(
                    {
                        "bank_type": bank,
                        "outcome": outcome,
                        "score": score,
                        "count": count,
                        "percentage": 100 * count / scored_n if scored_n else np.nan,
                        "scored_n": scored_n,
                    }
                )
    return pd.DataFrame(rows)


def draw(table: pd.DataFrame) -> Path:
    fig, axes = common.new_figure(1, 2)
    for ax, outcome in zip(axes, FOCUS):
        subset = table.loc[table["outcome"].eq(outcome)]
        x = np.arange(len(common.BANK_ORDER))
        bottoms = np.zeros(len(common.BANK_ORDER))
        scored_n = {
            bank: int(subset.loc[subset["bank_type"].eq(bank), "scored_n"].iloc[0])
            for bank in common.BANK_ORDER
        }
        for score in SCORES:
            heights = []
            counts = []
            for bank in common.BANK_ORDER:
                row = subset.loc[
                    subset["bank_type"].eq(bank) & subset["score"].eq(score)
                ].iloc[0]
                heights.append(float(row["percentage"]))
                counts.append(int(row["count"]))
            heights_arr = np.array(heights)
            color = common.SCORE_COLORS[score]
            bars = ax.bar(
                x,
                heights_arr,
                bottom=bottoms,
                color=color,
                width=0.62,
                edgecolor="white",
                linewidth=0.4,
                label=f"Score {score}",
            )
            for bar, bottom, height, count in zip(bars, bottoms, heights, counts):
                if count == 0:
                    continue
                label = f"{height:.1f}% ({common.format_int(count)})"
                if height >= 4:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bottom + height / 2,
                        f"{height:.1f}%\n{common.format_int(count)}",
                        ha="center",
                        va="center",
                        fontsize=7.5,
                        color=common.text_color_for(color),
                    )
                else:
                    ax.annotate(
                        label,
                        xy=(bar.get_x() + bar.get_width(), bottom + height / 2),
                        xytext=(3, 0),
                        textcoords="offset points",
                        ha="left",
                        va="center",
                        fontsize=7,
                        color="#222222",
                    )
            bottoms = bottoms + heights_arr
        ax.set_xticks(
            x,
            [
                f"{common.BANK_LABELS[bank]}\n(scored n={common.format_int(scored_n[bank])})"
                for bank in common.BANK_ORDER
            ],
        )
        ax.set_ylabel("Percentage of scored rows")
        ax.set_xlabel("Bank type")
        ax.set_ylim(0, 100)
        ax.set_title(common.OUTCOME_LABELS[outcome])
        ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.18))
        common.style_axis(ax)
    fig.suptitle(
        "Satisfaction score shares among scored rows",
        fontsize=13,
    )
    common.add_method(
        fig,
        "Each segment is the share of that score among scored rows in that outcome. "
        "The denominator is the scored rows, not every complaint. No mean is used.",
        y=-0.24,
    )
    return common.save_chart(fig, "step06_satisfaction_distribution")


def main() -> None:
    df = common.load_complaints()
    common.require_outcome(df)
    table = distribution_table(df)
    sums = table.groupby(["bank_type", "outcome"])["percentage"].sum()
    if not np.allclose(sums.to_numpy(), 100):
        raise SystemExit("Score percentages do not sum to 100 within a bar.")
    common.write_table(table, "step06_score_distribution.csv")
    chart = draw(table)

    def phrase(outcome: str, score: int) -> str:
        parts = []
        for bank in common.BANK_ORDER:
            row = table.loc[
                table["bank_type"].eq(bank)
                & table["outcome"].eq(outcome)
                & table["score"].eq(score)
            ].iloc[0]
            parts.append(
                f"{common.BANK_LABELS[bank]} {row['percentage']:.1f}% "
                f"({common.format_int(row['count'])} of {common.format_int(row['scored_n'])})"
            )
        return "; ".join(parts)

    note = f"""
# Satisfaction score distribution

**Chart:** `{chart.relative_to(common.ROOT).as_posix()}`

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
Resolved complaints are scores 4 and 5. The share at 5 is {phrase('resolved', 5)}. The share at 4 is {phrase('resolved', 4)}. Scores 1, 2, and 3 are 0% of scored resolved rows in every bank type.

Unresolved complaints are scores 1 and 2. The share at 1 is {phrase('unresolved', 1)}. The share at 2 is {phrase('unresolved', 2)}. Scores 3, 4, and 5 are 0% of scored unresolved rows in every bank type.

The medians in the previous chart are therefore 5 for resolved and 1 for unresolved in every bank type. The difference between bank types, where there is one, is the mix of 4 versus 5 among resolved rows and of 1 versus 2 among unresolved rows, not a different median.
"""
    common.write_note("step06_satisfaction_distribution", note)
    print(f"saved {chart}")


if __name__ == "__main__":
    main()
