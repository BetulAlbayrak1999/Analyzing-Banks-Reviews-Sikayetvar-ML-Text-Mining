# -*- coding: utf-8 -*-
"""Step 3. Outcome shares within each bank type, and a chi-square test."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common


def share_table(df: pd.DataFrame) -> pd.DataFrame:
    group_n = df.groupby("bank_type").size().to_dict()
    rows = []
    for bank in common.BANK_ORDER:
        for outcome in common.OUTCOME_ORDER:
            count = int(((df["bank_type"] == bank) & (df["outcome"] == outcome)).sum())
            denom = int(group_n[bank])
            rows.append(
                {
                    "bank_type": bank,
                    "outcome": outcome,
                    "count": count,
                    "percentage": 100 * count / denom,
                    "group_n": denom,
                }
            )
    return pd.DataFrame(rows)


def run_chi_square(shares: pd.DataFrame) -> dict:
    table = (
        shares.pivot(index="bank_type", columns="outcome", values="count")
        .loc[common.BANK_ORDER, common.OUTCOME_ORDER]
    )
    chi2, p_value, dof, expected = chi2_contingency(table.to_numpy())
    return {
        "test": "chi-square test of outcome counts by bank type",
        "chi2": chi2,
        "df": int(dof),
        "p_value": p_value,
        "n": int(table.to_numpy().sum()),
        "min_expected": float(expected.min()),
    }


def draw(shares: pd.DataFrame, test: dict) -> None:
    fig, ax = common.new_figure()
    x = np.arange(len(common.BANK_ORDER))
    bottoms = np.zeros(len(common.BANK_ORDER))
    group_n = {
        bank: int(shares.loc[shares["bank_type"].eq(bank), "group_n"].iloc[0])
        for bank in common.BANK_ORDER
    }
    for outcome in common.OUTCOME_ORDER:
        heights = []
        counts = []
        for bank in common.BANK_ORDER:
            row = shares.loc[
                shares["bank_type"].eq(bank) & shares["outcome"].eq(outcome)
            ].iloc[0]
            heights.append(float(row["percentage"]))
            counts.append(int(row["count"]))
        heights_arr = np.array(heights)
        bars = ax.bar(
            x,
            heights_arr,
            bottom=bottoms,
            color=common.OUTCOME_COLORS[outcome],
            width=0.62,
            edgecolor="white",
            linewidth=0.4,
            label=common.OUTCOME_LABELS[outcome],
        )
        for bar, bottom, height, count in zip(bars, bottoms, heights, counts):
            label = f"{height:.1f}%\n{common.format_int(count)}"
            center = bottom + height / 2
            if height >= 7:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    center,
                    label,
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color=common.text_color_for(common.OUTCOME_COLORS[outcome]),
                )
            else:
                ax.annotate(
                    label.replace("\n", " "),
                    xy=(bar.get_x() + bar.get_width(), center),
                    xytext=(4, 0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=7,
                    color="#222222",
                )
        bottoms = bottoms + heights_arr
    ax.set_xticks(x, common.bank_tick_labels(group_n))
    ax.set_ylabel("Percentage within the bank type")
    ax.set_xlabel("Bank type")
    ax.set_ylim(0, 100)
    ax.set_title("Outcome shares by bank type")
    common.add_method(
        fig,
        "Each segment is the percentage within that bank type. "
        "The chi-square test uses the counts. Pending stays pending, and withdrawn stays withdrawn.",
        y=-0.22,
    )
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    common.style_axis(ax)
    chart = common.save_chart(fig, "step03_outcome_shares")

    def cell(bank: str, outcome: str) -> str:
        row = shares.loc[
            shares["bank_type"].eq(bank) & shares["outcome"].eq(outcome)
        ].iloc[0]
        return (
            f"{row['percentage']:.1f}% "
            f"({common.format_int(row['count'])} of {common.format_int(row['group_n'])})"
        )

    note = f"""
# Outcome shares by bank type

**Chart:** `{chart.relative_to(common.ROOT).as_posix()}`

## Question
Does the mix of outcomes differ across the three bank types?

## Parameters
- Figure size: 12 by 7 inches, 150 dpi, white background.
- One 100% stacked bar per bank type. Segments are ordered resolved, unresolved, pending, withdrawn, other from bottom to top.
- Each segment is labeled with its percentage and its count. Thin segments are labeled just to the right of the bar.

## Axes
- X-axis: bank type, with the group size under the label.
- Y-axis: percentage within the bank type. The axis runs from 0 to 100.

## Colors
The series is the outcome.
- Resolved: #009E73
- Unresolved: #D55E00
- Pending: #56B4E9
- Withdrawn: #CC79A7
- Other: #999999

## Filter
Every row. Pending stays pending. Withdrawn stays withdrawn.

## Denominator
The bank type's own row count. Participation {common.format_int(group_n['participation'])}, İş Bankası {common.format_int(group_n['private'])}, VakıfBank {common.format_int(group_n['public'])}. The participation percentage is the share among all participation complaints together.

## Statistic
The chart shows the within-group percentage. The chi-square test uses the counts, not the percentages.

## Source columns
`bank_type` and `outcome`. Outcome was coded from `removed` and `resolve_status_code`.

## How the result was obtained
For each bank type, the count of each outcome is divided by that bank type's row count. A chi-square test of independence is then applied to the 3 by 5 table of counts.

Chi-square = {test['chi2']:.1f}, df = {test['df']}, p {common.format_p(test['p_value'])}, n = {common.format_int(test['n'])}. The smallest expected count is {test['min_expected']:.1f}.

## Reading
Pending is the largest share in every group: participation {cell('participation', 'pending')}, İş Bankası {cell('private', 'pending')}, and VakıfBank {cell('public', 'pending')}. Pending is code 4. It is not a failure and it is not counted as unresolved.

The resolved share is participation {cell('participation', 'resolved')}, İş Bankası {cell('private', 'resolved')}, and VakıfBank {cell('public', 'resolved')}. Unresolved, which is the customer saying the complaint was not resolved, is participation {cell('participation', 'unresolved')}, İş Bankası {cell('private', 'unresolved')}, and VakıfBank {cell('public', 'unresolved')}.

Withdrawn, the member taking the text down, is participation {cell('participation', 'withdrawn')}, İş Bankası {cell('private', 'withdrawn')}, and VakıfBank {cell('public', 'withdrawn')}. Those rows are not counted as resolved. Other, mostly status code 2, is participation {cell('participation', 'other')}, İş Bankası {cell('private', 'other')}, and VakıfBank {cell('public', 'other')}.

The chi-square test on the counts finds that the outcome mix differs by bank type (chi-square = {test['chi2']:.1f}, df = {test['df']}, p {common.format_p(test['p_value'])}). The visible gap is the resolved share: VakıfBank is higher than participation, and participation is higher than İş Bankası, while pending is the majority outcome in all three.
"""
    common.write_note("step03_outcome_shares", note)
    print(f"saved {chart}")


def main() -> None:
    df = common.load_complaints()
    common.require_outcome(df)
    shares = share_table(df)
    # Percentages within a bank type must sum to 100.
    sums = shares.groupby("bank_type")["percentage"].sum()
    if not np.allclose(sums.to_numpy(), 100):
        raise SystemExit(f"Outcome percentages do not sum to 100: {sums.to_dict()}")
    test = run_chi_square(shares)
    common.write_table(shares, "step03_outcome_shares.csv")
    common.write_table(pd.DataFrame([test]), "step03_chi_square.csv")
    print(
        f"chi-square {test['chi2']:.1f} df {test['df']} "
        f"p {common.format_p(test['p_value'])} min expected {test['min_expected']:.1f}"
    )
    draw(shares, test)


if __name__ == "__main__":
    main()
