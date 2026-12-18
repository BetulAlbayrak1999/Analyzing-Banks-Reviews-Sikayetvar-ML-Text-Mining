# -*- coding: utf-8 -*-
"""Step 2. Code a mutually exclusive outcome and chart the counts."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common


def code_outcome(df: pd.DataFrame) -> pd.Series:
    """Code outcome from the removed flag and resolve_status_code only."""
    removed = df["removed"].astype(bool)
    code = df["resolve_status_code"].astype(str).str.strip()
    outcome = pd.Series(pd.NA, index=df.index, dtype="object")
    outcome.loc[removed] = "withdrawn"
    outcome.loc[~removed & code.eq("1")] = "resolved"
    outcome.loc[~removed & code.eq("3")] = "unresolved"
    outcome.loc[~removed & code.eq("4")] = "pending"
    outcome.loc[~removed & (code.eq("2") | code.eq(""))] = "other"
    if outcome.isna().any():
        leftover = code.loc[outcome.isna()].value_counts().to_dict()
        raise SystemExit(f"Uncoded rows remain: {leftover}")
    return outcome


def draw(df: pd.DataFrame) -> None:
    counts = (
        df.groupby(["bank_type", "outcome"], observed=True)
        .size()
        .rename("count")
        .reset_index()
    )
    group_n = df["bank_type"].value_counts().to_dict()
    common.write_table(counts, "step02_outcome_counts.csv")

    fig, ax = common.new_figure()
    import numpy as np

    x = np.arange(len(common.BANK_ORDER))
    width = 0.15
    offsets = (np.arange(len(common.OUTCOME_ORDER)) - 2) * width
    max_count = 0
    for offset, outcome in zip(offsets, common.OUTCOME_ORDER):
        heights = []
        for bank in common.BANK_ORDER:
            match = counts.loc[
                counts["bank_type"].eq(bank) & counts["outcome"].eq(outcome),
                "count",
            ]
            heights.append(int(match.iloc[0]) if len(match) else 0)
        max_count = max(max_count, max(heights))
        bars = ax.bar(
            x + offset,
            heights,
            width=width,
            color=common.OUTCOME_COLORS[outcome],
            label=common.OUTCOME_LABELS[outcome],
        )
        for bar, height in zip(bars, heights):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height,
                common.format_int(height),
                ha="center",
                va="bottom",
                fontsize=6.5,
                rotation=90,
            )
    ax.set_xticks(x, common.bank_tick_labels(group_n))
    ax.set_ylabel("Count of complaints")
    ax.set_xlabel("Bank type")
    ax.set_title("Outcome counts by bank type")
    common.add_method(
        fig,
        "Outcome is coded only from removed and resolve_status_code. "
        "Removed is withdrawn. Code 1 is resolved, code 3 is unresolved, code 4 is pending, and code 2 or a blank code is other.",
    )
    ax.set_ylim(0, max_count * 1.22)
    ax.legend(ncol=5, loc="upper right")
    common.style_axis(ax)
    chart = common.save_chart(fig, "step02_outcome_counts")

    lines = []
    for bank in common.BANK_ORDER:
        parts = []
        for outcome in common.OUTCOME_ORDER:
            match = counts.loc[
                counts["bank_type"].eq(bank) & counts["outcome"].eq(outcome),
                "count",
            ]
            count = int(match.iloc[0]) if len(match) else 0
            parts.append(f"{common.OUTCOME_LABELS[outcome]} {common.format_int(count)}")
        lines.append(
            f"- {common.BANK_LABELS[bank]} (n={common.format_int(group_n[bank])}): "
            + "; ".join(parts)
            + "."
        )
    reading = "\n".join(lines)
    note = f"""
# Outcome counts by bank type

**Chart:** `{chart.relative_to(common.ROOT).as_posix()}`

## Question
After the outcome rules are applied, how many complaints fall in each outcome inside each bank type?

## Parameters
- Figure size: 12 by 7 inches, 150 dpi, white background.
- Grouped bars. The title and the y-axis are counts, not rates.
- The groups are unequal on purpose. No rate and no equal sample is used on this chart.

## Axes
- X-axis: bank type, with the group size under the label.
- Y-axis: count of complaints.

## Colors
The series is the outcome, so the outcome colors are used.
- Resolved: #009E73
- Unresolved: #D55E00
- Pending: #56B4E9
- Withdrawn: #CC79A7
- Other: #999999

## Filter
Every row in `data/analysis/complaints_2026.csv`. `is_resolved` is not used.

## Denominator
There is no percentage. Each bar is a count. The group sizes are the bank-type row counts: participation {common.format_int(group_n['participation'])}, İş Bankası {common.format_int(group_n['private'])}, VakıfBank {common.format_int(group_n['public'])}.

## Statistic
Count of rows in each outcome within each bank type.

## Source columns
`removed` and `resolve_status_code`. A row is withdrawn when `removed` is True or TRUE. Otherwise code 1 is resolved, code 3 is unresolved, code 4 is pending, and code 2 or a non-removed row with no code is other. The categories are mutually exclusive and cover every row.

## How the result was obtained
The outcome field was added to the analysis table and the table was saved again. Pending (code 4) is its own state. It is not coded as unresolved. Withdrawn rows have an empty complaint text and an empty status code. They stay withdrawn. They are not folded into resolved, even though the card still shows a solved badge and a score of 4 or 5.

## Reading
The counts follow the unequal group sizes, so VakıfBank's bars are taller because that file has more complaints, not because a rate is higher.

{reading}

Pending is the largest count in every bank type. That is a count of code 4, not a count of failures. The resolved count is much smaller for İş Bankası than for VakıfBank. The chart is a coding check against those unequal sizes. Shares are in the next step.
"""
    common.write_note("step02_outcome_counts", note)
    print(f"saved {chart}")


def main() -> None:
    df = common.load_complaints()
    df["outcome"] = code_outcome(df)
    coded = set(df["outcome"].unique())
    if coded != set(common.OUTCOME_ORDER):
        raise SystemExit(f"Unexpected outcome set: {coded}")
    # Removed rows must not be pulled into another outcome.
    if not df.loc[df["removed"], "outcome"].eq("withdrawn").all():
        raise SystemExit("A removed row was not coded as withdrawn.")
    if df.loc[~df["removed"] & df["resolve_status_code"].eq("4"), "outcome"].ne("pending").any():
        raise SystemExit("A code 4 row was not coded as pending.")
    save = pd.read_csv(common.TABLE_PATH, dtype=str, keep_default_na=False, encoding="utf-8")
    save["outcome"] = df["outcome"].to_numpy()
    save.to_csv(common.TABLE_PATH, index=False, encoding="utf-8")
    print(f"saved {common.TABLE_PATH}")
    print(df["outcome"].value_counts().to_string())
    draw(df)


if __name__ == "__main__":
    main()
