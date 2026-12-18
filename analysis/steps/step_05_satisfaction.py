# -*- coding: utf-8 -*-
"""Step 5. Median satisfaction within one outcome at a time.

The median is used. The mean is not computed and no mean line is drawn.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common

FOCUS = ["resolved", "unresolved"]


def satisfaction_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for outcome in FOCUS:
        for bank in common.BANK_ORDER:
            subset = df.loc[df["outcome"].eq(outcome) & df["bank_type"].eq(bank)]
            scored = subset["satisfaction"].dropna()
            if not scored.isin([1, 2, 3, 4, 5]).all():
                raise SystemExit(f"Scores outside 1–5 in {bank} {outcome}.")
            group_n = int(len(subset))
            scored_n = int(scored.shape[0])
            missing_n = group_n - scored_n
            rows.append(
                {
                    "bank_type": bank,
                    "outcome": outcome,
                    "group_n": group_n,
                    "scored_n": scored_n,
                    "missing_n": missing_n,
                    "missing_pct": 100 * missing_n / group_n if group_n else np.nan,
                    "median_score": float(scored.median()) if scored_n else np.nan,
                }
            )
    return pd.DataFrame(rows)


def kruskal_tests(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for outcome in FOCUS:
        samples = []
        counts = {}
        for bank in common.BANK_ORDER:
            scores = df.loc[
                df["outcome"].eq(outcome) & df["bank_type"].eq(bank),
                "satisfaction",
            ].dropna()
            samples.append(scores.to_numpy())
            counts[bank] = int(scores.shape[0])
        statistic, p_value = kruskal(*samples, nan_policy="omit")
        rows.append(
            {
                "outcome": outcome,
                "H": float(statistic),
                "df": 2,
                "p_value": float(p_value),
                "n_participation": counts["participation"],
                "n_private": counts["private"],
                "n_public": counts["public"],
            }
        )
    return pd.DataFrame(rows)


def withdrawn_check(df: pd.DataFrame) -> str:
    withdrawn = df.loc[df["outcome"].eq("withdrawn"), "satisfaction"]
    scored = withdrawn.dropna()
    high = int(scored.isin([4, 5]).sum())
    return (
        f"Withdrawn rows are excluded from both panels. "
        f"{common.format_int(high)} of {common.format_int(len(withdrawn))} withdrawn rows "
        f"have a score of 4 or 5, so pooling them would pull the median up."
    )


def draw(table: pd.DataFrame) -> Path:
    fig, axes = common.new_figure(1, 2)
    ax_med, ax_miss = axes
    x = np.arange(len(common.BANK_ORDER))
    width = 0.32
    for index, outcome in enumerate(FOCUS):
        subset = table.loc[table["outcome"].eq(outcome)].set_index("bank_type")
        positions = x + (index - 0.5) * width
        medians = [float(subset.loc[bank, "median_score"]) for bank in common.BANK_ORDER]
        scored = [int(subset.loc[bank, "scored_n"]) for bank in common.BANK_ORDER]
        ax_med.scatter(
            positions,
            medians,
            s=70,
            color=common.OUTCOME_COLORS[outcome],
            zorder=3,
            label=common.OUTCOME_LABELS[outcome],
        )
        for position, median, count in zip(positions, medians, scored):
            ax_med.annotate(
                f"{common.format_median_score(median)}\n(n={common.format_int(count)})",
                (position, median),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                va="bottom",
                fontsize=8,
            )
        missing = [float(subset.loc[bank, "missing_pct"]) for bank in common.BANK_ORDER]
        ax_miss.bar(
            positions,
            missing,
            width=width * 0.9,
            color=common.OUTCOME_COLORS[outcome],
            label=common.OUTCOME_LABELS[outcome],
        )
    for bank_index, bank in enumerate(common.BANK_ORDER):
        lines = []
        for outcome in FOCUS:
            row = table.loc[
                table["bank_type"].eq(bank) & table["outcome"].eq(outcome)
            ].iloc[0]
            lines.append(
                f"{common.OUTCOME_LABELS[outcome]} {row['missing_pct']:.0f}% "
                f"({common.format_int(row['missing_n'])} of {common.format_int(row['group_n'])})"
            )
        ax_miss.text(
            bank_index,
            8,
            "\n".join(lines),
            ha="center",
            va="bottom",
            fontsize=7,
        )
    ax_med.set_xticks(x, [common.BANK_LABELS[bank] for bank in common.BANK_ORDER])
    ax_med.set_ylabel("Median score (1–5)")
    ax_med.set_xlabel("Bank type")
    ax_med.set_ylim(0.5, 5.8)
    ax_med.set_yticks([1, 2, 3, 4, 5])
    ax_med.set_title("Median score within one outcome")
    ax_med.legend(loc="center right")
    common.style_axis(ax_med)

    ax_miss.set_xticks(
        x,
        [f"{common.BANK_LABELS[bank]}" for bank in common.BANK_ORDER],
    )
    ax_miss.set_ylabel("Percentage of rows with no score")
    ax_miss.set_xlabel("Bank type")
    ax_miss.set_ylim(0, 100)
    ax_miss.set_title("Rows with no score")
    ax_miss.legend(loc="upper right")
    common.style_axis(ax_miss)
    fig.suptitle(
        "Satisfaction within resolved, and separately within unresolved",
        fontsize=13,
    )
    common.add_method(
        fig,
        "The point is the median of the 1–5 score inside that one outcome. "
        "No mean is drawn. Kruskal-Wallis compares the score ranks. Pending has no score and is not in this chart.",
    )
    return common.save_chart(fig, "step05_satisfaction_median")


def main() -> None:
    df = common.load_complaints()
    common.require_outcome(df)
    scored_all = df["satisfaction"].dropna()
    if not scored_all.isin([1, 2, 3, 4, 5]).all():
        raise SystemExit("Satisfaction has values outside the 1–5 scale.")
    pending = df.loc[df["outcome"].eq("pending"), "satisfaction"]
    if pending.notna().any():
        raise SystemExit("A pending row has a satisfaction score.")
    table = satisfaction_table(df)
    tests = kruskal_tests(df)
    common.write_table(table, "step05_satisfaction_by_outcome.csv")
    common.write_table(tests, "step05_kruskal.csv")
    chart = draw(table)
    withdrawn_sentence = withdrawn_check(df)

    def median_phrase(outcome: str) -> str:
        parts = []
        for bank in common.BANK_ORDER:
            row = table.loc[
                table["bank_type"].eq(bank) & table["outcome"].eq(outcome)
            ].iloc[0]
            parts.append(
                f"{common.BANK_LABELS[bank]} "
                f"{common.format_median_score(row['median_score'])} "
                f"(scored n={common.format_int(row['scored_n'])})"
            )
        return "; ".join(parts)

    def missing_phrase(outcome: str) -> str:
        parts = []
        for bank in common.BANK_ORDER:
            row = table.loc[
                table["bank_type"].eq(bank) & table["outcome"].eq(outcome)
            ].iloc[0]
            parts.append(
                f"{common.BANK_LABELS[bank]} {row['missing_pct']:.1f}% "
                f"({common.format_int(row['missing_n'])} of {common.format_int(row['group_n'])})"
            )
        return "; ".join(parts)

    test_lines = []
    for _, row in tests.iterrows():
        test_lines.append(
            f"- {common.OUTCOME_LABELS[row['outcome']]}: H = {row['H']:.2f}, "
            f"df = {int(row['df'])}, p {common.format_p(row['p_value'])}, "
            f"scored n = participation {common.format_int(row['n_participation'])}, "
            f"İş Bankası {common.format_int(row['n_private'])}, "
            f"VakıfBank {common.format_int(row['n_public'])}."
        )
    test_block = "\n".join(test_lines)
    note = f"""
# Satisfaction median and missing scores

**Chart:** `{chart.relative_to(common.ROOT).as_posix()}`

## Question
Within resolved complaints, and separately within unresolved complaints, does the median satisfaction score differ by bank type, and how often is the score missing?

## Parameters
- Figure size: 12 by 7 inches, 150 dpi, white background.
- Two panels. The first panel plots the median as a point. It does not plot a mean, and no mean line is drawn.
- The second panel is the percentage of rows with no score.
- Point labels on the median panel include the median and the scored count.

## Axes
- Both x-axes: bank type.
- Left y-axis: median score on the 1–5 scale. Ticks are 1, 2, 3, 4, and 5.
- Right y-axis: percentage of rows with no score. The axis runs from 0 to 100.

## Colors
The series is the outcome, not the bank type.
- Resolved: #009E73
- Unresolved: #D55E00

## Filter
Resolved rows and, separately, unresolved rows. Pending rows are excluded; in this table every pending row has no score. Withdrawn rows are excluded from the median and from the missingness panel.

## Denominator
For the median, the scored rows inside that one outcome and bank type. For the missingness percentage, all rows in that outcome and bank type, scored or not.

## Statistic
Median of the ordinal 1–5 score. The three bank types are compared with a Kruskal-Wallis test on the scores within that one outcome. The mean is not used, and ANOVA is not used. The Kruskal-Wallis test uses the rank distribution, so it can detect a shift even when the median is the same.

## Source columns
`satisfaction` (the 1–5 score), `outcome`, and `bank_type`. `satisfaction_score` (the 0–100 field) is not used. `is_resolved` is not used.

## How the result was obtained
Scores are read from `satisfaction` and kept as 1, 2, 3, 4, or 5. Empty scores are missing. The median is the ordinary median of the scored rows. Kruskal-Wallis is run separately on resolved scores and on unresolved scores, with the three bank types as the groups. Ties are left for the test's tie correction.

{withdrawn_sentence}

{test_block}

## Reading
Among resolved complaints the median is {median_phrase('resolved')}. Among unresolved complaints the median is {median_phrase('unresolved')}. The median does not separate the bank types: resolved complaints sit at the top of the scale and unresolved complaints sit at the bottom in every group.

The share with no score is {missing_phrase('resolved')} among resolved rows, and {missing_phrase('unresolved')} among unresolved rows. Pending rows are not in this chart because they have no score. Withdrawn rows are not pooled into the median.

The Kruskal-Wallis results are in the list above. A small p-value with the same median means the ranks differ (more 4s versus 5s, or more 1s versus 2s), not that the median itself differs. The score mix is shown in the next chart.
"""
    common.write_note("step05_satisfaction_median", note)
    print(f"saved {chart}")
    print(tests.to_string(index=False))


if __name__ == "__main__":
    main()
