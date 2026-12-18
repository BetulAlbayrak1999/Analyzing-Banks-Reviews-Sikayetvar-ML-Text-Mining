# -*- coding: utf-8 -*-
"""Step 16. Reply template and median hours for each participation bank.

The three banks stay inside the participation group. This chart does not
compare them with İş Bankası or VakıfBank.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common

ORDER = ["Kuveyt Türk", "Türkiye Finans", "Albaraka Türk"]
COLORS = {
    "Kuveyt Türk": "#0072B2",
    "Türkiye Finans": "#56B4E9",
    "Albaraka Türk": "#332288",
}


def main() -> None:
    path = common.TABLE_DIR / "step09_templates.csv"
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run step 9 first.")
    table = pd.read_csv(path, encoding="utf-8")
    table = table.loc[table["operator"].isin(ORDER)].copy()
    table["operator"] = pd.Categorical(table["operator"], ORDER, ordered=True)
    table = table.sort_values("operator")
    if list(table["operator"].astype(str)) != ORDER:
        raise SystemExit("A participation operator is missing from the reply table.")
    if not table["bank_type"].eq("participation").all():
        raise SystemExit("A participation operator is not in the participation group.")
    common.write_table(table, "step16_participation_operator_replies.csv")

    fig, axes = common.new_figure(1, 2, figsize=(12, 7.4))
    ax_share, ax_hours = axes
    x = list(range(len(ORDER)))
    shares = table["template_share_pct"].astype(float).tolist()
    hours = table["median_hours"].astype(float).tolist()
    reply_n = table["reply_n"].astype(int).tolist()
    match_n = table["template_match_n"].astype(int).tolist()
    colors = [COLORS[name] for name in ORDER]
    labels = [f"{name}\n(n={common.format_int(n)})" for name, n in zip(ORDER, reply_n)]

    share_bars = ax_share.bar(x, shares, color=colors, width=0.62)
    for bar, share, matches, n in zip(share_bars, shares, match_n, reply_n):
        ax_share.text(
            bar.get_x() + bar.get_width() / 2,
            share,
            f"{share:.1f}%\n({common.format_int(matches)} of {common.format_int(n)})",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax_share.set_xticks(x, labels)
    ax_share.set_ylim(0, 118)
    ax_share.set_ylabel("Percentage of that bank's replies")
    ax_share.set_xlabel("Participation bank")
    ax_share.set_title("Share equal to that bank's own template")
    common.style_axis(ax_share)

    hour_bars = ax_hours.bar(x, hours, color=colors, width=0.62)
    for bar, hour, n in zip(hour_bars, hours, reply_n):
        ax_hours.text(
            bar.get_x() + bar.get_width() / 2,
            hour,
            f"{common.format_hours(hour)} h\n(n={common.format_int(n)})",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax_hours.set_xticks(x, labels)
    ax_hours.set_ylim(0, max(hours) * 1.28)
    ax_hours.set_ylabel("Median hours")
    ax_hours.set_xlabel("Participation bank")
    ax_hours.set_title("Median hours to the first reply")
    common.style_axis(ax_hours)
    fig.suptitle(
        "Each participation bank's own reply, still inside one participation group",
        fontsize=12,
    )
    common.add_method(
        fig,
        "A reply is the text before |||. It matches when that text equals the most common first reply of the same operator. "
        "Hours are the median from datetime_created to the earliest company_reply_dates timestamp, in hours, not the mean. "
        "Kuveyt Türk, Türkiye Finans, and Albaraka Türk stay one participation group on every other chart. "
        "İş Bankası and VakıfBank are not drawn here.",
        y=-0.08,
    )
    chart = common.save_chart(fig, "step16_participation_operator_replies")

    blocks = []
    for row in table.itertuples(index=False):
        blocks.append(
            f"- {row.operator}: template share {row.template_share_pct:.1f}% "
            f"({common.format_int(row.template_match_n)} of {common.format_int(row.reply_n)}); "
            f"median hours {common.format_hours(row.median_hours)} "
            f"(n={common.format_int(row.reply_n)}).\n\n> {row.template_text}\n"
        )
    note = f"""
# Participation banks: own reply template and median hours

**Chart:** `{chart.relative_to(common.ROOT).as_posix()}`

## Question
What share of each participation bank's replies is its own standard text, and how many hours until the first reply?

## Parameters
- Figure size: 12 by 7.4 inches, 150 dpi, white background.
- Left panel: template share. Right panel: median hours.
- The three banks are Kuveyt Türk, Türkiye Finans, and Albaraka Türk.

## Axes
- X-axis: the participation bank, with its reply count.
- Left y-axis: percentage of that bank's replies.
- Right y-axis: median hours.

## Colors
- Kuveyt Türk: #0072B2
- Türkiye Finans: #56B4E9
- Albaraka Türk: #332288
These shades mark the operator inside participation. They are not a new bank-type comparison.

## Filter
Stored replies of the three participation operators. İş Bankası and VakıfBank are off this chart.

## Denominator
That operator's own stored replies.

## Statistic
Template share and median hours. No mean.

## Source columns
`operator`, `company_reply`, `company_reply_dates`, and `datetime_created`, through `step09_templates.csv`.

## How the result was obtained
The step 9 table already identified each operator's modal first reply. This step keeps the participation operators and draws each one.

## Reading
{chr(10).join(blocks)}

The participation rate on the other charts still pools these replies. This chart shows the template each bank actually sends.
"""
    common.write_note("step16_participation_operator_replies", note)
    print(
        table[["operator", "template_share_pct", "median_hours", "reply_n"]].to_string(
            index=False
        )
    )
    print(f"saved {chart}")


if __name__ == "__main__":
    main()
