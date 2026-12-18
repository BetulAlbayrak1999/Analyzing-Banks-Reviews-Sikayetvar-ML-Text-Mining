# -*- coding: utf-8 -*-
"""Step 15. One decision page for the three bank groups.

Every number is read from an earlier saved table. This step does not recode
outcomes or rename products.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common

OUTCOME_MEANING = {
    "pending": "Pending: not removed, code 4. Open case, not a failure.",
    "unresolved": "Unresolved: not removed, code 3. The customer says it was not resolved.",
    "resolved": "Resolved: not removed, code 1.",
    "withdrawn": "Withdrawn: removed is true. Own state, not resolved.",
    "other": "Other: code 2, or not removed and no code.",
}


def load(name: str) -> pd.DataFrame:
    path = common.TABLE_DIR / name
    if not path.exists():
        raise SystemExit(f"Missing {path}.")
    return pd.read_csv(path, encoding="utf-8")


def outcome_row(shares: pd.DataFrame, outcome: str) -> dict:
    cells = {}
    for bank in common.BANK_ORDER:
        row = shares.loc[
            shares["bank_type"].eq(bank) & shares["outcome"].eq(outcome)
        ].iloc[0]
        cells[bank] = (
            f"{row['percentage']:.1f}%\n"
            f"({common.format_int(row['count'])} of {common.format_int(row['group_n'])})"
        )
    return cells


def build() -> pd.DataFrame:
    shares = load("step03_outcome_shares.csv")
    products = load("step11_top_products.csv")
    themes = load("step12_complaint_themes.csv")
    replies = load("step09_replies.csv")
    rows = []

    count_cells = {}
    for bank in common.BANK_ORDER:
        group_n = int(shares.loc[shares["bank_type"].eq(bank), "group_n"].iloc[0])
        count_cells[bank] = common.format_int(group_n)
    rows.append(
        {
            "variable": "Complaints",
            "meaning": "Rows dated 1 Jan–15 Dec 2026.",
            **count_cells,
        }
    )
    for outcome in common.OUTCOME_ORDER:
        cells = outcome_row(shares, outcome)
        rows.append(
            {
                "variable": common.OUTCOME_LABELS[outcome],
                "meaning": OUTCOME_MEANING[outcome],
                **cells,
            }
        )
    for bank in common.BANK_ORDER:
        pass
    product_cells = {}
    for bank in common.BANK_ORDER:
        row = products.loc[
            products["bank_type"].eq(bank) & products["rank"].eq(1)
        ].iloc[0]
        product_cells[bank] = (
            f"{row['surface']}\n"
            f"{row['percentage']:.1f}% ({common.format_int(row['count'])} of "
            f"{common.format_int(row['named_n'])} named)"
        )
    rows.append(
        {
            "variable": "Top product",
            "meaning": "Kredi Kartı share of complaints that name a product. Card brands and card operations are this one term.",
            **product_cells,
        }
    )
    channel_cells = {}
    for bank in common.BANK_ORDER:
        row = themes.loc[themes["bank_type"].eq(bank) & themes["rank"].eq(1)].iloc[0]
        channel_cells[bank] = (
            f"{row['surface']}\n"
            f"{row['percentage']:.1f}% ({common.format_int(row['count'])} of "
            f"{common.format_int(row['text_n'])} text)"
        )
    rows.append(
        {
            "variable": "Top channel",
            "meaning": "Most common service-channel tag, as a percentage of text complaints.",
            **channel_cells,
        }
    )
    hour_cells = {}
    template_cells = {}
    for bank in common.BANK_ORDER:
        match = replies.loc[replies["bank_type"].eq(bank)]
        if match.empty:
            hour_cells[bank] = "Omitted\n(1 stored reply)"
            template_cells[bank] = "Omitted\n(1 stored reply)"
            continue
        row = match.iloc[0]
        hour_cells[bank] = (
            f"{common.format_hours(row['median_hours'])} h\n"
            f"(n={common.format_int(row['reply_n'])})"
        )
        template_cells[bank] = (
            f"{row['template_share_pct']:.1f}%\n"
            f"({common.format_int(row['template_match_n'])} of "
            f"{common.format_int(row['reply_n'])})"
        )
    rows.append(
        {
            "variable": "Median hours",
            "meaning": "Median hours from the complaint to the first stored reply. Not the mean.",
            **hour_cells,
        }
    )
    rows.append(
        {
            "variable": "Template share",
            "meaning": "First stored reply equals that operator's own most common reply. Participation pools its operators.",
            **template_cells,
        }
    )
    return pd.DataFrame(rows)


def draw(table: pd.DataFrame) -> Path:
    fig, ax = common.new_figure(figsize=(13.5, 8.2))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    columns = ["Variable", * [common.BANK_LABELS[bank] for bank in common.BANK_ORDER]]
    cell_text = [
        [row.variable, row.participation, row.private, row.public]
        for row in table.itertuples(index=False)
    ]
    grid = ax.table(
        cellText=cell_text,
        colLabels=columns,
        loc="upper center",
        cellLoc="left",
        colLoc="center",
        bbox=[0.0, 0.02, 1.0, 0.90],
    )
    grid.auto_set_font_size(False)
    grid.set_fontsize(8)
    for (r, c), cell in grid.get_celld().items():
        cell.set_edgecolor("#D0D0D0")
        cell.set_height(0.09)
        if r == 0:
            cell.set_text_props(weight="bold", color="white")
            cell.set_facecolor("#333333")
            continue
        if c == 0:
            cell.set_facecolor("#F7F7F7")
            cell.set_text_props(weight="bold")
        else:
            cell.set_facecolor("white")
    fig.suptitle(
        "Decision page for the three bank groups, 1 Jan–15 Dec 2026",
        fontsize=13,
    )
    common.add_method(
        fig,
        "Numbers are copied from the earlier tables. Complaints = row count. "
        "Pending = not removed and resolve_status_code 4, an open case, not a failure. "
        "Unresolved = not removed and code 3: the customer says it was not resolved. "
        "Resolved = not removed and code 1. "
        "Withdrawn = removed is true, its own state, not resolved. "
        "Other = code 2, or not removed and no code. "
        "Top product = Kredi Kartı, one term: Banka Kartı, Sağlam Kart, Maximum Kart, Worldcard, Nakit Avans, and POS are inside it; "
        "the percentage uses complaints that name a product. "
        "Top channel = the most common service tag as a percentage of text complaints. "
        "Median hours = median time from the complaint to the first reply, not the mean. "
        "Template share = the first reply equals that operator's own most common reply; participation pools its operators. "
        "İş Bankası reply cells are omitted because the file stores one reply.",
        y=-0.08,
    )
    return common.save_chart(fig, "step15_decision_page")


def main() -> None:
    table = build()
    common.write_table(table, "step15_decision_page.csv")
    chart = draw(table)
    lines = []
    for row in table.itertuples(index=False):
        lines.append(
            f"- {row.variable}: {common.BANK_LABELS['participation']} {row.participation.replace(chr(10), ' ')}; "
            f"{common.BANK_LABELS['private']} {row.private.replace(chr(10), ' ')}; "
            f"{common.BANK_LABELS['public']} {row.public.replace(chr(10), ' ')}. "
            f"{row.meaning}"
        )
    note = f"""
# Decision page

**Chart:** `{chart.relative_to(common.ROOT).as_posix()}`

## Question
What should each bank group see first: volume, each outcome, the leading product, the leading channel, and the reply facts?

## Parameters
- Figure size: 13.5 by 8.2 inches, 150 dpi, white background.
- One cell per bank group and variable. The cell is the percentage with the count, or the count, or the median hours.
- This page reads the saved tables of steps 3, 9, 11, and 12. It does not recode a row.

## Axes
The page is a table. Columns are the three bank groups. Rows are the variables defined below.

## Colors
The header is dark gray. Body cells are white. Outcome colors are not reused here, because each cell already names its variable.

## Filter
The filters are the ones already applied in the source tables. İş Bankası has one stored reply, so the two reply rows say omitted.

## Denominator
Complaints: all rows in the group. Outcomes: the group's own row count. Top product: complaints that name a product. Top channel: text rows. Replies: stored replies in that group.

## Statistic
Count, within-group percentage, or median hours. No mean.

## Source columns
`bank_type`, `outcome`, `collection`, `brand_tags`, `company_reply`, `company_reply_dates`, and `datetime_created`, through the saved tables.

## How the result was obtained
{chr(10).join(lines)}

## Reading
Pending stays an open case. Withdrawn is not added to resolved. The reply rows do not invent an İş Bankası median.
"""
    common.write_note("step15_decision_page", note)
    print(f"saved {chart}")


if __name__ == "__main__":
    main()
