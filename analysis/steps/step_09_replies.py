# -*- coding: utf-8 -*-
"""Step 9. Reply templates and median hours to the first reply.

İş Bankası is left off the chart: the file stores one reply.
Participation stays one group. A reply matches the modal text of its own operator,
and the participation share uses all participation replies together.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common

CHART_BANKS = ["participation", "public"]


def normalize_reply(text: str) -> str:
    first = str(text).split("|||", 1)[0]
    return " ".join(first.split())


def earliest_reply(value: str) -> pd.Timestamp:
    parts = [part.strip() for part in str(value).split("|") if part.strip()]
    parsed = pd.to_datetime(parts, utc=True, errors="coerce")
    parsed = pd.DatetimeIndex(parsed).dropna()
    if len(parsed) == 0:
        return pd.NaT
    return parsed.min()


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    private_replies = int(
        (
            df["bank_type"].eq("private")
            & df["company_reply"].astype(str).str.strip().ne("")
        ).sum()
    )
    if private_replies != 1:
        raise SystemExit(
            f"Expected İş Bankası to have one stored reply, found {private_replies}."
        )
    work = df.loc[df["bank_type"].isin(CHART_BANKS)].copy()
    work = work.loc[work["company_reply"].astype(str).str.strip().ne("")].copy()
    work["first_text"] = work["company_reply"].map(normalize_reply)
    work["created"] = pd.to_datetime(work["datetime_created"], utc=True, errors="coerce")
    work["first_reply_at"] = work["company_reply_dates"].map(earliest_reply)
    work["hours"] = (
        work["first_reply_at"] - work["created"]
    ).dt.total_seconds() / 3600
    templates = {}
    for operator, subset in work.groupby("operator", sort=False):
        templates[operator] = subset["first_text"].value_counts().index[0]
    work["template_text"] = work["operator"].map(templates)
    work["template_match"] = work["first_text"].eq(work["template_text"])
    return work


def summarize(work: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    operator_rows = []
    for operator, subset in work.groupby("operator", sort=False):
        hours = subset["hours"].dropna()
        operator_rows.append(
            {
                "operator": operator,
                "bank_type": subset["bank_type"].iloc[0],
                "reply_n": int(len(subset)),
                "template_match_n": int(subset["template_match"].sum()),
                "template_share_pct": 100 * float(subset["template_match"].sum()) / len(subset),
                "median_hours": float(hours.median()),
                "negative_hour_n": int((hours < 0).sum()),
                "template_text": subset["template_text"].iloc[0],
            }
        )
    operators = pd.DataFrame(operator_rows)
    group_rows = []
    for bank in CHART_BANKS:
        subset = work.loc[work["bank_type"].eq(bank)]
        hours = subset["hours"].dropna()
        hours_positive = hours.loc[hours >= 0]
        group_rows.append(
            {
                "bank_type": bank,
                "reply_n": int(len(subset)),
                "template_match_n": int(subset["template_match"].sum()),
                "template_share_pct": 100 * float(subset["template_match"].sum()) / len(subset),
                "median_hours": float(hours.median()),
                "median_hours_excluding_negative": float(hours_positive.median()),
                "negative_hour_n": int((hours < 0).sum()),
                "unparsed_hour_n": int(subset["hours"].isna().sum()),
            }
        )
    return pd.DataFrame(group_rows), operators


def draw(groups: pd.DataFrame) -> Path:
    fig, axes = common.new_figure(1, 2)
    ax_share, ax_hours = axes
    x = np.arange(len(CHART_BANKS))
    colors = [common.BANK_COLORS[bank] for bank in CHART_BANKS]
    labels = [common.BANK_LABELS[bank] for bank in CHART_BANKS]
    shares = [
        float(groups.loc[groups["bank_type"].eq(bank), "template_share_pct"].iloc[0])
        for bank in CHART_BANKS
    ]
    match_n = [
        int(groups.loc[groups["bank_type"].eq(bank), "template_match_n"].iloc[0])
        for bank in CHART_BANKS
    ]
    reply_n = [
        int(groups.loc[groups["bank_type"].eq(bank), "reply_n"].iloc[0])
        for bank in CHART_BANKS
    ]
    hours = [
        float(groups.loc[groups["bank_type"].eq(bank), "median_hours"].iloc[0])
        for bank in CHART_BANKS
    ]
    share_bars = ax_share.bar(x, shares, color=colors, width=0.62)
    for bar, share, matches, replies in zip(share_bars, shares, match_n, reply_n):
        ax_share.text(
            bar.get_x() + bar.get_width() / 2,
            share,
            f"{share:.1f}%\n({common.format_int(matches)} of {common.format_int(replies)})",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax_share.set_xticks(x, labels)
    ax_share.set_ylabel("Percentage of replies")
    ax_share.set_xlabel("Bank type")
    ax_share.set_ylim(0, 110)
    ax_share.set_title("Share matching the bank's dominant template")
    common.style_axis(ax_share)

    hour_bars = ax_hours.bar(x, hours, color=colors, width=0.62)
    for bar, hour, replies in zip(hour_bars, hours, reply_n):
        ax_hours.text(
            bar.get_x() + bar.get_width() / 2,
            hour,
            f"{common.format_hours(hour)} h\n(n={common.format_int(replies)})",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax_hours.set_xticks(x, labels)
    ax_hours.set_ylabel("Median hours")
    ax_hours.set_xlabel("Bank type")
    ax_hours.set_ylim(0, max(hours) * 1.25 if max(hours) else 1)
    ax_hours.set_title("Median hours from complaint to first reply")
    common.style_axis(ax_hours)
    fig.suptitle(
        "Replies: participation and VakıfBank. İş Bankası is omitted.",
        fontsize=13,
    )
    common.add_method(
        fig,
        "A reply matches when its first stored text equals that operator's most common reply. "
        "The time is the median hours from the complaint to the first reply, not the mean.",
    )
    return common.save_chart(fig, "step09_replies")


def main() -> None:
    df = common.load_complaints()
    common.require_outcome(df)
    work = prepare(df)
    groups, operators = summarize(work)
    common.write_table(groups, "step09_replies.csv")
    common.write_table(
        operators[
            [
                "operator",
                "bank_type",
                "reply_n",
                "template_match_n",
                "template_share_pct",
                "median_hours",
                "negative_hour_n",
                "template_text",
            ]
        ],
        "step09_templates.csv",
    )
    chart = draw(groups)

    quotes = []
    for _, row in operators.iterrows():
        quotes.append(
            f"### {row['operator']}\n\n"
            f"Replies: {common.format_int(row['reply_n'])}. "
            f"Matches: {common.format_int(row['template_match_n'])} "
            f"({row['template_share_pct']:.1f}%). "
            f"Within-operator median hours: {common.format_hours(row['median_hours'])}.\n\n"
            f"> {row['template_text']}\n"
        )
    group_bits = []
    for bank in CHART_BANKS:
        row = groups.loc[groups["bank_type"].eq(bank)].iloc[0]
        same = abs(row["median_hours"] - row["median_hours_excluding_negative"]) < 1e-9
        negative = (
            f" {common.format_int(row['negative_hour_n'])} replies have a timestamp "
            f"before the complaint timestamp."
        )
        if same:
            negative += " Leaving them out does not change the median."
        else:
            negative += (
                f" Leaving them out, the median is "
                f"{common.format_hours(row['median_hours_excluding_negative'])} hours."
            )
        group_bits.append(
            f"- {common.BANK_LABELS[bank]}: template share {row['template_share_pct']:.1f}% "
            f"({common.format_int(row['template_match_n'])} of {common.format_int(row['reply_n'])} replies). "
            f"Median hours {common.format_hours(row['median_hours'])} "
            f"(n={common.format_int(row['reply_n'])}).{negative}"
        )
    note = f"""
# Reply templates and time to the first reply

**Chart:** `{chart.relative_to(common.ROOT).as_posix()}`

## Question
Among stored bank replies, what share is the bank's dominant template, and what is the median number of hours from the complaint timestamp to the first reply?

## Parameters
- Figure size: 12 by 7 inches, 150 dpi, white background.
- Two panels, with two bars in each. The left panel is the template share. The right panel is the median hours.
- Each bar is labeled with the reply count.
- İş Bankası is not drawn. The private file has one stored reply.
- No mean line is drawn. The hours panel is the median.

## Axes
- X-axis: bank type (participation and VakıfBank).
- Left y-axis: percentage of replies.
- Right y-axis: median hours from the complaint timestamp to the first reply.

## Colors
- Participation: #0072B2
- Public (VakıfBank): #009E73

## Filter
Participation and VakıfBank rows with a non-empty `company_reply`. İş Bankası is excluded after checking that it has one stored reply.

## Denominator
Replies, not all complaints. The participation denominator is every participation reply together, so Kuveyt Türk contributes more replies than Türkiye Finans or Albaraka Türk.

## Statistic
Template share: a reply matches when its first stored reply text equals the modal first-reply text of its own operator. The participation percentage is the volume-weighted share of those matches. Hours: the median of (earliest `company_reply_dates` timestamp minus `datetime_created`), in hours.

## Source columns
`company_reply`, `company_reply_dates`, `datetime_created`, `operator`, and `bank_type`. The first stored reply is the text before `|||`, with whitespace collapsed. The first reply time is the earliest parsed timestamp in `company_reply_dates`.

## How the result was obtained
The dominant template is defined inside each operator because the three participation banks do not use one common sentence. The chart still has one participation bar: matches and hours are pooled across Kuveyt Türk, Türkiye Finans, and Albaraka Türk. The template text counted as dominant is quoted below.

## Reading
{chr(10).join(group_bits)}

VakıfBank's median gap is a fraction of an hour, so the stored reply is timestamped at nearly the same moment as the complaint. The participation median is many hours. That comparison uses the median because the hour distribution is skewed.

The within-operator template shares sit inside the one participation figure. They are not separate comparison groups.

{chr(10).join(quotes)}
"""
    common.write_note("step09_replies", note)
    print(groups.to_string(index=False))
    print(f"saved {chart}")


if __name__ == "__main__":
    main()
