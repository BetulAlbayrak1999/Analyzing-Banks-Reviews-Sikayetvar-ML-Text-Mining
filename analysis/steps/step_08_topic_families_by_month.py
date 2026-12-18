# -*- coding: utf-8 -*-
"""Step 8. Topic-family shares by bank type and month.

The denominator is the text rows in that bank-month. December is partial.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
from step_07_topic_families import match_families, row_names


def monthly_table(matched: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for bank in common.BANK_ORDER:
        for month in common.MONTHS:
            subset = matched.loc[
                matched["bank_type"].eq(bank) & matched["year_month"].eq(month)
            ]
            denom = int(len(subset))
            named = 0
            if denom:
                for collection, listing, tags in zip(
                    subset["collection"], subset["source_listing"], subset["brand_tags"]
                ):
                    if row_names(collection, listing, tags):
                        named += 1
            for family in common.FAMILY_ORDER:
                count = int(subset[family].sum()) if denom else 0
                rows.append(
                    {
                        "bank_type": bank,
                        "year_month": month,
                        "family": family,
                        "count": count,
                        "percentage": 100 * count / denom if denom else np.nan,
                        "text_n": denom,
                        "rows_with_any_name": named,
                        "december_partial": month == "2026-12",
                    }
                )
    return pd.DataFrame(rows)


def draw(monthly: pd.DataFrame) -> Path:
    fig, axes = common.new_figure(2, 2, figsize=(12, 7))
    text_n = (
        monthly.loc[monthly["family"].eq(common.FAMILY_ORDER[0])]
        .groupby("bank_type")["text_n"]
        .sum()
        .astype(int)
        .to_dict()
    )
    max_pct = float(monthly["percentage"].max())
    for ax, family in zip(axes.ravel(), common.FAMILY_ORDER):
        subset = monthly.loc[monthly["family"].eq(family)]
        for bank in common.BANK_ORDER:
            series = subset.loc[subset["bank_type"].eq(bank)].set_index("year_month")
            y = []
            for month in common.MONTHS:
                if int(series.loc[month, "rows_with_any_name"]) == 0:
                    y.append(np.nan)
                else:
                    y.append(float(series.loc[month, "percentage"]))
            ax.plot(
                range(12),
                y,
                color=common.BANK_COLORS[bank],
                marker="o",
                markersize=3.2,
                linewidth=1.4,
                label=(
                    f"{common.BANK_LABELS[bank]} "
                    f"(text n={common.format_int(text_n[bank])})"
                ),
            )
        common.mark_partial_december(ax)
        ax.set_xlim(-0.4, 11.4)
        ax.set_ylim(0, max(100, max_pct * 1.08))
        ax.set_title(common.FAMILY_LABELS[family])
        ax.set_ylabel("Percentage of text rows")
        ax.set_xlabel("Month (* = 1–15 Dec; a break = no stored name)")
        ax.set_xticks(range(12), common.month_tick_labels(), rotation=45, ha="right")
        common.style_axis(ax)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle(
        "Topic-family shares by month. Lines join months; they are not a fitted slope.",
        fontsize=12,
    )
    common.add_method(
        fig,
        "Same exact-name dictionary as the family chart. Each point is the percentage of that bank-month's text rows. "
        "A break means the name field is empty. December is 1–15 December.",
        y=-0.14,
    )
    return common.save_chart(fig, "step08_topic_families_by_month")


def endpoint(monthly: pd.DataFrame, bank: str, family: str, month: str) -> str:
    row = monthly.loc[
        monthly["bank_type"].eq(bank)
        & monthly["family"].eq(family)
        & monthly["year_month"].eq(month)
    ].iloc[0]
    return (
        f"{row['percentage']:.1f}% "
        f"({common.format_int(row['count'])} of {common.format_int(row['text_n'])})"
    )


def main() -> None:
    if not common.MAP_PATH.exists():
        raise SystemExit(
            "Missing the topic-family map. Run analysis/steps/step_07_topic_families.py first."
        )
    df = common.load_complaints()
    common.require_outcome(df)
    mapped = pd.read_csv(common.MAP_PATH, dtype=str, keep_default_na=False, encoding="utf-8")
    lookup = dict(zip(mapped["name"], mapped["family"]))
    text = df.loc[df["has_text"]].copy()
    matched = match_families(text, lookup)
    monthly = monthly_table(matched)
    if monthly["text_n"].eq(0).any():
        raise SystemExit("A bank-month has no text rows.")
    common.write_table(monthly, "step08_family_by_month.csv")
    coverage = (
        monthly.loc[monthly["family"].eq(common.FAMILY_ORDER[0]),
                    ["bank_type", "year_month", "text_n", "rows_with_any_name"]]
        .copy()
    )
    common.write_table(coverage, "step08_name_field_coverage.csv")
    chart = draw(monthly)

    def rank_sentence(family: str, month: str, month_name: str) -> str:
        ranked = []
        for bank in common.BANK_ORDER:
            row = monthly.loc[
                monthly["bank_type"].eq(bank)
                & monthly["family"].eq(family)
                & monthly["year_month"].eq(month)
            ].iloc[0]
            ranked.append((float(row["percentage"]), bank, row))
        ranked.sort(key=lambda item: item[0], reverse=True)
        high_pct, high_bank, high_row = ranked[0]
        low_pct, low_bank, low_row = ranked[-1]
        return (
            f"In {month_name}, {common.FAMILY_LABELS[family]} is highest for "
            f"{common.BANK_LABELS[high_bank]} at {high_pct:.1f}% "
            f"({common.format_int(high_row['count'])} of {common.format_int(high_row['text_n'])}) "
            f"and lowest for {common.BANK_LABELS[low_bank]} at {low_pct:.1f}% "
            f"({common.format_int(low_row['count'])} of {common.format_int(low_row['text_n'])})."
        )

    sentences = []
    for family in common.FAMILY_ORDER:
        sentences.append(
            f"- {common.FAMILY_LABELS[family]}, January: "
            f"participation {endpoint(monthly, 'participation', family, '2026-01')}; "
            f"İş Bankası {endpoint(monthly, 'private', family, '2026-01')}; "
            f"VakıfBank {endpoint(monthly, 'public', family, '2026-01')}. "
            f"November: participation {endpoint(monthly, 'participation', family, '2026-11')}; "
            f"İş Bankası {endpoint(monthly, 'private', family, '2026-11')}; "
            f"VakıfBank {endpoint(monthly, 'public', family, '2026-11')}. "
            f"{rank_sentence(family, '2026-01', 'January')}"
        )
    note = f"""
# Topic families by month

**Chart:** `{chart.relative_to(common.ROOT).as_posix()}`

## Question
Does each family's share of text complaints move across the year in the same way for the three bank types?

## Parameters
- Figure size: 12 by 7 inches, 150 dpi, white background.
- One line chart per family. One line per bank type.
- The line joins the monthly percentages. It is not a fitted slope, and month is not treated as a numeric score.
- `2026-12*` is shaded and starred. December is 1–15 December only.
- The line breaks in a bank-month where no text row has a collection name, a brand tag, or a `kategori:` listing. The saved table still records a match rate of 0% there. The chart omits the point so the empty field is not read as a measured disappearance of the family.
- The legend n is the bank type's text rows over the whole window.

## Axes
- X-axis: `year_month`.
- Y-axis: percentage of text rows in that bank type in that month.

## Colors
The series is the bank type.
- Participation: #0072B2
- Private (İş Bankası): #E69F00
- Public (VakıfBank): #009E73

## Filter
Rows with `has_text`. The same name dictionary as step 7. A complaint is counted in every family it matches, so the four panels are not shares of a single partition.

## Denominator
Text rows in that bank type and that month.

## Statistic
Percentage of that bank-month's text rows.

## Source columns
`bank_type`, `year_month`, `has_text`, and the family flags built from `collection`, `source_listing`, and `brand_tags` with `data/analysis/topic_family_map.csv`.

## How the result was obtained
For each bank type and month, the family count among text rows is divided by the number of text rows in that bank-month. The dictionary is not refit. No numeric trend is estimated.

## Reading
The late-year breaks are empty name fields. Participation text rows have no collection name, no brand tag, and no listing category in September, October, November, and December. İş Bankası text rows are in the same position in October, November, and December; September still has listing categories, so that month stays on the chart. VakıfBank collection names continue through December. VakıfBank brand tags are blank from September, so the service-channel line, which is carried by those tags, falls while card, loan, and account names in `collection` remain.

January is the cross-section in which all three groups have stored names. November is not used as a like-for-like comparison: participation and İş Bankası have nothing to match in that month. December is a partial month on top of that gap. The sentences below give January in full and November only to show the blank-field result.

{chr(10).join(sentences)}

The January ranking uses months in which the name fields are filled. The November figures for participation and İş Bankası are match rates against blank fields, so they are not read as a change in the complaint mix. A complaint can sit in more than one panel. December remains a partial month.
"""
    common.write_note("step08_topic_families_by_month", note)
    print(f"saved {chart}")


if __name__ == "__main__":
    main()
