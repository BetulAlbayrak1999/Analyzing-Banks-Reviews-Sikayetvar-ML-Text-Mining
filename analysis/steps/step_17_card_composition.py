# -*- coding: utf-8 -*-
"""Step 17. Stored names inside the one product Kredi Kartı.

The bars are parts of that one product. They are not new topics.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
from step_11_top_product_topics import assign_topic

TOP_N = 6


def component_table(df: pd.DataFrame) -> pd.DataFrame:
    text = df.loc[df["has_text"]].copy()
    raw = text["collection"].astype(str).str.strip()
    folded = raw.map(common.fold_name)
    text["topic"] = folded.map(assign_topic)
    text["component"] = folded
    text["component_surface"] = raw
    card = text.loc[text["topic"].eq("kredi kartı")].copy()
    surfaces = (
        card.groupby("component")["component_surface"]
        .agg(lambda values: values.value_counts().index[0])
        .to_dict()
    )
    rows = []
    for bank in common.BANK_ORDER:
        subset = card.loc[card["bank_type"].eq(bank)]
        card_n = int(len(subset))
        counts = subset["component"].value_counts()
        for rank, (component, count) in enumerate(counts.head(TOP_N).items(), start=1):
            rows.append(
                {
                    "bank_type": bank,
                    "component": component,
                    "surface": surfaces[component],
                    "rank": rank,
                    "count": int(count),
                    "percentage": 100 * int(count) / card_n if card_n else 0,
                    "card_n": card_n,
                }
            )
    return pd.DataFrame(rows)


def draw(table: pd.DataFrame) -> Path:
    fig, axes = common.new_figure(1, 3)
    for ax, bank in zip(axes, common.BANK_ORDER):
        subset = table.loc[table["bank_type"].eq(bank)].sort_values("rank")
        card_n = int(subset["card_n"].iloc[0])
        labels = subset["surface"].tolist()
        heights = subset["count"].astype(int).tolist()
        positions = list(range(len(labels)))
        bars = ax.barh(positions, heights, color=common.BANK_COLORS[bank], height=0.7)
        ax.set_yticks(positions, labels)
        ax.invert_yaxis()
        ax.set_xlabel("Count inside Kredi Kartı")
        ax.set_xlim(0, max(heights) * 1.38)
        ax.set_title(
            f"{common.BANK_LABELS[bank]}\nParts of one product: Kredi Kartı\n"
            f"(card n={common.format_int(card_n)})"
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
        "Names stored inside Kredi Kartı. These bars are one product, not six topics.",
        fontsize=12,
    )
    common.add_method(
        fig,
        "Same rule as the product chart: Banka Kartı, Sağlam Kart, Maximum Kart, Worldcard, Platinum, "
        "Nakit Avans, Harcama İtirazı, card points, NFC, and POS are Kredi Kartı. "
        "Each bar is the count of that stored collection name inside this one product. "
        "The six largest names are drawn. The card total in the title is the denominator. "
        "Kazandıran Tarife is not a card name and is not in these bars.",
        y=-0.10,
    )
    return common.save_chart(fig, "step17_card_composition")


def main() -> None:
    df = common.load_complaints()
    common.require_outcome(df)
    table = component_table(df)
    products = pd.read_csv(common.TABLE_DIR / "step11_top_products.csv", encoding="utf-8")
    for bank in common.BANK_ORDER:
        card_n = int(table.loc[table["bank_type"].eq(bank), "card_n"].iloc[0])
        saved = products.loc[
            products["bank_type"].eq(bank) & products["surface"].eq("Kredi Kartı")
        ].iloc[0]
        if card_n != int(saved["count"]):
            raise SystemExit(
                f"{bank} card count {card_n} does not match step 11 ({int(saved['count'])})."
            )
    common.write_table(table, "step17_card_composition.csv")
    chart = draw(table)
    lines = []
    for bank in common.BANK_ORDER:
        subset = table.loc[table["bank_type"].eq(bank)].sort_values("rank")
        parts = [
            f"{row.surface} {common.format_int(row.count)}"
            for row in subset.itertuples(index=False)
        ]
        lines.append(
            f"- {common.BANK_LABELS[bank]} (Kredi Kartı n={common.format_int(subset['card_n'].iloc[0])}): "
            + "; ".join(parts)
            + "."
        )
    note = f"""
# Stored names inside Kredi Kartı

**Chart:** `{chart.relative_to(common.ROOT).as_posix()}`

## Question
Which stored collection names make up the single product Kredi Kartı in each bank group?

## Parameters
- Figure size: 12 by 7 inches, 150 dpi, white background.
- One panel per bank group. Six names, largest count at the top.
- The title gives the full Kredi Kartı count.

## Axes
- Y-axis: the collection name as stored, before it was counted under Kredi Kartı.
- X-axis: count of text complaints with that name. Not a percentage of all products.

## Colors
Each panel uses that bank group's color.
- Participation: #0072B2
- Private (İş Bankası): #E69F00
- Public (VakıfBank): #009E73

## Filter
Text rows whose collection name is mapped to Kredi Kartı by the step 11 rule.

## Denominator
The Kredi Kartı count in that bank group, shown in the panel title. The six bars are the largest parts and do not have to sum to that total.

## Statistic
Count.

## Source columns
`collection`, `has_text`, and `bank_type`.

## How the result was obtained
`assign_topic` from step 11 marks the card rows. The original collection spelling is kept as the bar label. The count is checked against the Kredi Kartı count in `step11_top_products.csv`.

## Reading
{chr(10).join(lines)}

A debit-card name on this chart is still part of Kredi Kartı. It is not a second product topic.
"""
    common.write_note("step17_card_composition", note)
    print(table.loc[table["rank"].eq(1), ["bank_type", "surface", "count", "card_n"]].to_string(index=False))
    print(f"saved {chart}")


if __name__ == "__main__":
    main()
