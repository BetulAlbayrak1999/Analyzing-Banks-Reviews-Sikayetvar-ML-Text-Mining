# -*- coding: utf-8 -*-
"""Step 11. The leading product term inside each bank type.

Brand names of one product are counted under that product's own term.
The label is always a term stored in the bank categories. No new phrase is added.
Blank names and $undefined are not topics, so they are left out of the denominator.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common

TOP_N = 6

# Kredi Kartı is the product term stored in the bank categories.
# Banka Kartı, card brands, and card operations are that same product.
# The chart does not invent a second card label.
LINE_LABELS = {
    "kredi kartı": "Kredi Kartı",
    "kredi": "Kredi",
    "hesap": "Hesap",
}
LINE_NAMES = {
    "kredi kartı": [
        "Kredi Kartı",
        "Banka Kartı",
        "Bankamatik Kartı",
        "Debit Kart",
        "Nakit Kart",
        "Ön Ödemeli Kart",
        "Sağlam Kart",
        "Tarım Kart",
        "Tohum Kart",
        "Sosyal Destek Kartı",
        "Sanal Kart",
        "Troy Kart",
        "Gold Kart",
        "Genç Kart",
        "Platinum",
        "Platinum Kart",
        "Black Kart",
        "Business Kart",
        "Business Card",
        "Express Card",
        "Ace Card",
        "Click Kart",
        "Like Card",
        "Kampüs Kart",
        "Fenerbahçe Kart",
        "Galatasaray Kart",
        "Worldcard",
        "Maximum",
        "Maximum Kart",
        "Maximum Genç Kart",
        "Maximiles Kart",
        "İlk İmza Kartı",
        "İhtiyaç Kart",
        "World Puan",
        "Maxipuan",
        "MaxiPuan",
        "Milplus",
        "Nakit Avans",
        "Taksitli Nakit Avans",
        "Harcama İtirazı",
        "Provizyon",
        "NFC",
        "Pos",
        "POS",
    ],
    "kredi": [
        "Kredi",
        "İhtiyaç Kredisi",
        "Konut Kredisi",
        "Araç Kredisi",
        "Taşıt Kredisi",
        "Bireysel Kredi",
        "Faizsiz Kredi",
        "Anında Kredi",
        "Tarım Kredisi",
        "Esnaf Kredisi",
        "Bayram Kredisi",
        "Borç Kapatma Kredisi",
        "Dijital Kredi",
        "Devlet Destekli Kredi",
        "Sarı Panjur Konut Kredisi",
    ],
    "hesap": [
        "Hesap",
        "Vadesiz Hesap",
        "Vadeli Hesap",
        "Katılım Hesabı",
        "Mevduat Hesabı",
        "Mevduat",
        "Birikim Hesabı",
        "Arı Hesabı",
        "Banka Hesabı",
        "Maaş Hesabı",
    ],
}


def _line_lookup() -> dict[str, str]:
    lookup = {}
    for line, names in LINE_NAMES.items():
        for surface in names:
            folded = common.fold_name(surface)
            if folded in lookup and lookup[folded] != line:
                raise SystemExit(f"{surface} is in both {lookup[folded]} and {line}.")
            lookup[folded] = line
    return lookup


LINE_LOOKUP = _line_lookup()
NOT_A_CARD = {"sim kart bloke"}


def assign_topic(folded: str) -> str:
    """Count every card name under Kredi Kartı. Leave every other stored term as it is."""
    if folded in ("", "$undefined"):
        return ""
    if folded in LINE_LOOKUP:
        return LINE_LOOKUP[folded]
    if folded not in NOT_A_CARD and folded.endswith((" kart", " kartı", " card", " cards")):
        return "kredi kartı"
    return folded


def topic_surface(topic: str, raw_surface: str) -> str:
    return LINE_LABELS.get(topic, raw_surface)


def named_products(df: pd.DataFrame) -> pd.DataFrame:
    text = df.loc[df["has_text"]].copy()
    raw = text["collection"].astype(str).str.strip()
    folded = raw.map(common.fold_name)
    text["topic"] = folded.map(assign_topic)
    text["surface"] = [
        topic_surface(topic, surface)
        for topic, surface in zip(text["topic"], raw)
    ]
    return text


def surface_lookup(named: pd.DataFrame) -> dict[str, str]:
    rows = named.loc[named["topic"].ne(""), ["topic", "surface"]]
    labels = {}
    for topic, group in rows.groupby("topic"):
        if topic in LINE_LABELS:
            labels[topic] = LINE_LABELS[topic]
        else:
            labels[topic] = group["surface"].value_counts().index[0]
    return labels


def ranking(named: pd.DataFrame) -> pd.DataFrame:
    surfaces = surface_lookup(named)
    rows = []
    for bank in common.BANK_ORDER:
        subset = named.loc[named["bank_type"].eq(bank)]
        text_n = int(len(subset))
        labeled = subset.loc[subset["topic"].ne("")]
        named_n = int(len(labeled))
        counts = labeled["topic"].value_counts()
        for rank, (topic, count) in enumerate(counts.head(TOP_N).items(), start=1):
            rows.append(
                {
                    "bank_type": bank,
                    "topic": topic,
                    "surface": surfaces[topic],
                    "rank": rank,
                    "count": int(count),
                    "percentage": 100 * int(count) / named_n if named_n else 0,
                    "named_n": named_n,
                    "text_n": text_n,
                }
            )
    return pd.DataFrame(rows)


def draw(table: pd.DataFrame) -> Path:
    fig, axes = common.new_figure(1, 3)
    for ax, bank in zip(axes, common.BANK_ORDER):
        subset = table.loc[table["bank_type"].eq(bank)].sort_values("rank")
        named_n = int(subset["named_n"].iloc[0])
        text_n = int(subset["text_n"].iloc[0])
        labels = subset["surface"].tolist()
        heights = subset["percentage"].tolist()
        counts = subset["count"].astype(int).tolist()
        positions = list(range(len(labels)))
        bars = ax.barh(
            positions,
            heights,
            color=common.BANK_COLORS[bank],
            height=0.7,
        )
        ax.set_yticks(positions, labels)
        ax.invert_yaxis()
        ax.set_xlabel("Percentage of complaints that name a product")
        ax.set_xlim(0, max(heights) * 1.45)
        top = subset.loc[subset["rank"].eq(1)].iloc[0]
        ax.set_title(
            f"{common.BANK_LABELS[bank]}\nTop product: {top['surface']}\n"
            f"(named n={common.format_int(named_n)} of {common.format_int(text_n)} text rows)"
        )
        for bar, height, count in zip(bars, heights, counts):
            ax.text(
                height,
                bar.get_y() + bar.get_height() / 2,
                f"  {height:.1f}% ({common.format_int(count)})",
                va="center",
                ha="left",
                fontsize=8,
            )
        common.style_axis(ax, ygrid=False)
        ax.xaxis.grid(True, linestyle="--", linewidth=0.5, color="#D0D0D0")
    fig.suptitle(
        "Leading product term stored on the complaint card",
        fontsize=12,
    )
    common.add_method(
        fig,
        "One product term from the bank categories: Kredi Kartı. "
        "Banka Kartı, Sağlam Kart, Maximum Kart, Worldcard, Nakit Avans, and POS are the same product and are counted in Kredi Kartı. "
        "İhtiyaç Kredisi is Kredi. Vadesiz Hesap is Hesap. "
        "Para Yatırma, EFT, Maaş, Ek Hesap, and Kazandıran Tarife keep their own terms. "
        "Blank names are not in the denominator.",
    )
    return common.save_chart(fig, "step11_top_product_topics")


def main() -> None:
    df = common.load_complaints()
    common.require_outcome(df)
    table = ranking(named_products(df))
    common.write_table(table, "step11_top_products.csv")
    chart = draw(table)
    lines = []
    for bank in common.BANK_ORDER:
        subset = table.loc[table["bank_type"].eq(bank)].sort_values("rank")
        top = subset.iloc[0]
        lines.append(
            f"- {common.BANK_LABELS[bank]}: {top['surface']} is first, "
            f"{top['percentage']:.1f}% ({common.format_int(top['count'])} of "
            f"{common.format_int(top['named_n'])} complaints that name a product)."
        )
    note = f"""
# Top product topic by bank type

**Chart:** `{chart.relative_to(common.ROOT).as_posix()}`

## Question
Which product term is the most common complaint topic inside each bank type?

## Parameters
- Figure size: 12 by 7 inches, 150 dpi, white background.
- One panel per bank type. The bars are the six largest product terms, longest bar at the top.
- The panel title names the top product and the number of complaints that have a product name.
- Method on the chart: a brand is counted under the product term already used for that product. No new label is added.

## Axes
- Y-axis: product term from the bank categories. Every card name and card operation is Kredi Kartı.
- X-axis: percentage of complaints that name a product, inside that bank type.

## Colors
Each panel uses that bank type's color.
- Participation: #0072B2
- Private (İş Bankası): #E69F00
- Public (VakıfBank): #009E73

## Filter
Rows with text. A row counts only when `collection` is a real product name. Blank and `$undefined` are excluded.

## Denominator
Complaints in that bank type that name a product. The title also shows how many text rows that is, out of all text rows.

## Statistic
Percentage and count. The rank is the order of those counts.

## Source columns
`collection`, `has_text`, and `bank_type`. The complaint text is not searched. The label is a term that already appears in `collection`.

## How the result was obtained
Each collection name is folded. Banka Kartı, Sağlam Kart, Maximum Kart, Worldcard, Platinum, Nakit Avans, Harcama İtirazı, card points, NFC, and POS are counted as Kredi Kartı, because they are the same card product. A leftover name that is itself a card is also Kredi Kartı. Sim Kart Bloke is not a card. Loan names such as İhtiyaç Kredisi are Kredi. Account names such as Vadesiz Hesap are Hesap. Para Yatırma, Para Çekme, EFT, Havale, FAST, Maaş, Ek Hesap, and Kazandıran Tarife keep the term stored on the card. The six largest counts in each bank type are drawn.

## Reading
{chr(10).join(lines)}

There is one card bar, Kredi Kartı. A debit-card name is not a second topic, and a card operation is not a second topic. Blank names are a data gap, not a product of their own.
"""
    common.write_note("step11_top_product_topics", note)
    print(table.loc[table["rank"].eq(1), ["bank_type", "surface", "percentage", "count", "named_n"]].to_string(index=False))
    print(f"saved {chart}")


if __name__ == "__main__":
    main()
