# -*- coding: utf-8 -*-
"""Step 12. The complaint channel members attach most often, by bank type.

Tags for the same service channel are one theme. A complaint can carry more
than one channel, so it can count in more than one bar. It counts once inside
a channel even when it carries several tags for that channel.
"""

from __future__ import annotations

import sys
from pathlib import Path

import re

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common

TOP_N = 5

THEME_LABELS = {
    "musteri_hizmetleri": "Müşteri hizmetleri",
    "mobil": "Mobil bankacılık",
    "sube": "Şube",
    "telefon": "Telefon",
    "atm": "ATM",
    "internet": "İnternet bankacılığı",
    "genel": "Genel müdürlük",
}
THEME_NAMES = {
    "musteri_hizmetleri": [
        "müşteri hizmetleri",
        "müşteri temsilcisi",
        "çağrı merkezi",
        "canlı destek",
    ],
    "mobil": ["mobil bankacılık", "mobil uygulama", "mobil", "mobil şube", "işcep"],
    "sube": ["şube"],
    "telefon": ["telefon"],
    "atm": ["atm", "bankamatik"],
    "internet": ["internet bankacılığı", "internet şubesi", "dijital bankacılık"],
    "genel": ["genel müdürlük"],
}
# These tags are not a service a bank staffs, so they are not ranked.
VAGUE_TAGS = {
    "müşteri",
    "iletişim",
    "kampanya",
    "müşteri numarası",
    "iletişim numarası",
}
HAS_LETTER = re.compile(r"[a-zçğıöşü]")


def theme_lookup() -> dict[str, str]:
    lookup = {}
    for theme, names in THEME_NAMES.items():
        for surface in names:
            folded = common.fold_name(surface)
            lookup[folded] = theme
    return lookup


THEME_LOOKUP = theme_lookup()


def theme_table(df: pd.DataFrame) -> pd.DataFrame:
    text = df.loc[df["has_text"], ["bank_type", "brand_tags"]].copy()
    token_rows = []
    surfaces: dict[str, str] = {}
    for bank, tags in zip(text["bank_type"], text["brand_tags"]):
        seen = set()
        for token in str(tags).split("|"):
            surface = " ".join(token.strip().split())
            folded = common.fold_name(surface)
            if not folded or folded in VAGUE_TAGS or not HAS_LETTER.search(folded):
                continue
            theme = THEME_LOOKUP.get(folded, folded)
            if theme in seen:
                continue
            seen.add(theme)
            surfaces.setdefault(theme, THEME_LABELS.get(theme, surface))
            token_rows.append({"bank_type": bank, "theme": theme})
    tokens = pd.DataFrame(token_rows)
    rows = []
    for bank in common.BANK_ORDER:
        text_n = int(text["bank_type"].eq(bank).sum())
        counts = tokens.loc[tokens["bank_type"].eq(bank), "theme"].value_counts()
        for rank, (theme, count) in enumerate(counts.head(TOP_N).items(), start=1):
            rows.append(
                {
                    "bank_type": bank,
                    "theme": theme,
                    "surface": surfaces[theme],
                    "rank": rank,
                    "count": int(count),
                    "percentage": 100 * int(count) / text_n if text_n else 0,
                    "text_n": text_n,
                }
            )
    return pd.DataFrame(rows)


def draw(table: pd.DataFrame) -> Path:
    fig, axes = common.new_figure(1, 3)
    for ax, bank in zip(axes, common.BANK_ORDER):
        subset = table.loc[table["bank_type"].eq(bank)].sort_values("rank")
        text_n = int(subset["text_n"].iloc[0])
        labels = subset["surface"].tolist()
        heights = subset["percentage"].tolist()
        counts = subset["count"].astype(int).tolist()
        positions = list(range(len(labels)))
        bars = ax.barh(positions, heights, color=common.BANK_COLORS[bank], height=0.7)
        ax.set_yticks(positions, labels)
        ax.invert_yaxis()
        ax.set_xlabel("Percentage of text complaints")
        ax.set_xlim(0, max(heights) * 1.55)
        top = subset.loc[subset["rank"].eq(1)].iloc[0]
        ax.set_title(
            f"{common.BANK_LABELS[bank]}\nTop theme: {top['surface']}\n"
            f"(text n={common.format_int(text_n)})"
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
        "Service channel on the complaint, after tags for the same channel are one theme",
        fontsize=12,
    )
    common.add_method(
        fig,
        "Exact match on the brand tag, then one channel. "
        "Müşteri hizmetleri includes the representative, the call center, and live support. "
        "Mobil bankacılık includes the mobile app. "
        "Vague tags (müşteri, iletişim, kampanya) and a tag that is only a number are left out. "
        "One complaint can carry more than one channel, so the bars are not a 100% total. "
        "Inside one channel it is counted once.",
    )
    return common.save_chart(fig, "step12_complaint_themes")


def main() -> None:
    df = common.load_complaints()
    common.require_outcome(df)
    table = theme_table(df)
    common.write_table(table, "step12_complaint_themes.csv")
    chart = draw(table)
    lines = []
    for bank in common.BANK_ORDER:
        top = table.loc[table["bank_type"].eq(bank) & table["rank"].eq(1)].iloc[0]
        lines.append(
            f"- {common.BANK_LABELS[bank]}: {top['surface']} is first, "
            f"{top['percentage']:.1f}% ({common.format_int(top['count'])} of "
            f"{common.format_int(top['text_n'])} text complaints)."
        )
    note = f"""
# Top complaint theme by bank type

**Chart:** `{chart.relative_to(common.ROOT).as_posix()}`

## Question
Which theme do members attach most often to complaints in each bank type?

## Parameters
- Figure size: 12 by 7 inches, 150 dpi, white background.
- One panel per bank type. The five most common themes are shown, longest bar at the top.
- The panel title names the top theme and the text-row count.

## Axes
- Y-axis: service channel. Tags for the same channel are one bar.
- X-axis: percentage of text complaints in that bank type.

## Colors
Each panel uses that bank type's color.
- Participation: #0072B2
- Private (İş Bankası): #E69F00
- Public (VakıfBank): #009E73

## Filter
Rows with text. Tags for the same channel count once on a complaint. Vague tags (müşteri, iletişim, kampanya) and tags that are only a number are not a channel and are not ranked.

## Denominator
All text rows in the bank type, including rows with no theme tag.

## Statistic
Percentage of text complaints that carry the theme, with the count on the bar.

## Source columns
`brand_tags`, split on `|`, plus `has_text` and `bank_type`. This is the tag the member attached. It is not a reading of the complaint wording, and it is not the product name in `collection`.

## How the result was obtained
Each brand tag is folded, then assigned to a channel by an exact dictionary. Müşteri hizmetleri, müşteri temsilcisi, and çağrı merkezi are one theme. Mobil bankacılık, mobil uygulama, mobil, and mobil şube are one theme. ATM and bankamatik are one theme. İnternet bankacılığı and internet şubesi are one theme. Şube and telefon stay their own channels. A tag with no channel stays itself. The five largest counts in each bank type are drawn.

## Reading
{chr(10).join(lines)}

Participation and VakıfBank complaints are most often tagged as customer service. İş Bankası complaints are most often tagged as the branch. A complaint can sit in more than one of these bars.
"""
    common.write_note("step12_complaint_themes", note)
    print(table.loc[table["rank"].eq(1), ["bank_type", "surface", "percentage", "count", "text_n"]].to_string(index=False))
    print(f"saved {chart}")


if __name__ == "__main__":
    main()
