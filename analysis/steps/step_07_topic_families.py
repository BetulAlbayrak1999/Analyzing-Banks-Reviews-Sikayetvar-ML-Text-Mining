# -*- coding: utf-8 -*-
"""Step 7. Map product and category names into four shared families.

A complaint can match more than one family and is counted in each match.
The complaint text itself is not searched.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common

# Exact surface names. Matching uses the same case fold as the data fields.
FAMILY_NAMES = {
    "card_and_fees": [
        "Kredi Kartı",
        "Banka Kartı",
        "Bankamatik Kartı",
        "Debit Kart",
        "Sanal Kart",
        "Troy Kart",
        "Nakit Kart",
        "Ön Ödemeli Kart",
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
        "Tarım Kart",
        "Sosyal Destek Kartı",
        "Kampüs Kart",
        "Fenerbahçe Kart",
        "Galatasaray Kart",
        "Worldcard",
        "Maximum",
        "Maximum Kart",
        "Maximum Genç Kart",
        "Maximiles Kart",
        "Sağlam Kart",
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
        "Kazandıran Tarife",
    ],
    "loan": [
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
        "Ek Hesap",
        "Borç Yapılandırma",
    ],
    "service_channel": [
        "müşteri hizmetleri",
        "müşteri temsilcisi",
        "çağrı merkezi",
        "şube",
        "atm",
        "bankamatik",
        "mobil bankacılık",
        "mobil uygulama",
        "mobil",
        "mobil şube",
        "telefon",
        "internet bankacılığı",
        "internet şubesi",
        "dijital bankacılık",
        "canlı destek",
        "Mobil Bankacılık",
        "ATM",
        "İşCep",
        "İnternet Bankacılığı",
        "Şifre",
        "Şifre Alma",
        "Numara Güncelleme",
        "Bilgi Güncelleme",
        "Adres Güncelleme",
        "Telefon Numarası Güncelleme",
        "Sim Kart Bloke",
        "Operatör Değişikliği",
        "Kurye",
        "Bankamatik",
    ],
    "account_movement": [
        "Hesap",
        "Para Yatırma",
        "Para Çekme",
        "EFT",
        "Havale",
        "FAST",
        "Fast",
        "Virman",
        "Swift",
        "MoneyGram",
        "Hesap Açma",
        "Vadesiz Hesap",
        "Vadeli Hesap",
        "Katılım Hesabı",
        "Mevduat Hesabı",
        "Mevduat",
        "Birikim Hesabı",
        "Yatırım Hesabı",
        "Arı Hesabı",
        "Banka Hesabı",
        "Maaş Hesabı",
        "Maaş",
        "Emekli Maaşı",
        "Maaş Müşterisi",
    ],
}

RULE_NOTES = {
    "Kazandıran Tarife": "VakıfBank fee tariff; coded under card and fees.",
    "Ek Hesap": "Overdraft limit; coded under loan.",
    "Kurye": "Courier delivery; coded under service channel.",
    "Maaş": "Salary category; coded under account movement.",
    "Yatırım Hesabı": "Investment account; coded under account movement because it is an account.",
    "Platinum": "Card tier; coded under card and fees.",
    "Maximum": "Card-family listing name; coded under card and fees.",
}
DEFAULT_NOTES = {
    "card_and_fees": "Card product, card fee, card points, cash advance, chargeback, POS, or NFC.",
    "loan": "Loan product. Kredi Kartı is not in this family.",
    "service_channel": "Branch, ATM, mobile, internet, phone, call center, courier, or access update.",
    "account_movement": "Account product or money-movement category (deposit, withdrawal, transfer).",
}


def build_map() -> pd.DataFrame:
    rows = []
    seen = {}
    for family, names in FAMILY_NAMES.items():
        for surface in names:
            folded = common.fold_name(surface)
            if folded in seen and seen[folded] != family:
                raise SystemExit(f"{surface} maps to both {seen[folded]} and {family}.")
            seen[folded] = family
            rows.append(
                {
                    "name": folded,
                    "surface": surface,
                    "family": family,
                    "rule_note": RULE_NOTES.get(surface, DEFAULT_NOTES[family]),
                }
            )
    mapped = pd.DataFrame(rows).drop_duplicates(subset=["name"])
    checks = {
        "kredi kartı": "card_and_fees",
        "kredi": "loan",
        "kazandıran tarife": "card_and_fees",
        "ek hesap": "loan",
        "müşteri hizmetleri": "service_channel",
        "eft": "account_movement",
    }
    lookup = dict(zip(mapped["name"], mapped["family"]))
    for name, family in checks.items():
        if lookup.get(common.fold_name(name)) != family:
            raise SystemExit(f"Dictionary check failed for {name}.")
    return mapped.sort_values(["family", "name"]).reset_index(drop=True)


def row_names(collection: str, source_listing: str, brand_tags: str) -> set[str]:
    names = set()
    collection_name = common.fold_name(collection)
    if collection_name and collection_name != "$undefined":
        names.add(collection_name)
    listing = str(source_listing).strip()
    if listing.lower().startswith("kategori:"):
        names.add(common.fold_name(listing.split(":", 1)[1]))
    for token in str(brand_tags).split("|"):
        folded = common.fold_name(token)
        if folded:
            names.add(folded)
    return names


def match_families(df: pd.DataFrame, lookup: dict[str, str]) -> pd.DataFrame:
    flags = {family: [] for family in common.FAMILY_ORDER}
    n_families = []
    for collection, listing, tags in zip(
        df["collection"], df["source_listing"], df["brand_tags"]
    ):
        matched = set()
        for name in row_names(collection, listing, tags):
            family = lookup.get(name)
            if family:
                matched.add(family)
        n_families.append(len(matched))
        for family in common.FAMILY_ORDER:
            flags[family].append(family in matched)
    out = df.copy()
    for family, values in flags.items():
        out[family] = values
    out["n_families"] = n_families
    return out


def share_table(matched: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    share_rows = []
    cover_rows = []
    text = matched.loc[matched["has_text"]].copy()
    for bank in common.BANK_ORDER:
        subset = text.loc[text["bank_type"].eq(bank)]
        denom = int(len(subset))
        no_stored_name = 0
        for collection, listing, tags in zip(
            subset["collection"], subset["source_listing"], subset["brand_tags"]
        ):
            if not row_names(collection, listing, tags):
                no_stored_name += 1
        cover_rows.append(
            {
                "bank_type": bank,
                "text_n": denom,
                "matched_any": int((subset["n_families"] > 0).sum()),
                "matched_none": int((subset["n_families"] == 0).sum()),
                "matched_two_or_more": int((subset["n_families"] >= 2).sum()),
                "rows_with_no_stored_name": no_stored_name,
            }
        )
        for family in common.FAMILY_ORDER:
            count = int(subset[family].sum())
            share_rows.append(
                {
                    "bank_type": bank,
                    "family": family,
                    "count": count,
                    "percentage": 100 * count / denom if denom else np.nan,
                    "text_n": denom,
                }
            )
    return pd.DataFrame(share_rows), pd.DataFrame(cover_rows)


def run_chi_square(shares: pd.DataFrame) -> dict:
    table = (
        shares.pivot(index="family", columns="bank_type", values="count")
        .loc[common.FAMILY_ORDER, common.BANK_ORDER]
    )
    chi2, p_value, dof, expected = chi2_contingency(table.to_numpy())
    return {
        "test": "chi-square test of family-hit counts by bank type",
        "chi2": chi2,
        "df": int(dof),
        "p_value": p_value,
        "n_hits": int(table.to_numpy().sum()),
        "min_expected": float(expected.min()),
    }


def draw(shares: pd.DataFrame) -> Path:
    fig, ax = common.new_figure()
    x = np.arange(len(common.FAMILY_ORDER))
    width = 0.24
    text_n = {
        bank: int(shares.loc[shares["bank_type"].eq(bank), "text_n"].iloc[0])
        for bank in common.BANK_ORDER
    }
    max_pct = 0.0
    for index, bank in enumerate(common.BANK_ORDER):
        subset = shares.loc[shares["bank_type"].eq(bank)].set_index("family")
        heights = [float(subset.loc[family, "percentage"]) for family in common.FAMILY_ORDER]
        counts = [int(subset.loc[family, "count"]) for family in common.FAMILY_ORDER]
        max_pct = max(max_pct, max(heights))
        positions = x + (index - 1) * width
        bars = ax.bar(
            positions,
            heights,
            width=width,
            color=common.BANK_COLORS[bank],
            label=(
                f"{common.BANK_LABELS[bank]} "
                f"(text n={common.format_int(text_n[bank])})"
            ),
        )
        for bar, height, count in zip(bars, heights, counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height,
                f"{height:.1f}%\n{common.format_int(count)}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    ax.set_xticks(x, [common.FAMILY_LABELS[family] for family in common.FAMILY_ORDER])
    ax.set_ylabel("Percentage of text rows in the bank type")
    ax.set_xlabel("Topic family")
    ax.set_ylim(0, max(100, max_pct * 1.2))
    ax.set_title("Topic-family shares among complaints with text")
    common.add_method(
        fig,
        "Exact-name dictionary into four families. A complaint can match more than one family, so the bars are not a 100% total. "
        "The chi-square test uses the hit counts.",
    )
    ax.legend(loc="upper right")
    common.style_axis(ax)
    return common.save_chart(fig, "step07_topic_family_shares")


def main() -> None:
    df = common.load_complaints()
    common.require_outcome(df)
    mapped = build_map()
    common.ensure_dirs()
    mapped.to_csv(common.MAP_PATH, index=False, encoding="utf-8")
    lookup = dict(zip(mapped["name"], mapped["family"]))
    text = df.loc[df["has_text"]].copy()
    matched = match_families(text, lookup)
    shares, coverage = share_table(matched.assign(has_text=True))
    test = run_chi_square(shares)
    common.write_table(shares, "step07_family_shares.csv")
    common.write_table(coverage, "step07_family_coverage.csv")
    common.write_table(pd.DataFrame([test]), "step07_chi_square.csv")

    # Show large product names that the dictionary left out, so a miss is visible.
    unmapped = []
    for name, count in text["collection"].value_counts().items():
        folded = common.fold_name(name)
        if count < 30 or not folded or folded == "$undefined":
            continue
        if folded not in lookup:
            unmapped.append(f"{name} ({count})")
    print("unmapped collections with n>=30:", "; ".join(unmapped) if unmapped else "none")
    print(
        f"chi-square {test['chi2']:.1f} df {test['df']} "
        f"p {common.format_p(test['p_value'])}"
    )
    chart = draw(shares)

    def cell(bank: str, family: str) -> str:
        row = shares.loc[
            shares["bank_type"].eq(bank) & shares["family"].eq(family)
        ].iloc[0]
        return (
            f"{row['percentage']:.1f}% "
            f"({common.format_int(row['count'])} of {common.format_int(row['text_n'])})"
        )

    cover_bits = []
    for _, row in coverage.iterrows():
        cover_bits.append(
            f"{common.BANK_LABELS[row['bank_type']]}: "
            f"{common.format_int(row['matched_two_or_more'])} of "
            f"{common.format_int(row['text_n'])} text rows match two or more families; "
            f"{common.format_int(row['matched_none'])} match none; "
            f"{common.format_int(row['rows_with_no_stored_name'])} have no stored product or category name."
        )
    family_sentences = []
    for family in common.FAMILY_ORDER:
        family_sentences.append(
            f"- {common.FAMILY_LABELS[family]}: participation {cell('participation', family)}; "
            f"İş Bankası {cell('private', family)}; VakıfBank {cell('public', family)}."
        )
    note = f"""
# Topic-family shares

**Chart:** `{chart.relative_to(common.ROOT).as_posix()}`

## Question
Among complaints that still have text, how common is each shared product family in the three bank types?

## Parameters
- Figure size: 12 by 7 inches, 150 dpi, white background.
- Grouped bars. Each family has one bar per bank type.
- The bar label is the percentage and the count of matching text rows.
- A complaint can match more than one family, so the percentages in a bank type can sum to more than 100. This is not a 100% stacked chart.

## Axes
- X-axis: topic family.
- Y-axis: percentage of text rows in the bank type.

## Colors
The series is the bank type.
- Participation: #0072B2
- Private (İş Bankası): #E69F00
- Public (VakıfBank): #009E73

## Filter
Rows with `has_text` only. Withdrawn rows have empty text, so they are out. The complaint body is not searched.

## Denominator
Text rows of that bank type. Participation text n = {common.format_int(int(coverage.loc[coverage.bank_type.eq('participation'), 'text_n'].iloc[0]))}, İş Bankası {common.format_int(int(coverage.loc[coverage.bank_type.eq('private'), 'text_n'].iloc[0]))}, VakıfBank {common.format_int(int(coverage.loc[coverage.bank_type.eq('public'), 'text_n'].iloc[0]))}.

## Statistic
Percentage of text rows that match the family. The chi-square test uses the family-hit counts. Because one complaint can add a count to more than one family, those counts are not a partition of complaints.

## Source columns
`collection`, the category name in `source_listing` when it starts with `kategori:`, and `brand_tags` split on `|`. Names are matched exactly after a case fold. The dictionary is `data/analysis/topic_family_map.csv`.

## How the result was obtained
Bank-specific product and category names are mapped into four families.

- Card and fees: card products, card fees, card points, cash advance, chargeback, POS, NFC, and the VakıfBank fee tariff Kazandıran Tarife.
- Loan: loan products, including faizsiz kredi. Ek hesap (overdraft) is coded here. Kredi Kartı is not coded here.
- Service channel: branch, ATM, mobile, internet, phone, call center, courier, and access updates such as password or SIM block. Vague tags such as müşteri, iletişim, and kampanya are not mapped.
- Account movement: account products and money-movement categories (deposit, withdrawal, EFT, havale, FAST, virman, SWIFT), including salary-account names.

Insurance, precious metal, foreign exchange, investment instruments that are not accounts, bills, tax payments, the rental safe, and Sky Limit are left unmapped. A complaint is counted once in each family it matches.

Chi-square = {test['chi2']:.1f}, df = {test['df']}, p {common.format_p(test['p_value'])}, family-hit n = {common.format_int(test['n_hits'])}. The smallest expected count is {test['min_expected']:.1f}.

## Reading
{chr(10).join(family_sentences)}

{" ".join(cover_bits)} Rows with no stored name stay in the denominator. They are concentrated in September–December for participation and in October–December for İş Bankası, when those fields were not filled. They lower the family percentages. They are not a text measurement that the family is absent. The chi-square test on the hit counts finds that the family mix differs by bank type (chi-square = {test['chi2']:.1f}, df = {test['df']}, p {common.format_p(test['p_value'])}). The test treats each family hit as a count, so it does not describe a set of complaints that sit in only one family. The hit counts themselves only exist in months where a name was stored.
"""
    common.write_note("step07_topic_family_shares", note)
    print(f"saved {chart}")
    print(f"saved {common.MAP_PATH}")


if __name__ == "__main__":
    main()
