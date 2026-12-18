# -*- coding: utf-8 -*-
"""Step 10. Write the comparison and the service note from the saved tables.

The note does not add a chart. Every statistic it quotes already has its own chart.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common

REQUIRED = [
    "step03_outcome_shares.csv",
    "step03_chi_square.csv",
    "step04_outcome_by_month.csv",
    "step04_interaction_test.csv",
    "step05_satisfaction_by_outcome.csv",
    "step05_kruskal.csv",
    "step06_score_distribution.csv",
    "step07_family_shares.csv",
    "step07_family_coverage.csv",
    "step07_chi_square.csv",
    "step08_family_by_month.csv",
    "step08_name_field_coverage.csv",
    "step09_replies.csv",
    "step09_templates.csv",
    "step11_top_products.csv",
    "step12_complaint_themes.csv",
    "step13_topics_by_month.csv",
    "step14_topic_outcomes.csv",
    "step15_decision_page.csv",
    "step16_participation_operator_replies.csv",
    "step17_card_composition.csv",
    "step18_work_queue.csv",
]


def load_table(name: str) -> pd.DataFrame:
    path = common.TABLE_DIR / name
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run the earlier comparison steps first.")
    return pd.read_csv(path, encoding="utf-8")


def outcome_cell(shares: pd.DataFrame, bank: str, outcome: str) -> str:
    row = shares.loc[
        shares["bank_type"].eq(bank) & shares["outcome"].eq(outcome)
    ].iloc[0]
    return (
        f"{row['percentage']:.1f}% "
        f"({common.format_int(row['count'])} of {common.format_int(row['group_n'])})"
    )


def month_cell(monthly: pd.DataFrame, bank: str, outcome: str, month: str) -> str:
    row = monthly.loc[
        monthly["bank_type"].eq(bank)
        & monthly["outcome"].eq(outcome)
        & monthly["year_month"].eq(month)
    ].iloc[0]
    return (
        f"{row['percentage']:.1f}% "
        f"({common.format_int(row['count'])} of {common.format_int(row['month_n'])})"
    )


def family_cell(shares: pd.DataFrame, bank: str, family: str) -> str:
    row = shares.loc[
        shares["bank_type"].eq(bank) & shares["family"].eq(family)
    ].iloc[0]
    return (
        f"{row['percentage']:.1f}% "
        f"({common.format_int(row['count'])} of {common.format_int(row['text_n'])})"
    )


def family_month_cell(monthly: pd.DataFrame, bank: str, family: str, month: str) -> str:
    row = monthly.loc[
        monthly["bank_type"].eq(bank)
        & monthly["family"].eq(family)
        & monthly["year_month"].eq(month)
    ].iloc[0]
    return (
        f"{row['percentage']:.1f}% "
        f"({common.format_int(row['count'])} of {common.format_int(row['text_n'])})"
    )


def score_cell(scores: pd.DataFrame, bank: str, outcome: str, score: int) -> str:
    row = scores.loc[
        scores["bank_type"].eq(bank)
        & scores["outcome"].eq(outcome)
        & scores["score"].eq(score)
    ].iloc[0]
    return (
        f"{row['percentage']:.1f}% "
        f"({common.format_int(row['count'])} of {common.format_int(row['scored_n'])})"
    )


def write_comparison(tables: dict) -> None:
    shares = tables["shares"]
    chi = tables["chi"].iloc[0]
    monthly = tables["monthly"]
    interaction = tables["interaction"].iloc[0]
    satisfaction = tables["satisfaction"]
    kruskal = tables["kruskal"]
    scores = tables["scores"]
    families = tables["families"]
    coverage = tables["coverage"]
    family_chi = tables["family_chi"].iloc[0]
    family_month = tables["family_month"]
    name_coverage = tables["name_coverage"]
    replies = tables["replies"]
    templates = tables["templates"]
    products = tables["products"]
    themes = tables["themes"]
    topic_outcomes = tables["topic_outcomes"]

    def sat_phrase(outcome: str) -> str:
        parts = []
        for bank in common.BANK_ORDER:
            row = satisfaction.loc[
                satisfaction["bank_type"].eq(bank) & satisfaction["outcome"].eq(outcome)
            ].iloc[0]
            parts.append(
                f"{common.BANK_LABELS[bank]} "
                f"{common.format_median_score(row['median_score'])} "
                f"(scored n={common.format_int(row['scored_n'])} of "
                f"{common.format_int(row['group_n'])}; "
                f"no score {row['missing_pct']:.1f}%)"
            )
        return "; ".join(parts)

    kw_bits = []
    for _, row in kruskal.iterrows():
        kw_bits.append(
            f"{common.OUTCOME_LABELS[row['outcome']]}: H = {row['H']:.2f}, "
            f"df = {int(row['df'])}, p {common.format_p(row['p_value'])}"
        )
    resolved_medians = satisfaction.loc[
        satisfaction["outcome"].eq("resolved"), "median_score"
    ]
    unresolved_medians = satisfaction.loc[
        satisfaction["outcome"].eq("unresolved"), "median_score"
    ]
    if not (
        np.allclose(resolved_medians.to_numpy(), 5)
        and np.allclose(unresolved_medians.to_numpy(), 1)
        and np.allclose(satisfaction["missing_pct"].to_numpy(), 0)
    ):
        raise SystemExit(
            "The satisfaction paragraph does not match the saved medians. "
            "Update that paragraph before writing the comparison."
        )
    small_p = kruskal.loc[kruskal["p_value"] < 0.05, "outcome"].tolist()
    if small_p:
        labels = [common.OUTCOME_LABELS[name].lower() for name in small_p]
        named = " and ".join(labels) if len(labels) < 3 else ", ".join(labels[:-1]) + f", and {labels[-1]}"
        kw_extra = (
            f"For {named}, the p-value is below 0.05 while the median is the same "
            "in every bank type, so the rank test is picking up the mix of adjacent "
            "scores. That mix is in the next section."
        )
    else:
        kw_extra = (
            "The rank tests do not separate the bank types. The medians already agree."
        )

    family_lines = []
    for family in common.FAMILY_ORDER:
        family_lines.append(
            f"- {common.FAMILY_LABELS[family]}: participation "
            f"{family_cell(families, 'participation', family)}; "
            f"İş Bankası {family_cell(families, 'private', family)}; "
            f"VakıfBank {family_cell(families, 'public', family)}."
        )
    cover_bits = []
    for _, row in coverage.iterrows():
        cover_bits.append(
            f"{common.BANK_LABELS[row['bank_type']]} "
            f"{common.format_int(row['matched_two_or_more'])} of "
            f"{common.format_int(row['text_n'])} text rows match two or more families, and "
            f"{common.format_int(row['rows_with_no_stored_name'])} have no stored name"
        )
    blank_months = []
    for bank in common.BANK_ORDER:
        months = name_coverage.loc[
            name_coverage["bank_type"].eq(bank) & name_coverage["rows_with_any_name"].eq(0),
            "year_month",
        ].tolist()
        if months:
            blank_months.append(
                f"{common.BANK_LABELS[bank]}: {', '.join(months)}"
            )
    blank_sentence = (
        "Bank-months with no stored product or category name, where the monthly line breaks: "
        + "; ".join(blank_months)
        + ". The saved match rate in those months is 0% because the fields are empty. "
        "That is not a measurement of the complaint text."
    )
    thin = name_coverage.loc[
        (name_coverage["rows_with_any_name"] > 0)
        & (name_coverage["rows_with_any_name"] < 10)
    ]
    thin_bits = [
        (
            f"{common.BANK_LABELS[row['bank_type']]} {row['year_month']} has "
            f"{common.format_int(row['rows_with_any_name'])} text rows with a stored name "
            f"out of {common.format_int(row['text_n'])}"
        )
        for _, row in thin.iterrows()
    ]
    if thin_bits:
        blank_sentence += (
            " " + "; ".join(thin_bits) + ", so that month is drawn and sits near zero."
        )

    january_lines = []
    for family in common.FAMILY_ORDER:
        january_lines.append(
            f"- {common.FAMILY_LABELS[family]} in January: participation "
            f"{family_month_cell(family_month, 'participation', family, '2026-01')}; "
            f"İş Bankası {family_month_cell(family_month, 'private', family, '2026-01')}; "
            f"VakıfBank {family_month_cell(family_month, 'public', family, '2026-01')}."
        )

    if float(interaction["p_value"]) < 0.05:
        interaction_reading = (
            "At the 5% level, the test rejects a shared monthly shift. "
            "The month-to-month mix does not move in the same way for all three bank types."
        )
    else:
        interaction_reading = (
            "At the 5% level, the test does not reject a shared monthly shift "
            "on top of the bank-type differences. The chart still shows VakıfBank's "
            "resolved share above İş Bankası's in the months quoted above."
        )
    reply_lines = []
    for bank in ["participation", "public"]:
        row = replies.loc[replies["bank_type"].eq(bank)].iloc[0]
        reply_lines.append(
            f"- {common.BANK_LABELS[bank]}: template share {row['template_share_pct']:.1f}% "
            f"({common.format_int(row['template_match_n'])} of {common.format_int(row['reply_n'])} replies); "
            f"median hours {common.format_hours(row['median_hours'])} "
            f"(n={common.format_int(row['reply_n'])})."
        )
    template_blocks = []
    for _, row in templates.iterrows():
        template_blocks.append(
            f"**{row['operator']}** ({row['template_share_pct']:.1f}% of "
            f"{common.format_int(row['reply_n'])} replies):\n\n> {row['template_text']}\n"
        )

    def product_at(bank: str, rank: int) -> pd.Series:
        return products.loc[
            products["bank_type"].eq(bank) & products["rank"].eq(rank)
        ].iloc[0]

    def outcome_at(bank: str, rank: int, outcome: str) -> pd.Series:
        return topic_outcomes.loc[
            topic_outcomes["bank_type"].eq(bank)
            & topic_outcomes["rank"].eq(rank)
            & topic_outcomes["outcome"].eq(outcome)
        ].iloc[0]

    def bank_advice(bank: str, first: pd.Series, second: pd.Series, third: pd.Series, theme: pd.Series, second_theme: pd.Series) -> str:
        if bank == "participation":
            reply = replies.loc[replies["bank_type"].eq("participation")].iloc[0]
            return (
            f"Improve {first['surface']}, {second['surface']}, and {third['surface']}, and the "
            f"{theme['surface']} path ({second_theme['surface']} is the next theme). "
            f"The first stored reply arrives at a median of {common.format_hours(reply['median_hours'])} hours, "
            f"and {reply['template_share_pct']:.1f}% of the {common.format_int(reply['reply_n'])} replies "
            f"match that operator's own template. A reply that names the product or the service channel "
            f"matches the complaints that are actually on file."
            )
        if bank == "private":
            return (
                f"Improve {first['surface']}, {second['surface']}, and {third['surface']}, and branch contact "
                f"({theme['surface']} is the leading theme; {second_theme['surface']} is next). "
                f"The file stores one İş Bankası reply, so the reply practice is not part of this note. "
                f"The cases to work first are those products and the branch contact."
            )
        reply = replies.loc[replies["bank_type"].eq("public")].iloc[0]
        tariff_resolved = outcome_at("public", 3, "resolved")
        tariff_pending = outcome_at("public", 3, "pending")
        return (
            f"Improve {first['surface']}, {second['surface']}, and the {theme['surface']} channel. "
            f"{third['surface']} is a separate case: resolved is {tariff_resolved['percentage']:.1f}% "
            f"({common.format_int(tariff_resolved['count'])} of {common.format_int(tariff_resolved['topic_n'])}) "
            f"and pending is {tariff_pending['percentage']:.1f}% "
            f"({common.format_int(tariff_pending['count'])}). "
            f"The first stored reply arrives at a median of {common.format_hours(reply['median_hours'])} hours, "
            f"and {reply['template_share_pct']:.1f}% of the {common.format_int(reply['reply_n'])} replies "
            f"use one template. The recorded reply is already close to the complaint time. "
            f"The cases to work are {first['surface']}, {second['surface']}, {third['surface']}, and the {theme['surface']} channel."
        )

    product_lines = []
    theme_lines = []
    product_outcome_lines = []
    advice_blocks = []
    for bank in common.BANK_ORDER:
        first = product_at(bank, 1)
        second = product_at(bank, 2)
        third = product_at(bank, 3)
        theme = themes.loc[themes["bank_type"].eq(bank) & themes["rank"].eq(1)].iloc[0]
        second_theme = themes.loc[themes["bank_type"].eq(bank) & themes["rank"].eq(2)].iloc[0]
        pending = outcome_at(bank, 1, "pending")
        unresolved = outcome_at(bank, 1, "unresolved")
        resolved = outcome_at(bank, 1, "resolved")
        product_lines.append(
            f"- {common.BANK_LABELS[bank]}: {first['surface']} "
            f"{first['percentage']:.1f}% ({common.format_int(first['count'])} of "
            f"{common.format_int(first['named_n'])}). Next are {second['surface']} "
            f"({second['percentage']:.1f}%) and {third['surface']} ({third['percentage']:.1f}%)."
        )
        theme_lines.append(
            f"- {common.BANK_LABELS[bank]}: {theme['surface']} "
            f"{theme['percentage']:.1f}% ({common.format_int(theme['count'])} of "
            f"{common.format_int(theme['text_n'])} text complaints). "
            f"Next is {second_theme['surface']} ({second_theme['percentage']:.1f}%)."
        )
        product_outcome_lines.append(
            f"- {common.BANK_LABELS[bank]}, {first['surface']}: pending "
            f"{pending['percentage']:.1f}% ({common.format_int(pending['count'])} of "
            f"{common.format_int(pending['topic_n'])}), unresolved "
            f"{unresolved['percentage']:.1f}% ({common.format_int(unresolved['count'])}), "
            f"resolved {resolved['percentage']:.1f}% ({common.format_int(resolved['count'])})."
        )
        advice_blocks.append(
            f"### {common.BANK_LABELS[bank]}\n\n"
            f"The leading product is {first['surface']} "
            f"({first['percentage']:.1f}% of named products, "
            f"{common.format_int(first['count'])} of {common.format_int(first['named_n'])}). "
            f"{second['surface']} and {third['surface']} follow. "
            f"The leading complaint theme is {theme['surface']} "
            f"({theme['percentage']:.1f}% of text complaints, "
            f"{common.format_int(theme['count'])} of {common.format_int(theme['text_n'])}), "
            f"followed by {second_theme['surface']}. "
            f"Inside {first['surface']}, {pending['percentage']:.1f}% are pending "
            f"({common.format_int(pending['count'])} of {common.format_int(pending['topic_n'])}) "
            f"and {unresolved['percentage']:.1f}% are unresolved "
            f"({common.format_int(unresolved['count'])}). "
            f"Resolved is {resolved['percentage']:.1f}% "
            f"({common.format_int(resolved['count'])}).\n\n"
            + bank_advice(bank, first, second, third, theme, second_theme)
        )

    def month_product(bank: str) -> str:
        row = tables["topic_month"].loc[
            tables["topic_month"]["bank_type"].eq(bank)
            & tables["topic_month"]["rank"].eq(1)
            & tables["topic_month"]["year_month"].eq("2026-01")
        ].iloc[0]
        return (
            f"{common.BANK_LABELS[bank]} {row['surface']} "
            f"{row['percentage']:.1f}% ({common.format_int(row['count'])} of "
            f"{common.format_int(row['named_n'])})"
        )

    operator_lines = []
    for _, row in tables["operators"].iterrows():
        operator_lines.append(
            f"- {row['operator']}: template share {row['template_share_pct']:.1f}% "
            f"({common.format_int(row['template_match_n'])} of {common.format_int(row['reply_n'])}); "
            f"median hours {common.format_hours(row['median_hours'])} "
            f"(n={common.format_int(row['reply_n'])}).\n\n> {row['template_text']}\n"
        )
    card_lines = []
    for bank in common.BANK_ORDER:
        subset = tables["card_parts"].loc[
            tables["card_parts"]["bank_type"].eq(bank)
        ].sort_values("rank")
        parts = [
            f"{row.surface} {common.format_int(row.count)}"
            for row in subset.itertuples(index=False)
        ]
        card_lines.append(
            f"- {common.BANK_LABELS[bank]} "
            f"(Kredi Kartı n={common.format_int(subset['card_n'].iloc[0])}): "
            + "; ".join(parts)
            + "."
        )
    queue_lines = []
    for outcome in ("pending", "unresolved"):
        for bank in common.BANK_ORDER:
            top = tables["queue"].loc[
                tables["queue"]["bank_type"].eq(bank)
                & tables["queue"]["queue"].eq(outcome)
                & tables["queue"]["rank"].eq(1)
            ].iloc[0]
            queue_lines.append(
                f"- {common.OUTCOME_LABELS[outcome]}, {common.BANK_LABELS[bank]}: "
                f"{top['surface']} {common.format_int(top['count'])}."
            )

    text = f"""
# Comparison of Şikayetvar complaints, 1 January 2026–15 December 2026

Three groups are compared. Participation is Kuveyt Türk, Türkiye Finans, and Albaraka Türk counted together, so a participation rate is the share among all participation complaints and Kuveyt Türk has more weight. Private is İş Bankası. Public is VakıfBank. December on every time chart is 1–15 December only.

Outcome is coded from `removed` and `resolve_status_code`. A removed complaint is withdrawn. Code 1 is resolved. Code 3 is unresolved, which means the customer says it was not resolved. Code 4 is pending. Code 2 is other. Pending is its own state and is not read as a failure. Withdrawn is its own state and is not read as resolved. The stored `is_resolved` label is not used. Satisfaction is the ordinal score from 1 to 5. The summaries below report the median and the share at each score.

## Outcome shares

Chart: `results/comparison_2026/charts/step03_outcome_shares.png`

The denominator is each bank type's own row count. Pending is the largest share in every group: participation {outcome_cell(shares, 'participation', 'pending')}, İş Bankası {outcome_cell(shares, 'private', 'pending')}, and VakıfBank {outcome_cell(shares, 'public', 'pending')}.

The resolved share is participation {outcome_cell(shares, 'participation', 'resolved')}, İş Bankası {outcome_cell(shares, 'private', 'resolved')}, and VakıfBank {outcome_cell(shares, 'public', 'resolved')}. The unresolved share is participation {outcome_cell(shares, 'participation', 'unresolved')}, İş Bankası {outcome_cell(shares, 'private', 'unresolved')}, and VakıfBank {outcome_cell(shares, 'public', 'unresolved')}.

Withdrawn is participation {outcome_cell(shares, 'participation', 'withdrawn')}, İş Bankası {outcome_cell(shares, 'private', 'withdrawn')}, and VakıfBank {outcome_cell(shares, 'public', 'withdrawn')}. Other is participation {outcome_cell(shares, 'participation', 'other')}, İş Bankası {outcome_cell(shares, 'private', 'other')}, and VakıfBank {outcome_cell(shares, 'public', 'other')}.

A chi-square test on the counts finds that the mix differs by bank type (chi-square = {chi['chi2']:.1f}, df = {int(chi['df'])}, p {common.format_p(chi['p_value'])}, n = {common.format_int(chi['n'])}). The smallest expected count is {chi['min_expected']:.1f}. The gap that the stacked bars show is the resolved share: VakıfBank, then participation, then İş Bankası. Pending remains the majority outcome in all three, and it is not counted as unresolved.

## Monthly outcome path

Chart: `results/comparison_2026/charts/step04_outcome_by_month.png`

Each point is the percentage within that bank type in that month. `year_month` is a category in the model: January is the reference month, and February through December are separate indicators. December's indicator is the partial month. There is no straight numeric line for month.

In January the resolved share is participation {month_cell(monthly, 'participation', 'resolved', '2026-01')}, İş Bankası {month_cell(monthly, 'private', 'resolved', '2026-01')}, and VakıfBank {month_cell(monthly, 'public', 'resolved', '2026-01')}. In November, the last full month, it is participation {month_cell(monthly, 'participation', 'resolved', '2026-11')}, İş Bankası {month_cell(monthly, 'private', 'resolved', '2026-11')}, and VakıfBank {month_cell(monthly, 'public', 'resolved', '2026-11')}. In 1–15 December it is participation {month_cell(monthly, 'participation', 'resolved', '2026-12')}, İş Bankası {month_cell(monthly, 'private', 'resolved', '2026-12')}, and VakıfBank {month_cell(monthly, 'public', 'resolved', '2026-12')}.

Pending in January is participation {month_cell(monthly, 'participation', 'pending', '2026-01')}, İş Bankası {month_cell(monthly, 'private', 'pending', '2026-01')}, and VakıfBank {month_cell(monthly, 'public', 'pending', '2026-01')}. Pending in November is participation {month_cell(monthly, 'participation', 'pending', '2026-11')}, İş Bankası {month_cell(monthly, 'private', 'pending', '2026-11')}, and VakıfBank {month_cell(monthly, 'public', 'pending', '2026-11')}.

The likelihood-ratio test of the bank-type by month interaction is {interaction['lr_stat']:.1f} on {int(interaction['df'])} df, p {common.format_p(interaction['p_value'])}, n = {common.format_int(interaction['n'])}. {interaction_reading}

## Satisfaction median

Chart: `results/comparison_2026/charts/step05_satisfaction_median.png`

The median is computed inside one outcome at a time. Pending rows have no score and are not in this comparison. Withdrawn rows are not pooled into the median.

Resolved: {sat_phrase('resolved')}.

Unresolved: {sat_phrase('unresolved')}.

The median is 5 for every bank type among resolved complaints and 1 for every bank type among unresolved complaints. The missing-score share in these two outcomes is 0%. Kruskal-Wallis tests on the ordinal scores give {'; '.join(kw_bits)}. {kw_extra}

## Satisfaction score distribution

Chart: `results/comparison_2026/charts/step06_satisfaction_distribution.png`

The denominator of each bar is the scored rows in that bank type and that outcome.

Among resolved complaints, score 5 is participation {score_cell(scores, 'participation', 'resolved', 5)}, İş Bankası {score_cell(scores, 'private', 'resolved', 5)}, and VakıfBank {score_cell(scores, 'public', 'resolved', 5)}. Score 4 is participation {score_cell(scores, 'participation', 'resolved', 4)}, İş Bankası {score_cell(scores, 'private', 'resolved', 4)}, and VakıfBank {score_cell(scores, 'public', 'resolved', 4)}. Scores 1, 2, and 3 are 0% of scored resolved rows.

Among unresolved complaints, score 1 is participation {score_cell(scores, 'participation', 'unresolved', 1)}, İş Bankası {score_cell(scores, 'private', 'unresolved', 1)}, and VakıfBank {score_cell(scores, 'public', 'unresolved', 1)}. Score 2 is participation {score_cell(scores, 'participation', 'unresolved', 2)}, İş Bankası {score_cell(scores, 'private', 'unresolved', 2)}, and VakıfBank {score_cell(scores, 'public', 'unresolved', 2)}. Scores 3, 4, and 5 are 0% of scored unresolved rows.

## Topic families

Chart: `results/comparison_2026/charts/step07_topic_family_shares.png`

Only rows with text are used. Bank-specific product and category names are mapped to four families. A complaint is counted in every family it matches, so the percentages are not parts of one 100% bar. The dictionary is `data/analysis/topic_family_map.csv`.

{chr(10).join(family_lines)}

{'; '.join(cover_bits)}. Rows with no stored name stay in the denominator, so they lower the percentages. The chi-square test on the family-hit counts is chi-square = {family_chi['chi2']:.1f}, df = {int(family_chi['df'])}, p {common.format_p(family_chi['p_value'])}, hit n = {common.format_int(family_chi['n_hits'])}. The counts are not a partition of complaints, because one complaint can contribute to more than one family. Hits can occur only in months where a name was stored.

## Topic families over time

Chart: `results/comparison_2026/charts/step08_topic_families_by_month.png`

The denominator is the text rows in that bank type and month. The lines join the months. They are not a fitted slope, and December is 1–15 December only. {blank_sentence} VakıfBank collection names continue through December. Its brand tags are blank from September, so the service-channel line falls while the collection-based families stay on the chart.

{chr(10).join(january_lines)}

January is the month in which all three groups have stored names. The family rules are the same ones used for the overall shares.

## Replies

Chart: `results/comparison_2026/charts/step09_replies.png`

İş Bankası is omitted because the file stores one reply. The participation figures pool Kuveyt Türk, Türkiye Finans, and Albaraka Türk. A reply matches when its first stored reply equals the modal reply of its own operator. Hours are the median from `datetime_created` to the earliest reply timestamp.

{chr(10).join(reply_lines)}

The template text counted as dominant:

{chr(10).join(template_blocks)}

## Leading product topics

Chart: `results/comparison_2026/charts/step11_top_product_topics.png`

The product is a term stored on the complaint. Kredi Kartı, Banka Kartı, Sağlam Kart, Maximum Kart, Worldcard, Nakit Avans, and POS are the same product, so they are counted as Kredi Kartı. İhtiyaç Kredisi is Kredi. Vadesiz Hesap is Hesap. Para Yatırma, EFT, Maaş, Ek Hesap, and Kazandıran Tarife keep their own terms. The denominator is the complaints that have a product name.

{chr(10).join(product_lines)}

## Complaint themes

Chart: `results/comparison_2026/charts/step12_complaint_themes.png`

The theme is the service channel on the tag. Tags for the same channel are one theme: müşteri hizmetleri includes the representative and the call center, and mobil bankacılık includes the mobile app. A complaint can carry more than one channel.

{chr(10).join(theme_lines)}

## Leading products over the months

Chart: `results/comparison_2026/charts/step13_topics_by_month.png`

Each panel follows that bank type's three leading products. The line breaks when a month has fewer than 30 named products. December is 1–15 December only. In January the leading product is {month_product('participation')}, {month_product('private')}, and {month_product('public')}.

## Outcomes inside the leading products

Chart: `results/comparison_2026/charts/step14_topic_outcomes.png`

{chr(10).join(product_outcome_lines)}

Pending inside these products is an open case. It is not counted as unresolved.

## What each bank type should improve

The notes below use the charts above. They name the largest product, the largest complaint theme, and the pending and unresolved shares inside the leading product.

{"\n\n".join(advice_blocks)}

## Decision page

Chart: `results/comparison_2026/charts/step15_decision_page.png`

The page puts the group size, each outcome, the leading product, the leading channel, the median reply hours, and the template share in one table. Pending is not removed and code 4, an open case. Unresolved is not removed and code 3: the customer says it was not resolved. Resolved is not removed and code 1. Withdrawn is removed, and it is not resolved. Other is code 2, or not removed and no code. İş Bankası reply cells are omitted because the file stores one reply.

## Participation banks' own replies

Chart: `results/comparison_2026/charts/step16_participation_operator_replies.png`

These three banks stay inside the participation group. Each share uses that bank's own replies. A match is the first stored reply equal to that bank's own most common reply. Hours are the median.

{chr(10).join(operator_lines)}

## Names inside Kredi Kartı

Chart: `results/comparison_2026/charts/step17_card_composition.png`

The bars are stored collection names counted inside the one product Kredi Kartı. They are not extra topics.

{chr(10).join(card_lines)}

## Work queue

Chart: `results/comparison_2026/charts/step18_work_queue.png`

The pending queue is ranked by the pending count. The unresolved queue is ranked by the unresolved count. The two counts are not added.

{chr(10).join(queue_lines)}
"""
    common.COMPARISON_PATH.write_text(text.strip() + "\n", encoding="utf-8")
    print(f"saved {common.COMPARISON_PATH}")


def main() -> None:
    for name in REQUIRED:
        if not (common.TABLE_DIR / name).exists():
            raise SystemExit(f"Missing results table {name}.")
    tables = {
        "shares": load_table("step03_outcome_shares.csv"),
        "chi": load_table("step03_chi_square.csv"),
        "monthly": load_table("step04_outcome_by_month.csv"),
        "interaction": load_table("step04_interaction_test.csv"),
        "satisfaction": load_table("step05_satisfaction_by_outcome.csv"),
        "kruskal": load_table("step05_kruskal.csv"),
        "scores": load_table("step06_score_distribution.csv"),
        "families": load_table("step07_family_shares.csv"),
        "coverage": load_table("step07_family_coverage.csv"),
        "family_chi": load_table("step07_chi_square.csv"),
        "family_month": load_table("step08_family_by_month.csv"),
        "name_coverage": load_table("step08_name_field_coverage.csv"),
        "replies": load_table("step09_replies.csv"),
        "templates": load_table("step09_templates.csv"),
        "products": load_table("step11_top_products.csv"),
        "themes": load_table("step12_complaint_themes.csv"),
        "topic_month": load_table("step13_topics_by_month.csv"),
        "topic_outcomes": load_table("step14_topic_outcomes.csv"),
        "decision": load_table("step15_decision_page.csv"),
        "operators": load_table("step16_participation_operator_replies.csv"),
        "card_parts": load_table("step17_card_composition.csv"),
        "queue": load_table("step18_work_queue.csv"),
    }
    write_comparison(tables)


if __name__ == "__main__":
    main()
