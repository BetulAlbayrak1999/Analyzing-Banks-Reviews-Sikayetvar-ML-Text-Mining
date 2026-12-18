# -*- coding: utf-8 -*-
"""Step 1. Build the 2026 comparison table and the size-check chart.

Reads the three source files, codes bank_type, parses mixed dates to
YYYY-MM-DD, and writes data/analysis/complaints_2026.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common

KEEP_COLUMNS = [
    "id",
    "operator",
    "bank_type",
    "date",
    "year_month",
    "has_text",
    "resolve_status_code",
    "removed",
    "satisfaction",
    "collection",
    "brand_tags",
    "source_listing",
    "company_reply",
    "company_reply_dates",
    "datetime_created",
]

EXPECTED_ROWS = {
    "public": 14566,
    "private": 10324,
    "participation": 5371,
}
EXPECTED_OPERATORS = {
    "VakifBank": 14566,
    "İş Bank": 10324,
    "Kuveyt Türk": 3936,
    "Türkiye Finans": 798,
    "Albaraka Türk": 637,
}


def parse_dates(raw: pd.Series) -> pd.Series:
    """Parse ISO and M/D/YYYY values with a mixed parser and check both."""
    parsed = pd.to_datetime(raw, format="mixed", dayfirst=False, errors="coerce")
    slash = raw.str.contains("/", regex=False)
    dash = raw.str.contains("-", regex=False) & ~slash
    other = ~(slash | dash)
    if other.any():
        samples = raw.loc[other].head(5).tolist()
        raise SystemExit(f"Dates are neither ISO nor M/D/YYYY: {samples}")
    if parsed.isna().any():
        samples = raw.loc[parsed.isna()].head(5).tolist()
        raise SystemExit(f"Mixed parser left unparsed dates: {samples}")

    if slash.any():
        slash_check = pd.to_datetime(raw.loc[slash], format="%m/%d/%Y", errors="coerce")
        if slash_check.isna().any() or not parsed.loc[slash].equals(slash_check):
            raise SystemExit("Mixed parser disagreed with M/D/YYYY for slash dates.")
    if dash.any():
        dash_check = pd.to_datetime(raw.loc[dash], format="%Y-%m-%d", errors="coerce")
        if dash_check.isna().any() or not parsed.loc[dash].equals(dash_check):
            raise SystemExit("Mixed parser disagreed with YYYY-MM-DD for dash dates.")
    return parsed


def load_source(bank_type: str) -> pd.DataFrame:
    path = common.SOURCE_FILES[bank_type]
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    parsed = parse_dates(df["date"])
    satisfaction = pd.to_numeric(df["satisfaction"], errors="coerce")
    bad_score = satisfaction.notna() & ~satisfaction.isin([1, 2, 3, 4, 5])
    if bad_score.any():
        raise SystemExit(
            f"{bank_type} has satisfaction values outside 1–5: "
            f"{sorted(satisfaction.loc[bad_score].unique().tolist())}"
        )
    out = pd.DataFrame(
        {
            "id": df["id"].str.strip(),
            "operator": df["operator"].str.strip(),
            "bank_type": bank_type,
            "date": parsed.dt.strftime("%Y-%m-%d"),
            "year_month": parsed.dt.strftime("%Y-%m"),
            "has_text": df["full_text"].str.strip().ne(""),
            "resolve_status_code": df["resolve_status_code"].str.strip(),
            "removed": df["removed"].str.strip().str.upper().isin(["TRUE", "1"]),
            "satisfaction": satisfaction,
            "collection": df["collection"].str.strip(),
            "brand_tags": df["brand_tags"].str.strip(),
            "source_listing": df["source_listing"].str.strip(),
            "company_reply": df["company_reply"],
            "company_reply_dates": df["company_reply_dates"].str.strip(),
            "datetime_created": df["datetime_created"].str.strip(),
        }
    )
    return out


def audit(df: pd.DataFrame) -> dict:
    counts = df["bank_type"].value_counts().to_dict()
    operators = df["operator"].value_counts().to_dict()
    if counts != EXPECTED_ROWS:
        raise SystemExit(f"Row counts do not match the source figures: {counts}")
    if operators != EXPECTED_OPERATORS:
        raise SystemExit(f"Operator counts do not match the source figures: {operators}")
    if df["id"].duplicated().any() or df["id"].nunique() != len(df):
        raise SystemExit(
            f"IDs are not unique: rows={len(df)} unique={df['id'].nunique()}"
        )
    date_min = df["date"].min()
    date_max = df["date"].max()
    if date_min != common.WINDOW_START or date_max != common.WINDOW_END:
        raise SystemExit(f"Date range is {date_min} to {date_max}, not the stated window.")
    december = df.loc[df["year_month"].eq("2026-12"), "date"]
    if december.empty or december.max() > "2026-12-15" or december.min() < "2026-12-01":
        raise SystemExit("December is not confined to 1–15 December 2026.")
    missing_months = sorted(set(common.MONTHS) - set(df["year_month"].unique()))
    if missing_months:
        raise SystemExit(f"Missing months: {missing_months}")
    for bank in common.BANK_ORDER:
        bank_months = set(df.loc[df["bank_type"].eq(bank), "year_month"])
        if bank_months != set(common.MONTHS):
            raise SystemExit(f"{bank} does not cover every month in the window.")
    print("AUDIT")
    print(f"rows {len(df)}")
    for bank in common.BANK_ORDER:
        print(f"  {bank} {counts[bank]}")
    print(f"unique ids {df['id'].nunique()}")
    print(f"date min {date_min}")
    print(f"date max {date_max}")
    print(f"december min {december.min()} max {december.max()}")
    for operator, count in operators.items():
        print(f"  operator {operator} {count}")
    return {"counts": counts, "operators": operators, "date_min": date_min, "date_max": date_max}


def draw(df: pd.DataFrame) -> None:
    counts = df["bank_type"].value_counts().to_dict()
    monthly = (
        df.groupby(["year_month", "bank_type"], observed=True)
        .size()
        .rename("count")
        .reset_index()
    )
    common.write_table(
        pd.DataFrame(
            {
                "bank_type": common.BANK_ORDER,
                "count": [counts[bank] for bank in common.BANK_ORDER],
            }
        ),
        "step01_counts_by_bank.csv",
    )
    common.write_table(monthly, "step01_counts_by_month.csv")

    fig, axes = common.new_figure(1, 2)
    ax_bar, ax_line = axes
    x = list(range(len(common.BANK_ORDER)))
    heights = [counts[bank] for bank in common.BANK_ORDER]
    colors = [common.BANK_COLORS[bank] for bank in common.BANK_ORDER]
    bars = ax_bar.bar(x, heights, color=colors, width=0.68)
    ax_bar.set_xticks(x, common.bank_tick_labels(counts))
    ax_bar.set_ylabel("Count of complaints")
    ax_bar.set_xlabel("Bank type")
    ax_bar.set_title("Complaint counts by bank type")
    ax_bar.set_ylim(0, max(heights) * 1.14)
    for bar, height in zip(bars, heights):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            common.format_int(height),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    common.style_axis(ax_bar)

    for bank in common.BANK_ORDER:
        series = monthly.loc[monthly["bank_type"].eq(bank)].set_index("year_month")
        y = [int(series.loc[month, "count"]) for month in common.MONTHS]
        ax_line.plot(
            range(12),
            y,
            color=common.BANK_COLORS[bank],
            marker="o",
            markersize=4.5,
            linewidth=1.8,
            label=f"{common.BANK_LABELS[bank]} (n={common.format_int(counts[bank])})",
        )
    common.mark_partial_december(ax_line)
    ax_line.set_xticks(range(12), common.month_tick_labels(), rotation=45, ha="right")
    ax_line.set_ylabel("Count of complaints")
    ax_line.set_xlabel("Month")
    ax_line.set_title("Monthly complaint counts")
    ax_line.set_xlim(-0.4, 11.4)
    ax_line.set_ylim(0, monthly["count"].max() * 1.18)
    ax_line.legend(loc="upper right")
    common.style_axis(ax_line)
    fig.suptitle(
        "Size check: participation is counted as one pooled group",
        fontsize=13,
    )
    common.add_method(
        fig,
        "Count of complaints after every date is stored as YYYY-MM-DD. "
        "The line is the monthly count, not a percentage. December is 1–15 December.",
    )
    chart = common.save_chart(fig, "step01_complaint_counts")

    operator_bits = ", ".join(
        f"{name} ({common.format_int(EXPECTED_OPERATORS[name])})"
        for name in ("Kuveyt Türk", "Türkiye Finans", "Albaraka Türk")
    )
    note = f"""
# Complaint counts by bank type and month

**Chart:** `{chart.relative_to(common.ROOT).as_posix()}`

## Question
How large is each comparison group, and how do the monthly complaint counts move from January through 15 December 2026?

## Parameters
- Figure size: 12 by 7 inches, 150 dpi, white background.
- Two panels. The left panel is a bar for each bank type. The right panel is a line for each bank type.
- The line joins the monthly counts. It is not a fitted slope.

## Axes
- Left x-axis: bank type (participation, İş Bankası, VakıfBank).
- Left y-axis: count of complaints.
- Right x-axis: month (`year_month`). `2026-12*` is 1–15 December only.
- Right y-axis: count of complaints in that month. This is a count, not a percentage.

## Colors
- Participation: #0072B2
- Private (İş Bankası): #E69F00
- Public (VakıfBank): #009E73

## Filter
All rows in the three source files. No equal-sized sample is drawn. The window is {common.WINDOW_START} through {common.WINDOW_END}.

## Denominator
There is no percentage on this chart. The left-hand labels are the group sizes. The right-hand legend repeats those group sizes. Each line point is the number of complaints in that bank type and month.

## Statistic
Count.

## Source columns
`operator` is kept as the source label and is not a comparison group. `bank_type` is added: VakıfBank is public, İş Bankası is private, and Kuveyt Türk, Türkiye Finans, and Albaraka Türk are participation. `date` is parsed with a mixed parser and stored as YYYY-MM-DD before `year_month` is taken. `has_text` is true when `full_text` is non-empty. The chart itself uses `bank_type` and `year_month`.

## How the result was obtained
İş Bankası dates are mixed: 6,918 older rows use M/D/YYYY and 3,406 rows use YYYY-MM-DD. The mixed parser was checked against an explicit M/D/YYYY parse for slash dates and an explicit YYYY-MM-DD parse for dash dates. The saved `date` column is YYYY-MM-DD only. Row counts, unique ids, operator counts, and the date range were checked against the source figures before this chart was saved.

## Reading
The table has {common.format_int(len(df))} complaints and {common.format_int(df['id'].nunique())} distinct ids. Public VakıfBank has {common.format_int(counts['public'])} complaints, private İş Bankası has {common.format_int(counts['private'])}, and the participation group has {common.format_int(counts['participation'])}. Participation is one group: {operator_bits}. Kuveyt Türk contributes most of that group, so later participation rates are volume-weighted. Dates run from {common.WINDOW_START} to {common.WINDOW_END}. December is a partial month, so the December point is not a full-month volume.
"""
    common.write_note("step01_complaint_counts", note)
    print(f"saved {chart}")


def main() -> None:
    frames = [load_source(bank) for bank in common.BANK_ORDER]
    df = pd.concat(frames, ignore_index=True)
    audit(df)
    common.ensure_dirs()
    save = df[KEEP_COLUMNS].copy()
    save["has_text"] = save["has_text"].map({True: "True", False: "False"})
    save["removed"] = save["removed"].map({True: "True", False: "False"})
    save["satisfaction"] = save["satisfaction"].apply(
        lambda value: "" if pd.isna(value) else str(int(value))
    )
    save.to_csv(common.TABLE_PATH, index=False, encoding="utf-8")
    print(f"saved {common.TABLE_PATH}")
    draw(df)


if __name__ == "__main__":
    main()
