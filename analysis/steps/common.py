# -*- coding: utf-8 -*-
"""Shared paths, colors, and chart helpers for the 2026 comparison."""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "analysis"
TABLE_PATH = DATA_DIR / "complaints_2026.csv"
MAP_PATH = DATA_DIR / "topic_family_map.csv"
CHART_DIR = ROOT / "results" / "comparison_2026" / "charts"
NOTE_DIR = ROOT / "results" / "comparison_2026" / "notes"
TABLE_DIR = ROOT / "results" / "comparison_2026" / "tables"
COMPARISON_PATH = ROOT / "results" / "comparison_2026" / "comparison.md"

SOURCE_DIR = ROOT / "sikayetvar-web-scraper"
SOURCE_FILES = {
    "public": SOURCE_DIR / "vakifbank_2026_new.csv",
    "private": SOURCE_DIR / "is-bankasi_2026_new.csv",
    "participation": SOURCE_DIR / "participation-banks_2026_new.csv",
}

WINDOW_START = "2026-01-01"
WINDOW_END = "2026-12-15"
MONTHS = [f"2026-{month:02d}" for month in range(1, 13)]

BANK_ORDER = ["participation", "private", "public"]
BANK_COLORS = {
    "participation": "#0072B2",
    "private": "#E69F00",
    "public": "#009E73",
}
BANK_LABELS = {
    "participation": "Participation",
    "private": "İş Bankası",
    "public": "VakıfBank",
}

OUTCOME_ORDER = ["resolved", "unresolved", "pending", "withdrawn", "other"]
OUTCOME_COLORS = {
    "resolved": "#009E73",
    "unresolved": "#D55E00",
    "pending": "#56B4E9",
    "withdrawn": "#CC79A7",
    "other": "#999999",
}
OUTCOME_LABELS = {
    "resolved": "Resolved",
    "unresolved": "Unresolved",
    "pending": "Pending",
    "withdrawn": "Withdrawn",
    "other": "Other",
}

FAMILY_ORDER = ["card_and_fees", "loan", "service_channel", "account_movement"]
FAMILY_LABELS = {
    "card_and_fees": "Card and fees",
    "loan": "Loan",
    "service_channel": "Service channel",
    "account_movement": "Account movement",
}

SCORE_COLORS = {
    1: "#332288",
    2: "#88CCEE",
    3: "#DDCC77",
    4: "#AA4499",
    5: "#117733",
}

FIGURE_SIZE = (12, 7)
DPI = 150


def ensure_dirs() -> None:
    for path in (DATA_DIR, CHART_DIR, NOTE_DIR, TABLE_DIR):
        path.mkdir(parents=True, exist_ok=True)


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.labelcolor": "#222222",
            "xtick.color": "#222222",
            "ytick.color": "#222222",
            "text.color": "#222222",
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "legend.frameon": False,
        }
    )


def style_axis(ax, ygrid: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    if ygrid:
        ax.yaxis.grid(True, linestyle="--", linewidth=0.5, color="#D0D0D0")


def new_figure(nrows: int = 1, ncols: int = 1, figsize=FIGURE_SIZE):
    apply_style()
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figsize,
        constrained_layout=True,
    )
    fig.patch.set_facecolor("white")
    return fig, axes


def save_chart(fig, stem: str) -> Path:
    ensure_dirs()
    path = CHART_DIR / f"{stem}.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def write_note(stem: str, text: str) -> Path:
    ensure_dirs()
    path = NOTE_DIR / f"{stem}.md"
    path.write_text(text.strip() + "\n", encoding="utf-8")
    return path


def write_table(df: pd.DataFrame, name: str) -> Path:
    ensure_dirs()
    path = TABLE_DIR / name
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def load_complaints() -> pd.DataFrame:
    if not TABLE_PATH.exists():
        raise SystemExit(
            f"Missing {TABLE_PATH}. Run analysis/steps/step_01_build_table.py first."
        )
    df = pd.read_csv(TABLE_PATH, dtype=str, keep_default_na=False, encoding="utf-8")
    df["has_text"] = df["has_text"].str.strip().str.upper().isin(["TRUE", "1"])
    df["removed"] = df["removed"].str.strip().str.upper().isin(["TRUE", "1"])
    df["satisfaction"] = pd.to_numeric(df["satisfaction"], errors="coerce")
    return df


def require_outcome(df: pd.DataFrame) -> None:
    if "outcome" not in df.columns:
        raise SystemExit(
            "The analysis table has no outcome column. "
            "Run analysis/steps/step_02_code_outcome.py first."
        )


def fold_name(value: str) -> str:
    text = " ".join(str(value).strip().split())
    text = text.replace("İ", "i")
    return text.lower()


def format_int(value: int) -> str:
    return f"{int(value):,}"


def format_pct(value: float) -> str:
    return f"{value:.1f}%"


def format_p(p_value: float) -> str:
    if pd.isna(p_value):
        return "not available"
    if p_value < 0.001:
        return "< 0.001"
    return f"{p_value:.3f}"


def format_median_score(value: float) -> str:
    if pd.isna(value):
        return "not available"
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.1f}"


def format_hours(value: float) -> str:
    if pd.isna(value):
        return "not available"
    if abs(value) < 1:
        return f"{value:.3f}"
    return f"{value:.1f}"


def bank_tick_labels(group_n: dict) -> list[str]:
    return [
        f"{BANK_LABELS[bank]}\n(n={format_int(group_n[bank])})"
        for bank in BANK_ORDER
    ]


def month_tick_labels() -> list[str]:
    labels = []
    for month in MONTHS:
        labels.append("2026-12*" if month == "2026-12" else month)
    return labels


def mark_partial_december(ax) -> None:
    ax.axvspan(10.5, 11.5, color="#F4F4F4", zorder=0)


def add_december_footnote(fig) -> None:
    fig.text(
        0.01,
        -0.02,
        "December is 1–15 December 2026 only (marked *).",
        ha="left",
        va="top",
        fontsize=8,
        color="#333333",
    )


def add_method(fig, text: str, y: float = -0.06) -> None:
    """State the method on the chart, under the panels."""
    wrapped = textwrap.fill("Method: " + text, width=120)
    fig.text(
        0.5,
        y,
        wrapped,
        ha="center",
        va="top",
        fontsize=8,
        color="#333333",
    )


def text_color_for(hex_color: str) -> str:
    color = hex_color.lstrip("#")
    red = int(color[0:2], 16)
    green = int(color[2:4], 16)
    blue = int(color[4:6], 16)
    luminance = (0.299 * red + 0.587 * green + 0.114 * blue) / 255
    return "white" if luminance < 0.55 else "black"
