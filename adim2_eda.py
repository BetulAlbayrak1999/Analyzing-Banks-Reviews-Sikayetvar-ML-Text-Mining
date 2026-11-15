# -*- coding: utf-8 -*-

"""
===============================================================================
STEP 2 — DESCRIPTIVE EXPLORATORY DATA ANALYSIS (EDA)
===============================================================================

THESIS:
Bankacılık Sektöründe Çevrimiçi Müşteri Şikayetlerinin Metin Madenciliği
ve Makine Öğrenmesi Teknikleri ile İncelenmesi:
Kuveyt Türk, VakıfBank ve İş Bankası Üzerine Karşılaştırmalı Bir Araştırma

Analysis Period:
01 January 2026 – 31 August 2026

===============================================================================
PURPOSE OF STEP 2
===============================================================================

Step 2 is STRICTLY DESCRIPTIVE.

Main outcome:

                    RESOLVED vs UNRESOLVED COMPLAINTS

This step describes:

1. Complaint counts by bank.
2. Resolved / unresolved complaint counts and percentages.
3. Monthly complaint distributions.
4. Monthly resolution distributions.
5. Satisfaction frequency distributions.
6. Satisfaction MODE.
7. Satisfaction median, Q1, Q3 and IQR as secondary ordinal summaries.
8. Satisfaction according to resolution status.
9. Company-reply availability.
10. Answered / Not answered status.
11. Answered status according to complaint resolution.
12. Keyword availability.
13. Raw keyword characteristics.
14. Descriptive charts corresponding to analytical outputs.

===============================================================================
WHAT STEP 2 DOES NOT DO
===============================================================================

NO:

- hypothesis testing
- p-values
- statistical significance conclusions
- Chi-square testing
- Fisher's exact test
- Mann–Whitney testing
- Kruskal–Wallis testing
- LDA
- TF-IDF
- machine learning
- causal interpretation

Formal statistical hypothesis testing is reserved for STEP 6.

===============================================================================
IMPORTANT OPERATIONAL DEFINITIONS
===============================================================================

RESOLUTION

Resolved:
    is_resolved == "Çözüldü"

Unresolved:
    is_resolved == "Çözülmedi"

Missing/unknown resolution is NOT converted to unresolved.


ANSWERED

The analytical variable contains ONLY:

    Answered
    Not answered

Answered includes explicit positive source values:

    True
    1
    Yes
    Evet
    Answered

Not answered includes:

    False
    0
    No
    Hayır
    Not answered

AND:

    missing
    blank
    NaN
    None
    Null
    unrecognized values

A separate source-audit variable preserves the original data-quality distinction.


SATISFACTION

Satisfaction is treated as ORDINAL.

Mode:
    Most frequently occurring satisfaction score.

Median:
    Middle ordered response.

Q1 / Q3 / IQR:
    Secondary ordinal distribution summaries.

===============================================================================
INPUT
===============================================================================

data/processed/veri_step1_base.csv

===============================================================================
"""

# =============================================================================
# 1. IMPORT LIBRARIES
# =============================================================================

from pathlib import Path
import json
import warnings
import re
import unicodedata

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


# =============================================================================
# 2. CONFIGURATION
# =============================================================================

INPUT_FILE = Path(
    "data/processed/veri_step1_base.csv"
)

RESULTS_DIR = Path(
    "results/step2"
)

CHARTS_DIR = (
    RESULTS_DIR
    / "charts"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CHARTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


ANALYSIS_START = pd.Timestamp(
    "2026-01-01"
)

ANALYSIS_END = pd.Timestamp(
    "2026-08-31"
)


BANK_ORDER = [
    "VakıfBank",
    "İş Bankası",
    "Kuveyt Türk",
]


RESOLUTION_ORDER = [
    "Çözülmedi",
    "Çözüldü",
]


ANSWERED_ORDER = [
    "Not answered",
    "Answered",
]


SATISFACTION_MIN = 1
SATISFACTION_MAX = 5


MONTH_ORDER = [
    "2026-01",
    "2026-02",
    "2026-03",
    "2026-04",
    "2026-05",
    "2026-06",
    "2026-07",
    "2026-08",
]


# =============================================================================
# 3. HELPER FUNCTION — MISSING VALUE DETECTION
# =============================================================================

def missing_mask(series):

    string_series = (
        series
        .astype("string")
        .str.strip()
    )

    lower = (
        string_series
        .str.lower()
    )

    return (
        string_series.isna()
        |
        lower.isin([
            "",
            "nan",
            "none",
            "null",
            "nat",
        ])
    )


# =============================================================================
# 4. HELPER FUNCTION — MODE
# =============================================================================

def get_modes(series):

    clean = (
        series
        .dropna()
    )

    if clean.empty:
        return np.nan

    modes = clean.mode()

    if modes.empty:
        return np.nan

    return " | ".join(
        str(x)
        for x in modes.tolist()
    )


# =============================================================================
# 5. HELPER FUNCTION — SATISFACTION SUMMARY
# =============================================================================

def satisfaction_summary(series):

    x = pd.to_numeric(
        series,
        errors="coerce"
    )

    x = x[
        x.between(
            SATISFACTION_MIN,
            SATISFACTION_MAX,
            inclusive="both"
        )
    ]

    if len(x) == 0:

        return {
            "valid_n": 0,
            "mode": np.nan,
            "median": np.nan,
            "q1": np.nan,
            "q3": np.nan,
            "iqr": np.nan,
        }

    q1 = x.quantile(0.25)
    q3 = x.quantile(0.75)

    return {
        "valid_n": len(x),
        "mode": get_modes(x),
        "median": x.median(),
        "q1": q1,
        "q3": q3,
        "iqr": q3 - q1,
    }


# =============================================================================
# 6. HELPER FUNCTION — ANSWERED CLASSIFICATION
# =============================================================================

def classify_answered(value):

    if pd.isna(value):
        return "Not answered"

    value_clean = (
        str(value)
        .strip()
        .lower()
    )

    positive_values = {
        "true",
        "1",
        "1.0",
        "yes",
        "evet",
        "answered",
    }

    if value_clean in positive_values:
        return "Answered"

    return "Not answered"


# =============================================================================
# 7. HELPER FUNCTION — ANSWERED SOURCE QUALITY
# =============================================================================

def classify_answered_source(value):

    if pd.isna(value):
        return "Missing"

    value_clean = (
        str(value)
        .strip()
        .lower()
    )

    if value_clean in {
        "",
        "nan",
        "none",
        "null",
        "nat",
    }:
        return "Missing"

    positive_values = {
        "true",
        "1",
        "1.0",
        "yes",
        "evet",
        "answered",
    }

    negative_values = {
        "false",
        "0",
        "0.0",
        "no",
        "hayır",
        "hayir",
        "not answered",
        "unanswered",
    }

    if value_clean in positive_values:
        return "Explicitly answered"

    if value_clean in negative_values:
        return "Explicitly not answered"

    return "Unrecognized → treated as not answered"


# =============================================================================
# 8. HELPER FUNCTION — SAFE FILE NAME
# =============================================================================
#
# Used only for chart filenames.
# =============================================================================

def safe_filename(text):

    normalized = unicodedata.normalize(
        "NFKD",
        str(text)
    )

    normalized = "".join(
        character
        for character in normalized
        if not unicodedata.combining(character)
    )

    normalized = re.sub(
        r"[^A-Za-z0-9]+",
        "_",
        normalized
    )

    return normalized.strip("_")


# =============================================================================
# 9. HELPER FUNCTION — ADD BAR LABELS
# =============================================================================
#
# Adds numerical labels above bars.
# =============================================================================

def add_bar_labels(axis, decimals=1, suffix=""):

    for container in axis.containers:

        labels = []

        for bar in container:

            height = bar.get_height()

            if pd.isna(height):
                labels.append("")
            else:
                labels.append(
                    f"{height:.{decimals}f}{suffix}"
                )

        axis.bar_label(
            container,
            labels=labels,
            padding=3,
            fontsize=8
        )


# =============================================================================
# 10. READ STEP 1 DATASET
# =============================================================================

print("=" * 80)
print("STEP 2 — DESCRIPTIVE EXPLORATORY DATA ANALYSIS")
print("=" * 80)


if not INPUT_FILE.exists():

    raise FileNotFoundError(
        f"\nStep 1 dataset not found:\n"
        f"{INPUT_FILE}\n\n"
        "Please run Step 1 first."
    )


df = pd.read_csv(
    INPUT_FILE,
    encoding="utf-8-sig",
    low_memory=False,
)


print(
    f"\nDataset loaded: {INPUT_FILE}"
)

print(
    f"Total rows: {len(df):,}"
)


# =============================================================================
# 11. VALIDATE REQUIRED COLUMNS
# =============================================================================

REQUIRED_COLUMNS = [
    "id",
    "date",
    "bank",
    "is_resolved",
    "satisfaction",
    "company_reply",
    "answered",
    "keywords",
]


missing_columns = [
    column
    for column in REQUIRED_COLUMNS
    if column not in df.columns
]


if missing_columns:

    raise ValueError(
        "\nThe following required columns are missing:\n"
        f"{missing_columns}"
    )


# =============================================================================
# 12. VALIDATE DATE RANGE
# =============================================================================

df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce"
)


valid_date = (
    df["date"].notna()
    &
    df["date"].between(
        ANALYSIS_START,
        ANALYSIS_END,
        inclusive="both"
    )
)


if not valid_date.all():

    invalid_count = int(
        (~valid_date).sum()
    )

    raise ValueError(
        f"\n{invalid_count:,} records contain invalid dates "
        "or dates outside the approved analysis period."
    )


df["month"] = (
    df["date"]
    .dt.to_period("M")
    .astype(str)
)


# =============================================================================
# 13. PREPARE RESOLUTION STATUS
# =============================================================================

df["resolution"] = (
    df["is_resolved"]
    .astype("string")
    .str.strip()
)


df["valid_resolution"] = (
    df["resolution"]
    .isin(
        RESOLUTION_ORDER
    )
)


resolution_data = (
    df.loc[
        df["valid_resolution"]
    ]
    .copy()
)


# =============================================================================
# 14. PREPARE ANSWERED STATUS
# =============================================================================

df["answered_analysis"] = (
    df["answered"]
    .apply(
        classify_answered
    )
)


df["answered_source_status"] = (
    df["answered"]
    .apply(
        classify_answered_source
    )
)


# =============================================================================
# 15. PREPARE COMPANY REPLY AVAILABILITY
# =============================================================================

df["company_reply_available"] = (
    ~missing_mask(
        df["company_reply"]
    )
)


# =============================================================================
# 16. PREPARE SATISFACTION
# =============================================================================

df["satisfaction_numeric"] = (
    pd.to_numeric(
        df["satisfaction"],
        errors="coerce"
    )
)


df["satisfaction_valid"] = (
    df["satisfaction_numeric"]
    .between(
        SATISFACTION_MIN,
        SATISFACTION_MAX,
        inclusive="both"
    )
)


df["satisfaction_analysis"] = (
    df["satisfaction_numeric"]
    .where(
        df["satisfaction_valid"]
    )
)


# =============================================================================
# 17. COMPLAINT DISTRIBUTION BY BANK
# =============================================================================

bank_counts = (
    df["bank"]
    .value_counts()
    .reindex(
        BANK_ORDER,
        fill_value=0
    )
)


complaints_by_bank = pd.DataFrame({
    "bank":
        BANK_ORDER,

    "complaint_count":
        [
            int(bank_counts[bank])
            for bank in BANK_ORDER
        ],
})


complaints_by_bank[
    "percent_of_dataset"
] = (
    complaints_by_bank[
        "complaint_count"
    ]
    /
    len(df)
    *
    100
)


complaints_by_bank.to_csv(
    RESULTS_DIR
    / "step2_complaints_by_bank.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# 18. RESOLUTION SUMMARY BY BANK
# =============================================================================

resolution_rows = []


for bank in BANK_ORDER:

    all_bank = df.loc[
        df["bank"] == bank
    ]


    valid_bank = resolution_data.loc[
        resolution_data["bank"] == bank
    ]


    valid_n = len(
        valid_bank
    )


    invalid_n = (
        len(all_bank)
        -
        valid_n
    )


    resolved_n = int(
        (
            valid_bank[
                "resolution"
            ]
            == "Çözüldü"
        )
        .sum()
    )


    unresolved_n = int(
        (
            valid_bank[
                "resolution"
            ]
            == "Çözülmedi"
        )
        .sum()
    )


    resolution_rows.append({

        "bank":
            bank,

        "total_complaints":
            len(all_bank),

        "valid_resolution_n":
            valid_n,

        "missing_or_invalid_resolution_n":
            invalid_n,

        "resolved_n":
            resolved_n,

        "resolved_percent_within_valid":
            (
                resolved_n
                / valid_n
                * 100
                if valid_n > 0
                else np.nan
            ),

        "unresolved_n":
            unresolved_n,

        "unresolved_percent_within_valid":
            (
                unresolved_n
                / valid_n
                * 100
                if valid_n > 0
                else np.nan
            ),
    })


resolution_summary = pd.DataFrame(
    resolution_rows
)


resolution_summary.to_csv(
    RESULTS_DIR
    / "step2_resolution_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# 19. MONTHLY COMPLAINT COUNTS
# =============================================================================

monthly_complaints = (
    df.groupby(
        [
            "bank",
            "month",
        ],
        observed=True
    )
    .size()
    .rename(
        "complaint_count"
    )
    .reset_index()
)


full_month_index = (
    pd.MultiIndex
    .from_product(
        [
            BANK_ORDER,
            MONTH_ORDER,
        ],
        names=[
            "bank",
            "month",
        ]
    )
)


monthly_complaints = (
    monthly_complaints
    .set_index(
        [
            "bank",
            "month",
        ]
    )
    .reindex(
        full_month_index,
        fill_value=0
    )
    .reset_index()
)


monthly_complaints.to_csv(
    RESULTS_DIR
    / "step2_monthly_complaints.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# 20. MONTHLY RESOLUTION
# =============================================================================

monthly_resolution = (
    resolution_data
    .groupby(
        [
            "bank",
            "month",
            "resolution",
        ],
        observed=True
    )
    .size()
    .rename("count")
    .reset_index()
)


full_index = (
    pd.MultiIndex
    .from_product(
        [
            BANK_ORDER,
            MONTH_ORDER,
            RESOLUTION_ORDER,
        ],
        names=[
            "bank",
            "month",
            "resolution",
        ]
    )
)


monthly_resolution = (
    monthly_resolution
    .set_index(
        [
            "bank",
            "month",
            "resolution",
        ]
    )
    .reindex(
        full_index,
        fill_value=0
    )
    .reset_index()
)


monthly_resolution[
    "valid_resolution_n_in_bank_month"
] = (
    monthly_resolution
    .groupby(
        [
            "bank",
            "month",
        ]
    )["count"]
    .transform("sum")
)


monthly_resolution[
    "percent_within_bank_month"
] = np.where(

    monthly_resolution[
        "valid_resolution_n_in_bank_month"
    ] > 0,

    monthly_resolution["count"]
    /
    monthly_resolution[
        "valid_resolution_n_in_bank_month"
    ]
    *
    100,

    np.nan
)


monthly_resolution.to_csv(
    RESULTS_DIR
    / "step2_monthly_resolution.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# 21. SATISFACTION FREQUENCY BY BANK
# =============================================================================

satisfaction_frequency_rows = []


for bank in BANK_ORDER:

    subset = df.loc[
        (df["bank"] == bank)
        &
        (df["satisfaction_valid"])
    ]


    valid_n = len(
        subset
    )


    for score in range(
        SATISFACTION_MIN,
        SATISFACTION_MAX + 1
    ):

        count = int(
            (
                subset[
                    "satisfaction_analysis"
                ]
                == score
            )
            .sum()
        )


        satisfaction_frequency_rows.append({

            "bank":
                bank,

            "satisfaction_score":
                score,

            "count":
                count,

            "percent_among_valid_satisfaction":
                (
                    count
                    / valid_n
                    * 100
                    if valid_n > 0
                    else np.nan
                ),

            "valid_satisfaction_n":
                valid_n,
        })


satisfaction_frequency = pd.DataFrame(
    satisfaction_frequency_rows
)


satisfaction_frequency.to_csv(
    RESULTS_DIR
    / "step2_satisfaction_frequency_by_bank.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# 22. SATISFACTION SUMMARY BY BANK
# =============================================================================

satisfaction_summary_rows = []


for bank in BANK_ORDER:

    subset = df.loc[
        df["bank"] == bank
    ]


    result = satisfaction_summary(
        subset[
            "satisfaction_analysis"
        ]
    )


    missing_n = (
        len(subset)
        -
        result["valid_n"]
    )


    satisfaction_summary_rows.append({

        "bank":
            bank,

        "total_complaints":
            len(subset),

        "valid_satisfaction_n":
            result["valid_n"],

        "missing_or_invalid_satisfaction_n":
            missing_n,

        "missing_or_invalid_satisfaction_percent":
            (
                missing_n
                / len(subset)
                * 100
                if len(subset) > 0
                else np.nan
            ),

        "mode_most_frequent":
            result["mode"],

        "median":
            result["median"],

        "q1":
            result["q1"],

        "q3":
            result["q3"],

        "iqr":
            result["iqr"],
    })


satisfaction_summary_df = (
    pd.DataFrame(
        satisfaction_summary_rows
    )
)


satisfaction_summary_df.to_csv(
    RESULTS_DIR
    / "step2_satisfaction_summary_by_bank.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# 23. SATISFACTION BY RESOLUTION STATUS
# =============================================================================

satisfaction_resolution_rows = []


for bank in BANK_ORDER:

    for status in RESOLUTION_ORDER:

        subset = df.loc[
            (df["bank"] == bank)
            &
            (df["resolution"] == status)
        ]


        result = satisfaction_summary(
            subset[
                "satisfaction_analysis"
            ]
        )


        missing_n = (
            len(subset)
            -
            result["valid_n"]
        )


        satisfaction_resolution_rows.append({

            "bank":
                bank,

            "resolution_status":
                status,

            "complaint_n":
                len(subset),

            "valid_satisfaction_n":
                result["valid_n"],

            "missing_satisfaction_n":
                missing_n,

            "missing_satisfaction_percent":
                (
                    missing_n
                    / len(subset)
                    * 100
                    if len(subset) > 0
                    else np.nan
                ),

            "mode_most_frequent":
                result["mode"],

            "median":
                result["median"],

            "q1":
                result["q1"],

            "q3":
                result["q3"],

            "iqr":
                result["iqr"],
        })


satisfaction_by_resolution = (
    pd.DataFrame(
        satisfaction_resolution_rows
    )
)


satisfaction_by_resolution.to_csv(
    RESULTS_DIR
    / "step2_satisfaction_by_resolution.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# 24. RESOLUTION × SATISFACTION FREQUENCY
# =============================================================================

resolution_satisfaction_rows = []


for bank in BANK_ORDER:

    for status in RESOLUTION_ORDER:

        subset = df.loc[
            (df["bank"] == bank)
            &
            (df["resolution"] == status)
            &
            (df["satisfaction_valid"])
        ]


        denominator = len(
            subset
        )


        for score in range(
            SATISFACTION_MIN,
            SATISFACTION_MAX + 1
        ):

            count = int(
                (
                    subset[
                        "satisfaction_analysis"
                    ]
                    == score
                )
                .sum()
            )


            resolution_satisfaction_rows.append({

                "bank":
                    bank,

                "resolution_status":
                    status,

                "satisfaction_score":
                    score,

                "count":
                    count,

                "percent_within_resolution_group":
                    (
                        count
                        / denominator
                        * 100
                        if denominator > 0
                        else np.nan
                    ),

                "valid_satisfaction_n":
                    denominator,
            })


resolution_x_satisfaction = (
    pd.DataFrame(
        resolution_satisfaction_rows
    )
)


resolution_x_satisfaction.to_csv(
    RESULTS_DIR
    / "step2_resolution_x_satisfaction.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# 25. ANSWERED SUMMARY
# =============================================================================

answered_rows = []


for bank in BANK_ORDER:

    subset = df.loc[
        df["bank"] == bank
    ]


    total = len(
        subset
    )


    for status in ANSWERED_ORDER:

        count = int(
            (
                subset[
                    "answered_analysis"
                ]
                == status
            )
            .sum()
        )


        answered_rows.append({

            "bank":
                bank,

            "answered_status":
                status,

            "count":
                count,

            "percent_within_bank":
                (
                    count
                    / total
                    * 100
                    if total > 0
                    else np.nan
                ),

            "bank_complaint_n":
                total,
        })


answered_summary = pd.DataFrame(
    answered_rows
)


answered_summary.to_csv(
    RESULTS_DIR
    / "step2_answered_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# 26. ANSWERED SOURCE-QUALITY AUDIT
# =============================================================================

answered_source_audit = (
    df.groupby(
        [
            "bank",
            "answered_source_status",
        ],
        observed=True
    )
    .size()
    .rename("count")
    .reset_index()
)


answered_source_audit[
    "percent_within_bank"
] = (
    answered_source_audit[
        "count"
    ]
    /
    answered_source_audit
    .groupby("bank")[
        "count"
    ]
    .transform("sum")
    *
    100
)


answered_source_audit.to_csv(
    RESULTS_DIR
    / "step2_answered_source_audit.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# 27. ANSWERED STATUS × RESOLUTION
# =============================================================================

answered_resolution_rows = []


for bank in BANK_ORDER:

    for resolution_status in RESOLUTION_ORDER:

        subset = df.loc[
            (df["bank"] == bank)
            &
            (
                df["resolution"]
                == resolution_status
            )
        ]


        denominator = len(
            subset
        )


        for answered_status in ANSWERED_ORDER:

            count = int(
                (
                    subset[
                        "answered_analysis"
                    ]
                    == answered_status
                )
                .sum()
            )


            answered_resolution_rows.append({

                "bank":
                    bank,

                "resolution_status":
                    resolution_status,

                "answered_status":
                    answered_status,

                "count":
                    count,

                "percent_within_resolution_group":
                    (
                        count
                        / denominator
                        * 100
                        if denominator > 0
                        else np.nan
                    ),

                "resolution_group_n":
                    denominator,
            })


answered_by_resolution = (
    pd.DataFrame(
        answered_resolution_rows
    )
)


answered_by_resolution.to_csv(
    RESULTS_DIR
    / "step2_answered_by_resolution.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# 28. COMPANY REPLY SUMMARY
# =============================================================================

company_reply_rows = []


for bank in BANK_ORDER:

    subset = df.loc[
        df["bank"] == bank
    ]


    total = len(
        subset
    )


    available = int(
        subset[
            "company_reply_available"
        ].sum()
    )


    company_reply_rows.append({

        "bank":
            bank,

        "complaint_n":
            total,

        "company_reply_available_n":
            available,

        "company_reply_not_available_n":
            total - available,

        "company_reply_available_percent":
            (
                available
                / total
                * 100
                if total > 0
                else np.nan
            ),
    })


company_reply_summary = (
    pd.DataFrame(
        company_reply_rows
    )
)


company_reply_summary.to_csv(
    RESULTS_DIR
    / "step2_company_reply_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# 29. COMPANY REPLY × RESOLUTION
# =============================================================================

reply_resolution_rows = []


for bank in BANK_ORDER:

    for status in RESOLUTION_ORDER:

        subset = df.loc[
            (df["bank"] == bank)
            &
            (df["resolution"] == status)
        ]


        denominator = len(
            subset
        )


        available = int(
            subset[
                "company_reply_available"
            ].sum()
        )


        reply_resolution_rows.append({

            "bank":
                bank,

            "resolution_status":
                status,

            "complaint_n":
                denominator,

            "company_reply_available_n":
                available,

            "company_reply_available_percent":
                (
                    available
                    / denominator
                    * 100
                    if denominator > 0
                    else np.nan
                ),
        })


company_reply_by_resolution = (
    pd.DataFrame(
        reply_resolution_rows
    )
)


company_reply_by_resolution.to_csv(
    RESULTS_DIR
    / "step2_company_reply_by_resolution.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# 30. KEYWORD AVAILABILITY
# =============================================================================

df["keywords_available"] = (
    ~missing_mask(
        df["keywords"]
    )
)


keyword_rows = []


for bank in BANK_ORDER:

    subset = df.loc[
        df["bank"] == bank
    ]


    total = len(
        subset
    )


    available = int(
        subset[
            "keywords_available"
        ].sum()
    )


    keyword_rows.append({

        "bank":
            bank,

        "complaint_n":
            total,

        "keywords_available_n":
            available,

        "keywords_missing_n":
            total - available,

        "keywords_available_percent":
            (
                available
                / total
                * 100
                if total > 0
                else np.nan
            ),
    })


keyword_availability = pd.DataFrame(
    keyword_rows
)


keyword_availability.to_csv(
    RESULTS_DIR
    / "step2_keyword_availability.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# 31. RAW KEYWORD FREQUENCY
# =============================================================================

keyword_frequency_rows = []


for bank in BANK_ORDER:

    subset = df.loc[
        (df["bank"] == bank)
        &
        (df["keywords_available"])
    ]


    counts = (
        subset["keywords"]
        .astype(str)
        .str.strip()
        .value_counts()
        .head(50)
    )


    for rank, (
        raw_keyword,
        count
    ) in enumerate(
        counts.items(),
        start=1
    ):

        keyword_frequency_rows.append({

            "bank":
                bank,

            "rank":
                rank,

            "raw_keyword_value":
                raw_keyword,

            "count":
                int(count),
        })


raw_keyword_frequency = (
    pd.DataFrame(
        keyword_frequency_rows
    )
)


raw_keyword_frequency.to_csv(
    RESULTS_DIR
    / "step2_raw_keyword_frequency.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# 32. CREATE STATISTICS / OUTPUT EXPLANATION FILE
# =============================================================================

explanation_rows = [

    {
        "output_file": "step2_complaints_by_bank.csv",
        "statistic_or_variable": "complaint_count",
        "meaning": "Number of complaint records belonging to each bank.",
        "calculation": "Count of rows for each bank.",
        "denominator": "Not applicable for count.",
        "missing_handling": "Bank identity is validated in Step 1.",
        "interpretation": "Complaint volume in the collected dataset; not complaints per customer."
    },

    {
        "output_file": "step2_complaints_by_bank.csv",
        "statistic_or_variable": "percent_of_dataset",
        "meaning": "Share of the complete complaint dataset belonging to each bank.",
        "calculation": "Bank complaint count / all complaints × 100.",
        "denominator": "All complaints in Step 1 dataset.",
        "missing_handling": "Not applicable after bank validation.",
        "interpretation": "Dataset composition, not customer-level complaint rate."
    },

    {
        "output_file": "step2_resolution_summary.csv",
        "statistic_or_variable": "resolved_n",
        "meaning": "Number of complaints explicitly classified as Çözüldü.",
        "calculation": "Count where is_resolved = Çözüldü.",
        "denominator": "Not applicable for count.",
        "missing_handling": "Missing/invalid resolution is excluded.",
        "interpretation": "Observed resolved complaint count."
    },

    {
        "output_file": "step2_resolution_summary.csv",
        "statistic_or_variable": "unresolved_n",
        "meaning": "Number of complaints explicitly classified as Çözülmedi.",
        "calculation": "Count where is_resolved = Çözülmedi.",
        "denominator": "Not applicable for count.",
        "missing_handling": "Missing/invalid resolution is not automatically unresolved.",
        "interpretation": "Observed unresolved complaint count."
    },

    {
        "output_file": "step2_resolution_summary.csv",
        "statistic_or_variable": "resolved_percent_within_valid",
        "meaning": "Percentage of valid-resolution complaints resolved within each bank.",
        "calculation": "resolved_n / valid_resolution_n × 100.",
        "denominator": "Valid resolution records within the same bank.",
        "missing_handling": "Unknown resolution excluded from denominator.",
        "interpretation": "Descriptive resolution proportion only."
    },

    {
        "output_file": "step2_monthly_complaints.csv",
        "statistic_or_variable": "complaint_count",
        "meaning": "Number of complaints recorded for a bank in a particular month.",
        "calculation": "Count by bank and month.",
        "denominator": "Not applicable for count.",
        "missing_handling": "All dates were validated in Step 1.",
        "interpretation": "Monthly complaint volume in the collected dataset."
    },

    {
        "output_file": "step2_monthly_resolution.csv",
        "statistic_or_variable": "percent_within_bank_month",
        "meaning": "Resolved or unresolved share within the same bank and month.",
        "calculation": "Status count / valid resolution records in same bank-month × 100.",
        "denominator": "Valid resolution complaints for same bank and month.",
        "missing_handling": "Unknown resolution excluded.",
        "interpretation": "Descriptive monthly resolution composition."
    },

    {
        "output_file": "step2_satisfaction_frequency_by_bank.csv",
        "statistic_or_variable": "percent_among_valid_satisfaction",
        "meaning": "Percentage of valid satisfaction responses represented by each score.",
        "calculation": "Score count / valid satisfaction responses within bank × 100.",
        "denominator": "Valid satisfaction responses within same bank.",
        "missing_handling": "Missing/invalid satisfaction excluded and reported elsewhere.",
        "interpretation": "Ordinal satisfaction distribution."
    },

    {
        "output_file": "step2_satisfaction_summary_by_bank.csv",
        "statistic_or_variable": "mode_most_frequent",
        "meaning": "Most frequently occurring valid satisfaction level.",
        "calculation": "Statistical mode; all tied modes reported.",
        "denominator": "Valid satisfaction observations.",
        "missing_handling": "Missing/invalid satisfaction excluded.",
        "interpretation": "Most commonly observed satisfaction score."
    },

    {
        "output_file": "step2_satisfaction_summary_by_bank.csv",
        "statistic_or_variable": "median",
        "meaning": "Middle ordered satisfaction response.",
        "calculation": "50th percentile.",
        "denominator": "Valid satisfaction observations.",
        "missing_handling": "Missing/invalid satisfaction excluded.",
        "interpretation": "Secondary ordinal central tendency; not the most frequent value."
    },

    {
        "output_file": "step2_satisfaction_summary_by_bank.csv",
        "statistic_or_variable": "iqr",
        "meaning": "Spread of the middle 50% of satisfaction responses.",
        "calculation": "Q3 - Q1.",
        "denominator": "Valid satisfaction observations.",
        "missing_handling": "Missing/invalid satisfaction excluded.",
        "interpretation": "Secondary ordinal dispersion measure."
    },

    {
        "output_file": "step2_answered_summary.csv",
        "statistic_or_variable": "Answered",
        "meaning": "Complaint explicitly marked as answered.",
        "calculation": "answered = True, 1, Yes, Evet or Answered.",
        "denominator": "All complaints within bank.",
        "missing_handling": "Missing values are not counted as answered.",
        "interpretation": "Explicit positive answer status."
    },

    {
        "output_file": "step2_answered_summary.csv",
        "statistic_or_variable": "Not answered",
        "meaning": "Complaint not explicitly identified as answered.",
        "calculation": "Explicit negative + missing + blank + unrecognized values.",
        "denominator": "All complaints within bank.",
        "missing_handling": "Missing/unrecognized is classified as Not answered.",
        "interpretation": "Absence of explicit positive answered status."
    },

    {
        "output_file": "step2_answered_source_audit.csv",
        "statistic_or_variable": "answered_source_status",
        "meaning": "Original quality/status of answered source field.",
        "calculation": "Classified as explicit positive, explicit negative, missing or unrecognized.",
        "denominator": "All complaints within bank.",
        "missing_handling": "Missing is retained as a source-audit category.",
        "interpretation": "Data-quality audit only; not a third analytical answer category."
    },

    {
        "output_file": "step2_answered_by_resolution.csv",
        "statistic_or_variable": "percent_within_resolution_group",
        "meaning": "Answered/Not answered composition within each resolution group.",
        "calculation": "Answer-status count / complaints in same bank-resolution group × 100.",
        "denominator": "Complaints in same bank and valid resolution group.",
        "missing_handling": "Missing answered status defaults to Not answered.",
        "interpretation": "Descriptive association only; no causal inference."
    },

    {
        "output_file": "step2_company_reply_summary.csv",
        "statistic_or_variable": "company_reply_available",
        "meaning": "Whether non-empty company reply text exists.",
        "calculation": "company_reply is not missing or blank.",
        "denominator": "All complaints within bank.",
        "missing_handling": "Missing/blank means reply text not available.",
        "interpretation": "Reply-text availability only."
    },

    {
        "output_file": "step2_company_reply_by_resolution.csv",
        "statistic_or_variable": "company_reply_available_percent",
        "meaning": "Share of complaints with company reply text within each resolution group.",
        "calculation": "Reply available / complaints in same bank-resolution group × 100.",
        "denominator": "Complaints in same bank-resolution group.",
        "missing_handling": "Missing reply text counted as unavailable.",
        "interpretation": "Descriptive relationship only."
    },

    {
        "output_file": "step2_keyword_availability.csv",
        "statistic_or_variable": "keywords_available",
        "meaning": "Whether the complaint contains a populated keywords field.",
        "calculation": "keywords is non-missing and non-blank.",
        "denominator": "All complaints within bank.",
        "missing_handling": "Missing keyword field classified as unavailable.",
        "interpretation": "Assesses suitability for later NLP/topic-model experiments."
    },

    {
        "output_file": "step2_raw_keyword_frequency.csv",
        "statistic_or_variable": "count",
        "meaning": "Frequency of each complete raw keyword-field value.",
        "calculation": "Exact raw keyword string frequency before tokenization.",
        "denominator": "Complaints with available keyword values.",
        "missing_handling": "Missing keywords excluded.",
        "interpretation": "Preliminary raw-field inspection; not yet an NLP topic result."
    },
]


explanation_df = pd.DataFrame(
    explanation_rows
)


explanation_df.to_csv(
    RESULTS_DIR
    / "step2_statistics_explanations.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# 33. SAVE STEP 2 ANALYSIS DATASET
# =============================================================================

df.to_csv(
    RESULTS_DIR
    / "step2_analysis_dataset.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# 34. SAVE CONFIGURATION
# =============================================================================

config = {

    "step": 2,

    "analysis_type":
        "Descriptive EDA only",

    "primary_outcome":
        "is_resolved",

    "resolution_definition": {

        "resolved":
            "Çözüldü",

        "unresolved":
            "Çözülmedi",

        "missing_resolution":
            "Excluded from resolution denominator and reported separately"
    },

    "answered_definition": {

        "analytical_categories": [
            "Answered",
            "Not answered"
        ],

        "answered_values": [
            "True",
            "1",
            "Yes",
            "Evet",
            "Answered"
        ],

        "not_answered_values": [
            "False",
            "0",
            "No",
            "Hayır",
            "Not answered",
            "Missing",
            "Blank",
            "Unrecognized"
        ],

        "missing_default":
            "Not answered",

        "unrecognized_default":
            "Not answered",

        "source_quality_preserved":
            True
    },

    "satisfaction": {

        "measurement_level":
            "ordinal",

        "primary_description":
            "frequency distribution",

        "most_frequent_statistic":
            "mode",

        "secondary_center":
            "median",

        "secondary_dispersion":
            "Q1, Q3, IQR",

        "mean_as_primary_measure":
            False
    },

    "inferential_statistics": {

        "performed":
            False,

        "planned_for":
            "Step 6"
    },

    "keywords": {

        "modified":
            False,

        "tokenized":
            False,

        "current_use":
            "availability and raw inspection only"
    },

    "charts": {

        "generated":
            True,

        "directory":
            str(CHARTS_DIR),

        "purpose":
            "Descriptive visualization of Step 2 analytical outputs"
    }
}


with open(
    RESULTS_DIR
    / "step2_config.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        config,
        file,
        ensure_ascii=False,
        indent=4
    )


# =============================================================================
# 35. CHART — COMPLAINTS BY BANK
# =============================================================================
#
# Corresponds to:
# step2_complaints_by_bank.csv
# =============================================================================

fig, ax = plt.subplots(
    figsize=(9, 6)
)


ax.bar(
    complaints_by_bank["bank"],
    complaints_by_bank["complaint_count"]
)


ax.set_title(
    "Complaint Count by Bank"
)

ax.set_xlabel(
    "Bank"
)

ax.set_ylabel(
    "Number of Complaints"
)


add_bar_labels(
    ax,
    decimals=0
)


fig.tight_layout()


fig.savefig(
    CHARTS_DIR
    / "01_complaints_by_bank.png",
    dpi=300,
    bbox_inches="tight"
)


plt.close(fig)


# =============================================================================
# 36. CHART — RESOLUTION SUMMARY BY BANK
# =============================================================================
#
# Corresponds to:
# step2_resolution_summary.csv
#
# Uses percentages because bank complaint volumes differ.
# =============================================================================

x = np.arange(
    len(BANK_ORDER)
)

width = 0.35


plot_resolution = (
    resolution_summary
    .set_index("bank")
    .reindex(BANK_ORDER)
)


fig, ax = plt.subplots(
    figsize=(10, 6)
)


ax.bar(
    x - width / 2,
    plot_resolution[
        "resolved_percent_within_valid"
    ],
    width,
    label="Resolved"
)


ax.bar(
    x + width / 2,
    plot_resolution[
        "unresolved_percent_within_valid"
    ],
    width,
    label="Unresolved"
)


ax.set_xticks(
    x
)

ax.set_xticklabels(
    BANK_ORDER
)

ax.set_ylim(
    0,
    100
)

ax.set_title(
    "Resolved and Unresolved Complaints by Bank"
)

ax.set_xlabel(
    "Bank"
)

ax.set_ylabel(
    "Percentage of Valid Resolution Records"
)

ax.legend()


add_bar_labels(
    ax,
    decimals=1,
    suffix="%"
)


fig.tight_layout()


fig.savefig(
    CHARTS_DIR
    / "02_resolution_summary_by_bank.png",
    dpi=300,
    bbox_inches="tight"
)


plt.close(fig)


# =============================================================================
# 37. CHART — MONTHLY COMPLAINTS
# =============================================================================
#
# Corresponds to:
# step2_monthly_complaints.csv
# =============================================================================

fig, ax = plt.subplots(
    figsize=(12, 7)
)


for bank in BANK_ORDER:

    temp = (
        monthly_complaints
        .loc[
            monthly_complaints["bank"] == bank
        ]
        .set_index("month")
        .reindex(MONTH_ORDER)
        .reset_index()
    )


    ax.plot(
        temp["month"],
        temp["complaint_count"],
        marker="o",
        label=bank
    )


ax.set_title(
    "Monthly Complaint Distribution by Bank"
)

ax.set_xlabel(
    "Month"
)

ax.set_ylabel(
    "Number of Complaints"
)

ax.tick_params(
    axis="x",
    rotation=45
)

ax.legend()


fig.tight_layout()


fig.savefig(
    CHARTS_DIR
    / "03_monthly_complaints.png",
    dpi=300,
    bbox_inches="tight"
)


plt.close(fig)


# =============================================================================
# 38. CHARTS — MONTHLY RESOLUTION BY BANK
# =============================================================================
#
# Corresponds to:
# step2_monthly_resolution.csv
#
# One chart per bank improves readability.
# =============================================================================

for bank in BANK_ORDER:

    temp = monthly_resolution.loc[
        monthly_resolution["bank"] == bank
    ]


    fig, ax = plt.subplots(
        figsize=(12, 7)
    )


    for status in RESOLUTION_ORDER:

        status_data = (
            temp.loc[
                temp["resolution"] == status
            ]
            .set_index("month")
            .reindex(MONTH_ORDER)
            .reset_index()
        )


        ax.plot(
            status_data["month"],
            status_data[
                "percent_within_bank_month"
            ],
            marker="o",
            label=status
        )


    ax.set_ylim(
        0,
        100
    )

    ax.set_title(
        f"Monthly Resolution Distribution — {bank}"
    )

    ax.set_xlabel(
        "Month"
    )

    ax.set_ylabel(
        "Percentage Within Bank-Month"
    )

    ax.tick_params(
        axis="x",
        rotation=45
    )

    ax.legend()


    fig.tight_layout()


    fig.savefig(
        CHARTS_DIR
        / (
            "04_monthly_resolution_"
            + safe_filename(bank)
            + ".png"
        ),
        dpi=300,
        bbox_inches="tight"
    )


    plt.close(fig)


# =============================================================================
# 39. CHART — SATISFACTION FREQUENCY BY BANK
# =============================================================================
#
# Corresponds to:
# step2_satisfaction_frequency_by_bank.csv
#
# Displays the full ordinal distribution.
# =============================================================================

x = np.arange(
    SATISFACTION_MIN,
    SATISFACTION_MAX + 1
)

width = 0.25


fig, ax = plt.subplots(
    figsize=(11, 7)
)


for index, bank in enumerate(BANK_ORDER):

    temp = (
        satisfaction_frequency
        .loc[
            satisfaction_frequency["bank"] == bank
        ]
        .set_index("satisfaction_score")
        .reindex(
            range(
                SATISFACTION_MIN,
                SATISFACTION_MAX + 1
            )
        )
    )


    offset = (
        index - 1
    ) * width


    ax.bar(
        x + offset,
        temp[
            "percent_among_valid_satisfaction"
        ],
        width,
        label=bank
    )


ax.set_xticks(
    x
)

ax.set_xticklabels(
    [str(score) for score in x]
)

ax.set_title(
    "Satisfaction Distribution by Bank"
)

ax.set_xlabel(
    "Satisfaction Score"
)

ax.set_ylabel(
    "Percentage of Valid Satisfaction Responses"
)

ax.legend()


fig.tight_layout()


fig.savefig(
    CHARTS_DIR
    / "05_satisfaction_frequency_by_bank.png",
    dpi=300,
    bbox_inches="tight"
)


plt.close(fig)


# =============================================================================
# 40. CHART — SATISFACTION SUMMARY BY BANK
# =============================================================================
#
# Corresponds to:
# step2_satisfaction_summary_by_bank.csv
#
# Because mode can contain tied values, the visual focuses on:
#
# median + Q1/Q3
#
# The mode remains available in the CSV and explanation file.
# =============================================================================

plot_sat_summary = (
    satisfaction_summary_df
    .set_index("bank")
    .reindex(BANK_ORDER)
)


median_values = (
    plot_sat_summary["median"]
    .astype(float)
    .to_numpy()
)


q1_values = (
    plot_sat_summary["q1"]
    .astype(float)
    .to_numpy()
)


q3_values = (
    plot_sat_summary["q3"]
    .astype(float)
    .to_numpy()
)


lower_error = (
    median_values
    -
    q1_values
)


upper_error = (
    q3_values
    -
    median_values
)


fig, ax = plt.subplots(
    figsize=(9, 6)
)


ax.errorbar(
    BANK_ORDER,
    median_values,
    yerr=[
        lower_error,
        upper_error
    ],
    fmt="o",
    capsize=6
)


ax.set_ylim(
    SATISFACTION_MIN - 0.5,
    SATISFACTION_MAX + 0.5
)

ax.set_title(
    "Median Satisfaction and Interquartile Range by Bank"
)

ax.set_xlabel(
    "Bank"
)

ax.set_ylabel(
    "Satisfaction Score"
)


fig.tight_layout()


fig.savefig(
    CHARTS_DIR
    / "06_satisfaction_summary_by_bank.png",
    dpi=300,
    bbox_inches="tight"
)


plt.close(fig)


# =============================================================================
# 41. CHART — SATISFACTION BY RESOLUTION
# =============================================================================
#
# Corresponds to:
# step2_satisfaction_by_resolution.csv
#
# Shows median satisfaction by resolution group.
# =============================================================================

plot_sat_resolution = (
    satisfaction_by_resolution
    .pivot(
        index="bank",
        columns="resolution_status",
        values="median"
    )
    .reindex(
        index=BANK_ORDER,
        columns=RESOLUTION_ORDER
    )
)


x = np.arange(
    len(BANK_ORDER)
)

width = 0.35


fig, ax = plt.subplots(
    figsize=(10, 6)
)


ax.bar(
    x - width / 2,
    plot_sat_resolution[
        "Çözülmedi"
    ],
    width,
    label="Unresolved"
)


ax.bar(
    x + width / 2,
    plot_sat_resolution[
        "Çözüldü"
    ],
    width,
    label="Resolved"
)


ax.set_xticks(
    x
)

ax.set_xticklabels(
    BANK_ORDER
)

ax.set_ylim(
    0,
    SATISFACTION_MAX + 0.5
)

ax.set_title(
    "Median Satisfaction by Resolution Status"
)

ax.set_xlabel(
    "Bank"
)

ax.set_ylabel(
    "Median Satisfaction Score"
)

ax.legend()


add_bar_labels(
    ax,
    decimals=1
)


fig.tight_layout()


fig.savefig(
    CHARTS_DIR
    / "07_satisfaction_by_resolution.png",
    dpi=300,
    bbox_inches="tight"
)


plt.close(fig)


# =============================================================================
# 42. CHARTS — RESOLUTION × SATISFACTION
# =============================================================================
#
# Corresponds to:
# step2_resolution_x_satisfaction.csv
#
# One chart per bank.
#
# Each chart compares the complete satisfaction distribution between:
#
# resolved
# unresolved
# =============================================================================

for bank in BANK_ORDER:

    temp = (
        resolution_x_satisfaction
        .loc[
            resolution_x_satisfaction["bank"] == bank
        ]
    )


    pivot = (
        temp
        .pivot(
            index="satisfaction_score",
            columns="resolution_status",
            values="percent_within_resolution_group"
        )
        .reindex(
            index=range(
                SATISFACTION_MIN,
                SATISFACTION_MAX + 1
            ),
            columns=RESOLUTION_ORDER
        )
    )


    x = np.arange(
        SATISFACTION_MIN,
        SATISFACTION_MAX + 1
    )

    width = 0.35


    fig, ax = plt.subplots(
        figsize=(10, 6)
    )


    ax.bar(
        x - width / 2,
        pivot["Çözülmedi"],
        width,
        label="Unresolved"
    )


    ax.bar(
        x + width / 2,
        pivot["Çözüldü"],
        width,
        label="Resolved"
    )


    ax.set_xticks(
        x
    )

    ax.set_xticklabels(
        [str(score) for score in x]
    )

    ax.set_title(
        f"Satisfaction Distribution by Resolution — {bank}"
    )

    ax.set_xlabel(
        "Satisfaction Score"
    )

    ax.set_ylabel(
        "Percentage Within Resolution Group"
    )

    ax.legend()


    fig.tight_layout()


    fig.savefig(
        CHARTS_DIR
        / (
            "08_resolution_x_satisfaction_"
            + safe_filename(bank)
            + ".png"
        ),
        dpi=300,
        bbox_inches="tight"
    )


    plt.close(fig)


# =============================================================================
# 43. CHART — ANSWERED SUMMARY
# =============================================================================
#
# Corresponds to:
# step2_answered_summary.csv
# =============================================================================

answered_pivot = (
    answered_summary
    .pivot(
        index="bank",
        columns="answered_status",
        values="percent_within_bank"
    )
    .reindex(
        index=BANK_ORDER,
        columns=ANSWERED_ORDER
    )
)


x = np.arange(
    len(BANK_ORDER)
)

width = 0.35


fig, ax = plt.subplots(
    figsize=(10, 6)
)


ax.bar(
    x - width / 2,
    answered_pivot[
        "Not answered"
    ],
    width,
    label="Not answered"
)


ax.bar(
    x + width / 2,
    answered_pivot[
        "Answered"
    ],
    width,
    label="Answered"
)


ax.set_xticks(
    x
)

ax.set_xticklabels(
    BANK_ORDER
)

ax.set_ylim(
    0,
    100
)

ax.set_title(
    "Answered and Not Answered Complaints by Bank"
)

ax.set_xlabel(
    "Bank"
)

ax.set_ylabel(
    "Percentage Within Bank"
)

ax.legend()


add_bar_labels(
    ax,
    decimals=1,
    suffix="%"
)


fig.tight_layout()


fig.savefig(
    CHARTS_DIR
    / "09_answered_summary.png",
    dpi=300,
    bbox_inches="tight"
)


plt.close(fig)


# =============================================================================
# 44. CHART — ANSWERED SOURCE AUDIT
# =============================================================================
#
# Corresponds to:
# step2_answered_source_audit.csv
#
# This is a DATA QUALITY chart.
# =============================================================================

source_categories = [
    "Explicitly answered",
    "Explicitly not answered",
    "Missing",
    "Unrecognized → treated as not answered",
]


source_pivot = (
    answered_source_audit
    .pivot(
        index="bank",
        columns="answered_source_status",
        values="percent_within_bank"
    )
    .reindex(
        index=BANK_ORDER,
        columns=source_categories,
        fill_value=0
    )
    .fillna(0)
)


x = np.arange(
    len(BANK_ORDER)
)

width = 0.18


fig, ax = plt.subplots(
    figsize=(12, 7)
)


for index, category in enumerate(
    source_categories
):

    offset = (
        index
        -
        (len(source_categories) - 1) / 2
    ) * width


    ax.bar(
        x + offset,
        source_pivot[category],
        width,
        label=category
    )


ax.set_xticks(
    x
)

ax.set_xticklabels(
    BANK_ORDER
)

ax.set_title(
    "Answered Source-Data Audit"
)

ax.set_xlabel(
    "Bank"
)

ax.set_ylabel(
    "Percentage Within Bank"
)

ax.legend(
    fontsize=8
)


fig.tight_layout()


fig.savefig(
    CHARTS_DIR
    / "10_answered_source_audit.png",
    dpi=300,
    bbox_inches="tight"
)


plt.close(fig)


# =============================================================================
# 45. CHARTS — ANSWERED BY RESOLUTION
# =============================================================================
#
# Corresponds to:
# step2_answered_by_resolution.csv
#
# One chart per bank.
# =============================================================================

for bank in BANK_ORDER:

    temp = (
        answered_by_resolution
        .loc[
            answered_by_resolution["bank"] == bank
        ]
    )


    pivot = (
        temp
        .pivot(
            index="resolution_status",
            columns="answered_status",
            values="percent_within_resolution_group"
        )
        .reindex(
            index=RESOLUTION_ORDER,
            columns=ANSWERED_ORDER
        )
    )


    x = np.arange(
        len(RESOLUTION_ORDER)
    )

    width = 0.35


    fig, ax = plt.subplots(
        figsize=(9, 6)
    )


    ax.bar(
        x - width / 2,
        pivot["Not answered"],
        width,
        label="Not answered"
    )


    ax.bar(
        x + width / 2,
        pivot["Answered"],
        width,
        label="Answered"
    )


    ax.set_xticks(
        x
    )

    ax.set_xticklabels(
        [
            "Unresolved",
            "Resolved"
        ]
    )

    ax.set_ylim(
        0,
        100
    )

    ax.set_title(
        f"Answered Status by Resolution — {bank}"
    )

    ax.set_xlabel(
        "Resolution Status"
    )

    ax.set_ylabel(
        "Percentage Within Resolution Group"
    )

    ax.legend()


    add_bar_labels(
        ax,
        decimals=1,
        suffix="%"
    )


    fig.tight_layout()


    fig.savefig(
        CHARTS_DIR
        / (
            "11_answered_by_resolution_"
            + safe_filename(bank)
            + ".png"
        ),
        dpi=300,
        bbox_inches="tight"
    )


    plt.close(fig)


# =============================================================================
# 46. CHART — COMPANY REPLY SUMMARY
# =============================================================================
#
# Corresponds to:
# step2_company_reply_summary.csv
# =============================================================================

company_reply_plot = (
    company_reply_summary
    .set_index("bank")
    .reindex(BANK_ORDER)
)


available_percent = (
    company_reply_plot[
        "company_reply_available_percent"
    ]
)


not_available_percent = (
    100
    -
    available_percent
)


x = np.arange(
    len(BANK_ORDER)
)

width = 0.35


fig, ax = plt.subplots(
    figsize=(10, 6)
)


ax.bar(
    x - width / 2,
    available_percent,
    width,
    label="Reply available"
)


ax.bar(
    x + width / 2,
    not_available_percent,
    width,
    label="Reply not available"
)


ax.set_xticks(
    x
)

ax.set_xticklabels(
    BANK_ORDER
)

ax.set_ylim(
    0,
    100
)

ax.set_title(
    "Company Reply Availability by Bank"
)

ax.set_xlabel(
    "Bank"
)

ax.set_ylabel(
    "Percentage Within Bank"
)

ax.legend()


add_bar_labels(
    ax,
    decimals=1,
    suffix="%"
)


fig.tight_layout()


fig.savefig(
    CHARTS_DIR
    / "12_company_reply_summary.png",
    dpi=300,
    bbox_inches="tight"
)


plt.close(fig)


# =============================================================================
# 47. CHARTS — COMPANY REPLY BY RESOLUTION
# =============================================================================
#
# Corresponds to:
# step2_company_reply_by_resolution.csv
#
# One chart per bank.
# =============================================================================

for bank in BANK_ORDER:

    temp = (
        company_reply_by_resolution
        .loc[
            company_reply_by_resolution["bank"] == bank
        ]
        .set_index("resolution_status")
        .reindex(RESOLUTION_ORDER)
    )


    fig, ax = plt.subplots(
        figsize=(8, 6)
    )


    bars = ax.bar(
        [
            "Unresolved",
            "Resolved"
        ],
        temp[
            "company_reply_available_percent"
        ]
    )


    ax.set_ylim(
        0,
        100
    )

    ax.set_title(
        f"Company Reply Availability by Resolution — {bank}"
    )

    ax.set_xlabel(
        "Resolution Status"
    )

    ax.set_ylabel(
        "Reply Available (%)"
    )


    labels = [
        (
            f"{value:.1f}%"
            if not pd.isna(value)
            else ""
        )
        for value in temp[
            "company_reply_available_percent"
        ]
    ]


    ax.bar_label(
        bars,
        labels=labels,
        padding=3
    )


    fig.tight_layout()


    fig.savefig(
        CHARTS_DIR
        / (
            "13_company_reply_by_resolution_"
            + safe_filename(bank)
            + ".png"
        ),
        dpi=300,
        bbox_inches="tight"
    )


    plt.close(fig)


# =============================================================================
# 48. CHART — KEYWORD AVAILABILITY
# =============================================================================
#
# Corresponds to:
# step2_keyword_availability.csv
# =============================================================================

keyword_plot = (
    keyword_availability
    .set_index("bank")
    .reindex(BANK_ORDER)
)


keyword_available = (
    keyword_plot[
        "keywords_available_percent"
    ]
)


keyword_missing = (
    100
    -
    keyword_available
)


x = np.arange(
    len(BANK_ORDER)
)

width = 0.35


fig, ax = plt.subplots(
    figsize=(10, 6)
)


ax.bar(
    x - width / 2,
    keyword_available,
    width,
    label="Keywords available"
)


ax.bar(
    x + width / 2,
    keyword_missing,
    width,
    label="Keywords missing"
)


ax.set_xticks(
    x
)

ax.set_xticklabels(
    BANK_ORDER
)

ax.set_ylim(
    0,
    100
)

ax.set_title(
    "Keyword Availability by Bank"
)

ax.set_xlabel(
    "Bank"
)

ax.set_ylabel(
    "Percentage Within Bank"
)

ax.legend()


add_bar_labels(
    ax,
    decimals=1,
    suffix="%"
)


fig.tight_layout()


fig.savefig(
    CHARTS_DIR
    / "14_keyword_availability.png",
    dpi=300,
    bbox_inches="tight"
)


plt.close(fig)


# =============================================================================
# 49. CHARTS — RAW KEYWORD FREQUENCY
# =============================================================================
#
# Corresponds to:
# step2_raw_keyword_frequency.csv
#
# The CSV retains the TOP 50 raw keyword values.
#
# For readability, the chart displays TOP 15 for each bank.
#
# IMPORTANT:
# These are complete RAW keyword-field values.
# They have NOT yet been tokenized or treated as NLP topics.
# =============================================================================

for bank in BANK_ORDER:

    temp = (
        raw_keyword_frequency
        .loc[
            raw_keyword_frequency["bank"] == bank
        ]
        .sort_values(
            "count",
            ascending=False
        )
        .head(15)
        .copy()
    )


    if temp.empty:
        continue


    temp = temp.sort_values(
        "count",
        ascending=True
    )


    labels = (
        temp[
            "raw_keyword_value"
        ]
        .astype(str)
        .str.slice(
            0,
            70
        )
    )


    fig, ax = plt.subplots(
        figsize=(12, 8)
    )


    ax.barh(
        labels,
        temp["count"]
    )


    ax.set_title(
        f"Top 15 Raw Keyword Values — {bank}"
    )

    ax.set_xlabel(
        "Frequency"
    )

    ax.set_ylabel(
        "Raw Keyword Value"
    )


    fig.tight_layout()


    fig.savefig(
        CHARTS_DIR
        / (
            "15_raw_keyword_frequency_"
            + safe_filename(bank)
            + ".png"
        ),
        dpi=300,
        bbox_inches="tight"
    )


    plt.close(fig)


# =============================================================================
# 50. CHART — OVERALL RESOLVED VS UNRESOLVED
# =============================================================================
#
# Additional main-outcome visualization.
#
# This uses all complaints with a valid resolution status.
# =============================================================================

overall_resolution = (
    resolution_data[
        "resolution"
    ]
    .value_counts()
    .reindex(
        RESOLUTION_ORDER,
        fill_value=0
    )
)


fig, ax = plt.subplots(
    figsize=(8, 6)
)


bars = ax.bar(
    [
        "Unresolved",
        "Resolved"
    ],
    overall_resolution.values
)


ax.set_title(
    "Overall Resolved and Unresolved Complaints"
)

ax.set_xlabel(
    "Resolution Status"
)

ax.set_ylabel(
    "Number of Complaints"
)


ax.bar_label(
    bars,
    labels=[
        f"{int(value):,}"
        for value in overall_resolution.values
    ],
    padding=3
)


fig.tight_layout()


fig.savefig(
    CHARTS_DIR
    / "16_overall_resolution_counts.png",
    dpi=300,
    bbox_inches="tight"
)


plt.close(fig)


# =============================================================================
# 51. CHART — MISSING / INVALID SATISFACTION
# =============================================================================
#
# Additional data-quality visualization corresponding to the missing
# satisfaction information already contained in the satisfaction summary CSV.
# =============================================================================

missing_sat_plot = (
    satisfaction_summary_df
    .set_index("bank")
    .reindex(BANK_ORDER)
)


fig, ax = plt.subplots(
    figsize=(9, 6)
)


bars = ax.bar(
    BANK_ORDER,
    missing_sat_plot[
        "missing_or_invalid_satisfaction_percent"
    ]
)


ax.set_title(
    "Missing or Invalid Satisfaction by Bank"
)

ax.set_xlabel(
    "Bank"
)

ax.set_ylabel(
    "Percentage of Complaints"
)


labels = [
    (
        f"{value:.1f}%"
        if not pd.isna(value)
        else ""
    )
    for value in missing_sat_plot[
        "missing_or_invalid_satisfaction_percent"
    ]
]


ax.bar_label(
    bars,
    labels=labels,
    padding=3
)


fig.tight_layout()


fig.savefig(
    CHARTS_DIR
    / "17_missing_satisfaction_by_bank.png",
    dpi=300,
    bbox_inches="tight"
)


plt.close(fig)


# =============================================================================
# 52. CREATE CHART INDEX
# =============================================================================
#
# This file explains which chart corresponds to which analytical CSV.
# =============================================================================

chart_index_rows = [

    {
        "source_csv":
            "step2_complaints_by_bank.csv",
        "chart_file":
            "01_complaints_by_bank.png",
        "chart_purpose":
            "Compare total complaint volume across banks."
    },

    {
        "source_csv":
            "step2_resolution_summary.csv",
        "chart_file":
            "02_resolution_summary_by_bank.png",
        "chart_purpose":
            "Compare resolved and unresolved percentages across banks."
    },

    {
        "source_csv":
            "step2_monthly_complaints.csv",
        "chart_file":
            "03_monthly_complaints.png",
        "chart_purpose":
            "Show monthly complaint trends for the three banks."
    },

    {
        "source_csv":
            "step2_monthly_resolution.csv",
        "chart_file":
            "04_monthly_resolution_[BANK].png",
        "chart_purpose":
            "Show monthly resolved/unresolved percentages separately for each bank."
    },

    {
        "source_csv":
            "step2_satisfaction_frequency_by_bank.csv",
        "chart_file":
            "05_satisfaction_frequency_by_bank.png",
        "chart_purpose":
            "Compare complete ordinal satisfaction distributions across banks."
    },

    {
        "source_csv":
            "step2_satisfaction_summary_by_bank.csv",
        "chart_file":
            "06_satisfaction_summary_by_bank.png",
        "chart_purpose":
            "Show median satisfaction and Q1-Q3 interval by bank."
    },

    {
        "source_csv":
            "step2_satisfaction_by_resolution.csv",
        "chart_file":
            "07_satisfaction_by_resolution.png",
        "chart_purpose":
            "Compare median satisfaction between resolved and unresolved complaints."
    },

    {
        "source_csv":
            "step2_resolution_x_satisfaction.csv",
        "chart_file":
            "08_resolution_x_satisfaction_[BANK].png",
        "chart_purpose":
            "Compare complete satisfaction distributions between resolved and unresolved complaints."
    },

    {
        "source_csv":
            "step2_answered_summary.csv",
        "chart_file":
            "09_answered_summary.png",
        "chart_purpose":
            "Compare Answered and Not answered complaint percentages across banks."
    },

    {
        "source_csv":
            "step2_answered_source_audit.csv",
        "chart_file":
            "10_answered_source_audit.png",
        "chart_purpose":
            "Visualize original answered-field data quality."
    },

    {
        "source_csv":
            "step2_answered_by_resolution.csv",
        "chart_file":
            "11_answered_by_resolution_[BANK].png",
        "chart_purpose":
            "Compare answer status within resolved and unresolved complaint groups."
    },

    {
        "source_csv":
            "step2_company_reply_summary.csv",
        "chart_file":
            "12_company_reply_summary.png",
        "chart_purpose":
            "Compare company-reply text availability across banks."
    },

    {
        "source_csv":
            "step2_company_reply_by_resolution.csv",
        "chart_file":
            "13_company_reply_by_resolution_[BANK].png",
        "chart_purpose":
            "Compare company-reply availability between resolved and unresolved complaints."
    },

    {
        "source_csv":
            "step2_keyword_availability.csv",
        "chart_file":
            "14_keyword_availability.png",
        "chart_purpose":
            "Compare keyword-field availability across banks."
    },

    {
        "source_csv":
            "step2_raw_keyword_frequency.csv",
        "chart_file":
            "15_raw_keyword_frequency_[BANK].png",
        "chart_purpose":
            "Show the 15 most frequent raw keyword-field values for each bank."
    },

    {
        "source_csv":
            "step2_resolution_summary.csv",
        "chart_file":
            "16_overall_resolution_counts.png",
        "chart_purpose":
            "Show overall resolved versus unresolved complaint counts."
    },

    {
        "source_csv":
            "step2_satisfaction_summary_by_bank.csv",
        "chart_file":
            "17_missing_satisfaction_by_bank.png",
        "chart_purpose":
            "Show missing/invalid satisfaction percentages by bank."
    },
]


chart_index = pd.DataFrame(
    chart_index_rows
)


chart_index.to_csv(
    RESULTS_DIR
    / "step2_chart_index.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# 53. FINAL CONSOLE SUMMARY
# =============================================================================

print("\n" + "=" * 80)
print("STEP 2 COMPLETED SUCCESSFULLY")
print("=" * 80)


print("\nRESOLUTION SUMMARY\n")


print(
    resolution_summary.to_string(
        index=False
    )
)


print("\nANSWERED SUMMARY\n")


print(
    answered_summary.to_string(
        index=False
    )
)


print(
    "\nAll descriptive charts were saved in:"
)

print(
    CHARTS_DIR
)


print(
    "\nIMPORTANT:"
)

print(
    "- Step 2 remains descriptive only."
)

print(
    "- No inferential statistical tests were performed."
)

print(
    "- Missing/unrecognized answered values are classified as Not answered."
)

print(
    "- The original answered source quality is preserved separately."
)

print(
    "- Satisfaction is treated as ordinal."
)

print(
    "- Mode is used for the most frequently occurring satisfaction score."
)

print(
    "- Median and IQR are secondary ordinal summaries."
)

print(
    "- Charts do not imply statistical significance."
)


# =============================================================================
# YOU WOULD FIND THE RESULT IN THE FOLLOWING FILES:
#
# CORE COMPLAINT / RESOLUTION RESULTS
#
# 1. results/step2/step2_complaints_by_bank.csv
#
# 2. results/step2/step2_resolution_summary.csv
#
# 3. results/step2/step2_monthly_complaints.csv
#
# 4. results/step2/step2_monthly_resolution.csv
#
#
# SATISFACTION RESULTS
#
# 5. results/step2/step2_satisfaction_frequency_by_bank.csv
#
# 6. results/step2/step2_satisfaction_summary_by_bank.csv
#
# 7. results/step2/step2_satisfaction_by_resolution.csv
#
# 8. results/step2/step2_resolution_x_satisfaction.csv
#
#
# ANSWERED / COMPANY RESPONSE RESULTS
#
# 9. results/step2/step2_answered_summary.csv
#
# 10. results/step2/step2_answered_source_audit.csv
#
# 11. results/step2/step2_answered_by_resolution.csv
#
# 12. results/step2/step2_company_reply_summary.csv
#
# 13. results/step2/step2_company_reply_by_resolution.csv
#
#
# KEYWORD RESULTS
#
# 14. results/step2/step2_keyword_availability.csv
#
# 15. results/step2/step2_raw_keyword_frequency.csv
#
#
# EXPLANATION / DOCUMENTATION
#
# 16. results/step2/step2_statistics_explanations.csv
#
# 17. results/step2/step2_chart_index.csv
#
# 18. results/step2/step2_config.json
#
#
# ANALYSIS DATA
#
# 19. results/step2/step2_analysis_dataset.csv
#
#
# CHARTS
#
# 20. results/step2/charts/01_complaints_by_bank.png
#
# 21. results/step2/charts/02_resolution_summary_by_bank.png
#
# 22. results/step2/charts/03_monthly_complaints.png
#
# 23. results/step2/charts/04_monthly_resolution_[BANK].png
#
# 24. results/step2/charts/05_satisfaction_frequency_by_bank.png
#
# 25. results/step2/charts/06_satisfaction_summary_by_bank.png
#
# 26. results/step2/charts/07_satisfaction_by_resolution.png
#
# 27. results/step2/charts/08_resolution_x_satisfaction_[BANK].png
#
# 28. results/step2/charts/09_answered_summary.png
#
# 29. results/step2/charts/10_answered_source_audit.png
#
# 30. results/step2/charts/11_answered_by_resolution_[BANK].png
#
# 31. results/step2/charts/12_company_reply_summary.png
#
# 32. results/step2/charts/13_company_reply_by_resolution_[BANK].png
#
# 33. results/step2/charts/14_keyword_availability.png
#
# 34. results/step2/charts/15_raw_keyword_frequency_[BANK].png
#
# 35. results/step2/charts/16_overall_resolution_counts.png
#
# 36. results/step2/charts/17_missing_satisfaction_by_bank.png
# =============================================================================