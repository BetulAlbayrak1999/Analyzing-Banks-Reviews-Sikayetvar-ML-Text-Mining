# -*- coding: utf-8 -*-

"""
===============================================================================
STEP 1 — DATA PREPARATION, VALIDATION AND QUALITY CONTROL
===============================================================================

THESIS:
Online Banking Complaint Analysis Using Text Mining and Machine Learning
Kuveyt Türk, VakıfBank and İş Bankası
Analysis Period: January–August 2026

-------------------------------------------------------------------------------
WHAT DOES THIS STEP DO?
-------------------------------------------------------------------------------


The purpose of Step 1 is to establish a statistically and technically reliable
dataset before any analytical method is applied.

This script will:

1. Read ONLY the new 2026 datasets.
2. Retain ONLY the 30 thesis variables approved for the study.
3. Validate the required schema.
4. Validate and standardize dates.
5. restrict observations to:
       01 January 2026 – 31 August 2026.
6. Inspect missing values.
7. Inspect exact duplicate rows.
8. Inspect duplicate complaint IDs.
9. Validate the resolution target.
10. Validate satisfaction as an ordinal variable.
11. Report MODE for the most frequent satisfaction category.
12. Report MEDIAN + IQR separately as ordinal distribution summaries.
13. Inspect complaint-text availability.
14. Inspect keywords availability without modifying them.
15. Inspect company-response variables.
17. Inspect attachment variables.
18. Create bank-level quality-control summaries.
19. Create a clean BASE dataset for later steps.

IMPORTANT:
No linguistic transformation is performed in Step 1.

The original full_text and keywords columns are preserved.

-------------------------------------------------------------------------------
INPUT FILES
-------------------------------------------------------------------------------

data/raw/vakifbank_2026_new_sample3000.csv
data/raw/is-bankasi_2026_new_sample3000.csv
data/raw/kuveyt-turk_2026_new_sample3000.csv

-------------------------------------------------------------------------------
OUTPUT FILES
-------------------------------------------------------------------------------

data/processed/veri_step1_base.csv

results/step1/step1_dataset_summary.csv
results/step1/step1_missing_values.csv
results/step1/step1_satisfaction_summary.csv
results/step1/step1_resolution_summary.csv
results/step1/step1_text_quality.csv
results/step1/step1_duplicate_report.csv
results/step1/step1_response_variables.csv
results/step1/step1_validation_report.txt
results/step1/step1_config.json

===============================================================================
"""


# =============================================================================
# 1. IMPORT LIBRARIES
# =============================================================================
#
# This section imports only the libraries needed for data preparation,
# validation and descriptive quality-control calculations.
#
# No NLP or machine-learning library is needed in Step 1.
# =============================================================================

import os
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# =============================================================================
# 2. GLOBAL CONFIGURATION
# =============================================================================
#
# All important study settings are defined here.
#
# Keeping these settings in one place improves reproducibility and prevents
# later steps from accidentally using different dates, files or target labels.
# =============================================================================

RANDOM_STATE = 42

ANALYSIS_START = pd.Timestamp("2026-01-01")
ANALYSIS_END = pd.Timestamp("2026-08-31")

ANALYSIS_PERIOD = "January–August 2026"


# -----------------------------------------------------------------------------
# Input datasets
# -----------------------------------------------------------------------------

DATA_FILES = {
    "VakifBank": Path("data/raw/vakifbank_2026_new_sample3000.csv"),
    "IsBank": Path("data/raw/is-bankasi_2026_new_sample3000.csv"),
    "KuveytTurk": Path("data/raw/kuveyt-turk_2026_new_sample3000.csv"),
}


# -----------------------------------------------------------------------------
# Human-readable bank names
# -----------------------------------------------------------------------------

BANK_NAMES = {
    "VakifBank": "VakıfBank",
    "IsBank": "İş Bankası",
    "KuveytTurk": "Kuveyt Türk",
}


BANK_ORDER = [
    "VakifBank",
    "IsBank",
    "KuveytTurk",
]


# =============================================================================
# 3. APPROVED THESIS VARIABLES
# =============================================================================
#
# IMPORTANT:
# These are the ONLY original source columns that will be retained from the
# raw datasets.
#
# Additional derived variables such as:
#
#     bank
#     bank_key
#     analysis_month
#
# may be created by us because they are analytical variables rather than
# additional raw source variables.
# =============================================================================

THESIS_COLUMNS = [
    "operator",
    "id",
    "date",
    "date_raw",
    "username",
    "title",
    "full_text",
    "company_reply",
    "is_resolved",
    "satisfaction",
    "description_preview",
    "keywords",
    "view_count",
    "url",
    "datetime_created",
    "datetime_modified",
    "resolve_status_code",
    "resolution_type",
    "thanked",
    "answered",
    "member_followups",
    "comment_count",
    "collection",
    "brand_tags",
    "member_city",
    "has_photo",
    "has_video",
    "has_doc",
    "attachment_count",
    "hidden",
]


# =============================================================================
# 4. CRITICAL VARIABLES
# =============================================================================
#
# Not every column has the same importance.
#
# These columns are considered critical because later analyses depend directly
# on them.
# =============================================================================

CRITICAL_COLUMNS = [
    "id",
    "date",
    "full_text",
    "is_resolved",
    "satisfaction",
    "keywords",
]


# =============================================================================
# 5. TARGET DEFINITION
# =============================================================================
#
# Complaint resolution is the main binary outcome for the supervised
# machine-learning stage.
#
# IMPORTANT:
# We do NOT yet transform the original is_resolved column.
#
# We preserve it and create a separate numeric target variable.
# =============================================================================

TARGET_COLUMN = "is_resolved"

POSITIVE_CLASS = "Çözüldü"
NEGATIVE_CLASS = "Çözülmedi"

TARGET_MAP = {
    NEGATIVE_CLASS: 0,
    POSITIVE_CLASS: 1,
}


# =============================================================================
# 6. SATISFACTION CONFIGURATION
# =============================================================================
#
# Satisfaction is treated as an ORDINAL variable.
#
# Statistical interpretation:
#
# MODE:
#     Most frequently occurring satisfaction category.
#
# MEDIAN:
#     Central position of the ordered satisfaction distribution.
#
# IQR:
#     Dispersion of the middle 50% of ordinal responses.
#
# MEAN:
#     Not used as the principal satisfaction summary in Step 1.
#
# This avoids treating an ordinal scale automatically as an interval scale.
# =============================================================================

SATISFACTION_COLUMN = "satisfaction"

SATISFACTION_MIN = 1
SATISFACTION_MAX = 5


# =============================================================================
# 7. OUTPUT DIRECTORIES
# =============================================================================
#
# This section creates the folders in which Step 1 results will be stored.
# =============================================================================

PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results/step1")

PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =============================================================================
# 8. OUTPUT FILE PATHS
# =============================================================================

BASE_DATA_FILE = (
    PROCESSED_DIR
    / "veri_step1_base.csv"
)

DATASET_SUMMARY_FILE = (
    RESULTS_DIR
    / "step1_dataset_summary.csv"
)

MISSING_FILE = (
    RESULTS_DIR
    / "step1_missing_values.csv"
)

SATISFACTION_FILE = (
    RESULTS_DIR
    / "step1_satisfaction_summary.csv"
)

RESOLUTION_FILE = (
    RESULTS_DIR
    / "step1_resolution_summary.csv"
)

TEXT_QUALITY_FILE = (
    RESULTS_DIR
    / "step1_text_quality.csv"
)

DUPLICATE_FILE = (
    RESULTS_DIR
    / "step1_duplicate_report.csv"
)

RESPONSE_FILE = (
    RESULTS_DIR
    / "step1_response_variables.csv"
)


VALIDATION_FILE = (
    RESULTS_DIR
    / "step1_validation_report.txt"
)

CONFIG_FILE = (
    RESULTS_DIR
    / "step1_config.json"
)


# =============================================================================
# 9. HELPER FUNCTION — SAFE CSV READING
# =============================================================================
#
# The datasets are expected to be UTF-8 encoded.
#
# This function tries utf-8-sig first and falls back to utf-8 if necessary.
# =============================================================================

def read_csv_safely(path):

    try:

        return pd.read_csv(
            path,
            encoding="utf-8-sig",
            low_memory=False,
        )

    except UnicodeDecodeError:

        return pd.read_csv(
            path,
            encoding="utf-8",
            low_memory=False,
        )


# =============================================================================
# 10. HELPER FUNCTION — MISSING VALUE DETECTION
# =============================================================================
#
# Some CSV files contain empty-looking strings rather than actual NaN values.
#
# This function treats the following as missing:
#
#     NaN
#     ""
#     whitespace-only strings
#     "nan"
#     "none"
#     "null"
#
# without modifying the original value.
# =============================================================================

def missing_mask(series):

    actual_nan = series.isna()

    text = (
        series
        .astype(str)
        .str.strip()
        .str.lower()
    )

    textual_missing = text.isin(
        [
            "",
            "nan",
            "none",
            "null",
            "nat",
        ]
    )

    return (
        actual_nan
        |
        textual_missing
    )


# =============================================================================
# 11. HELPER FUNCTION — BOOLEAN STANDARDIZATION
# =============================================================================
#
# Some scraper fields may represent Boolean values as:
#
#     True / False
#     1 / 0
#     yes / no
#     evet / hayır
#
# This function creates a standardized nullable Boolean representation.
#
# The original source columns remain unchanged.
# =============================================================================

def standardize_boolean(series):

    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "yes": True,
        "no": False,
        "evet": True,
        "hayır": False,
        "hayir": False,
    }

    result = (
        series
        .astype(str)
        .str.strip()
        .str.lower()
        .map(mapping)
    )

    return result.astype("boolean")


# =============================================================================
# 12. HELPER FUNCTION — MODE
# =============================================================================
#
# Mode is used when we explicitly want:
#
#     "the most frequently occurring value"
#
# Multiple modes can exist.
#
# Therefore, the function does NOT arbitrarily select only the first mode.
# =============================================================================

def get_modes(series):

    clean = series.dropna()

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
# 13. HELPER FUNCTION — IQR
# =============================================================================
#
# IQR = Q3 - Q1
#
# This is used as a robust measure of spread.
# =============================================================================

def calculate_iqr(series):

    clean = series.dropna()

    if clean.empty:
        return np.nan

    q1 = clean.quantile(0.25)
    q3 = clean.quantile(0.75)

    return q3 - q1


# =============================================================================
# 15. START VALIDATION LOG
# =============================================================================
#
# All important validation messages are also written to a text report.
# =============================================================================

validation_log = []


def log(message=""):

    print(message)

    validation_log.append(
        str(message)
    )


log("=" * 80)
log("STEP 1 — DATA PREPARATION AND VALIDATION")
log("=" * 80)

log(
    f"\nAnalysis period: "
    f"{ANALYSIS_START.date()} – "
    f"{ANALYSIS_END.date()}"
)

log(
    f"Approved source variables: "
    f"{len(THESIS_COLUMNS)}"
)


# =============================================================================
# 16. READ AND VALIDATE EACH BANK DATASET
# =============================================================================
#
# This is the main data-ingestion stage.
#
# For each bank:
#
#     1. verify file exists,
#     2. read CSV,
#     3. validate columns,
#     4. retain thesis variables,
#     5. parse dates,
#     6. restrict analysis period,
#     7. preserve bank identity.
# =============================================================================

all_datasets = []

dataset_summary_rows = []


log("\n" + "=" * 80)
log("1. READING DATASETS")
log("=" * 80)


for bank_key in BANK_ORDER:

    path = DATA_FILES[bank_key]

    bank_name = BANK_NAMES[bank_key]


    log(
        f"\n--- {bank_name} ---"
    )


    # -------------------------------------------------------------------------
    # File existence
    # -------------------------------------------------------------------------

    if not path.exists():

        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )


    # -------------------------------------------------------------------------
    # Read
    # -------------------------------------------------------------------------

    raw = read_csv_safely(
        path
    )


    original_rows = len(raw)

    original_columns = len(
        raw.columns
    )


    log(
        f"Raw rows    : {original_rows:,}"
    )

    log(
        f"Raw columns : {original_columns:,}"
    )


    # -------------------------------------------------------------------------
    # Schema validation
    # -------------------------------------------------------------------------

    missing_columns = [
        col
        for col in THESIS_COLUMNS
        if col not in raw.columns
    ]


    if missing_columns:

        raise ValueError(
            f"\n{bank_name} is missing "
            f"{len(missing_columns)} approved columns:\n"
            f"{missing_columns}"
        )


    log(
        "Schema check : ✓ all 30 approved columns found"
    )


    # -------------------------------------------------------------------------
    # Retain ONLY approved thesis columns
    # -------------------------------------------------------------------------

    df = raw[
        THESIS_COLUMNS
    ].copy()


    # -------------------------------------------------------------------------
    # Add analytical bank identifiers
    # -------------------------------------------------------------------------

    df["bank_key"] = bank_key

    df["bank"] = bank_name


    # -------------------------------------------------------------------------
    # Preserve original date before parsing
    # -------------------------------------------------------------------------

    df["date_original_step1"] = (
        df["date"]
        .copy()
    )


    # -------------------------------------------------------------------------
    # Parse date
    #
    # dayfirst=True is appropriate for Turkish-style date strings such as
    # 25.08.2026 or 25/08/2026.
    #
    # If the source already contains ISO dates, pandas handles them correctly.
    # -------------------------------------------------------------------------

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce",
        dayfirst=True,
    )


    invalid_dates = int(
        df["date"]
        .isna()
        .sum()
    )


    log(
        f"Invalid/unparsed dates : "
        f"{invalid_dates:,}"
    )


    # -------------------------------------------------------------------------
    # Filter analysis period
    # -------------------------------------------------------------------------

    valid_date_mask = (
        df["date"].notna()
    )


    period_mask = (
        valid_date_mask
        &
        (df["date"] >= ANALYSIS_START)
        &
        (df["date"] <= ANALYSIS_END)
    )


    outside_period = int(
        (
            valid_date_mask
            &
            ~period_mask
        ).sum()
    )


    df = df.loc[
        period_mask
    ].copy()


    log(
        f"Outside analysis period: "
        f"{outside_period:,}"
    )

    log(
        f"Rows retained          : "
        f"{len(df):,}"
    )


    # -------------------------------------------------------------------------
    # Derived month variables
    #
    # These are analytical variables, not additional source variables.
    # -------------------------------------------------------------------------

    df["analysis_month"] = (
        df["date"]
        .dt.to_period("M")
        .astype(str)
    )

    df["analysis_month_number"] = (
        df["date"]
        .dt.month
    )


    # -------------------------------------------------------------------------
    # Dataset summary
    # -------------------------------------------------------------------------

    dataset_summary_rows.append(
        {
            "bank": bank_name,
            "source_file": str(path),
            "raw_rows": original_rows,
            "raw_columns": original_columns,
            "approved_source_columns": len(THESIS_COLUMNS),
            "invalid_dates": invalid_dates,
            "outside_analysis_period": outside_period,
            "rows_after_date_filter": len(df),
        }
    )


    all_datasets.append(
        df
    )


# =============================================================================
# 17. COMBINE THE THREE BANK DATASETS
# =============================================================================
#
# After each dataset has passed the same validation rules, they are combined
# into one analytical base dataset.
# =============================================================================

data = pd.concat(
    all_datasets,
    ignore_index=True,
)


log("\n" + "=" * 80)
log("2. COMBINED DATASET")
log("=" * 80)

log(
    f"Total observations: "
    f"{len(data):,}"
)

log(
    f"Number of banks   : "
    f"{data['bank'].nunique():,}"
)


# =============================================================================
# 18. EXACT DUPLICATE VALIDATION
# =============================================================================
#
# We distinguish:
#
#     exact duplicate rows
#
# from:
#
#     duplicate complaint IDs.
#
# They are not automatically deleted because duplicate IDs may require
# investigation before deciding whether they represent scraper duplication,
# revisions, or legitimate repeated records.
# =============================================================================

log("\n" + "=" * 80)
log("3. DUPLICATE VALIDATION")
log("=" * 80)


duplicate_report = []


for bank_name in data["bank"].unique():

    subset = data.loc[
        data["bank"] == bank_name
    ].copy()


    # Exact duplicate based on the 30 original variables
    exact_duplicates = int(
        subset[
            THESIS_COLUMNS
        ]
        .duplicated(
            keep=False
        )
        .sum()
    )


    # Duplicate IDs
    duplicate_ids = int(
        subset["id"]
        .duplicated(
            keep=False
        )
        .sum()
    )


    unique_duplicate_ids = int(
        subset.loc[
            subset["id"]
            .duplicated(
                keep=False
            ),
            "id"
        ]
        .nunique()
    )


    duplicate_report.append(
        {
            "bank": bank_name,
            "n_rows": len(subset),
            "exact_duplicate_rows": exact_duplicates,
            "rows_with_duplicate_id": duplicate_ids,
            "unique_duplicated_ids": unique_duplicate_ids,
        }
    )


    log(
        f"{bank_name:<15} "
        f"exact duplicate rows = "
        f"{exact_duplicates:,}; "
        f"rows with duplicate ID = "
        f"{duplicate_ids:,}"
    )


duplicate_report_df = pd.DataFrame(
    duplicate_report
)


# =============================================================================
# 19. MISSING VALUE ANALYSIS
# =============================================================================
#
# Missingness is calculated separately for every bank and every approved
# thesis variable.
#
# Both:
#
#     number missing
#     percentage missing
#
# are reported.
# =============================================================================

log("\n" + "=" * 80)
log("4. MISSING VALUE ANALYSIS")
log("=" * 80)


missing_rows = []


for bank_name in data["bank"].unique():

    subset = data.loc[
        data["bank"] == bank_name
    ]


    for column in THESIS_COLUMNS:

        mask = missing_mask(
            subset[column]
        )


        n_missing = int(
            mask.sum()
        )


        missing_pct = (
            n_missing
            / len(subset)
            * 100
            if len(subset) > 0
            else np.nan
        )


        missing_rows.append(
            {
                "bank": bank_name,
                "variable": column,
                "n_total": len(subset),
                "n_missing": n_missing,
                "missing_percent": missing_pct,
            }
        )


missing_df = pd.DataFrame(
    missing_rows
)


# Print only critical variables to console
for variable in CRITICAL_COLUMNS:

    log(
        f"\n{variable}:"
    )

    temp = missing_df.loc[
        missing_df["variable"] == variable
    ]

    for _, row in temp.iterrows():

        log(
            f"  {row['bank']:<15} "
            f"{row['missing_percent']:.2f}% missing"
        )


# =============================================================================
# 20. RESOLUTION TARGET VALIDATION
# =============================================================================
#
# This section checks the values actually present in is_resolved.
#
# We do NOT silently force unknown values into one of the two classes.
#
# Only:
#
#     Çözüldü
#     Çözülmedi
#
# are accepted as valid target classes for the binary prediction task.
# =============================================================================

log("\n" + "=" * 80)
log("5. RESOLUTION TARGET VALIDATION")
log("=" * 80)


data["is_resolved_clean"] = (
    data[TARGET_COLUMN]
    .astype("string")
    .str.strip()
)


valid_target_mask = (
    data["is_resolved_clean"]
    .isin(
        TARGET_MAP.keys()
    )
)


data["target_valid"] = (
    valid_target_mask
)


data["target_binary"] = (
    data["is_resolved_clean"]
    .map(
        TARGET_MAP
    )
    .astype("Int64")
)


resolution_rows = []


for bank_name in data["bank"].unique():

    subset = data.loc[
        data["bank"] == bank_name
    ]


    valid_subset = subset.loc[
        subset["target_valid"]
    ]


    invalid_n = int(
        (~subset["target_valid"])
        .sum()
    )


    for status in [
        NEGATIVE_CLASS,
        POSITIVE_CLASS,
    ]:

        count = int(
            (
                valid_subset[
                    "is_resolved_clean"
                ]
                == status
            )
            .sum()
        )


        denominator = len(
            valid_subset
        )


        percentage = (
            count
            / denominator
            * 100
            if denominator > 0
            else np.nan
        )


        resolution_rows.append(
            {
                "bank": bank_name,
                "resolution_status": status,
                "count": count,
                "percentage_among_valid_targets": percentage,
                "valid_target_n": denominator,
                "invalid_or_missing_target_n": invalid_n,
            }
        )


    log(
        f"\n{bank_name}"
    )

    log(
        f"  Valid targets   : "
        f"{len(valid_subset):,}"
    )

    log(
        f"  Invalid/missing : "
        f"{invalid_n:,}"
    )


resolution_df = pd.DataFrame(
    resolution_rows
)


# =============================================================================
# 21. SATISFACTION VALIDATION
# =============================================================================
#
# Satisfaction is handled as an ORDINAL variable.
#
# We report:
#
#     N valid
#     N missing
#     MODE   -> most frequently occurring score
#     MEDIAN -> central ordered response
#     Q1
#     Q3
#     IQR
#
# The mean is intentionally NOT used as the primary satisfaction statistic.
#
# IMPORTANT:
# Mode and median answer different questions.
# =============================================================================

log("\n" + "=" * 80)
log("6. SATISFACTION VALIDATION")
log("=" * 80)


data["satisfaction_numeric"] = pd.to_numeric(
    data[SATISFACTION_COLUMN],
    errors="coerce",
)


# -----------------------------------------------------------------------------
# Validate range
# -----------------------------------------------------------------------------

satisfaction_out_of_range = (
    data[
        "satisfaction_numeric"
    ].notna()
    &
    ~data[
        "satisfaction_numeric"
    ].between(
        SATISFACTION_MIN,
        SATISFACTION_MAX,
        inclusive="both",
    )
)


data[
    "satisfaction_valid"
] = (
    data[
        "satisfaction_numeric"
    ].between(
        SATISFACTION_MIN,
        SATISFACTION_MAX,
        inclusive="both",
    )
)


# Invalid values are NOT converted into valid values.
# A separate analysis-ready variable is created.

data[
    "satisfaction_analysis"
] = (
    data[
        "satisfaction_numeric"
    ]
    .where(
        data[
            "satisfaction_valid"
        ]
    )
)


satisfaction_rows = []


for bank_name in data["bank"].unique():

    subset = data.loc[
        data["bank"] == bank_name
    ]


    x = subset[
        "satisfaction_analysis"
    ].dropna()


    n_total = len(
        subset
    )

    n_valid = len(
        x
    )

    n_missing_or_invalid = (
        n_total
        -
        n_valid
    )


    mode_value = get_modes(
        x
    )


    median_value = (
        x.median()
        if n_valid > 0
        else np.nan
    )


    q1 = (
        x.quantile(0.25)
        if n_valid > 0
        else np.nan
    )


    q3 = (
        x.quantile(0.75)
        if n_valid > 0
        else np.nan
    )


    iqr = (
        q3 - q1
        if n_valid > 0
        else np.nan
    )


    out_of_range_n = int(
        satisfaction_out_of_range.loc[
            subset.index
        ].sum()
    )


    satisfaction_rows.append(
        {
            "bank": bank_name,
            "n_total": n_total,
            "n_valid_satisfaction": n_valid,
            "n_missing_or_invalid": n_missing_or_invalid,

            # Correct statistic for "most frequent"
            "mode_most_frequent": mode_value,

            # Ordinal central tendency
            "median": median_value,

            # Ordinal/robust dispersion
            "q1": q1,
            "q3": q3,
            "iqr": iqr,

            "out_of_range_values": out_of_range_n,
        }
    )


    log(
        f"\n{bank_name}"
    )

    log(
        f"  Valid satisfaction : "
        f"{n_valid:,}"
    )

    log(
        f"  Mode               : "
        f"{mode_value}"
    )

    log(
        f"  Median             : "
        f"{median_value}"
    )

    log(
        f"  IQR                : "
        f"{iqr}"
    )


satisfaction_df = pd.DataFrame(
    satisfaction_rows
)


# =============================================================================
# 22. TEXT QUALITY VALIDATION
# =============================================================================
#
# Step 1 does NOT clean the text.
#
# It only determines whether usable text exists.
#
# We separately inspect:
#
#     title
#     full_text
#     description_preview
#     keywords
#
# This is especially important because later we may compare:
#
#     full_text-based topic modeling
#     keywords-based topic modeling
#     hybrid approaches
#
# without losing the original information.
# =============================================================================

log("\n" + "=" * 80)
log("7. TEXT AND KEYWORD AVAILABILITY")
log("=" * 80)


text_quality_rows = []


TEXT_FIELDS = [
    "title",
    "full_text",
    "description_preview",
    "keywords",
]


for bank_name in data["bank"].unique():

    subset = data.loc[
        data["bank"] == bank_name
    ]


    for variable in TEXT_FIELDS:

        missing = missing_mask(
            subset[variable]
        )


        valid_n = int(
            (~missing).sum()
        )


        missing_n = int(
            missing.sum()
        )


        # Character length is measured only as a quality indicator.
        valid_text = (
            subset.loc[
                ~missing,
                variable
            ]
            .astype(str)
            .str.strip()
        )


        char_length = (
            valid_text
            .str.len()
        )


        median_length = (
            char_length.median()
            if len(char_length) > 0
            else np.nan
        )


        text_quality_rows.append(
            {
                "bank": bank_name,
                "variable": variable,
                "n_total": len(subset),
                "n_available": valid_n,
                "n_missing": missing_n,
                "availability_percent": (
                    valid_n
                    / len(subset)
                    * 100
                    if len(subset) > 0
                    else np.nan
                ),
                "median_character_length": median_length,
            }
        )


        log(
            f"{bank_name:<15} "
            f"{variable:<22} "
            f"available = {valid_n:,}"
        )


text_quality_df = pd.DataFrame(
    text_quality_rows
)


# =============================================================================
# 23. COMPANY RESPONSE VARIABLE VALIDATION
# =============================================================================
#
# The new dataset contains several variables potentially related to company
# response:
#
#     company_reply
#     answered
#     resolve_status_code
#     resolution_type
#
# We do NOT assume that these variables mean the same thing.
#
# We inspect them independently.
#
# This is important because company_reply / answered may later represent
# post-complaint information and could cause data leakage if incorrectly used
# in resolution prediction.
# =============================================================================

log("\n" + "=" * 80)
log("8. COMPANY RESPONSE VARIABLE VALIDATION")
log("=" * 80)


data["company_reply_available"] = (
    ~missing_mask(
        data["company_reply"]
    )
)


data["answered_standardized"] = (
    standardize_boolean(
        data["answered"]
    )
)


response_rows = []


for bank_name in data["bank"].unique():

    subset = data.loc[
        data["bank"] == bank_name
    ]


    reply_available = int(
        subset[
            "company_reply_available"
        ].sum()
    )


    answered_true = int(
        (
            subset[
                "answered_standardized"
            ]
            == True
        )
        .fillna(False)
        .sum()
    )


    answered_false = int(
        (
            subset[
                "answered_standardized"
            ]
            == False
        )
        .fillna(False)
        .sum()
    )


    answered_missing = int(
        subset[
            "answered_standardized"
        ]
        .isna()
        .sum()
    )


    response_rows.append(
        {
            "bank": bank_name,
            "n_total": len(subset),
            "company_reply_available_n": reply_available,
            "company_reply_available_percent": (
                reply_available
                / len(subset)
                * 100
                if len(subset) > 0
                else np.nan
            ),
            "answered_true_n": answered_true,
            "answered_false_n": answered_false,
            "answered_missing_or_unrecognized_n": answered_missing,
        }
    )


    log(
        f"\n{bank_name}"
    )

    log(
        f"  company_reply available : "
        f"{reply_available:,}"
    )

    log(
        f"  answered=True            : "
        f"{answered_true:,}"
    )

    log(
        f"  answered=False           : "
        f"{answered_false:,}"
    )


response_df = pd.DataFrame(
    response_rows
)



# =============================================================================
# 25. BOOLEAN / ATTACHMENT VARIABLE VALIDATION
# =============================================================================
#
# These fields are retained but are not yet interpreted as predictors.
#
# Their distributions are checked only for data quality.
# =============================================================================

BOOLEAN_COLUMNS = [
    "thanked",
    "answered",
    "has_photo",
    "has_video",
    "has_doc",
    "hidden",
]


log("\n" + "=" * 80)
log("10. BOOLEAN VARIABLE CHECK")
log("=" * 80)


for variable in BOOLEAN_COLUMNS:

    values = (
        data[variable]
        .astype(str)
        .str.strip()
        .value_counts(
            dropna=False
        )
        .head(10)
    )


    log(
        f"\n{variable}:"
    )

    for value, count in values.items():

        log(
            f"  {value}: {count:,}"
        )


# =============================================================================
# 26. FINAL DATASET SUMMARY
# =============================================================================
#
# This creates a bank-level overview after all Step 1 validation procedures.
# =============================================================================

log("\n" + "=" * 80)
log("11. FINAL DATASET SUMMARY")
log("=" * 80)


final_summary_rows = []


for bank_key in BANK_ORDER:

    bank_name = BANK_NAMES[
        bank_key
    ]


    subset = data.loc[
        data["bank_key"] == bank_key
    ]


    valid_target = int(
        subset[
            "target_valid"
        ].sum()
    )


    valid_satisfaction = int(
        subset[
            "satisfaction_valid"
        ].sum()
    )


    valid_full_text = int(
        (
            ~missing_mask(
                subset[
                    "full_text"
                ]
            )
        )
        .sum()
    )


    valid_keywords = int(
        (
            ~missing_mask(
                subset[
                    "keywords"
                ]
            )
        )
        .sum()
    )


    final_summary_rows.append(
        {
            "bank": bank_name,
            "n_complaints": len(subset),
            "valid_resolution_n": valid_target,
            "valid_satisfaction_n": valid_satisfaction,
            "full_text_available_n": valid_full_text,
            "keywords_available_n": valid_keywords,
            "date_min": (
                subset["date"].min()
                if len(subset) > 0
                else pd.NaT
            ),
            "date_max": (
                subset["date"].max()
                if len(subset) > 0
                else pd.NaT
            ),
        }
    )


final_summary_df = pd.DataFrame(
    final_summary_rows
)


log(
    "\n"
    + final_summary_df.to_string(
        index=False
    )
)


# =============================================================================
# 27. SAVE STEP 1 BASE DATASET
# =============================================================================
#
# IMPORTANT:
#
# This is NOT a linguistically cleaned dataset.
#
# It is the validated analytical BASE dataset.
#
# full_text and keywords remain in their original textual form.
# =============================================================================

log("\n" + "=" * 80)
log("12. SAVING STEP 1 OUTPUTS")
log("=" * 80)


data.to_csv(
    BASE_DATA_FILE,
    index=False,
    encoding="utf-8-sig",
)


log(
    f"Saved: {BASE_DATA_FILE}"
)


# =============================================================================
# 28. SAVE QUALITY-CONTROL TABLES
# =============================================================================

pd.DataFrame(
    dataset_summary_rows
).to_csv(
    DATASET_SUMMARY_FILE,
    index=False,
    encoding="utf-8-sig",
)


missing_df.to_csv(
    MISSING_FILE,
    index=False,
    encoding="utf-8-sig",
)


satisfaction_df.to_csv(
    SATISFACTION_FILE,
    index=False,
    encoding="utf-8-sig",
)


resolution_df.to_csv(
    RESOLUTION_FILE,
    index=False,
    encoding="utf-8-sig",
)


text_quality_df.to_csv(
    TEXT_QUALITY_FILE,
    index=False,
    encoding="utf-8-sig",
)


duplicate_report_df.to_csv(
    DUPLICATE_FILE,
    index=False,
    encoding="utf-8-sig",
)


response_df.to_csv(
    RESPONSE_FILE,
    index=False,
    encoding="utf-8-sig",
)


# =============================================================================
# 29. SAVE CONFIGURATION
# =============================================================================
#
# This file documents the exact settings used in Step 1.
#
# It is useful for reproducibility and later thesis documentation.
# =============================================================================

config = {

    "analysis_period": {
        "start": str(
            ANALYSIS_START.date()
        ),
        "end": str(
            ANALYSIS_END.date()
        ),
        "label": ANALYSIS_PERIOD,
    },

    "random_state": RANDOM_STATE,

    "data_files": {
        key: str(value)
        for key, value
        in DATA_FILES.items()
    },

    "approved_source_columns":
        THESIS_COLUMNS,

    "number_of_approved_source_columns":
        len(THESIS_COLUMNS),

    "target": {
        "column": TARGET_COLUMN,
        "positive_class": POSITIVE_CLASS,
        "negative_class": NEGATIVE_CLASS,
        "mapping": TARGET_MAP,
    },

    "satisfaction": {
        "measurement_level": "ordinal",
        "valid_min": SATISFACTION_MIN,
        "valid_max": SATISFACTION_MAX,
        "most_frequent_statistic": "mode",
        "central_ordered_statistic": "median",
        "dispersion_statistic": "IQR",
        "mean_as_primary_summary": False,
    },

    "step1_text_processing": {
        "cleaning": False,
        "stemming": False,
        "lemmatization": False,
        "stopword_removal": False,
        "keywords_modified": False,
        "full_text_modified": False,
    },

    "notes": [
        (
            "Step 1 performs validation and quality control only."
        ),
        (
            "The original full_text and keywords variables are preserved."
        ),
        (
            "Company-response variables are not assumed to be valid "
            "prediction-time features."
        ),
        (
            "No inferential hypothesis test is performed in Step 1."
        ),
    ],
}


with open(
    CONFIG_FILE,
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        config,
        file,
        ensure_ascii=False,
        indent=4,
    )


# =============================================================================
# 30. SAVE VALIDATION REPORT
# =============================================================================

with open(
    VALIDATION_FILE,
    "w",
    encoding="utf-8",
) as file:

    file.write(
        "\n".join(
            validation_log
        )
    )


# =============================================================================
# 31. FINAL CHECKS
# =============================================================================
#
# These assertions protect us from silently continuing with the wrong data.
# =============================================================================

assert (
    data["date"].min()
    >= ANALYSIS_START
), "Dataset contains dates before the analysis period."


assert (
    data["date"].max()
    <= ANALYSIS_END
), "Dataset contains dates after the analysis period."


assert set(
    data["bank_key"]
    .dropna()
    .unique()
) == set(
    BANK_ORDER
), "One or more banks are missing."


for column in THESIS_COLUMNS:

    assert (
        column
        in data.columns
    ), f"Approved thesis variable missing: {column}"


# =============================================================================
# 32. COMPLETION MESSAGE
# =============================================================================

log("\n" + "=" * 80)
log("STEP 1 COMPLETED SUCCESSFULLY")
log("=" * 80)


log(
    f"\nFinal number of complaints: "
    f"{len(data):,}"
)


log(
    "\nIMPORTANT:"
)

log(
    "No complaint text was linguistically cleaned in Step 1."
)

log(
    "The original full_text and keywords fields were preserved."
)

log(
    "Satisfaction was treated as an ordinal variable."
)

log(
    "Mode represents the most frequently occurring satisfaction score."
)

log(
    "Median and IQR represent ordinal central tendency and dispersion."
)


# =============================================================================
# YOU WOULD FIND THE RESULT IN THE FOLLOWING FILES:
#
# 1. data/processed/veri_step1_base.csv
#
# 2. results/step1/step1_dataset_summary.csv
#
# 3. results/step1/step1_missing_values.csv
#
# 4. results/step1/step1_satisfaction_summary.csv
#
# 5. results/step1/step1_resolution_summary.csv
#
# 6. results/step1/step1_text_quality.csv
#
# 7. results/step1/step1_duplicate_report.csv
#
# 8. results/step1/step1_response_variables.csv
#
# 10. results/step1/step1_validation_report.txt
#
# 11. results/step1/step1_config.json
# =============================================================================