"""
Randomly sample rows from large CSV files and save them as NEW .csv and .xlsx
files (with new, unique names).

NEW: the script now applies the SAME date rule as your Step 1 script
(parse `date` with dayfirst=True, keep 2026-01-01 .. 2026-08-31) BEFORE
sampling. So every sampled row survives Step 1's date filter, and
rows_after_date_filter will equal NUM_ROWS (3000) for each bank.

Install once in the VS Code terminal:
    pip install pandas openpyxl

Edit the PARAMETERS section below, then run:
    python sample_csv.py
"""

import os
from datetime import datetime

import pandas as pd

# ============================== PARAMETERS ==============================

# Paths of the FULL (large) CSV files. Use r"..." for Windows paths.
CSV_PATHS = [
    r"D:\Documents\Analyzing-Banks-Reviews-Sikayetvar-ML-Text-Mining\data\raw\is-bankasi_2026_new.csv",
    r"D:\Documents\Analyzing-Banks-Reviews-Sikayetvar-ML-Text-Mining\data\raw\kuveyt-turk_2026_new.csv",
    r"D:\Documents\Analyzing-Banks-Reviews-Sikayetvar-ML-Text-Mining\data\raw\vakifbank_2026_new.csv",
]

# How many random rows to take from each file
NUM_ROWS = 3000

# Folder where the new files will be saved (created if it doesn't exist)
OUTPUT_DIR = "data/raw"

# Output file name pattern. {base} = original file name, {n} = rows taken,
# {stamp} = timestamp. Keep {stamp} so the names are always new.
NAME_PATTERN = "{base}_sample{n}_{stamp}"

# ---- Date filter (must match Step 1) ----
DATE_COLUMN = "date"
DATE_DAYFIRST = True
ANALYSIS_START = pd.Timestamp("2026-01-01")
ANALYSIS_END = pd.Timestamp("2026-08-31")
APPLY_DATE_FILTER = True

# Remove rows that are exact duplicates or have a repeated complaint id
# BEFORE sampling (avoids duplicate complaints in your sample)
DROP_DUPLICATE_IDS = True
ID_COLUMN = "id"

# A number (e.g. 42) gives the same rows every run, None gives different rows
RANDOM_SEED = None

# If True, also create one combined file from all samples
COMBINE_ALL = False

# Output file types
SAVE_CSV = True
SAVE_XLSX = True

# ========================================================================


def read_csv_safely(path: str) -> pd.DataFrame:
    """Try common encodings so Arabic / Turkish files don't break."""
    for enc in ("utf-8-sig", "utf-8", "cp1254", "cp1256", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode file: {path}")


def save(df: pd.DataFrame, name: str) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if SAVE_CSV:
        p = os.path.join(OUTPUT_DIR, name + ".csv")
        df.to_csv(p, index=False, encoding="utf-8-sig")
        print(f"       {p}")
    if SAVE_XLSX:
        p = os.path.join(OUTPUT_DIR, name + ".xlsx")
        df.to_excel(p, index=False, engine="openpyxl")
        print(f"       {p}")


def main() -> None:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    all_samples = []

    for path in CSV_PATHS:
        print(f"\nProcessing: {path}")
        if not os.path.isfile(path):
            print("  [error] file not found.")
            continue

        df = read_csv_safely(path)
        total = len(df)
        if total == 0:
            print("  [skip] file is empty.")
            continue

        pool = df

        # ---- 1) same date rule as Step 1 (original date text is NOT changed)
        if APPLY_DATE_FILTER:
            parsed = pd.to_datetime(
                pool[DATE_COLUMN], errors="coerce", dayfirst=DATE_DAYFIRST
            )
            invalid = int(parsed.isna().sum())
            in_period = parsed.notna() & (parsed >= ANALYSIS_START) & (
                parsed <= ANALYSIS_END
            )
            outside = int((parsed.notna() & ~in_period).sum())
            pool = pool.loc[in_period]
            print(f"  rows in file            : {total:,}")
            print(f"  invalid/unparsed dates  : {invalid:,}  (excluded)")
            print(f"  outside analysis period : {outside:,}  (excluded)")
            print(f"  eligible rows           : {len(pool):,}")

        # ---- 2) optional duplicate-id removal
        if DROP_DUPLICATE_IDS and ID_COLUMN in pool.columns:
            before = len(pool)
            pool = pool.drop_duplicates(subset=[ID_COLUMN], keep="first")
            print(f"  duplicate ids removed   : {before - len(pool):,}")

        # ---- 3) random sample
        n = min(NUM_ROWS, len(pool))
        if n < NUM_ROWS:
            print(
                f"  [WARNING] only {len(pool):,} eligible rows, "
                f"but {NUM_ROWS:,} were requested. "
                f"Use a larger source file to reach {NUM_ROWS:,}."
            )
        if n == 0:
            print("  [skip] no eligible rows.")
            continue

        sampled = pool.sample(n=n, random_state=RANDOM_SEED).reset_index(drop=True)
        all_samples.append(sampled)

        base = os.path.splitext(os.path.basename(path))[0]
        print(f"  [ok] sampled {n:,} random rows")
        save(sampled, NAME_PATTERN.format(base=base, n=n, stamp=stamp))

    if COMBINE_ALL and all_samples:
        combined = pd.concat(all_samples, ignore_index=True)
        print(f"\nCombined file ({len(combined):,} rows):")
        save(combined, NAME_PATTERN.format(base="combined", n=len(combined), stamp=stamp))

    print("\nDone.")


if __name__ == "__main__":
    main()
