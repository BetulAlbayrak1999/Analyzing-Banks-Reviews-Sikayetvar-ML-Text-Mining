# -*- coding: utf-8 -*-
"""
Türkiye Finans ve Albaraka Türk şikayetlerini 2026-01-01 .. 2026-12-15
aralığında çeker, sonra participation-banks_2026_new dosyasına ekler.

Bankalar operator sütununda ayrı kalır.
Çalıştırma (bu klasörden):
    python -u scrape_katilim_extra.py
"""

import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
LOG_DIR = HERE / "logs"
SCRIPTS = [
    "get_raw_data_turkiyefinans.py",
    "get_raw_data_albaraka.py",
]
SOURCE_KUVEYT = HERE / "kuveyt-turk_2026_new.csv"
TARGET = HERE / "participation-banks_2026_new.csv"
TARGET_XLSX = HERE / "participation-banks_2026_new.xlsx"
EXTRA = [
    HERE / "turkiye-finans_2026_new.csv",
    HERE / "albaraka-turk_2026_new.csv",
]


def run_script(script: str, log) -> int:
    header = f"\n===== {script} {datetime.now().isoformat()} =====\n"
    print(header, flush=True)
    log.write(header)
    log.flush()
    proc = subprocess.run(
        [sys.executable, "-u", str(HERE / script)],
        cwd=HERE,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    footer = f"\n===== {script} exit={proc.returncode} =====\n"
    print(footer, flush=True)
    log.write(footer)
    log.flush()
    return proc.returncode


def merge_into_kuveyt(log) -> None:
    frames = [pd.read_csv(SOURCE_KUVEYT, dtype=str, encoding="utf-8-sig", keep_default_na=False)]
    before = len(frames[0])
    for path in EXTRA:
        if not path.exists():
            raise SystemExit(f"Eksik dosya: {path.name}")
        frames.append(pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False))
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(subset=["id"], keep="first")
    if "date" in combined.columns:
        combined = combined.sort_values(
            ["date", "datetime_created"] if "datetime_created" in combined.columns else ["date"],
            ascending=False,
        )
    combined = combined.reset_index(drop=True)
    tmp = TARGET.with_suffix(".csv.tmp")
    combined.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(TARGET)
    combined.to_excel(TARGET_XLSX, index=False, engine="openpyxl")
    counts = combined.groupby("operator").size().to_dict() if "operator" in combined.columns else {}
    line = (
        f"\nBirlesti: Kuveyt dosyasi {before} -> {len(combined)} satir. "
        f"operator sayilari: {counts}\n"
    )
    print(line, flush=True)
    log.write(line)


def main() -> int:
    LOG_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOG_DIR / f"scrape_katilim_extra_{stamp}.log"
    print(f"Log: {log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"start {datetime.now().isoformat()}\n")
        log.write("window 2026-01-01 .. 2026-12-15\n")
        log.write("banks turkiye-finans, albaraka-turk -> kuveyt-turk_2026_new.csv\n")
        for script in SCRIPTS:
            code = run_script(script, log)
            if code != 0:
                log.write(f"stopped {datetime.now().isoformat()}\n")
                return code
        merge_into_kuveyt(log)
        log.write(f"done {datetime.now().isoformat()}\n")
    print(f"Bitti. Log: {log_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
