# -*- coding: utf-8 -*-
"""
Üç bankayı sırayla çeker: VakıfBank, İş Bankası, Kuveyt Türk.

Pencere: 2026-01-01 .. 2026-12-15
Mevcut CSV'deki id'ler tekrar indirilmez; 1 Eylül–15 Aralık eklenir.

Çalıştırma (bu klasörden):
    python -u scrape_three_banks.py
"""

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG_DIR = HERE / "logs"
CHECKPOINT = LOG_DIR / "scrape_checkpoint.json"
SCRIPTS = [
    "get_raw_data_vakifbank.py",
    "get_raw_data_isbank.py",
    "get_raw_data_kuveytturk.py",
]


def load_completed() -> set[str]:
    if not CHECKPOINT.exists():
        return set()
    try:
        data = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    return set(data.get("completed") or [])


def mark_completed(script: str) -> None:
    data = {}
    if CHECKPOINT.exists():
        try:
            data = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {}
    done = list(dict.fromkeys([*(data.get("completed") or []), script]))
    data["completed"] = done
    data["saved_at"] = datetime.now().isoformat(timespec="seconds")
    remaining = [s for s in SCRIPTS if s not in done]
    data["next"] = remaining[0] if remaining else None
    CHECKPOINT.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    LOG_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOG_DIR / f"scrape_to_2026-12-15_{stamp}.log"
    print(f"Log: {log_path}", flush=True)

    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"start {datetime.now().isoformat()}\n")
        log.write("window 2026-01-01 .. 2026-12-15\n")
        completed = load_completed()
        for script in SCRIPTS:
            if script in completed:
                skip = f"\n===== {script} skipped (checkpoint) =====\n"
                print(skip, flush=True)
                log.write(skip)
                continue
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
            if proc.returncode != 0:
                return proc.returncode
            mark_completed(script)
        log.write(f"done {datetime.now().isoformat()}\n")
    print(f"Bitti. Log: {log_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
