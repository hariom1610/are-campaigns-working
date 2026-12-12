"""UTF-8 LF CSV writer for output.csv and usage_report.md."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from config import OUTPUT_COLUMNS


def write_output_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=OUTPUT_COLUMNS,
            lineterminator="\n",
            quoting=csv.QUOTE_MINIMAL,
        )
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in OUTPUT_COLUMNS})
