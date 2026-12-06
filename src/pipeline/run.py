"""Run the whole data pipeline: raw file -> clean transactions -> model-ready tables.

Usage (from the project folder):
    python -m src.pipeline.run                      # finds the raw file in data/raw/
    python -m src.pipeline.run --input path/to/online_retail_II.csv --output data/processed

Outputs (Parquet, plus a JSON report):
    transactions.parquet   clean sales lines           -> analysis tools
    rfm.parquet            one row per customer        -> segmentation model
    churn.parquet          features + label per cutoff -> churn model
    monthly.parquet        sales per month             -> analysis tools, forecast
    cleaning_report.json   rows removed by each cleaning step
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from src.config import get_settings
from src.pipeline.clean import clean_transactions
from src.pipeline.features import build_churn_dataset, build_rfm, monthly_sales
from src.pipeline.ingest import find_raw_file, load_raw

logger = logging.getLogger(__name__)

# Monthly cutoffs from Dec 2010 (one year of history) to Sep 2011 (the last one whose
# 90-day label window ends before the data does, on 9 Dec 2011).
DEFAULT_CUTOFFS = tuple(
    f"{d:%Y-%m-%d}" for d in pd.date_range("2010-12-01", "2011-09-01", freq="MS")
)


def run_pipeline(
    raw_path: str | Path, output_dir: str | Path, cutoffs: Iterable[str] = DEFAULT_CUTOFFS
) -> dict[str, Path]:
    """Ingest, clean, build features and save every output table. Returns the file paths."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = load_raw(raw_path)
    transactions, report = clean_transactions(raw)
    tables = {
        "transactions": transactions,
        "rfm": build_rfm(transactions).reset_index(),
        "churn": build_churn_dataset(transactions, cutoffs),
        "monthly": monthly_sales(transactions),
    }

    paths: dict[str, Path] = {}
    for name, table in tables.items():
        paths[name] = output_dir / f"{name}.parquet"
        table.to_parquet(paths[name], index=False)
        logger.info("Saved %-12s %9s rows -> %s", name, f"{len(table):,}", paths[name])

    paths["cleaning_report"] = output_dir / "cleaning_report.json"
    paths["cleaning_report"].write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return paths


def main(argv: list[str] | None = None) -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Run the Online Retail II data pipeline.")
    parser.add_argument(
        "--input", type=Path, help="raw CSV or Excel file (default: search data/raw)"
    )
    parser.add_argument("--output", type=Path, default=settings.data_dir / "processed")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raw_path = args.input or find_raw_file([settings.data_dir / "raw"])
    run_pipeline(raw_path, args.output)


if __name__ == "__main__":
    main()
