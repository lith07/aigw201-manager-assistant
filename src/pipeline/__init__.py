"""Data pipeline for Online Retail II.

    ingest.py     load the raw CSV/Excel file with standard column names and types
    clean.py      ordered cleaning rules, with a row-count report
    features.py   RFM, churn features + labels, monthly sales
    transform.py  log + scaling preprocessors and the time-based train/test split
    run.py        run everything and save the outputs (python -m src.pipeline.run)

run.py is not imported here, so `python -m src.pipeline.run` loads it only once.
"""

from src.pipeline.clean import CleaningReport, clean_transactions
from src.pipeline.features import (
    CHURN_FEATURES,
    RFM_COLUMNS,
    build_churn_dataset,
    build_churn_features,
    build_rfm,
    monthly_sales,
    reference_date,
)
from src.pipeline.ingest import find_raw_file, load_raw
from src.pipeline.transform import make_churn_preprocessor, make_rfm_preprocessor, temporal_split

__all__ = [
    "CHURN_FEATURES",
    "RFM_COLUMNS",
    "CleaningReport",
    "build_churn_dataset",
    "build_churn_features",
    "build_rfm",
    "clean_transactions",
    "find_raw_file",
    "load_raw",
    "make_churn_preprocessor",
    "make_rfm_preprocessor",
    "monthly_sales",
    "reference_date",
    "temporal_split",
]
