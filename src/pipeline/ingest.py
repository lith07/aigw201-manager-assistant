"""Pipeline step 1 - ingestion: load the raw Online Retail II file with clean names and types.

The Kaggle copy is a CSV; the UCI original is an Excel workbook with one sheet per year.
Older copies also use different column names. Whatever the source, `load_raw` returns
the same columns, in snake_case, with the same types.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

RAW_COLUMNS = [
    "invoice",
    "stock_code",
    "description",
    "quantity",
    "invoice_date",
    "price",
    "customer_id",
    "country",
]

# Every column name seen in copies of the dataset -> our standard name.
COLUMN_MAP = {
    "Invoice": "invoice",
    "InvoiceNo": "invoice",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_date",
    "Price": "price",
    "UnitPrice": "price",
    "Customer ID": "customer_id",
    "CustomerID": "customer_id",
    "Customer_ID": "customer_id",
    "Country": "country",
}

# Codes such as "C489449" (invoice) and "85123A" (stock code) are text, not numbers.
_TEXT_DTYPES = {"Invoice": str, "InvoiceNo": str, "StockCode": str}


def find_raw_file(search_dirs: Iterable[Path]) -> Path:
    """Return the first Online Retail file (CSV preferred over Excel) found in `search_dirs`."""
    for folder in map(Path, search_dirs):
        if not folder.exists():
            continue
        files = [p for p in folder.rglob("*") if p.suffix.lower() in {".csv", ".xlsx"}]
        files = [p for p in files if "retail" in p.name.lower()] or files
        if files:
            return sorted(files, key=lambda p: (p.suffix.lower() != ".csv", p.name))[0]
    raise FileNotFoundError(
        "No Online Retail II file found. Put online_retail_II.csv (or .xlsx) in data/raw/."
    )


def _read_file(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".xlsx":
        sheets = pd.read_excel(path, sheet_name=None, dtype=_TEXT_DTYPES)  # one sheet per year
        return pd.concat(sheets.values(), ignore_index=True)
    try:
        return pd.read_csv(path, dtype=_TEXT_DTYPES, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, dtype=_TEXT_DTYPES, encoding="latin-1")


def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to snake_case, keep only the 8 raw columns and set their types."""
    df = df.rename(columns=lambda name: COLUMN_MAP.get(str(name).strip(), str(name).strip()))
    missing = set(RAW_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Raw data is missing columns: {sorted(missing)}")

    out = df[RAW_COLUMNS].copy()
    out["invoice"] = out["invoice"].astype(str).str.strip().str.upper()
    out["stock_code"] = out["stock_code"].astype(str).str.strip().str.upper()
    description = out["description"]
    out["description"] = description.where(description.isna(), description.astype(str).str.strip())
    out["country"] = out["country"].astype(str).str.strip()
    out["quantity"] = out["quantity"].astype("int64")
    out["price"] = out["price"].astype("float64")
    out["invoice_date"] = pd.to_datetime(out["invoice_date"])
    out["customer_id"] = out["customer_id"].astype("Int64")  # nullable: some rows have no customer
    return out


def load_raw(path: str | Path) -> pd.DataFrame:
    """Load the raw transactions from a CSV or Excel file."""
    path = Path(path)
    df = standardise_columns(_read_file(path))
    logger.info("Loaded %s: %s rows", path.name, f"{len(df):,}")
    return df
