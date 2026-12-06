"""Shared test data: a tiny, hand-made slice of Online Retail II where every answer is known."""

import pandas as pd
import pytest

from src.pipeline.ingest import standardise_columns

KAGGLE_COLUMNS = [
    "Invoice",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "Price",
    "Customer ID",
    "Country",
]
HEART = "WHITE HANGING HEART T-LIGHT HOLDER"
CAKESTAND = "REGENCY CAKESTAND 3 TIER"
CASES = "PACK OF 72 RETRO SPOT CAKE CASES"
BIRD = "ASSORTED COLOUR BIRD ORNAMENT"

# fmt: off
RAW_ROWS = [
    # Customer 1001 (UK)
    ("500001",  "85123A", HEART,      6, "2011-01-10 09:00", 2.55,  1001, "United Kingdom"),
    ("500001",  "22423",  CAKESTAND,  2, "2011-01-10 09:00", 12.75, 1001, "United Kingdom"),
    ("500001",  "85123A", HEART,      6, "2011-01-10 09:00", 2.55,  1001, "United Kingdom"),  # duplicate
    ("500010",  "85123A", HEART,      6, "2011-03-01 09:00", 2.55,  1001, "United Kingdom"),  # reversed
    ("C500011", "85123A", HEART,     -6, "2011-03-02 09:00", 2.55,  1001, "United Kingdom"),  # cancels 500010
    ("500012",  "85123A", HEART,      6, "2011-03-05 09:00", 2.55,  1001, "United Kingdom"),  # after: keep
    # Customer 1002 (EIRE)
    ("500005",  "21212",  CASES,     24, "2011-02-01 10:00", 0.55,  1002, "EIRE"),
    ("500008",  "22423",  None,       1, "2011-02-10 12:00", 12.75, 1002, "EIRE"),  # missing description
    ("C500020", "21212",  CASES,     -5, "2011-03-06 10:00", 0.55,  1002, "EIRE"),  # no matching purchase
    ("500041",  "84879",  BIRD,      10, "2011-03-09 10:00", 0.0,   1002, "EIRE"),  # free item
    # No customer ID
    ("500006",  "POST",   "POSTAGE",  1, "2011-02-02 10:00", 18.0,  None, "United Kingdom"),  # not a product
    ("500007",  "84879",  BIRD,       1, "2011-02-03 11:00", 1.69,  None, "United Kingdom"),
    ("A500030", "B",      "Adjust bad debt", 1, "2011-03-07 10:00", 500.0, None, "United Kingdom"),
    ("500040",  "22423",  "damaged", -3, "2011-03-08 10:00", 0.0,   None, "United Kingdom"),  # write-off
    ("500050",  "84879",  BIRD,       2, "2011-06-01 10:00", 1.69,  None, "United Kingdom"),
]
# fmt: on
CLEAN_ROW_COUNT = 7


@pytest.fixture
def kaggle_frame() -> pd.DataFrame:
    """The rows as they look in the Kaggle CSV."""
    return pd.DataFrame(RAW_ROWS, columns=KAGGLE_COLUMNS)


@pytest.fixture
def raw_df(kaggle_frame) -> pd.DataFrame:
    """The rows after ingestion (snake_case columns, proper types)."""
    return standardise_columns(kaggle_frame)
