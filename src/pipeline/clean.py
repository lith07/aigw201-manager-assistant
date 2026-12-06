"""Pipeline step 2 - cleaning: turn raw rows into valid product sales.

The rules come from the EDA (notebooks/01_eda.ipynb). They run in a fixed order, and every
step records how many rows it removed, so the report can show exactly what happened.

Outliers (very large wholesale orders) are real purchases, so they are kept here;
the skew they cause is handled later by a log transform (see transform.py).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd

logger = logging.getLogger(__name__)

PRODUCT_CODE_PATTERN = r"^\d{5}"  # real products start with 5 digits, e.g. 85123A
COUNTRY_NAMES = {"EIRE": "Ireland", "RSA": "South Africa", "USA": "United States"}
CANCELLATION_KEYS = ["customer_id", "stock_code", "quantity"]


@dataclass
class CleaningStep:
    name: str
    rows_before: int
    rows_after: int

    @property
    def rows_removed(self) -> int:
        return self.rows_before - self.rows_after


@dataclass
class CleaningReport:
    """Row counts before and after every cleaning step."""

    rows_in: int
    steps: list[CleaningStep] = field(default_factory=list)

    @property
    def rows_out(self) -> int:
        return self.steps[-1].rows_after if self.steps else self.rows_in

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "step": s.name,
                    "rows_before": s.rows_before,
                    "rows_removed": s.rows_removed,
                    "rows_after": s.rows_after,
                    "pct_of_raw_removed": round(100 * s.rows_removed / max(self.rows_in, 1), 2),
                }
                for s in self.steps
            ]
        )

    def to_dict(self) -> dict:
        return {
            "rows_in": self.rows_in,
            "rows_out": self.rows_out,
            "steps": self.to_frame().to_dict(orient="records"),
        }


# --- Steps that remove rows --------------------------------------------------------------


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that are exact copies of another row."""
    return df.drop_duplicates()


def find_reversed_purchases(df: pd.DataFrame) -> pd.Index:
    """Index labels of purchases that a later cancellation reverses.

    A cancellation (invoice starting with "C") is matched to the most recent earlier purchase
    with the same customer, stock code and quantity. Removing only the cancellation would
    leave the cancelled purchase in the revenue.
    """
    known_customer = df["customer_id"].notna()
    is_cancel = df["invoice"].str.startswith("C")
    cancels = df.loc[is_cancel & known_customer, ["invoice_date", *CANCELLATION_KEYS]]
    purchases = df.loc[~is_cancel & known_customer & (df["quantity"] > 0)]
    if cancels.empty or purchases.empty:
        return pd.Index([])

    left = cancels.assign(quantity=-cancels["quantity"])
    right = purchases[["invoice_date", *CANCELLATION_KEYS]].assign(purchase_row=purchases.index)
    for frame in (left, right):
        frame["customer_id"] = frame["customer_id"].astype("int64")

    matches = pd.merge_asof(
        left.sort_values("invoice_date"),
        right.sort_values("invoice_date"),
        on="invoice_date",
        by=CANCELLATION_KEYS,
        direction="backward",  # the purchase must happen before (or at) the cancellation
    )
    return pd.Index(matches["purchase_row"].dropna().astype("int64").unique())


def remove_cancellations(df: pd.DataFrame) -> pd.DataFrame:
    """Remove cancellation rows and the purchases they reverse."""
    is_cancel = df["invoice"].str.startswith("C")
    reversed_rows = df.index.isin(find_reversed_purchases(df))
    return df[~is_cancel & ~reversed_rows]


def drop_adjustments(df: pd.DataFrame) -> pd.DataFrame:
    """Drop accounting entries such as "Adjust bad debt" (invoice starting with "A")."""
    return df[~df["invoice"].str.startswith("A")]


def drop_non_products(df: pd.DataFrame) -> pd.DataFrame:
    """Drop postage, bank charges, manual entries and other non-product stock codes."""
    return df[df["stock_code"].str.match(PRODUCT_CODE_PATTERN)]


def drop_non_positive(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows whose quantity or price is zero or negative (write-offs, free items)."""
    return df[(df["quantity"] > 0) & (df["price"] > 0)]


CLEANING_STEPS: list[tuple[str, Callable[[pd.DataFrame], pd.DataFrame]]] = [
    ("Drop exact duplicate rows", drop_duplicates),
    ("Remove cancellations and the purchases they reverse", remove_cancellations),
    ("Drop bad-debt adjustments", drop_adjustments),
    ("Drop non-product stock codes", drop_non_products),
    ("Drop quantity <= 0 or price <= 0", drop_non_positive),
]


# --- Steps that fix or add values ---------------------------------------------------------


def standardise_descriptions(df: pd.DataFrame) -> pd.DataFrame:
    """Give every stock code one description: its most common one. This also fills gaps."""
    counts = (
        df.dropna(subset=["description"])
        .groupby(["stock_code", "description"])
        .size()
        .rename("n")
        .reset_index()
        .sort_values(["n", "description"], ascending=[False, True])
    )
    canonical = counts.drop_duplicates("stock_code").set_index("stock_code")["description"]
    return df.assign(description=df["stock_code"].map(canonical).fillna("UNKNOWN"))


def standardise_countries(df: pd.DataFrame) -> pd.DataFrame:
    """Use plain country names (e.g. "EIRE" -> "Ireland") so "sales in Ireland" works."""
    return df.assign(country=df["country"].replace(COUNTRY_NAMES))


def add_revenue(df: pd.DataFrame) -> pd.DataFrame:
    """Revenue of a line in pounds = quantity x unit price."""
    return df.assign(revenue=df["quantity"] * df["price"])


def clean_transactions(raw: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Run every cleaning step in order. Returns the clean table and a row-count report."""
    df = raw.reset_index(drop=True)
    report = CleaningReport(rows_in=len(df))
    for name, step in CLEANING_STEPS:
        before = len(df)
        df = step(df)
        report.steps.append(CleaningStep(name, before, len(df)))
        logger.info("%-55s -%s rows", name, f"{before - len(df):,}")

    df = add_revenue(standardise_countries(standardise_descriptions(df)))
    df = df.sort_values("invoice_date", kind="stable").reset_index(drop=True)
    logger.info("Clean rows: %s of %s", f"{len(df):,}", f"{report.rows_in:,}")
    return df, report
