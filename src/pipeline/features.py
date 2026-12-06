"""Pipeline step 3 - feature engineering: customer and time-series tables for the models.

* RFM (Recency, Frequency, Monetary) per customer -> customer segmentation (KMeans).
* Churn features + label at a cutoff date -> churn classification.
* Monthly sales -> analysis tools and the revenue forecast.

Churn features use only purchases BEFORE the cutoff and the label uses only purchases AFTER
it, so a model trained on them never sees the future.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

LOOKBACK_DAYS = 365  # a customer counts as active if they bought in the year before the cutoff
HORIZON_DAYS = 90  # churned = no purchase in the 90 days after the cutoff
RECENT_DAYS = 90  # window for the "recent activity" features
UK = "United Kingdom"

RFM_COLUMNS = ["recency", "frequency", "monetary"]
CHURN_NUMERIC_FEATURES = [
    "recency_days",
    "frequency",
    "monetary",
    "n_products",
    "tenure_days",
    "days_between_orders",
    "orders_last_90d",
    "revenue_last_90d",
]
CHURN_BINARY_FEATURES = ["is_uk"]
# Average order value is left out on purpose: it equals monetary / frequency, so after the
# log transform it is an exact combination of two other features and makes the linear
# model's coefficients (and their SHAP values) unstable.
CHURN_FEATURES = CHURN_NUMERIC_FEATURES + CHURN_BINARY_FEATURES


def _with_customer(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["customer_id"].notna()]


def main_country(df: pd.DataFrame) -> pd.Series:
    """Each customer's most frequent country."""
    counts = (
        _with_customer(df)
        .groupby(["customer_id", "country"])
        .size()
        .rename("n")
        .reset_index()
        .sort_values(["n", "country"], ascending=[False, True])
    )
    return counts.drop_duplicates("customer_id").set_index("customer_id")["country"]


def reference_date(df: pd.DataFrame) -> pd.Timestamp:
    """The day after the last transaction: the dataset's "today"."""
    return df["invoice_date"].max().normalize() + pd.Timedelta(days=1)


def build_rfm(df: pd.DataFrame, snapshot: pd.Timestamp | None = None) -> pd.DataFrame:
    """One row per customer: days since last order, number of orders, total spent, country."""
    customers = _with_customer(df)
    snapshot = reference_date(df) if snapshot is None else pd.Timestamp(snapshot)
    by_customer = customers.groupby("customer_id")
    rfm = pd.DataFrame(
        {
            "recency": (snapshot - by_customer["invoice_date"].max()).dt.days,
            "frequency": by_customer["invoice"].nunique(),
            "monetary": by_customer["revenue"].sum(),
        }
    )
    rfm["country"] = main_country(customers).reindex(rfm.index)
    return rfm


def build_churn_features(
    df: pd.DataFrame, cutoff: str | pd.Timestamp, lookback_days: int = LOOKBACK_DAYS
) -> pd.DataFrame:
    """Customer features at `cutoff`, using only purchases before it.

    One row per customer who bought at least once in the `lookback_days` before the cutoff.
    The same function serves training (past cutoffs) and the chatbot's predictions
    (cutoff = the dataset's "today").
    """
    cutoff = pd.Timestamp(cutoff)
    history = _with_customer(df)
    history = history[history["invoice_date"] < cutoff]
    window = history[history["invoice_date"] >= cutoff - pd.Timedelta(days=lookback_days)]
    recent = window[window["invoice_date"] >= cutoff - pd.Timedelta(days=RECENT_DAYS)]

    by_customer = window.groupby("customer_id")
    orders = by_customer["invoice"].nunique()
    customers = orders.index
    first_order = by_customer["invoice_date"].min()
    last_order = by_customer["invoice_date"].max()

    features = pd.DataFrame(index=customers)
    features["recency_days"] = (cutoff - last_order).dt.days
    features["frequency"] = orders
    features["monetary"] = by_customer["revenue"].sum()
    features["n_products"] = by_customer["stock_code"].nunique()
    first_ever = history.groupby("customer_id")["invoice_date"].min().reindex(customers)
    features["tenure_days"] = (cutoff - first_ever).dt.days
    # Average gap between orders; a single order gets the whole lookback window as its gap.
    span_days = (last_order - first_order).dt.days
    features["days_between_orders"] = np.where(
        orders > 1, span_days / (orders - 1).clip(lower=1), lookback_days
    )
    recent_by_customer = recent.groupby("customer_id")
    features["orders_last_90d"] = (
        recent_by_customer["invoice"].nunique().reindex(customers, fill_value=0)
    )
    features["revenue_last_90d"] = (
        recent_by_customer["revenue"].sum().reindex(customers, fill_value=0.0)
    )
    features["is_uk"] = (main_country(window).reindex(customers) == UK).astype("int64")
    return features[CHURN_FEATURES]


def build_churn_labels(
    df: pd.DataFrame,
    cutoff: str | pd.Timestamp,
    customer_ids: pd.Index,
    horizon_days: int = HORIZON_DAYS,
) -> pd.Series:
    """1 if the customer bought nothing in the `horizon_days` after `cutoff`, else 0."""
    cutoff = pd.Timestamp(cutoff)
    dates = df["invoice_date"]
    future = df[(dates >= cutoff) & (dates < cutoff + pd.Timedelta(days=horizon_days))]
    returned = customer_ids.isin(future["customer_id"].dropna().unique())
    return pd.Series((~returned).astype("int64"), index=customer_ids, name="churned")


def build_churn_dataset(
    df: pd.DataFrame,
    cutoffs: Iterable[str | pd.Timestamp],
    lookback_days: int = LOOKBACK_DAYS,
    horizon_days: int = HORIZON_DAYS,
) -> pd.DataFrame:
    """Stack one feature snapshot + label per cutoff (a "cutoff" column says which one).

    Several cutoffs give more training rows and let the model be tested on a later cutoff
    than it was trained on.
    """
    last_date = df["invoice_date"].max()
    frames = []
    for cutoff in map(pd.Timestamp, cutoffs):
        if cutoff + pd.Timedelta(days=horizon_days) > last_date:
            raise ValueError(
                f"Cutoff {cutoff:%Y-%m-%d} + {horizon_days} days goes past the last "
                f"transaction ({last_date:%Y-%m-%d}), so its labels would be incomplete."
            )
        features = build_churn_features(df, cutoff, lookback_days)
        labels = build_churn_labels(df, cutoff, features.index, horizon_days)
        frames.append(features.assign(churned=labels, cutoff=cutoff).reset_index())
    return pd.concat(frames, ignore_index=True)


def monthly_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Revenue, orders, active customers and units per calendar month.

    Months without sales appear with zeros. `is_complete` is False for the last month when
    the data stops before its end (the dataset ends on 9 Dec 2011), so forecasts can leave it out.
    """
    month = df["invoice_date"].dt.to_period("M").dt.to_timestamp().rename("month")
    monthly = df.groupby(month).agg(
        revenue=("revenue", "sum"),
        orders=("invoice", "nunique"),
        customers=("customer_id", "nunique"),
        units=("quantity", "sum"),
    )
    all_months = pd.date_range(monthly.index.min(), monthly.index.max(), freq="MS", name="month")
    monthly = monthly.reindex(all_months, fill_value=0)
    last_date = df["invoice_date"].max()
    monthly["is_complete"] = True
    if last_date.day < last_date.days_in_month:
        monthly.loc[monthly.index.max(), "is_complete"] = False
    return monthly.reset_index()
