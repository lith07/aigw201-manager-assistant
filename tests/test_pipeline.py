"""Tests for src/pipeline on the hand-made rows in conftest.py (answers worked out by hand)."""

import json

import numpy as np
import pandas as pd
import pytest

from src.pipeline.clean import clean_transactions, find_reversed_purchases
from src.pipeline.features import (
    CHURN_FEATURES,
    build_churn_dataset,
    build_churn_features,
    build_churn_labels,
    build_rfm,
    monthly_sales,
    reference_date,
)
from src.pipeline.ingest import find_raw_file, load_raw
from src.pipeline.run import run_pipeline
from src.pipeline.transform import make_churn_preprocessor, make_rfm_preprocessor, temporal_split
from tests.conftest import CAKESTAND, CLEAN_ROW_COUNT

# --- ingest --------------------------------------------------------------------------------


def test_load_raw_accepts_old_column_names(tmp_path, kaggle_frame):
    old_names = {"Invoice": "InvoiceNo", "Price": "UnitPrice", "Customer ID": "CustomerID"}
    path = tmp_path / "online_retail.csv"
    kaggle_frame.rename(columns=old_names).to_csv(path, index=False)

    df = load_raw(path)

    assert list(df.columns) == [
        "invoice",
        "stock_code",
        "description",
        "quantity",
        "invoice_date",
        "price",
        "customer_id",
        "country",
    ]
    assert df["customer_id"].dtype == "Int64"
    assert df["customer_id"].isna().sum() == 5
    assert pd.api.types.is_datetime64_any_dtype(df["invoice_date"])
    assert df.loc[0, "invoice"] == "500001"  # still text, not a number
    assert df.loc[0, "stock_code"] == "85123A"


def test_load_raw_rejects_missing_columns(tmp_path, kaggle_frame):
    path = tmp_path / "broken.csv"
    kaggle_frame.drop(columns=["Country"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="country"):
        load_raw(path)


def test_find_raw_file_prefers_csv(tmp_path):
    (tmp_path / "online_retail_II.xlsx").touch()
    (tmp_path / "online_retail_II.csv").touch()
    assert find_raw_file([tmp_path / "missing", tmp_path]).suffix == ".csv"


# --- clean ---------------------------------------------------------------------------------


@pytest.fixture
def cleaned(raw_df):
    return clean_transactions(raw_df)


def test_cancellation_reverses_only_the_latest_earlier_purchase(raw_df):
    reversed_rows = find_reversed_purchases(raw_df.drop_duplicates())
    assert raw_df.loc[reversed_rows, "invoice"].tolist() == ["500010"]


def test_clean_keeps_only_valid_product_sales(cleaned):
    clean, _ = cleaned
    assert len(clean) == CLEAN_ROW_COUNT
    assert sorted(clean["invoice"].unique()) == [
        "500001",
        "500005",
        "500007",
        "500008",
        "500012",
        "500050",
    ]
    assert not clean["invoice"].str.startswith(("C", "A")).any()
    assert (clean["quantity"] > 0).all() and (clean["price"] > 0).all()
    assert clean["invoice_date"].is_monotonic_increasing


def test_clean_fixes_values(cleaned):
    clean, _ = cleaned
    filled = clean.loc[clean["invoice"] == "500008", "description"].item()
    assert filled == CAKESTAND  # taken from another row with the same stock code
    assert "Ireland" in set(clean["country"]) and "EIRE" not in set(clean["country"])
    first = clean.iloc[0]
    assert first["revenue"] == pytest.approx(first["quantity"] * first["price"])


def test_cleaning_report_counts_every_step(cleaned):
    _, report = cleaned
    removed = report.to_frame().set_index("step")["rows_removed"].tolist()
    assert removed == [1, 3, 1, 1, 2]
    assert report.rows_in == 15
    assert report.rows_out == CLEAN_ROW_COUNT
    assert json.dumps(report.to_dict())  # can be saved as JSON


# --- features ------------------------------------------------------------------------------


@pytest.fixture
def clean(cleaned):
    return cleaned[0]


def test_reference_date_is_day_after_last_sale(clean):
    assert reference_date(clean) == pd.Timestamp("2011-06-02")


def test_rfm_values(clean):
    rfm = build_rfm(clean)
    assert list(rfm.index) == [1001, 1002]  # rows without a customer are left out
    assert rfm.loc[1001, ["recency", "frequency"]].tolist() == [88, 2]
    assert rfm.loc[1001, "monetary"] == pytest.approx(56.1)
    assert rfm.loc[1002, ["recency", "frequency"]].tolist() == [111, 2]
    assert rfm.loc[1002, "monetary"] == pytest.approx(25.95)
    assert rfm.loc[1002, "country"] == "Ireland"


def test_churn_features_use_only_the_past(clean):
    features = build_churn_features(clean, "2011-02-15")

    assert list(features.columns) == CHURN_FEATURES
    one, two = features.loc[1001], features.loc[1002]
    assert one["recency_days"] == 35
    assert one["frequency"] == 1
    assert one["monetary"] == pytest.approx(40.8)  # the March purchase is after the cutoff
    assert one["n_products"] == 2
    assert one["days_between_orders"] == 365  # single order -> whole lookback window
    assert one["is_uk"] == 1
    assert two["recency_days"] == 4
    assert two["tenure_days"] == 13
    assert two["days_between_orders"] == 9
    assert two["orders_last_90d"] == 2
    assert two["is_uk"] == 0


def test_churn_features_skip_customers_outside_lookback(clean):
    features = build_churn_features(clean, "2011-02-15", lookback_days=30)
    assert list(features.index) == [1002]


def test_churn_labels(clean):
    customers = pd.Index([1001, 1002], dtype="Int64")
    labels = build_churn_labels(clean, "2011-02-15", customers, horizon_days=90)
    assert labels.to_dict() == {1001: 0, 1002: 1}  # 1001 came back in March


def test_churn_dataset_stacks_cutoffs_and_checks_horizon(clean):
    dataset = build_churn_dataset(clean, ["2011-01-15", "2011-02-15"])
    assert dataset.groupby("cutoff").size().tolist() == [1, 2]
    assert {"customer_id", "churned", "cutoff", *CHURN_FEATURES} <= set(dataset.columns)

    with pytest.raises(ValueError, match="past the last transaction"):
        build_churn_dataset(clean, ["2011-05-01"])


def test_monthly_sales_fills_gaps_and_flags_partial_month(clean):
    monthly = monthly_sales(clean)
    assert monthly["month"].dt.strftime("%Y-%m").tolist() == [
        "2011-01",
        "2011-02",
        "2011-03",
        "2011-04",
        "2011-05",
        "2011-06",
    ]
    assert monthly["revenue"].round(2).tolist() == [40.8, 27.64, 15.3, 0.0, 0.0, 3.38]
    assert monthly["is_complete"].tolist() == [True] * 5 + [False]


# --- transform -----------------------------------------------------------------------------


def test_rfm_preprocessor_standardises(clean):
    transformed = make_rfm_preprocessor().fit_transform(build_rfm(clean))
    assert transformed.shape == (2, 3)
    np.testing.assert_allclose(transformed.mean(axis=0), 0, atol=1e-9)


def test_churn_preprocessor_keeps_binary_flag(clean):
    features = build_churn_features(clean, "2011-02-15")
    transformed = make_churn_preprocessor().fit_transform(features)
    assert transformed.shape == (2, len(CHURN_FEATURES))
    assert transformed[:, -1].tolist() == features["is_uk"].tolist()


def test_temporal_split(clean):
    dataset = build_churn_dataset(clean, ["2011-01-15", "2011-02-15"], horizon_days=30)
    train, test = temporal_split(dataset, "2011-02-15", horizon_days=30)
    assert (train["cutoff"] == pd.Timestamp("2011-01-15")).all()
    assert (test["cutoff"] == pd.Timestamp("2011-02-15")).all()
    # With a 90-day label window, the January labels overlap the test period: not allowed.
    with pytest.raises(ValueError):
        temporal_split(dataset, "2011-02-15", horizon_days=90)


# --- end to end ----------------------------------------------------------------------------


def test_run_pipeline_writes_all_outputs(tmp_path, kaggle_frame):
    raw_path = tmp_path / "online_retail_II.csv"
    kaggle_frame.to_csv(raw_path, index=False)

    paths = run_pipeline(raw_path, tmp_path / "processed", cutoffs=["2011-02-15"])

    assert set(paths) == {"transactions", "rfm", "churn", "monthly", "cleaning_report"}
    assert len(pd.read_parquet(paths["transactions"])) == CLEAN_ROW_COUNT
    assert len(pd.read_parquet(paths["rfm"])) == 2
    assert pd.read_parquet(paths["churn"])["churned"].tolist() == [0, 1]
    report = json.loads(paths["cleaning_report"].read_text(encoding="utf-8"))
    assert report["rows_out"] == CLEAN_ROW_COUNT
