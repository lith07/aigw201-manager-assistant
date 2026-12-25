"""Tests for the report's descriptive statistics (src/pipeline/describe.py), on four lines."""

import pandas as pd
import pytest

from src.pipeline.describe import (
    category_summary,
    markdown_tables,
    numeric_summary,
    order_and_customer_summary,
    overview_figure,
)


@pytest.fixture
def lines() -> pd.DataFrame:
    return pd.DataFrame({
        "invoice": ["1", "1", "2", "3"],
        "stock_code": ["A", "B", "A", "A"],
        "description": ["MUG", "CUP", "MUG", "MUG"],
        "quantity": [1, 3, 2, 10],
        "invoice_date": pd.to_datetime(["2011-01-03 09:00", "2011-01-03 09:00",
                                        "2011-01-04 10:00", "2011-01-05 11:00"]),
        "price": [2.0, 1.0, 2.0, 0.5],
        "customer_id": pd.array([7, 7, 8, None], dtype="Int64"),
        "country": ["United Kingdom", "United Kingdom", "France", "United Kingdom"],
        "revenue": [2.0, 3.0, 4.0, 5.0],
    })  # fmt: skip


def test_numeric_columns_are_described_line_by_line(lines):
    table = numeric_summary(lines)
    assert list(table.index) == ["Quantity (units)", "Price (£)", "Revenue (£)"]
    assert table.loc["Quantity (units)", "mean"] == 4 and table.loc["Quantity (units)", "max"] == 10
    assert table.loc["Revenue (£)", "50%"] == 3.5 and "skew" in table


def test_text_columns_count_missing_and_distinct_values(lines):
    table = category_summary(lines)
    assert table.loc["Customer ID", "missing"] == 1 and table.loc["Customer ID", "distinct"] == 2
    assert table.loc["StockCode", "most_common"] == "A" and table.loc["StockCode", "its_lines"] == 3
    assert table.loc["Country", "its_share"] == 0.75


def test_orders_and_customers_are_summed_first(lines):
    table = order_and_customer_summary(lines)
    assert table.loc["Lines per order", "count"] == 3 and table.loc["Lines per order", "max"] == 2
    assert table.loc["Order value (£)", "max"] == 5
    assert table.loc["Orders per customer", "count"] == 2  # the guest line has no customer
    assert table.loc["Spend per customer (£)", "max"] == 5


def test_the_markdown_has_the_three_tables_and_the_dates(lines):
    text = markdown_tables(lines)
    assert sum(line.startswith("|---") for line in text.splitlines()) == 3
    assert "| Customer ID | 3 | 1 | 2 | 7 | 2 (66.7%) |" in text
    assert "03 Jan 2011 09:00 to 05 Jan 2011 11:00, 3 days with orders" in text


def test_the_overview_figure_is_drawn(lines, tmp_path):
    eda = {
        "rows_raw": 10,
        "period": ["2011-01-03", "2011-01-05"],
        "data_quality": {"Missing Customer ID": {"rows": 2}, "Missing Description": {"rows": 1}},
    }
    path = overview_figure(lines, eda, tmp_path / "figures" / "overview.png")
    assert path.exists() and path.read_bytes()[:4] == b"\x89PNG"
