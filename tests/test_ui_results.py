"""Tests for src/ui/results.py: what the app shows under an answer ("Tools used")."""

from src.ui.overview import _month_last_year, short_gbp
from src.ui.results import call_label, error_of, number_columns, result_chart, result_table

SUMMARY = {
    "period": "Nov 2011 (2011-11-01 to 2011-11-30)",
    "country": "All countries",
    "revenue_gbp": 1439148.89,
    "orders": 2740,
    "customers": 1657,
    "units_sold": 739661,
    "average_order_value_gbp": 525.24,
    "vs_previous_period": {"period": "Oct 2011 (2011-10-01 to 2011-10-31)",
                           "revenue_gbp": 1072895.26, "orders": 1987, "customers": 1364,
                           "units_sold": 529000, "average_order_value_gbp": 539.96},
    "vs_same_period_last_year": "not available: the data starts on 2009-12-01",
}  # fmt: skip
TREND = {
    "points": [
        {"period": "2011-11", "revenue_gbp": 1439148.89, "orders": 2740},
        {"period": "2011-12", "revenue_gbp": 445130.31, "orders": 600, "partial": True},
    ]
}
FORECAST = {
    "forecasts": [
        {"month": "Dec 2011", "forecast_total_gbp": 953385.84,
         "likely_range_gbp": [919385.61, 987386.08], "same_month_last_year_gbp": 766858.4}
    ]
}  # fmt: skip


def test_call_label_leaves_out_empty_arguments():
    label = call_label("sales_summary", {"period": "last_month", "country": ""})
    assert label == "sales_summary(period='last_month')"


def test_summary_becomes_one_row_per_period():
    table = result_table("sales_summary", SUMMARY)
    assert list(table["Compared"]) == ["This period", "Previous period"]  # last year missing
    assert list(table["Period"]) == ["Nov 2011", "Oct 2011"]
    assert table["Orders"].tolist() == [2740, 1987]


def test_lists_become_tables_and_ranges_read_as_money():
    table = result_table("revenue_forecast", FORECAST)
    assert table.loc[0, "Likely range (£)"] == "£919,386 to £987,386"
    churn = result_table(
        "churn_risk", {"customers": [{"customer_id": 1, "churn_probability": 0.535}]}
    )
    assert churn.loc[0, "Churn probability (%)"] == 53.5
    assert list(result_table("sales_trend", TREND).columns) == [
        "Period",
        "Revenue (£)",
        "Orders",
        "Partial",
    ]


def test_charts_for_trends_rankings_and_forecasts():
    for name, result in (("sales_trend", TREND), ("revenue_forecast", FORECAST)):
        spec = result_chart(name, result).to_dict()
        assert "tooltip" in str(spec)  # every mark has a hover tooltip
    top = {"ranked_by": "units sold", "items": [{"product": "RABBIT NIGHT LIGHT", "units_sold": 9,
           "revenue_gbp": 2.0, "share_of_revenue_pct": 1.0}]}  # fmt: skip
    assert "units_sold" in str(result_chart("top_performers", top).to_dict())
    assert result_chart("sales_summary", SUMMARY) is None  # a table is enough


def test_errors_get_no_table_or_chart():
    failed = {"error": "Unknown country 'Germny'. Did you mean: Germany?"}
    assert error_of(failed).startswith("Unknown country")
    assert error_of("Error: country: Extra inputs are not permitted").startswith("Error")
    assert result_table("sales_summary", failed) is None
    assert result_chart("sales_trend", failed) is None


def test_numbers_get_separators_but_ids_do_not():
    table = result_table(
        "top_performers",
        {"items": [{"rank": 1, "customer_id": 14646, "revenue_gbp": 280206.02}]},
    )
    assert number_columns(table) == ["Rank", "Revenue (£)"]


def test_start_screen_money_reads_like_the_answers():
    assert [short_gbp(v) for v in (1439148.89, 953385.84, 525.24)] == ["£1.44M", "£953K", "£525"]
    assert _month_last_year("Dec 2011") == "Dec 2010"
