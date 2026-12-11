"""Tests for the look of the app that need no browser: src/ui/theme.py (HTML blocks, chart axes)
and the Insights page's data and charts (src/ui/dashboard.py)."""

import altair as alt
import pandas as pd

from src.ui import theme
from src.ui.dashboard import (
    actual_and_forecast,
    donut_chart,
    forecast_chart,
    ranking_chart,
    revenue_chart,
    segments_frame,
    year_over_year,
)


def test_changes_show_an_arrow_and_the_right_colour():
    assert theme.delta(34.06) == '<span class="delta up">▲ 34.1%</span>'
    assert theme.delta(-12.0) == '<span class="delta down">▼ 12.0%</span>'
    # For churn, fewer is better: a fall is good news (green).
    assert "delta up" in theme.delta(-5.0, better_when_up=False)
    assert theme.delta(None) == ""
    assert "flat" in theme.delta(0.01)


def test_kpis_and_tables_escape_their_text():
    strip = theme.kpi_strip([theme.Kpi("Revenue <b>", "£1.44M", theme.INDIGO, 34.1, "Nov 2011")])
    assert "Revenue &lt;b&gt;" in strip and "▲ 34.1%" in strip and theme.INDIGO in strip
    cell = theme.who("Customer 14646", "Champions · Netherlands", theme.INDIGO)
    assert ">46<" in cell and "Champions · Netherlands" in cell
    table = theme.people_table([("Customer", False), ("Revenue", True)], [[cell, "£267,014"]])
    assert table.count("<tr>") == 2 and '<td class="num">£267,014</td>' in table


def test_icon_tiles_use_digits_or_initials():
    assert theme.initials("Customer 14646") == "46"
    assert theme.initials("At-risk big spenders") == "AR"
    assert theme.initials("Germany") == "GE"


def test_risk_bars_fill_to_the_probability():
    assert "width:80%" in theme.risk_bar(0.802) and ">80%<" in theme.risk_bar(0.802)
    assert theme.risk_bar(None) == '<span class="sub">n/a</span>'
    assert theme.risk_colour(0.6) != theme.risk_colour(0.4) != theme.risk_colour(0.1)
    assert theme.segment_colour("Champions") == theme.INDIGO
    assert theme.segment_colour("unknown") == theme.GREY


def test_money_axis_writes_pounds():
    assert "'£'" in theme.MONEY_LABELS and "'M'" in theme.MONEY_LABELS
    axis = theme.axis(money=True, labelColor=None).to_dict()
    assert "labelColor" not in axis and axis["labelExpr"] == theme.MONEY_LABELS


def months(start: str, count: int, partial_last: bool = False) -> dict:
    periods = pd.period_range(start, periods=count, freq="M")
    points = [
        {"period": str(p), "revenue_gbp": 1000.0 + i, "orders": 10 + i}
        for i, p in enumerate(periods)
    ]
    if partial_last:
        points[-1]["partial"] = True
    return {"points": points}


def test_year_over_year_pairs_the_last_12_full_months_with_the_year_before():
    rows = year_over_year(months("2009-12", 25, partial_last=True))  # Dec 2009 .. Dec 2011
    recent = rows[rows["series"] == "Last 12 months"]
    before = rows[rows["series"] == "Year before"]
    assert recent["label"].iloc[0] == "Dec 2010" and recent["label"].iloc[-1] == "Nov 2011"
    assert before["label"].iloc[0] == "Dec 2009" and len(before) == 12
    assert isinstance(revenue_chart(rows), alt.LayerChart)
    revenue_chart(rows).to_dict()  # a valid Vega-Lite spec


def test_actual_months_come_before_the_forecast():
    forecast = {
        "forecasts": [
            {"month": "Dec 2011", "forecast_total_gbp": 9.0, "likely_range_gbp": [8.0, 10.0]},
            {"month": "Jan 2012", "forecast_total_gbp": 7.0, "likely_range_gbp": [6.0, 8.0]},
        ]
    }
    rows = actual_and_forecast(months("2011-06", 7, partial_last=True), forecast)
    assert list(rows["month"]) == ["Sep 2011", "Oct 2011", "Nov 2011", "Dec 2011", "Jan 2012"]
    assert list(rows["kind"]) == ["Actual"] * 3 + ["Forecast"] * 2
    forecast_chart(rows).to_dict()


def test_segment_donut_and_rankings_are_valid_charts():
    segments = segments_frame(
        {
            "segments": [
                {"segment": "Champions", "customers": 5, "share_of_revenue_pct": 73.4},
                {"segment": "Hibernating", "customers": 9, "share_of_revenue_pct": 3.8},
            ]
        }
    )
    assert list(segments["colour"]) == [theme.INDIGO, theme.HONEY]
    spec = donut_chart(segments, "Hibernating").to_dict()
    outer = {row["segment"]: row["outer"] for row in spec["datasets"][spec["data"]["name"]]}
    assert outer["Hibernating"] > outer["Champions"]  # the chosen segment is pulled out
    # The whole circle fits in the chart, and Streamlit cannot shrink it (it would cut the top).
    assert 2 * max(outer.values()) <= spec["height"] == spec["width"]
    assert spec["autosize"] == {"type": "none"} and spec["padding"] == 0
    assert spec["encoding"]["x"] == spec["encoding"]["y"] == {"value": spec["height"] / 2}
    top = {"items": [{"rank": 1, "country": "France", "revenue_gbp": 5.0}]}
    ranking_chart(top).to_dict()
    assert ranking_chart({"items": []}) is None
