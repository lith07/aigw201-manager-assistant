"""Checks the tools against the real Online Retail II outputs (skipped when they are not present).

They need data/processed/ (from the pipeline or aigw201_outputs.zip) and models/*.joblib.
The expected numbers come from files written independently by the Kaggle training run.
"""

import json

import pandas as pd
import pytest

from src.config import get_settings
from src.tools.store import get_store

SETTINGS = get_settings()
PROCESSED = SETTINGS.data_dir / "processed"
NEEDED = [
    PROCESSED / "transactions.parquet",
    PROCESSED / "monthly.parquet",
    SETTINGS.models_dir / "metrics.json",
    SETTINGS.models_dir / "churn_model.joblib",
]

pytestmark = pytest.mark.skipif(
    not all(path.exists() for path in NEEDED), reason="real data or models not available"
)


@pytest.fixture(scope="module")
def store():
    return get_store()


@pytest.fixture(scope="module")
def metrics():
    return json.loads((SETTINGS.models_dir / "metrics.json").read_text(encoding="utf-8"))


def test_today_is_the_last_day_of_the_data(store):
    assert store.today == pd.Timestamp("2011-12-09")


def test_monthly_revenue_matches_the_pipeline(store):
    from src.tools.sales import sales_summary, sales_trend

    monthly = pd.read_parquet(PROCESSED / "monthly.parquet").set_index("month")
    november = monthly.loc[pd.Timestamp("2011-11-01"), "revenue"]
    assert sales_summary(store, "last_month")["revenue_gbp"] == pytest.approx(november, abs=0.01)
    trend = sales_trend(store, "2011")["points"]
    assert [p["revenue_gbp"] for p in trend] == pytest.approx(
        monthly.loc["2011-01-01":"2011-12-01", "revenue"].tolist(), abs=0.01
    )


def test_the_uk_is_the_top_country(store):
    from src.tools.sales import top_performers

    top = top_performers(store, "country", "all", n=1)["items"][0]
    assert top["country"] == "United Kingdom" and top["share_of_revenue_pct"] > 80


def test_segments_match_the_training_run(store, metrics):
    from src.tools.customers import customer_segments

    sizes = {s["segment"]: s["customers"] for s in customer_segments(store)["segments"]}
    trained = {name: p["customers"] for name, p in metrics["segmentation"]["profile"].items()}
    assert sizes == trained


def test_forecast_matches_the_training_run(store, metrics):
    from src.tools.forecasting import revenue_forecast

    december = revenue_forecast(store, months=1)["forecasts"][0]
    expected = metrics["forecast"]["upcoming"]["2011-12-01T00:00:00.000"]["forecast_total"]
    assert december["forecast_total_gbp"] == pytest.approx(expected, abs=0.01)


def test_churn_scores_every_active_customer(store):
    from src.tools.customers import churn_risk

    result = churn_risk(store, top_n=5)
    assert result["summary"]["customers_scored"] > 4000
    assert len(result["customers"]) == 5
    assert all(c["churn_probability"] >= 0.5 for c in result["customers"])


def test_start_screen_cards_agree_with_the_tools(store):
    from src.ui.overview import headline

    month, cards = headline(store)
    assert month == "Nov 2011"
    shown = {card.label: (card.value, card.delta, card.compared_with) for card in cards}
    assert shown["Revenue, Nov 2011"] == ("£1.44M", "+34.1%", "vs Oct 2011")
    assert shown["Orders, Nov 2011"] == ("2,740", "+37.9%", "vs Oct 2011")
    assert shown["Forecast, Dec 2011"][1:] == ("+24.3%", "vs Dec 2010")
    assert len(cards[0].trend) == 12  # Dec 2010 to Nov 2011, complete months only
    high = int((store.churn_scores["churn_probability"] >= 0.7).sum())
    assert shown["High churn risk"][0] == f"{high:,}"


def test_insights_panels_on_the_real_data(store):
    from src.ui.dashboard import PERIODS, TOP_N, actual_and_forecast, panels, year_over_year

    data = panels(store, PERIODS["12M"][0])
    assert len(data["products"]["items"]) == TOP_N
    assert data["countries"]["items"][0]["country"] == "United Kingdom"
    assert len(data["trend"]["points"]) == 25  # Dec 2009 to Dec 2011 (partial)
    assert [f["month"] for f in data["forecast"]["forecasts"]] == [
        "Dec 2011",
        "Jan 2012",
        "Feb 2012",
    ]
    yoy = year_over_year(data["trend"])
    assert yoy.groupby("series").size().to_dict() == {"Last 12 months": 12, "Year before": 12}
    bars = actual_and_forecast(data["trend"], data["forecast"])
    assert list(bars["month"]) == ["Sep 2011", "Oct 2011", "Nov 2011", "Dec 2011", "Jan 2012",
                                   "Feb 2012"]  # fmt: skip


def test_alerts_on_the_real_data(store):
    from src.ui.overview import alerts

    titles = [a.title for a in alerts(store)]
    assert titles[0] == "Revenue in Nov 2011: £1.44M"
    assert titles[-1] == "Dec 2011 forecast: £953K"


def test_new_tools_on_the_real_data(store):
    from src.tools.customers import customer_profile
    from src.tools.monitoring import business_brief, unusual_activity
    from src.tools.products import bought_together

    profile = customer_profile(store, 14646)
    assert (profile["country"], profile["segment"]) == ("Netherlands", "Champions")
    assert profile["top_products"][0]["product"] == "ROUND SNACK BOXES SET OF4 WOODLAND"

    heart = bought_together(store, "white hanging heart")
    assert heart["product"]["stock_code"] == "85123A"
    assert heart["also_bought"][0]["product"] == "RED HANGING HEART T-LIGHT HOLDER"
    pairs = bought_together(store)["top_pairs"]
    assert {pairs[0]["if_bought"], pairs[0]["also_bought"]} == {
        "JUMBO BAG PINK POLKADOT",
        "JUMBO BAG RED RETROSPOT",
    }

    unusual = unusual_activity(store, "last_90_days")
    assert "2011-11-14" in [d["date"] for d in unusual["days"]]

    brief = business_brief(store)
    assert brief["last_month"]["revenue_gbp"] == 1439148.89
    assert brief["forecast_this_month"]["forecast_total_gbp"] == 953385.84


def test_next_questions_after_every_tool_on_the_real_data(store):
    from src.agent.graph import ToolStep, Turn
    from src.tools.customers import churn_risk, customer_segments
    from src.tools.forecasting import revenue_forecast
    from src.tools.sales import sales_summary, sales_trend, top_performers
    from src.ui.chat import next_questions

    runs = {
        "sales_summary": ({"period": "last_month"}, sales_summary(store, "last_month")),
        "sales_trend": ({"period": "2011"}, sales_trend(store, "2011")),
        "top_performers": (
            {"category": "country", "period": "2011"},
            top_performers(store, "country", "2011"),
        ),
        "customer_segments": ({}, customer_segments(store)),
        "churn_risk": ({"top_n": 5}, churn_risk(store, top_n=5)),
        "revenue_forecast": ({"months": 2}, revenue_forecast(store, months=2)),
    }
    for name, (args, result) in runs.items():
        ideas = next_questions([("q", Turn("a", [ToolStep(name, args, result)]))])
        assert len(ideas) == 3, name
    trend = runs["sales_trend"][1]
    best = next_questions([("q", Turn("a", [ToolStep("sales_trend", {}, trend)]))])[0]
    assert best == "Which products sold best in November 2011?"


def test_insights_unusual_days_match_the_tool(store):
    from src.tools.monitoring import unusual_activity
    from src.ui.dashboard import watch_frame

    chart = watch_frame(store.unusual_days)
    flagged = sorted(chart[chart["unusual"]]["date"].dt.strftime("%Y-%m-%d"))
    assert flagged == sorted(d["date"] for d in unusual_activity(store, "last_90_days")["days"])
