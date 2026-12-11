"""The headline figures and the alerts, read straight from the data tools and the ML models (no
LLM involved).

They show the manager where the business stands before the first question, and they work even
when the language model server is off. Plain functions without Streamlit, so they are tested
without a browser.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.tools.customers import RISK_BANDS, churn_risk
from src.tools.forecasting import revenue_forecast
from src.tools.monitoring import recent_unusual_days
from src.tools.sales import sales_summary, sales_trend
from src.tools.store import DataStore
from src.ui import theme

HIGH_RISK = RISK_BANDS[0][0]  # churn probability from which the churn tool says "high"


@dataclass(frozen=True)
class Card:
    label: str
    value: str
    delta: str | None = None  # "+34.1%": the app colours it green or red
    compared_with: str | None = None  # what the delta compares with, e.g. "vs Oct 2011"
    help: str = ""
    trend: list[float] = field(default_factory=list)  # a small line under the value
    neutral: bool = False  # the delta is a share, not a change: grey and without an arrow
    change_pct: float | None = None  # the delta as a number (for the KPI strip)


def short_gbp(value: float) -> str:
    """£1.44M, £953K, £525: money the way the assistant writes it."""
    if abs(value) >= 1_000_000:
        return f"£{value / 1_000_000:.2f}M"
    if abs(value) >= 1_000:
        return f"£{value / 1_000:.0f}K"
    return f"£{value:,.0f}"


def _signed(pct: float | None) -> str | None:
    return None if pct is None else f"{pct:+.1f}%"


def _month(period: str) -> str:
    """'Nov 2011 (2011-11-01 to 2011-11-30)' -> 'Nov 2011'."""
    return period.split(" (")[0]


def _month_last_year(month: str) -> str:
    """'Dec 2011' -> 'Dec 2010'."""
    name, year = month.split()
    return f"{name} {int(year) - 1}"


def headline(store: DataStore) -> tuple[str, list[Card]]:
    """The last full month in four cards: revenue, orders, next forecast and churn risk."""
    summary = sales_summary(store, "last_month")
    month = _month(summary["period"])
    before = summary["vs_previous_period"]
    versus = f"vs {_month(before['period'])}"
    points = [p for p in sales_trend(store, "last_12_months")["points"] if not p.get("partial")]

    forecast = revenue_forecast(store, months=1)["forecasts"][0]
    low, high = forecast["likely_range_gbp"]
    scores = store.churn_scores["churn_probability"]
    at_risk = int((scores >= HIGH_RISK).sum())

    cards = [
        Card(
            f"Revenue, {month}",
            short_gbp(summary["revenue_gbp"]),
            _signed(before["revenue_change_pct"]),
            versus,
            "Total sales in the last full month. The line shows the last 12 months.",
            [p["revenue_gbp"] for p in points],
            change_pct=before["revenue_change_pct"],
        ),
        Card(
            f"Orders, {month}",
            f"{summary['orders']:,}",
            _signed(before["orders_change_pct"]),
            versus,
            "Number of invoices in the last full month. The line shows the last 12 months.",
            [p["orders"] for p in points],
            change_pct=before["orders_change_pct"],
        ),
        Card(
            f"Forecast, {forecast['month']}",
            short_gbp(forecast["forecast_total_gbp"]),
            _signed(forecast.get("change_vs_last_year_pct")),
            f"vs {_month_last_year(forecast['month'])}",
            f"From the ML forecast model: likely between {short_gbp(low)} and {short_gbp(high)}. "
            f"It includes {short_gbp(forecast['actual_so_far_gbp'])} already sold this month.",
            change_pct=forecast.get("change_vs_last_year_pct"),
        ),
        Card(
            "High churn risk",
            f"{at_risk:,}",
            f"{at_risk / len(scores):.0%}",
            "of active",
            f"From the ML churn model: customers with a {HIGH_RISK:.0%} or higher chance of not "
            f"buying in the next 90 days, out of {len(scores):,} who bought in the last 12 months.",
            neutral=True,
        ),
    ]
    return month, cards


@dataclass(frozen=True)
class Alert:
    icon: str  # a Material Symbols name, e.g. "trending_up"
    colour: str
    title: str
    detail: str
    question: str  # what the "Ask" button sends to the assistant


def alerts(store: DataStore) -> list[Alert]:
    """What a manager should know today: last month's revenue, any unusual day in the last 30
    days (anomaly model), the customers likely to leave (the most valuable one by name) and the
    forecast for this month."""
    summary = sales_summary(store, "last_month")
    month = _month(summary["period"])
    before = summary["vs_previous_period"]
    last_year = summary.get("vs_same_period_last_year") or {}
    change = before["revenue_change_pct"]
    yearly = last_year.get("revenue_change_pct")
    versus = f"{change:+.1f}% vs {_month(before['period'])}"
    if yearly is not None:
        versus += f", {yearly:+.1f}% vs a year before"

    churn = churn_risk(store, top_n=1)
    leaving = churn["summary"]
    top = churn["customers"][0] if churn.get("customers") else None

    forecast = revenue_forecast(store, months=1)["forecasts"][0]
    low, high = forecast["likely_range_gbp"]
    on_last_year = forecast.get("change_vs_last_year_pct")

    found = [
        Alert(
            "trending_up" if change >= 0 else "trending_down",
            theme.GREEN if change >= 0 else theme.CORAL,
            f"Revenue in {month}: {short_gbp(summary['revenue_gbp'])}",
            versus,
            "What were total sales last month, compared with the month before?",
        ),
    ]
    for day in recent_unusual_days(store)[:2]:
        date = pd.Timestamp(day["date"])
        found.append(
            Alert(
                "troubleshoot",
                theme.VIOLET,
                f"Unusual day: {date:%a} {date.day} {date:%b}",
                f"{short_gbp(day['revenue_gbp'])}, {day['revenue_vs_usual_pct']:+.0f}% on a usual "
                f"{date:%A}; " + (day["what_stands_out"][1:2] or [""])[0],
                f"What was unusual about sales on {date.day} {date:%b %Y}?",
            )
        )
    found += [
        Alert(
            "group_remove",
            theme.CORAL,
            f"{leaving['predicted_to_churn']:,} customers may stop buying",
            f"{leaving['share_predicted_to_churn_pct']:.0f}% of the "
            f"{leaving['customers_scored']:,} active customers (ML churn model)",
            "Which of our customers are most at risk of leaving?",
        ),
    ]
    if top:
        found.append(
            Alert(
                "person_alert",
                theme.HONEY,
                f"Customer {top['customer_id']} is at risk",
                f"{top['churn_probability']:.0%} chance of leaving, spent "
                f"{short_gbp(top['spend_last_12_months_gbp'])} in 12 months",
                f"Why is customer {top['customer_id']} at risk, and what should we do?",
            )
        )
    found.append(
        Alert(
            "query_stats",
            theme.INDIGO,
            f"{forecast['month']} forecast: {short_gbp(forecast['forecast_total_gbp'])}",
            f"Likely {short_gbp(low)} to {short_gbp(high)}"
            + ("" if on_last_year is None else f", {on_last_year:+.1f}% on last year"),
            "How much revenue will we make this month and next month?",
        )
    )
    return found
