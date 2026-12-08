"""The headline cards on the app's start screen, read straight from the data tools and the ML
models (no LLM involved).

They show the manager where the business stands before the first question, and they work even
when the language model server is off. Plain functions without Streamlit, so they are tested
without a browser.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.tools.customers import RISK_BANDS
from src.tools.forecasting import revenue_forecast
from src.tools.sales import sales_summary, sales_trend
from src.tools.store import DataStore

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
        ),
        Card(
            f"Orders, {month}",
            f"{summary['orders']:,}",
            _signed(before["orders_change_pct"]),
            versus,
            "Number of invoices in the last full month. The line shows the last 12 months.",
            [p["orders"] for p in points],
        ),
        Card(
            f"Forecast, {forecast['month']}",
            short_gbp(forecast["forecast_total_gbp"]),
            _signed(forecast.get("change_vs_last_year_pct")),
            f"vs {_month_last_year(forecast['month'])}",
            f"From the ML forecast model: likely between {short_gbp(low)} and {short_gbp(high)}. "
            f"It includes {short_gbp(forecast['actual_so_far_gbp'])} already sold this month.",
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
