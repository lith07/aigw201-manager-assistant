"""The data behind the Dashboard page: the same tools the assistant calls, run directly (no LLM),
so the page works even when the language model server is off.
"""

from __future__ import annotations

from src.tools.customers import churn_risk, customer_segments
from src.tools.forecasting import revenue_forecast
from src.tools.sales import sales_trend, top_performers
from src.tools.store import DataStore

# Period picker for the rankings: label -> (tool period, words for a question about it)
PERIODS = {
    "Last month": ("last_month", "last month"),
    "Last 3 months": ("last_3_months", "in the last 3 months"),
    "Last 12 months": ("last_12_months", "in the last 12 months"),
    "This year": ("this_year", "this year"),
    "2010": ("2010", "in 2010"),
    "All data": ("all", "overall"),
}
TOP_N = 10


def panels(store: DataStore, period: str) -> dict[str, dict]:
    """Every result the page shows. Only the rankings depend on the chosen period."""
    return {
        "trend": sales_trend(store, "all"),
        "products": top_performers(store, "product", period, n=TOP_N),
        "countries": top_performers(store, "country", period, n=TOP_N),
        "customers": top_performers(store, "customer", period, n=TOP_N),
        "segments": customer_segments(store),
        "at_risk": churn_risk(store, top_n=TOP_N),
        "forecast": revenue_forecast(store, months=3),
    }


def questions(words: str) -> dict[str, str]:
    """The question each panel's "Ask" button sends to the assistant."""
    return {
        "trend": "Show me the monthly revenue trend for the last 12 months.",
        "products": f"Which products sold best {words}?",
        "countries": f"Which countries brought in the most revenue {words}?",
        "customers": f"Who were our top 5 customers {words}, and are any of them likely to stop "
        "buying?",
        "segments": "What customer segments do we have, and what should we do with each?",
        "at_risk": "Which of our customers are most at risk of leaving?",
        "forecast": "How much revenue will we make this month and next month?",
    }
