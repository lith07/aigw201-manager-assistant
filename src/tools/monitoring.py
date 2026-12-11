"""ML tools that watch the business: unusual trading days, and a one-call brief for the manager."""

from __future__ import annotations

import pandas as pd

from src.models.anomaly import CONTAMINATION, what_stands_out
from src.tools.common import money, pct, pct_change
from src.tools.store import DataStore


def _largest_order(store: DataStore, invoice: str, day_revenue: float) -> dict:
    lines = store.transactions[store.transactions["invoice"] == invoice]
    by_product = lines.groupby("description")["revenue"].sum().sort_values(ascending=False)
    customer = lines["customer_id"].dropna()
    revenue = float(lines["revenue"].sum())
    return {
        "invoice": str(invoice),
        "customer_id": int(customer.iat[0]) if len(customer) else None,
        "country": str(lines["country"].iat[0]),
        "revenue_gbp": money(revenue),
        "share_of_day_pct": pct(revenue, day_revenue),
        "biggest_product": str(by_product.index[0]) if len(by_product) else None,
    }


def describe_day(store: DataStore, date: pd.Timestamp, day: pd.Series) -> dict:
    """One flagged day in figures and words, with the order that weighed most."""
    return {
        "date": f"{date:%Y-%m-%d}",
        "weekday": f"{date:%A}",
        "direction": "higher than usual" if day["revenue_ratio"] >= 0 else "lower than usual",
        "revenue_gbp": money(day["revenue"]),
        "usual_revenue_gbp": money(day["usual_revenue"]),
        "revenue_vs_usual_pct": pct_change(day["revenue"], day["usual_revenue"]),
        "orders": int(day["orders"]),
        "usual_orders": int(round(day["usual_orders"])),
        "average_order_value_gbp": money(day["aov"]),
        "usual_average_order_value_gbp": money(day["usual_aov"]),
        "what_stands_out": what_stands_out(day),
        "largest_order": _largest_order(store, day["largest_invoice"], day["revenue"]),
    }


def unusual_activity(store: DataStore, period: str = "last_90_days", top_n: int = 5) -> dict:
    """Trading days the anomaly model flags as unusual in a period, with what stood out."""
    span = store.period(period)
    days = store.unusual_days
    in_period = days[span.contains(days.index.to_series())]
    flagged = in_period[in_period["unusual"]]
    top_n = max(1, min(int(top_n), 10))
    listed = flagged.nsmallest(top_n, "score").sort_index(ascending=False)
    result = {
        "period": span.describe(),
        "method": "Isolation Forest (unsupervised ML) on each trading day's revenue, orders, "
        "average order value and biggest order, each compared with the same weekday over the "
        f"previous 8 weeks. About {CONTAMINATION:.0%} of all trading days are flagged.",
        "trading_days_checked": int(len(in_period)),
        "unusual_days_found": int(len(flagged)),
        "days": [describe_day(store, date, row) for date, row in listed.iterrows()],
        "how_to_read": "usual_* = the median of the same weekday over the previous 8 weeks. An "
        "unusual day is worth a look, not always a problem: big wholesale orders often explain "
        "it (see largest_order).",
    }
    if flagged.empty:
        before = days[days["unusual"] & (days.index < span.start)]
        if len(before):
            result["most_recent_unusual_day_before"] = f"{before.index.max():%Y-%m-%d}"
    if len(flagged) > len(listed):
        result["notes"] = f"Showing the {len(listed)} most unusual of {len(flagged)} days."
    return result


def recent_unusual_days(store: DataStore, days: int = 30) -> list[dict]:
    """Flagged days in the last `days` days of the data, newest first (for the alerts)."""
    return unusual_activity(store, f"last_{days}_days", top_n=3)["days"]


def business_brief(store: DataStore) -> dict:
    """The figures for a short brief: last month, this month so far, forecast, risks, signals."""
    # Imported here: these modules import the store too, and the brief is built from them.
    from src.tools.customers import churn_risk
    from src.tools.forecasting import revenue_forecast
    from src.tools.sales import sales_summary, top_performers

    last = sales_summary(store, "last_month")
    previous = last["vs_previous_period"]
    year_before = last["vs_same_period_last_year"]
    now = sales_summary(store, "this_month")
    forecast = revenue_forecast(store, months=1)["forecasts"][0]
    risk = churn_risk(store, top_n=3)

    def top(category: str) -> list[dict]:
        items = top_performers(store, category, "last_month", n=3)["items"]
        name = "product" if category == "product" else "country"
        return [
            {name: item[name], "revenue_gbp": item["revenue_gbp"]}
            | {"share_of_revenue_pct": item["share_of_revenue_pct"]}
            for item in items
        ]

    def changes(block) -> dict:
        if not isinstance(block, dict):
            return {"revenue_change_pct": None}
        return {"revenue_change_pct": block["revenue_change_pct"]}

    unusual = recent_unusual_days(store)
    return {
        "as_of": f"{store.today:%Y-%m-%d} (the last day in the data)",
        "last_month": {
            "period": last["period"],
            "revenue_gbp": last["revenue_gbp"],
            "orders": last["orders"],
            "customers": last["customers"],
            "average_order_value_gbp": last["average_order_value_gbp"],
            "vs_month_before": {"period": previous["period"], **changes(previous)},
            "vs_same_month_last_year": {"period": year_before["period"], **changes(year_before)},
        },
        "this_month_so_far": {
            "period": now["period"],
            "revenue_gbp": now["revenue_gbp"],
            "orders": now["orders"],
        },
        "forecast_this_month": {
            key: forecast[key]
            for key in (
                "month",
                "forecast_total_gbp",
                "likely_range_gbp",
                "change_vs_last_year_pct",
            )
        },
        "top_products_last_month": top("product"),
        "top_countries_last_month": top("country"),
        "customers_at_risk": {
            "predicted_to_churn": risk["summary"]["predicted_to_churn"],
            "share_of_active_customers_pct": risk["summary"]["share_predicted_to_churn_pct"],
            "most_valuable_at_risk": [
                {
                    "customer_id": c["customer_id"],
                    "churn_probability": c["churn_probability"],
                    "spend_last_12_months_gbp": c["spend_last_12_months_gbp"],
                }
                for c in risk["customers"]
            ],
        },
        "unusual_days_last_30_days": [
            {
                "date": d["date"],
                "revenue_gbp": d["revenue_gbp"],
                "revenue_vs_usual_pct": d["revenue_vs_usual_pct"],
                "what_stands_out": d["what_stands_out"][:2],
            }
            for d in unusual
        ],
        "how_to_write_it": "Lead with last month's revenue and its change, then this month and "
        "the forecast with its range, then the customers at risk and any unusual day. Use only "
        "these figures.",
        "notes": "Churn probability 0.5 (50%) or more = predicted to stop buying in the next 90 "
        "days. This month is only partly in the data.",
    }
