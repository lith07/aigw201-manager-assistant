"""Data-analysis tools: sales totals, sales over time, and top products, countries or customers."""

from __future__ import annotations

import pandas as pd

from src.tools.common import ToolInputError, money, pct, pct_change
from src.tools.customers import model_view
from src.tools.periods import Period
from src.tools.store import DataStore

MAX_POINTS = 60  # longest series a tool returns, to keep the LLM's context small
GRANULARITY = {"month": "M", "week": "W", "day": "D"}
CATEGORIES = ("product", "country", "customer")


def _totals(rows: pd.DataFrame) -> dict:
    revenue = float(rows["revenue"].sum())
    orders = int(rows["invoice"].nunique())
    return {
        "revenue_gbp": money(revenue),
        "orders": orders,
        "customers": int(rows["customer_id"].nunique()),
        "units_sold": int(rows["quantity"].sum()),
        "average_order_value_gbp": money(revenue / orders) if orders else 0.0,
    }


def _compare(store: DataStore, current: dict, other: Period, country: str | None):
    if other.start < store.data_start:
        return "not available: the data starts on " + f"{store.data_start:%Y-%m-%d}"
    totals = _totals(store.select(other, country))
    # Every figure of the current period has its counterpart here, so the LLM never has to
    # fill a gap in a comparison table itself (the first live evaluation caught it doing so).
    changes = {
        key.removesuffix("_gbp") + "_change_pct": pct_change(current[key], value)
        for key, value in totals.items()
    }
    return {"period": other.describe(), **totals, **changes}


def sales_summary(store: DataStore, period: str = "last_month", country: str = "") -> dict:
    """Totals for a period, compared with the previous period and the same period last year."""
    span = store.period(period)
    where = store.country(country)
    current = _totals(store.select(span, where))
    result = {"period": span.describe(), "country": where or "All countries", **current}
    if where:
        everywhere = store.select(span)["revenue"].sum()
        result["share_of_all_revenue_pct"] = pct(current["revenue_gbp"], everywhere)
    result["vs_previous_period"] = _compare(store, current, span.previous(), where)
    result["vs_same_period_last_year"] = _compare(store, current, span.year_before(), where)
    result["notes"] = (
        "customers counts only orders with a customer ID (about 1 in 5 rows has none). "
        f"The data ends on {store.today:%Y-%m-%d}, treated as today."
    )
    return result


def sales_trend(
    store: DataStore, period: str = "last_12_months", country: str = "", granularity: str = "month"
) -> dict:
    """Revenue and orders per month, week or day."""
    if granularity not in GRANULARITY:
        raise ToolInputError(f"granularity must be one of {', '.join(GRANULARITY)}.")
    span = store.period(period)
    where = store.country(country)
    rows = store.select(span, where)

    freq = GRANULARITY[granularity]
    buckets = pd.period_range(span.start, span.end, freq=freq)
    if len(buckets) > MAX_POINTS:
        raise ToolInputError(
            f"That is {len(buckets)} {granularity}s, more than {MAX_POINTS}. "
            "Use a larger granularity (week or month) or a shorter period."
        )
    by_bucket = rows.groupby(rows["invoice_date"].dt.to_period(freq))
    table = pd.DataFrame(
        {"revenue": by_bucket["revenue"].sum(), "orders": by_bucket["invoice"].nunique()}
    ).reindex(buckets, fill_value=0)

    points = []
    for bucket, row in table.iterrows():
        partial = bucket.start_time < span.start or bucket.end_time.normalize() > span.end
        points.append(
            {
                "period": _bucket_label(bucket, granularity),
                "revenue_gbp": money(row["revenue"]),
                "orders": int(row["orders"]),
                **({"partial": True} if partial else {}),
            }
        )
    complete = [p for p in points if not p.get("partial")] or points
    best = max(complete, key=lambda p: p["revenue_gbp"])
    worst = min(complete, key=lambda p: p["revenue_gbp"])
    return {
        "period": span.describe(),
        "country": where or "All countries",
        "granularity": granularity,
        "total_revenue_gbp": money(table["revenue"].sum()),
        "highest": {"period": best["period"], "revenue_gbp": best["revenue_gbp"]},
        "lowest": {"period": worst["period"], "revenue_gbp": worst["revenue_gbp"]},
        "points": points,
        "notes": "Points marked partial cover only part of their "
        f"{granularity}; highest and lowest use complete {granularity}s only.",
    }


def _bucket_label(bucket: pd.Period, granularity: str) -> str:
    if granularity == "month":
        return f"{bucket.start_time:%Y-%m}"
    if granularity == "week":
        return f"week of {bucket.start_time:%Y-%m-%d}"
    return f"{bucket.start_time:%Y-%m-%d} ({bucket.start_time:%a})"


def top_performers(
    store: DataStore,
    category: str = "product",
    period: str = "all",
    n: int = 5,
    country: str = "",
    metric: str = "revenue",
) -> dict:
    """The top n products, countries or customers in a period."""
    if category not in CATEGORIES:
        raise ToolInputError(f"category must be one of {', '.join(CATEGORIES)}.")
    if metric not in ("revenue", "units"):
        raise ToolInputError("metric must be revenue or units.")
    n = max(1, min(int(n), 20))
    span = store.period(period)
    where = store.country(country)
    if category == "country" and where:
        raise ToolInputError("Leave country empty when ranking countries.")
    rows = store.select(span, where)
    total = float(rows["revenue"].sum())

    if category == "product":
        groups = rows.groupby("stock_code")
        table = pd.DataFrame(
            {
                "product": groups["description"].first(),
                "revenue_gbp": groups["revenue"].sum(),
                "units_sold": groups["quantity"].sum(),
                "orders": groups["invoice"].nunique(),
            }
        )
        sort_by = "units_sold" if metric == "units" else "revenue_gbp"
    elif category == "country":
        groups = rows.groupby("country")
        table = pd.DataFrame(
            {
                "revenue_gbp": groups["revenue"].sum(),
                "orders": groups["invoice"].nunique(),
                "customers": groups["customer_id"].nunique(),
            }
        )
        sort_by = "revenue_gbp"
    else:
        known = rows.dropna(subset=["customer_id"])
        groups = known.groupby("customer_id")
        table = pd.DataFrame(
            {
                "country": groups["country"].agg(lambda c: c.mode().iat[0]),
                "revenue_gbp": groups["revenue"].sum(),
                "orders": groups["invoice"].nunique(),
            }
        )
        sort_by = "revenue_gbp"

    top = table.sort_values(sort_by, ascending=False).head(n)
    id_key = {"product": "stock_code", "country": "country", "customer": "customer_id"}[category]
    items = []
    for rank, (key, row) in enumerate(top.iterrows(), start=1):
        item = {"rank": rank, id_key: _plain(key)}
        for column, value in row.items():
            item[column] = money(value) if column == "revenue_gbp" else _plain(value)
        item["share_of_revenue_pct"] = pct(row["revenue_gbp"], total)
        if category == "customer":
            item |= model_view(store, int(key))
        items.append(item)

    result = {
        "category": category,
        "ranked_by": "units sold" if sort_by == "units_sold" else "revenue",
        "period": span.describe(),
        "country": where or "All countries",
        "total_revenue_gbp": money(total),
        "items": items,
        # The combined share, so the LLM does not have to add up the shares itself.
        "listed_share_of_revenue_pct": pct(top["revenue_gbp"].sum(), total),
    }
    if category == "customer":
        result["notes"] = (
            f"Orders without a customer ID ({pct(total - known['revenue'].sum(), total)}% "
            "of revenue) are left out. segment and churn risk (no purchase in the next 90 "
            "days; probability 0.5 (50%) or more = predicted to churn) come from the ML models; "
            "churn_risk(customer_ids=[...]) gives the reasons."
        )
    if category == "product" and metric == "revenue":
        result["notes"] = "Large wholesale orders are included; use metric=units for volume."
    return result


def _plain(value):
    """numpy and pandas scalars -> plain Python, so the result is JSON-friendly."""
    if hasattr(value, "item"):
        value = value.item()
    return int(value) if isinstance(value, float) and value.is_integer() else value
