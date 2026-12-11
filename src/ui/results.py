"""How the app shows a tool call: a readable label, a table and, for some tools, a chart.

Plain functions without Streamlit, so they are tested without a browser. The app shows them
under each answer ("Tools used"), so the manager can check every figure the model quotes.
"""

from __future__ import annotations

from typing import Any

import altair as alt
import pandas as pd

from src.ui import theme

BLUE = theme.INDIGO  # the app's accent colour (src/ui/theme.py)
GREY = theme.GREY  # secondary ink, readable on the light and the dark theme
CHART_HEIGHT = 240

SUMMARY_ROWS = {
    "revenue_gbp": "Revenue (£)",
    "orders": "Orders",
    "customers": "Customers",
    "units_sold": "Units sold",
    "average_order_value_gbp": "Average order value (£)",
}
TOOL_TITLES = {  # how the app names each tool for the manager
    "sales_summary": "Sales summary",
    "sales_trend": "Sales trend",
    "top_performers": "Top performers",
    "customer_segments": "Customer segments (ML model)",
    "churn_risk": "Churn risk (ML model)",
    "revenue_forecast": "Revenue forecast (ML model)",
    "customer_profile": "Customer profile (ML models)",
    "bought_together": "Bought together (basket analysis)",
    "unusual_activity": "Unusual days (anomaly detection)",
    "business_brief": "Business brief",
}
LIST_KEYS = {  # tool -> the list in its result that becomes the table
    "sales_trend": "points",
    "top_performers": "items",
    "revenue_forecast": "forecasts",
    "churn_risk": "customers",
    "customer_profile": "top_products",
}


def call_label(name: str, args: dict) -> str:
    """sales_summary(period='last_month', country='Germany'), leaving out empty arguments."""
    shown = [f"{key}={value!r}" for key, value in args.items() if value not in ("", None, [])]
    return f"{name}({', '.join(shown)})"


def error_of(result: Any) -> str | None:
    """The error text of a failed call (a tool's {"error": ...} or a rejected argument)."""
    if isinstance(result, dict) and "error" in result:
        return str(result["error"])
    if isinstance(result, str) and result.startswith("Error"):
        return result
    return None


def _period_name(block: dict) -> str:
    return str(block.get("period", "")).split(" (")[0] or "Period"


def _summary_table(result: dict) -> pd.DataFrame:
    """One row each for this period, the previous period and the same period last year."""
    rows = []
    for role, block in (
        ("This period", result),
        ("Previous period", result.get("vs_previous_period")),
        ("Same period last year", result.get("vs_same_period_last_year")),
    ):
        if isinstance(block, dict):
            figures = {label: block.get(key) for key, label in SUMMARY_ROWS.items()}
            rows.append({"Compared": role, "Period": _period_name(block), **figures})
    return pd.DataFrame(rows)


def _cell(value: Any) -> Any:
    """Lists become one readable cell: a £ range, or reasons separated by semicolons."""
    if not isinstance(value, list):
        return value
    if len(value) == 2 and all(isinstance(v, int | float) for v in value):
        return f"£{value[0]:,.0f} to £{value[1]:,.0f}"
    return "; ".join(map(str, value))


def _heading(column: str) -> str:
    """revenue_gbp -> Revenue (£), share_of_revenue_pct -> Share of revenue (%)."""
    unit = " (£)" if column.endswith("_gbp") else " (%)" if column.endswith("_pct") else ""
    words = column.removesuffix("_gbp").removesuffix("_pct").replace("_", " ")
    return words[:1].upper() + words[1:] + unit


def _gbp(value: Any) -> str:
    return f"£{value:,.0f}" if isinstance(value, int | float) else "n/a"


def _change(value: Any) -> str:
    return f"{value:+.1f}%" if isinstance(value, int | float) else "n/a"


def brief_rows(result: dict) -> pd.DataFrame:
    """The brief's figures as (Topic, Figure) rows, in the order a manager reads them."""
    last, now = result.get("last_month", {}), result.get("this_month_so_far", {})
    forecast, risk = result.get("forecast_this_month", {}), result.get("customers_at_risk", {})
    month = _period_name(last)
    before = last.get("vs_month_before", {}).get("revenue_change_pct")
    year_before = last.get("vs_same_month_last_year", {}).get("revenue_change_pct")
    likely = _cell(forecast.get("likely_range_gbp", [0, 0]))
    rows = [
        (f"Revenue, {month}", _gbp(last.get("revenue_gbp"))),
        ("Change on the month before", _change(before)),
        ("Change on a year before", _change(year_before)),
        (f"Orders, {month}", f"{last.get('orders', 0):,}"),
        (f"{_period_name(now)} so far", _gbp(now.get("revenue_gbp"))),
        (
            f"Forecast, {forecast.get('month', '')}",
            f"{_gbp(forecast.get('forecast_total_gbp'))} (likely {likely})",
        ),
        (
            "Customers predicted to leave (chance 50%+)",
            f"{risk.get('predicted_to_churn', 0):,} "
            f"({risk.get('share_of_active_customers_pct', 0)}% of active customers)",
        ),
    ]
    for item in result.get("top_products_last_month", [])[:1]:
        rows.append(("Best product last month", f"{item['product']} ({_gbp(item['revenue_gbp'])})"))
    for day in result.get("unusual_days_last_30_days", []):
        rows.append((f"Unusual day {day['date']}", "; ".join(day.get("what_stands_out", []))))
    return pd.DataFrame(rows, columns=["Topic", "Figure"])


def _days_table(result: dict) -> pd.DataFrame | None:
    rows = []
    for day in result.get("days", []):
        largest = day.get("largest_order") or {}
        rows.append(
            {
                "date": f"{day['date']} ({day['weekday'][:3]})",
                "revenue_gbp": day["revenue_gbp"],
                "usual_revenue_gbp": day["usual_revenue_gbp"],
                "revenue_vs_usual_pct": day["revenue_vs_usual_pct"],
                "orders": day["orders"],
                "what_stands_out": day["what_stands_out"],
                "largest_order_gbp": largest.get("revenue_gbp"),
                "largest_order_customer": largest.get("customer_id") or "guest",
            }
        )
    return pd.DataFrame(rows) if rows else None


def result_table(name: str, result: Any) -> pd.DataFrame | None:
    if not isinstance(result, dict) or error_of(result):
        return None
    if name == "sales_summary":
        return _summary_table(result)
    if name == "business_brief":
        return brief_rows(result)
    if name == "unusual_activity":
        table = _days_table(result)
        return None if table is None else table.map(_cell).rename(columns=_heading)
    if name == "bought_together":
        key = "also_bought" if "also_bought" in result else "top_pairs"
        rows = result.get(key)
        return pd.DataFrame(rows).map(_cell).rename(columns=_heading) if rows else None
    if name == "customer_segments":
        lists = [k for k in result if k in ("segments", "customers") or k.startswith("top_")]
        key = lists[0] if lists else ""
    else:
        key = LIST_KEYS.get(name, "")
    rows = result.get(key)
    if not isinstance(rows, list) or not rows:
        return None
    table = pd.DataFrame(rows).map(_cell)
    if "churn_probability" in table:  # 0.535 -> 53.5, so it reads like the answers
        position = table.columns.get_loc("churn_probability")
        percent = (100 * table.pop("churn_probability")).round(1)
        table.insert(position, "churn_probability_pct", percent)
    return table.rename(columns=_heading)


def number_columns(table: pd.DataFrame) -> list[str]:
    """Columns to show with thousands separators (1,439,148.89), leaving IDs as they are."""
    numeric = table.select_dtypes("number").columns
    return [c for c in numeric if not str(c).lower().endswith(" id")]


# --- charts: one series each, so one colour and no legend; tooltips on every mark ----------


def _money_axis(title: str) -> alt.Axis:
    return theme.axis(title, money=True)


def has_partial_point(result: Any) -> bool:
    return isinstance(result, dict) and any(p.get("partial") for p in result.get("points", []))


def _trend_chart(result: dict) -> alt.LayerChart:
    """Revenue over time. A point that covers only part of its period is drawn hollow."""
    points = pd.DataFrame(result["points"])
    partial = points.get("partial", pd.Series(False, index=points.index)).eq(True)
    points["note"] = partial.map({True: "partial: not the whole period", False: ""})
    base = alt.Chart(points).encode(
        x=alt.X(
            "period:N",
            sort=list(points["period"]),
            title=None,
            axis=theme.axis(labelAngle=-45, grid=False),
        ),
        y=alt.Y("revenue_gbp:Q", axis=_money_axis("Revenue (£)")),
        tooltip=[
            alt.Tooltip("period:N", title="Period"),
            alt.Tooltip("revenue_gbp:Q", title="Revenue (£)", format=",.0f"),
            alt.Tooltip("orders:Q", title="Orders", format=","),
            alt.Tooltip("note:N", title="Note"),
        ],
    )
    line = base.mark_line(color=BLUE, strokeWidth=2.5, interpolate="monotone")
    dots = base.mark_point(color=BLUE, size=64, strokeWidth=2, filled=False).encode(
        fill=alt.condition("datum.note == ''", alt.value(BLUE), alt.value("transparent"))
    )
    return (line + dots).properties(height=CHART_HEIGHT)


def _top_chart(result: dict) -> alt.Chart:
    items = pd.DataFrame(result["items"])
    if "product" in items:
        items["name"] = items["product"].str.slice(0, 32)
    elif "customer_id" in items:
        items["name"] = "Customer " + items["customer_id"].astype(str)
    else:
        items["name"] = items["country"]
    units = result.get("ranked_by") == "units sold"
    value, title = ("units_sold", "Units sold") if units else ("revenue_gbp", "Revenue (£)")
    return (
        alt.Chart(items)
        .mark_bar(color=BLUE, cornerRadiusEnd=6, height={"band": 0.62})
        .encode(
            x=alt.X(f"{value}:Q", axis=_money_axis(title)),
            y=alt.Y("name:N", sort="-x", title=None, axis=theme.axis(labelLimit=220, grid=False)),
            tooltip=[
                alt.Tooltip("name:N", title="Name"),
                alt.Tooltip(f"{value}:Q", title=title, format=",.0f"),
                alt.Tooltip("share_of_revenue_pct:Q", title="Share of revenue (%)"),
            ],
        )
        .properties(height=min(CHART_HEIGHT + 60, 40 + 34 * len(items)))
    )


def _forecast_chart(result: dict) -> alt.Chart:
    rows = pd.DataFrame(result["forecasts"])
    rows["low"] = rows["likely_range_gbp"].str[0]
    rows["high"] = rows["likely_range_gbp"].str[1]
    base = alt.Chart(rows).encode(
        x=alt.X(
            "month:N",
            sort=list(rows["month"]),
            title=None,
            axis=theme.axis(labelAngle=0, grid=False),
        )
    )
    tooltip = [
        alt.Tooltip("month:N", title="Month"),
        alt.Tooltip("forecast_total_gbp:Q", title="Forecast (£)", format=",.0f"),
        alt.Tooltip("low:Q", title="Likely from (£)", format=",.0f"),
        alt.Tooltip("high:Q", title="Likely to (£)", format=",.0f"),
        alt.Tooltip("same_month_last_year_gbp:Q", title="Same month last year (£)", format=",.0f"),
    ]
    bars = base.mark_bar(color=BLUE, cornerRadiusEnd=8, width={"band": 0.45}).encode(
        y=alt.Y("forecast_total_gbp:Q", axis=_money_axis("Forecast revenue (£)")),
        tooltip=tooltip,
    )
    # the likely range as a grey whisker on each bar
    likely = base.mark_rule(color=GREY, strokeWidth=3).encode(
        y="low:Q", y2="high:Q", tooltip=tooltip
    )
    return (bars + likely).properties(height=CHART_HEIGHT)


def _segments_chart(result: dict) -> alt.Chart:
    rows = pd.DataFrame(result["segments"])
    return (
        alt.Chart(rows)
        .mark_bar(color=BLUE, cornerRadiusEnd=6, height={"band": 0.62})
        .encode(
            x=alt.X("share_of_revenue_pct:Q", axis=theme.axis("Share of revenue (%)")),
            y=alt.Y(
                "segment:N", sort="-x", title=None, axis=theme.axis(labelLimit=220, grid=False)
            ),
            tooltip=[
                alt.Tooltip("segment:N", title="Segment"),
                alt.Tooltip("customers:Q", title="Customers", format=","),
                alt.Tooltip("share_of_revenue_pct:Q", title="Share of revenue (%)"),
                alt.Tooltip("suggested_action:N", title="Suggested action"),
            ],
        )
        .properties(height=40 + 34 * len(rows))
    )


def _monthly_spend_chart(result: dict) -> alt.Chart:
    rows = pd.DataFrame(result["monthly_spend"])
    return (
        alt.Chart(rows)
        .mark_bar(color=BLUE, cornerRadiusEnd=6, width={"band": 0.55})
        .encode(
            x=alt.X(
                "month:N",
                sort=list(rows["month"]),
                title=None,
                axis=theme.axis(labelAngle=-45, grid=False),
            ),
            y=alt.Y("spend_gbp:Q", axis=_money_axis("Spend (£)")),
            tooltip=[
                alt.Tooltip("month:N", title="Month"),
                alt.Tooltip("spend_gbp:Q", title="Spend (£)", format=",.0f"),
            ],
        )
        .properties(height=CHART_HEIGHT)
    )


def _also_bought_chart(result: dict) -> alt.Chart:
    rows = pd.DataFrame(result["also_bought"])
    rows["name"] = rows["product"].str.slice(0, 32)
    return (
        alt.Chart(rows)
        .mark_bar(color=BLUE, cornerRadiusEnd=6, height={"band": 0.62})
        .encode(
            x=alt.X("in_pct_of_its_orders:Q", axis=theme.axis("In % of its orders")),
            y=alt.Y("name:N", sort="-x", title=None, axis=theme.axis(labelLimit=220, grid=False)),
            tooltip=[
                alt.Tooltip("product:N", title="Product"),
                alt.Tooltip("in_pct_of_its_orders:Q", title="In % of its orders"),
                alt.Tooltip("lift:Q", title="Lift"),
                alt.Tooltip("orders_together:Q", title="Orders together", format=","),
            ],
        )
        .properties(height=min(CHART_HEIGHT + 60, 40 + 34 * len(rows)))
    )


def _unusual_chart(result: dict) -> alt.LayerChart:
    """Each flagged day's revenue as a bar, with the usual revenue for that weekday as a tick."""
    rows = pd.DataFrame(result["days"]).sort_values("date")
    base = alt.Chart(rows).encode(
        x=alt.X(
            "date:N",
            sort=list(rows["date"]),
            title=None,
            axis=theme.axis(labelAngle=0, grid=False),
        )
    )
    tooltip = [
        alt.Tooltip("date:N", title="Day"),
        alt.Tooltip("revenue_gbp:Q", title="Revenue (£)", format=",.0f"),
        alt.Tooltip("usual_revenue_gbp:Q", title="Usual (£)", format=",.0f"),
        alt.Tooltip("revenue_vs_usual_pct:Q", title="Vs usual (%)"),
    ]
    bars = base.mark_bar(color=theme.CORAL, cornerRadiusEnd=8, width={"band": 0.45}).encode(
        y=alt.Y("revenue_gbp:Q", axis=_money_axis("Revenue (£)")), tooltip=tooltip
    )
    usual = base.mark_tick(color=GREY, thickness=3, size=46).encode(
        y="usual_revenue_gbp:Q", tooltip=tooltip
    )
    return (bars + usual).properties(height=CHART_HEIGHT)


def result_chart(name: str, result: Any) -> alt.Chart | None:
    if not isinstance(result, dict) or error_of(result):
        return None
    if name == "sales_trend" and len(result.get("points", [])) > 1:
        return _trend_chart(result)
    if name == "top_performers" and result.get("items"):
        return _top_chart(result)
    if name == "revenue_forecast" and result.get("forecasts"):
        return _forecast_chart(result)
    if name == "customer_segments" and result.get("segments"):
        return _segments_chart(result)
    if name == "customer_profile" and result.get("monthly_spend"):
        return _monthly_spend_chart(result)
    if name == "bought_together" and result.get("also_bought"):
        return _also_bought_chart(result)
    if name == "unusual_activity" and result.get("days"):
        return _unusual_chart(result)
    return None
