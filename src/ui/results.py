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
}
LIST_KEYS = {  # tool -> the list in its result that becomes the table
    "sales_trend": "points",
    "top_performers": "items",
    "revenue_forecast": "forecasts",
    "churn_risk": "customers",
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


def result_table(name: str, result: Any) -> pd.DataFrame | None:
    if not isinstance(result, dict) or error_of(result):
        return None
    if name == "sales_summary":
        return _summary_table(result)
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
    return None
