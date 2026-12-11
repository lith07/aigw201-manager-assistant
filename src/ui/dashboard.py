"""The data and charts behind the Insights page: the same tools the assistant calls, run directly
(no LLM), so the page works even when the language model server is off.

Plain functions without Streamlit, so they are tested without a browser.
"""

from __future__ import annotations

import altair as alt
import pandas as pd

from src.tools.customers import churn_risk, customer_segments
from src.tools.forecasting import revenue_forecast
from src.tools.sales import sales_trend, top_performers
from src.tools.store import DataStore
from src.ui import theme

# Period picker for the rankings: short label -> (tool period, words for a question about it,
# words for a card title)
PERIODS = {
    "1M": ("last_month", "last month", "last month"),
    "3M": ("last_3_months", "in the last 3 months", "last 3 months"),
    "12M": ("last_12_months", "in the last 12 months", "last 12 months"),
    "YTD": ("this_year", "this year", "this year"),
    "2010": ("2010", "in 2010", "2010"),
    "All": ("all", "overall", "all data"),
}
PERIOD_HELP = {
    "1M": "Last month (Nov 2011)",
    "3M": "Last 3 months",
    "12M": "Last 12 months",
    "YTD": "This year so far (2011)",
    "2010": "The year 2010",
    "All": "All the data (Dec 2009 to Dec 2011)",
}
TOP_N = 8


def panels(store: DataStore, period: str) -> dict[str, dict]:
    """Every result the page shows. Only the rankings depend on the chosen period."""
    return {
        "trend": sales_trend(store, "all"),
        "products": top_performers(store, "product", period, n=TOP_N),
        "countries": top_performers(store, "country", period, n=TOP_N),
        "customers": top_performers(store, "customer", period, n=6),
        "segments": customer_segments(store),
        "at_risk": churn_risk(store, top_n=6),
        "forecast": revenue_forecast(store, months=3),
    }


def questions(words: str) -> dict[str, str]:
    """The question each card's "Ask" button sends to the assistant."""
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


# --- revenue: the last 12 full months next to the 12 months before ----------------------------


def year_over_year(trend: dict) -> pd.DataFrame:
    """One row per month and series: the last 12 full months and the same months a year
    earlier. Months that cover only part of their period are left out."""
    points = [p for p in trend.get("points", []) if not p.get("partial")]
    recent, before = points[-12:], points[-24:-12]
    rows = []
    for series, block in (("Last 12 months", recent), ("Year before", before)):
        for position, point in enumerate(block):
            month = pd.Period(point["period"], freq="M")
            rows.append(
                {
                    "position": position,
                    "month": month.strftime("%b"),
                    "label": month.strftime("%b %Y"),
                    "series": series,
                    "revenue_gbp": point["revenue_gbp"],
                }
            )
    return pd.DataFrame(rows)


def revenue_chart(rows: pd.DataFrame) -> alt.LayerChart:
    """Two smooth lines with dots: this year in indigo, the year before in sky blue."""
    order = list(dict.fromkeys(rows.loc[rows["series"] == "Last 12 months", "month"]))
    colour = alt.Color(
        "series:N",
        scale=alt.Scale(domain=["Last 12 months", "Year before"], range=[theme.INDIGO, theme.SKY]),
        legend=None,
    )
    base = alt.Chart(rows).encode(
        x=alt.X(
            "position:O",
            title=None,
            axis=theme.axis(labelExpr=f"{order}[datum.value]", labelAngle=0, grid=False),
        ),
        y=alt.Y(
            "revenue_gbp:Q",
            axis=theme.axis(money=True, orient="right", tickCount=4),
        ),
        color=colour,
        tooltip=[
            alt.Tooltip("label:N", title="Month"),
            alt.Tooltip("series:N", title="Series"),
            alt.Tooltip("revenue_gbp:Q", title="Revenue (£)", format=",.0f"),
        ],
    )
    lines = base.mark_line(interpolate="monotone", strokeWidth=2.5)
    dots = base.mark_circle(size=55, opacity=1)
    return theme.finish(lines + dots, 300)


# --- actual months next to the forecast -------------------------------------------------------


def actual_and_forecast(trend: dict, forecast: dict, actual_months: int = 3) -> pd.DataFrame:
    """The last full months (actual) followed by the forecast months (ML model)."""
    full = [p for p in trend.get("points", []) if not p.get("partial")][-actual_months:]
    rows = [
        {
            "month": pd.Period(p["period"], freq="M").strftime("%b %Y"),
            "kind": "Actual",
            "revenue_gbp": p["revenue_gbp"],
            "low": None,
            "high": None,
        }
        for p in full
    ]
    for f in forecast.get("forecasts", []):
        low, high = f["likely_range_gbp"]
        rows.append(
            {
                "month": f["month"],
                "kind": "Forecast",
                "revenue_gbp": f["forecast_total_gbp"],
                "low": low,
                "high": high,
            }
        )
    frame = pd.DataFrame(rows)
    frame["short"] = frame["month"].str.slice(0, 3)
    return frame


def forecast_chart(rows: pd.DataFrame) -> alt.Chart:
    """Rounded bars: actual months in sky blue, forecast months in indigo."""
    return theme.finish(
        alt.Chart(rows)
        .mark_bar(cornerRadius=10, width={"band": 0.78})
        .encode(
            x=alt.X("month:N", sort=list(rows["month"]), title=None,
                    axis=theme.axis(labelExpr="slice(datum.label, 0, 3)", labelAngle=0)),
            y=alt.Y("revenue_gbp:Q",
                    axis=theme.axis(money=True, orient="right", tickCount=3)),
            color=alt.Color("kind:N", legend=None,
                            scale=alt.Scale(domain=["Actual", "Forecast"],
                                            range=[theme.SKY, theme.INDIGO])),
            tooltip=[
                alt.Tooltip("month:N", title="Month"),
                alt.Tooltip("kind:N", title="Kind"),
                alt.Tooltip("revenue_gbp:Q", title="Revenue (£)", format=",.0f"),
                alt.Tooltip("low:Q", title="Likely from (£)", format=",.0f"),
                alt.Tooltip("high:Q", title="Likely to (£)", format=",.0f"),
            ],
        ),
        170,
    )  # fmt: skip


# --- customer segments: a donut that pulls out the chosen segment -----------------------------


def segments_frame(segments: dict) -> pd.DataFrame:
    rows = pd.DataFrame(segments.get("segments", []))
    if rows.empty:
        return rows
    rows["colour"] = rows["segment"].map(theme.segment_colour)
    return rows


def donut_chart(rows: pd.DataFrame, chosen: str) -> alt.Chart:
    """Revenue share per segment; the chosen one is drawn larger, as if pulled out."""
    rows = rows.assign(outer=[56 if s == chosen else 48 for s in rows["segment"]])
    return theme.finish(
        alt.Chart(rows)
        .mark_arc(innerRadius=11, cornerRadius=2)
        .encode(
            theta=alt.Theta("share_of_revenue_pct:Q", stack=True),
            radius=alt.Radius("outer:Q", scale=None),
            color=alt.Color("colour:N", scale=None, legend=None),
            order=alt.Order("share_of_revenue_pct:Q", sort="descending"),
            tooltip=[
                alt.Tooltip("segment:N", title="Segment"),
                alt.Tooltip("customers:Q", title="Customers", format=","),
                alt.Tooltip("share_of_revenue_pct:Q", title="Share of revenue (%)"),
            ],
        )
        .properties(width=116),
        116,
    )


# --- horizontal bars for the rankings ----------------------------------------------------------


def ranking_chart(result: dict, colour: str = theme.INDIGO) -> alt.Chart | None:
    """Top products or countries as rounded bars, largest at the top."""
    items = pd.DataFrame(result.get("items", []))
    if items.empty:
        return None
    if "product" in items:
        items["name"] = items["product"].str.slice(0, 30)
    elif "country" in items:
        items["name"] = items["country"]
    else:
        return None
    return theme.finish(
        alt.Chart(items)
        .mark_bar(cornerRadius=6, height={"band": 0.62}, color=colour)
        .encode(
            x=alt.X("revenue_gbp:Q", axis=theme.axis(money=True, tickCount=4)),
            y=alt.Y("name:N", sort="-x", title=None,
                    axis=theme.axis(grid=False, labelLimit=200, labelColor=None)),
            tooltip=[
                alt.Tooltip("name:N", title="Name"),
                alt.Tooltip("revenue_gbp:Q", title="Revenue (£)", format=",.0f"),
                alt.Tooltip("share_of_revenue_pct:Q", title="Share of revenue (%)"),
            ],
        ),
        max(160, 34 * len(items)),
    )  # fmt: skip
