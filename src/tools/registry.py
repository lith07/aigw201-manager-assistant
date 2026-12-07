"""The tools as the LLM sees them: a name, a description and a typed argument schema.

LangChain turns each schema into the JSON schema sent to Ollama, so the model knows which
tool to call and with which arguments. Each tool returns a small JSON-friendly dict.
A bad argument (unknown country, unreadable period, ...) comes back as {"error": "..."},
so the model can correct itself instead of the chat crashing.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Literal

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.tools.common import ToolInputError
from src.tools.customers import churn_risk, customer_segments
from src.tools.forecasting import revenue_forecast
from src.tools.periods import PERIOD_HELP
from src.tools.sales import sales_summary, sales_trend, top_performers
from src.tools.store import get_store

PERIOD = (
    "Time period. Relative words count back from the last day in the data (2011-12-09), "
    "which is 'today'. " + PERIOD_HELP
)
COUNTRY = "Country name, e.g. 'United Kingdom', 'Germany', 'France'. Empty = all countries."
SEGMENT = (
    "Segment name: Champions, At-risk big spenders, Promising newcomers or Hibernating. "
    "Empty = all segments."
)
CUSTOMER_IDS = (
    "Customer IDs copied from a tool result (e.g. top_performers) or from the question. "
    "Never make them up."
)


class _Args(BaseModel):
    # An argument the tool does not have is an error the model sees, not silently dropped:
    # churn_risk(country="United Kingdom") once returned all countries without saying so.
    model_config = ConfigDict(extra="forbid")


class SalesSummaryArgs(_Args):
    period: str = Field("last_month", description=PERIOD)
    country: str = Field("", description=COUNTRY)


class SalesTrendArgs(_Args):
    period: str = Field("last_12_months", description=PERIOD)
    country: str = Field("", description=COUNTRY)
    granularity: Literal["month", "week", "day"] = Field(
        "month", description="Size of each point. At most 60 points."
    )


class TopPerformersArgs(_Args):
    category: Literal["product", "country", "customer"] = Field(
        "product", description="What to rank."
    )
    period: str = Field("all", description=PERIOD)
    n: int = Field(5, ge=1, le=20, description="How many to return (1-20).")
    country: str = Field("", description=COUNTRY + " Not allowed when category is country.")
    metric: Literal["revenue", "units"] = Field(
        "revenue", description="Rank by revenue, or by units sold (products only)."
    )


class _CustomerIdsMixin(_Args):
    customer_ids: list[int] = Field(default_factory=list, description=CUSTOMER_IDS)

    @field_validator("customer_ids", mode="before")
    @classmethod
    def _accept_text(cls, value):
        """Small models sometimes send "12346, 12347" or a single number."""
        if value is None:
            return []
        if isinstance(value, (int, float)):
            return [int(value)]
        if isinstance(value, str):
            return [int(float(n)) for n in re.findall(r"\d+(?:\.0+)?", value)]
        return value


class CustomerSegmentsArgs(_CustomerIdsMixin):
    segment: str = Field("", description=SEGMENT + " Lists that segment's top customers.")
    top_n: int = Field(10, ge=1, le=20, description="Customers to list for a segment (1-20).")


class ChurnRiskArgs(_CustomerIdsMixin):
    segment: str = Field("", description=SEGMENT)
    top_n: int = Field(10, ge=1, le=20, description="Customers to list (1-20).")
    rank_by: Literal["value_at_risk", "probability"] = Field(
        "value_at_risk",
        description="value_at_risk = probability x last-12-month spend (who matters most); "
        "probability = most likely to leave.",
    )


class RevenueForecastArgs(_Args):
    months: int = Field(2, ge=1, le=3, description="Months to forecast, starting this month.")


def _tool(func: Callable, name: str, args: type[BaseModel], description: str) -> BaseTool:
    def run(**kwargs) -> dict:
        try:
            return func(get_store(), **kwargs)
        except ToolInputError as error:
            return {"error": str(error)}

    return StructuredTool.from_function(
        func=run, name=name, description=description, args_schema=args
    )


ALL_TOOLS: list[BaseTool] = [
    _tool(
        sales_summary,
        "sales_summary",
        SalesSummaryArgs,
        "Total revenue, orders, customers, units sold and average order value for one period, "
        "optionally for one country, compared with the previous period and the same period "
        "last year. Use for: 'What were total sales last month?', 'How did Germany do in "
        "2011-Q3?', 'Are sales up this year?'.",
    ),
    _tool(
        sales_trend,
        "sales_trend",
        SalesTrendArgs,
        "Revenue and orders over time (per month, week or day), optionally for one country, "
        "with the highest and lowest point. Use for trends, seasonality, 'best month' or "
        "'show me monthly sales this year'.",
    ),
    _tool(
        top_performers,
        "top_performers",
        TopPerformersArgs,
        "Ranks the top products, countries or customers by revenue (products also by units "
        "sold) in a period. Use for: 'top 5 countries by revenue', 'best-selling products in "
        "November', 'our biggest customers this year'. Customer results also give each "
        "customer's segment and churn risk from the ML models, so 'are any of our top "
        "customers likely to leave?' or 'which segment are they in?' needs only this tool.",
    ),
    _tool(
        customer_segments,
        "customer_segments",
        CustomerSegmentsArgs,
        "Customer segments from the ML segmentation model (RFM + KMeans). No arguments: "
        "overview of every segment (size, revenue share, typical customer, suggested action). "
        "customer_ids: the segment of those customers. segment: that segment's top customers.",
    ),
    _tool(
        churn_risk,
        "churn_risk",
        ChurnRiskArgs,
        "Predicts which customers will stop buying (no purchase in the next 90 days) with the "
        "ML churn model, with the main reasons for each customer (SHAP). customer_ids: risk "
        "for those customers. Otherwise: the customers most at risk, optionally in one "
        "segment. Use for: 'Which customers might we lose?', 'Is customer 12347 at risk?', "
        "'Which Champions are at risk?'. For the risk of the top customers by revenue, use "
        "top_performers(category='customer'), which includes it.",
    ),
    _tool(
        revenue_forecast,
        "revenue_forecast",
        RevenueForecastArgs,
        "Forecasts total company revenue for the current month and the next months with the "
        "ML forecast model, compared with the same month last year, plus the model's "
        "backtest accuracy. Use for: 'How much will we sell next month?', 'Will December beat "
        "last year?'. Total revenue only, not per country or product.",
    ),
]
TOOLS_BY_NAME = {tool.name: tool for tool in ALL_TOOLS}
