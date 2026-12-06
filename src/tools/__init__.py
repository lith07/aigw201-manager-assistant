"""Tools the agent can call (function calling).

registry.py     the tools as the LLM sees them (names, descriptions, argument schemas)
sales.py        data analysis: sales_summary, sales_trend, top_performers
customers.py    ML: customer_segments (KMeans), churn_risk (classifier + SHAP)
forecasting.py  ML: revenue_forecast (Poisson regression)
periods.py      turns "last_month", "2011-Q3", ... into dates (the data's last day is "today")
store.py        loads data/processed/transactions.parquet and models/*.joblib once
common.py       small shared helpers and ToolInputError
"""

from src.tools.registry import ALL_TOOLS, TOOLS_BY_NAME
from src.tools.store import DataStore, get_store

__all__ = ["ALL_TOOLS", "TOOLS_BY_NAME", "DataStore", "get_store"]
