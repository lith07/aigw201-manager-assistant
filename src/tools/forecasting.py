"""ML tool: forecast total revenue for the current month and the next ones."""

from __future__ import annotations

import pandas as pd

from src.models.forecast import forecast_months
from src.tools.common import ToolInputError, money, pct_change
from src.tools.store import DataStore

MAX_MONTHS = 3  # further ahead the calendar model has too little history to be trusted


def revenue_forecast(store: DataStore, months: int = 2) -> dict:
    """Forecast monthly revenue, compared with the same month last year."""
    months = int(months)
    if not 1 <= months <= MAX_MONTHS:
        raise ToolInputError(f"months must be between 1 and {MAX_MONTHS}.")
    artifact = store.forecast
    daily = store.daily_revenue
    monthly = daily.resample("MS").sum()
    # Likely range: the model's average backtest error, applied to the part still to come
    # (sales already in the data are known exactly).
    error = float(artifact["mape_model"]) / 100

    rows = []
    for row in forecast_months(artifact["model"], daily, months).itertuples():
        last_year = row.month - pd.DateOffset(years=1)
        last_year_revenue = float(monthly.get(last_year, float("nan")))
        has_last_year = last_year in monthly.index
        item = {
            "month": f"{row.month:%b %Y}",
            "forecast_total_gbp": money(row.forecast_total),
            "likely_range_gbp": [
                money(row.actual_so_far + row.forecast_rest * (1 - error)),
                money(row.actual_so_far + row.forecast_rest * (1 + error)),
            ],
            "actual_so_far_gbp": money(row.actual_so_far),
            "forecast_remaining_gbp": money(row.forecast_rest),
            "same_month_last_year_gbp": money(last_year_revenue) if has_last_year else None,
            "change_vs_last_year_pct": pct_change(row.forecast_total, last_year_revenue)
            if has_last_year
            else None,
        }
        rows.append(item)

    backtest = artifact["backtest"]
    return {
        "forecasts": rows,
        "method": "Poisson regression on daily revenue (trend, weekday, month, Christmas break), "
        "summed per month; days already in the data count as actual sales.",
        "accuracy": {
            "backtest_months": ", ".join(f"{m:%b %Y}" for m in backtest.index),
            "model_mape_pct": round(float(artifact["mape_model"]), 1),
            "same_month_last_year_mape_pct": round(float(artifact["mape_seasonal_naive"]), 1),
            "largest_month_error_pct": round(float(backtest["model_error_pct"].max()), 1),
        },
        "how_to_read": "Give the forecast as an estimate with its likely range, not an exact "
        "number. likely_range_gbp = forecast +/- the average backtest error on the days still "
        "to come; a single month can miss by more (see largest_month_error_pct).",
        "notes": f"Total company revenue only (not by country or product). The data ends on "
        f"{store.today:%Y-%m-%d}; months after that are forecasts.",
    }
