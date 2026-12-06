"""Revenue forecast (stretch goal): how much will we sell this month and next month?

Method: model DAILY revenue from the calendar, then add up the days of a month.

    expected revenue on a day = exp(trend + weekday effect + month effect + holiday closure)

This is a Poisson regression (a generalised linear model). It keeps forecasts positive and makes
effects multiply, e.g. "a November day sells about 1.8x an average day", which suits retail
seasonality. Working with days gives about 700 training points instead of 24 months.

Baseline: "same month last year" (seasonal naive). The backtest shows whether the model beats it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

TREND_ORIGIN = pd.Timestamp("2009-12-01")  # first day of the dataset
SCALE = 1_000.0  # the model works in £ thousands, which keeps the optimiser stable


def daily_revenue(transactions: pd.DataFrame) -> pd.Series:
    """Total revenue per calendar day; days without sales (e.g. Saturdays) are 0."""
    daily = transactions.groupby(transactions["invoice_date"].dt.normalize())["revenue"].sum()
    all_days = pd.date_range(daily.index.min(), daily.index.max(), freq="D", name="date")
    return daily.reindex(all_days, fill_value=0.0).rename("revenue")


def calendar_features(dates: pd.DatetimeIndex) -> pd.DataFrame:
    dates = pd.DatetimeIndex(dates)
    christmas_break = ((dates.month == 12) & (dates.day >= 23)) | (
        (dates.month == 1) & (dates.day <= 3)
    )
    return pd.DataFrame(
        {
            "trend_years": (dates - TREND_ORIGIN).days / 365.25,
            "weekday": dates.dayofweek,
            "month": dates.month,
            "christmas_break": christmas_break.astype(int),
        },
        index=dates,
    )


def build_forecast_model() -> Pipeline:
    prep = ColumnTransformer(
        [
            ("calendar", OneHotEncoder(handle_unknown="ignore"), ["weekday", "month"]),
            ("numeric", "passthrough", ["trend_years", "christmas_break"]),
        ]
    )
    return Pipeline([("prep", prep), ("model", PoissonRegressor(alpha=1e-4, max_iter=5000))])


def fit_forecaster(daily: pd.Series) -> Pipeline:
    return build_forecast_model().fit(calendar_features(daily.index), daily.to_numpy() / SCALE)


def predict_daily(model: Pipeline, dates: pd.DatetimeIndex) -> pd.Series:
    if len(dates) == 0:
        return pd.Series(dtype=float)
    return pd.Series(model.predict(calendar_features(dates)) * SCALE, index=dates)


def _days_of(month: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(month, month + pd.offsets.MonthEnd(0), freq="D")


def backtest(daily: pd.Series, months: list[str]) -> pd.DataFrame:
    """For each month: train only on the days before it, forecast the month, compare with
    the actual revenue and with the "same month last year" baseline."""
    monthly = daily.resample("MS").sum()
    rows = []
    for month in map(pd.Timestamp, months):
        model = fit_forecaster(daily[daily.index < month])
        rows.append(
            {
                "month": month,
                "actual": monthly.loc[month],
                "model_forecast": predict_daily(model, _days_of(month)).sum(),
                "seasonal_naive": monthly.loc[month - pd.DateOffset(years=1)],
            }
        )
    result = pd.DataFrame(rows).set_index("month")
    for column, label in (("model_forecast", "model"), ("seasonal_naive", "naive")):
        result[f"{label}_error_pct"] = (
            (result[column] - result["actual"]).abs() / result["actual"] * 100
        )
    return result


def forecast_months(model: Pipeline, daily: pd.Series, n_months: int = 2) -> pd.DataFrame:
    """Forecast the current month and the next ones. Days already in the data count as actuals."""
    last_day = daily.index.max()
    month = last_day.to_period("M").to_timestamp()
    if last_day == month + pd.offsets.MonthEnd(0):  # the last month is complete: start after it
        month += pd.DateOffset(months=1)

    rows = []
    for _ in range(n_months):
        days = _days_of(month)
        actual = float(daily.reindex(days[days <= last_day]).sum())
        predicted = float(predict_daily(model, days[days > last_day]).sum())
        rows.append(
            {
                "month": month,
                "actual_so_far": actual,
                "forecast_rest": predicted,
                "forecast_total": actual + predicted,
            }
        )
        month += pd.DateOffset(months=1)
    return pd.DataFrame(rows)


def train_forecaster(transactions: pd.DataFrame, backtest_months: list[str]) -> dict:
    """Backtest, then fit on all days. Returns the artefact for models/forecast_model.joblib."""
    daily = daily_revenue(transactions)
    results = backtest(daily, backtest_months)
    return {
        "model": fit_forecaster(daily),
        "trained_until": daily.index.max(),
        "backtest": results,
        "mape_model": float(np.mean(results["model_error_pct"])),
        "mape_seasonal_naive": float(np.mean(results["naive_error_pct"])),
    }
