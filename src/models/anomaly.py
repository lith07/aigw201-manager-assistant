"""Anomaly detection: which trading days looked unusual (Isolation Forest).

Each trading day is described by four numbers, each compared with what is usual for that
weekday (the median of the same weekday over the previous 8 weeks, so the trend and the
season are already taken into account):

    revenue_ratio      log(revenue / usual revenue)
    orders_ratio       log(orders / usual orders)
    aov_ratio          log(average order value / usual average order value)
    largest_share      the biggest single order's share of the day's revenue

An Isolation Forest (unsupervised) builds random trees that split these numbers; a day that is
isolated after only a few splits is unlike the others. The days with the lowest scores
(`CONTAMINATION`, about 3% of trading days) are flagged. The ratios then explain the flag in
words a manager reads: "revenue 1.5x a usual Monday, average order 1.7x usual".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

FEATURES = ["revenue_ratio", "orders_ratio", "aov_ratio", "largest_share"]
BASELINE_WEEKS = 8
CONTAMINATION = 0.03
RANDOM_STATE = 0


def daily_table(transactions: pd.DataFrame) -> pd.DataFrame:
    """Revenue, orders, average order value and the biggest order for each trading day."""
    day = transactions["invoice_date"].dt.normalize().rename("date")
    orders = transactions.groupby([day, "invoice"])["revenue"].sum()
    per_day = orders.groupby(level="date")
    table = pd.DataFrame(
        {
            "revenue": per_day.sum(),
            "orders": per_day.size(),
            "largest_order": per_day.max(),
            "largest_invoice": orders.groupby(level="date").idxmax().str[1],
        }
    )
    table = table[table["revenue"] > 0]
    table["aov"] = table["revenue"] / table["orders"]
    table["largest_share"] = table["largest_order"] / table["revenue"]
    return table


def add_baselines(table: pd.DataFrame, weeks: int = BASELINE_WEEKS) -> pd.DataFrame:
    """The usual value of each measure for that weekday, and the log ratio to it."""
    table = table.copy()
    weekday = table.index.dayofweek
    for column in ("revenue", "orders", "aov"):
        usual = table.groupby(weekday)[column].transform(
            lambda values: values.shift(1).rolling(weeks, min_periods=weeks // 2).median()
        )
        table[f"usual_{column}"] = usual
        table[f"{column}_ratio"] = np.log(table[column] / usual)
    return table


def detect(table: pd.DataFrame, contamination: float = CONTAMINATION) -> pd.DataFrame:
    """Score every day that has a baseline; `unusual` marks the flagged ones."""
    scored = table.dropna(subset=FEATURES).copy()
    forest = IsolationForest(
        n_estimators=300, contamination=contamination, random_state=RANDOM_STATE
    ).fit(scored[FEATURES])
    scored["score"] = forest.decision_function(scored[FEATURES])  # below 0 = flagged
    scored["unusual"] = forest.predict(scored[FEATURES]) == -1
    return scored


def unusual_days(transactions: pd.DataFrame) -> pd.DataFrame:
    """Every trading day with its measures, usual values, anomaly score and flag."""
    return detect(add_baselines(daily_table(transactions)))


def what_stands_out(day: pd.Series) -> list[str]:
    """The measures furthest from usual, in plain words, largest first."""
    labels = {"revenue": "revenue", "orders": "orders", "aov": "average order value"}
    notes = []
    for column, label in labels.items():
        ratio = float(np.exp(day[f"{column}_ratio"]))
        if ratio >= 1.3 or ratio <= 0.7:
            size = f"{ratio:.1f}x" if ratio >= 1 else f"{100 * (1 - ratio):.0f}% below"
            notes.append((abs(np.log(ratio)), f"{label} {size} usual"))
    if day["largest_share"] >= 0.25:
        share = f"one order was {100 * day['largest_share']:.0f}% of the day's revenue"
        notes.append((day["largest_share"], share))
    return [text for _, text in sorted(notes, reverse=True)]
