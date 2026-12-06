"""Turn the period words a manager uses ("last month", "2011-11", "this year") into dates.

The data ends on 9 Dec 2011, so the assistant treats that day as "today": "last month" means
November 2011. Every period is clipped to the data and marked partial when it is cut short.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

import pandas as pd

from src.tools.common import ToolInputError

PERIOD_HELP = (
    "Keywords: this_month, last_month, this_quarter, last_quarter, this_year, last_year, "
    "this_week, last_week, last_7_days, last_30_days, last_90_days, last_12_months "
    "(any last_N_days or last_N_months), all. Calendar periods: 2011 (year), 2011-Q3 (quarter), "
    "2011-11 or Nov 2011 (month), 2011-11-25 (day). Ranges: 2011-09-01 to 2011-11-30."
)
DAY = pd.Timedelta(days=1)
MONTHS = {
    name: number
    for number in range(1, 13)
    for name in (
        pd.Timestamp(2000, number, 1).strftime("%B").lower(),
        pd.Timestamp(2000, number, 1).strftime("%b").lower(),
    )
}
RANGE_SEPARATOR = re.compile(r"\s+(?:to|until|through|-|–)\s+|\.\.")


@dataclass(frozen=True)
class Period:
    """A span of whole days.

    months: 1, 3 or 12 for a calendar month, quarter or year (N for "last N months"),
            0 for any other span of days.
    step_days: how far back "the previous period" is for a span of days (7 for weeks);
               0 means the span's own length.
    partial: the period was cut short by the start or end of the data.
    """

    start: pd.Timestamp  # first day, inclusive
    end: pd.Timestamp  # last day, inclusive
    label: str
    months: int = 0
    step_days: int = 0
    partial: bool = False

    @property
    def days(self) -> int:
        return (self.end - self.start).days + 1

    def describe(self) -> str:
        dates = f"{self.start:%Y-%m-%d} to {self.end:%Y-%m-%d}"
        text = dates if self.label == dates else f"{self.label} ({dates})"
        return text + (
            ", partial: the data does not cover the whole period" if self.partial else ""
        )

    def contains(self, dates: pd.Series) -> pd.Series:
        return (dates >= self.start) & (dates < self.end + DAY)

    def shifted(self, months: int) -> Period:
        """The same span `months` calendar months earlier. A period cut short by the end of
        the data keeps its number of days, so "1-9 Dec 2011" compares with "1-9 Nov 2011"."""
        start = self.start - pd.DateOffset(months=months)
        if self.months and not self.partial:
            end = start + pd.DateOffset(months=self.months) - DAY
            return Period(start, end, _label(start, end, self.months), self.months)
        end = start + (self.end - self.start)
        return Period(start, end, _label(start, end, 0), self.months, self.step_days)

    def previous(self) -> Period:
        """The period just before this one, of the same length."""
        if self.months:
            return self.shifted(self.months)
        step = pd.Timedelta(days=self.step_days or self.days)
        start, end = self.start - step, self.end - step
        return Period(start, end, _label(start, end, 0), 0, self.step_days)

    def year_before(self) -> Period:
        return self.shifted(12)


def _label(start: pd.Timestamp, end: pd.Timestamp, months: int) -> str:
    if months == 12 and start.month == 1:
        return f"{start.year}"
    if months == 3 and start.month in (1, 4, 7, 10):
        return f"{start.year}-Q{start.quarter}"
    if months == 1:
        return f"{start:%b %Y}"
    if months > 1:
        return f"{start:%b %Y} to {(start + pd.DateOffset(months=months) - DAY):%b %Y}"
    if start == end:
        return f"{start:%a %d %b %Y}"
    return f"{start:%Y-%m-%d} to {end:%Y-%m-%d}"


def _calendar(start: pd.Timestamp, months: int, label: str | None = None) -> Period:
    end = start + pd.DateOffset(months=months) - DAY
    return Period(start, end, label or _label(start, end, months), months)


def _month_start(day: pd.Timestamp) -> pd.Timestamp:
    return day.to_period("M").to_timestamp()


def _quarter_start(day: pd.Timestamp) -> pd.Timestamp:
    return day.to_period("Q").to_timestamp()


def _keyword(key: str, today: pd.Timestamp, data_start: pd.Timestamp) -> Period | None:
    this_month = _month_start(today)
    this_quarter = _quarter_start(today)
    this_year = pd.Timestamp(today.year, 1, 1)
    monday = today - pd.Timedelta(days=today.dayofweek)
    named = {
        "today": lambda: Period(today, today, "Today"),
        "yesterday": lambda: Period(today - DAY, today - DAY, "Yesterday"),
        "this_week": lambda: Period(monday, monday + 6 * DAY, "This week", step_days=7),
        "last_week": lambda: Period(monday - 7 * DAY, monday - DAY, "Last week", step_days=7),
        "this_month": lambda: _calendar(this_month, 1),
        "last_month": lambda: _calendar(this_month - pd.DateOffset(months=1), 1),
        "this_quarter": lambda: _calendar(this_quarter, 3),
        "last_quarter": lambda: _calendar(this_quarter - pd.DateOffset(months=3), 3),
        "this_year": lambda: _calendar(this_year, 12),
        "last_year": lambda: _calendar(this_year - pd.DateOffset(years=1), 12),
        "all": lambda: Period(data_start, today, "All data"),
    }
    synonyms = {
        "previous_month": "last_month",
        "previous_quarter": "last_quarter",
        "previous_year": "last_year",
        "ytd": "this_year",
        "year_to_date": "this_year",
        "month_to_date": "this_month",
        "mtd": "this_month",
        "all_time": "all",
        "overall": "all",
        "everything": "all",
        "total": "all",
    }
    key = synonyms.get(key, key)
    if key in named:
        return named[key]()
    rolling = re.fullmatch(r"(?:last|past|previous)_(\d+)_(day|week|month)s?", key)
    if rolling:
        n, unit = int(rolling.group(1)), rolling.group(2)
        if n < 1:
            return None
        if unit == "month":  # the n full calendar months before the current month
            return _calendar(this_month - pd.DateOffset(months=n), n, f"Last {n} months")
        days = n * (7 if unit == "week" else 1)
        return Period(today - (days - 1) * DAY, today, f"Last {days} days")
    return None


def _calendar_text(text: str) -> Period | None:
    """Years, quarters, months and days written as dates or names."""
    if re.fullmatch(r"\d{4}", text):
        return _calendar(pd.Timestamp(int(text), 1, 1), 12)
    quarter = re.fullmatch(r"(\d{4})[-_ ]?q([1-4])", text) or re.fullmatch(
        r"q([1-4])[-_ ]?(\d{4})", text
    )
    if quarter:
        a, b = quarter.groups()
        year, q = (int(a), int(b)) if len(a) == 4 else (int(b), int(a))
        return _calendar(pd.Timestamp(year, 3 * q - 2, 1), 3)
    month = re.fullmatch(r"(\d{4})[-/](\d{1,2})", text)
    if month and 1 <= int(month.group(2)) <= 12:
        return _calendar(pd.Timestamp(int(month.group(1)), int(month.group(2)), 1), 1)
    named = re.fullmatch(r"([a-z]+)[ ,_-]*(\d{4})", text) or re.fullmatch(
        r"(\d{4})[ ,_-]*([a-z]+)", text
    )
    if named:
        a, b = named.groups()
        name, year = (a, b) if a.isalpha() else (b, a)
        if name in MONTHS:
            return _calendar(pd.Timestamp(int(year), MONTHS[name], 1), 1)
    if re.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}", text):
        try:
            day = pd.Timestamp(text)
        except ValueError:
            return None
        return Period(day, day, _label(day, day, 0))
    return None


def parse_period(text: str | None, today: pd.Timestamp, data_start: pd.Timestamp) -> Period:
    """Read a period such as "last_month", "2011-Q3" or "2011-09-01 to 2011-11-30"."""
    today, data_start = pd.Timestamp(today).normalize(), pd.Timestamp(data_start).normalize()
    raw = (text or "all").strip()
    lowered = raw.lower()
    if lowered.startswith(("next", "future", "coming")):
        raise ToolInputError(
            f"'{raw}' is in the future: the data ends on {today:%Y-%m-%d}. "
            "Use the revenue_forecast tool for future months."
        )

    key = re.sub(r"[\s-]+", "_", lowered)
    period = _keyword(key, today, data_start) or _calendar_text(lowered)
    if period is None:
        parts = RANGE_SEPARATOR.split(lowered)
        if len(parts) == 2:
            first = _calendar_text(parts[0].strip()) or _keyword(
                re.sub(r"[\s-]+", "_", parts[0].strip()), today, data_start
            )
            last = _calendar_text(parts[1].strip()) or _keyword(
                re.sub(r"[\s-]+", "_", parts[1].strip()), today, data_start
            )
            if first and last and first.start <= last.end:
                period = Period(first.start, last.end, _label(first.start, last.end, 0))
    if period is None:
        raise ToolInputError(f"Could not understand the period '{raw}'. {PERIOD_HELP}")
    return clip(period, today, data_start)


def clip(period: Period, today: pd.Timestamp, data_start: pd.Timestamp) -> Period:
    """Cut a period to the days the data covers."""
    if period.start > today or period.end < data_start:
        raise ToolInputError(
            f"No data for {period.label}: the data covers "
            f"{data_start:%Y-%m-%d} to {today:%Y-%m-%d}."
        )
    start, end = max(period.start, data_start), min(period.end, today)
    if (start, end) == (period.start, period.end):
        return period
    return replace(period, start=start, end=end, partial=True)
