"""Tests for src/tools/periods.py: the data ends on 2011-12-09, which counts as "today"."""

import pandas as pd
import pytest

from src.tools.common import ToolInputError
from src.tools.periods import parse_period

TODAY = pd.Timestamp("2011-12-09")  # a Friday
DATA_START = pd.Timestamp("2009-12-01")


def period(text):
    return parse_period(text, TODAY, DATA_START)


def dates(p):
    return f"{p.start:%Y-%m-%d}..{p.end:%Y-%m-%d}"


def test_last_month_is_november_with_comparisons():
    p = period("last_month")
    assert (dates(p), p.label, p.partial) == ("2011-11-01..2011-11-30", "Nov 2011", False)
    assert dates(p.previous()) == "2011-10-01..2011-10-31"
    assert dates(p.year_before()) == "2010-11-01..2010-11-30"


def test_this_month_is_cut_at_today_and_compared_like_for_like():
    p = period("this month")
    assert (dates(p), p.partial) == ("2011-12-01..2011-12-09", True)
    assert dates(p.previous()) == "2011-11-01..2011-11-09"
    assert dates(p.year_before()) == "2010-12-01..2010-12-09"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("this_year", "2011-01-01..2011-12-09"),
        ("last_year", "2010-01-01..2010-12-31"),
        ("this_quarter", "2011-10-01..2011-12-09"),
        ("last_quarter", "2011-07-01..2011-09-30"),
        ("2011-Q3", "2011-07-01..2011-09-30"),
        ("Q3 2011", "2011-07-01..2011-09-30"),
        ("2011-11", "2011-11-01..2011-11-30"),
        ("2011/11", "2011-11-01..2011-11-30"),
        ("Nov 2011", "2011-11-01..2011-11-30"),
        ("November 2011", "2011-11-01..2011-11-30"),
        ("2011-11-25", "2011-11-25..2011-11-25"),
        ("last 7 days", "2011-12-03..2011-12-09"),
        ("last_3_months", "2011-09-01..2011-11-30"),
        ("last_12_months", "2010-12-01..2011-11-30"),
        ("this_week", "2011-12-05..2011-12-09"),
        ("last_week", "2011-11-28..2011-12-04"),
        ("2011-09-01 to 2011-11-30", "2011-09-01..2011-11-30"),
        ("2011-09 to 2011-10", "2011-09-01..2011-10-31"),
        ("all", "2009-12-01..2011-12-09"),
        ("", "2009-12-01..2011-12-09"),
    ],
)
def test_period_words(text, expected):
    assert dates(period(text)) == expected


def test_previous_periods_keep_calendar_lengths():
    assert dates(period("2011-03").previous()) == "2011-02-01..2011-02-28"
    assert dates(period("last_3_months").previous()) == "2011-06-01..2011-08-31"
    assert dates(period("this_week").previous()) == "2011-11-28..2011-12-02"
    assert dates(period("2011-09-01 to 2011-09-10").previous()) == "2011-08-22..2011-08-31"


def test_periods_are_clipped_to_the_data():
    p = period("2009")
    assert (dates(p), p.partial) == ("2009-12-01..2009-12-31", True)


@pytest.mark.parametrize(
    "text, message",
    [
        ("next month", "revenue_forecast"),
        ("2012", "No data"),
        ("banana", "Could not understand"),
        ("2011-13", "Could not understand"),
    ],
)
def test_bad_periods_explain_what_to_do(text, message):
    with pytest.raises(ToolInputError, match=message):
        period(text)
