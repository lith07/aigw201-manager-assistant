"""Tests for the app's helpers that need no browser: src/ui/history.py and src/ui/chat.py."""

from datetime import datetime

from src.agent.graph import ToolStep, Turn
from src.ui.chat import greeting, matches, next_questions, title_of, to_markdown
from src.ui.history import History


def test_history_keeps_names_ratings_and_times(tmp_path):
    history = History(tmp_path / "memory.sqlite")
    history.rename("t1", "  December   plan ")
    assert history.title("t1") == "December plan"
    history.rate("t1", 0, 1, "q0", "a0")
    history.rate("t1", 1, 0, "q1", "a1")
    history.rate("t2", 0, 1, "q", "a")
    history.rate("t2", 0, None)  # rating taken back
    assert history.ratings("t1") == {0: 1, 1: 0}
    assert history.summary() == {"up": 1, "down": 1}
    history.record_time("t1", 0, 8.7)
    history.record_time("t1", 1, 3.2)
    history.forget_turn("t1", 1)  # Retry on the second answer
    assert history.ratings("t1") == {0: 1} and history.times("t1") == {0: 8.7}
    history.delete("t1")
    assert history.title("t1") is None and history.ratings("t1") == {}
    # Survives a restart: a new History on the same file reads the same data.
    History(tmp_path / "memory.sqlite").rename("t3", "Kept")
    assert History(tmp_path / "memory.sqlite").title("t3") == "Kept"


TURNS = [
    ("What were total sales last month?", Turn(
        "Sales were £1.44M.",
        [ToolStep("sales_summary", {"period": "last_month"},
                  {"period": "Nov 2011 (2011-11-01 to 2011-11-30)",
                   "country": "All countries", "revenue_gbp": 1439148.89})],
    )),
]  # fmt: skip


def test_titles_search_and_greeting():
    assert title_of(None, []) == "New conversation"
    assert title_of(None, TURNS) == "What were total sales last month?"
    assert title_of("My name", TURNS) == "My name"
    assert title_of(None, [("x" * 60, Turn(""))]).endswith("...")
    assert matches("sales 1.44m", "Untitled", TURNS) and not matches("germany", "Untitled", TURNS)
    assert greeting(datetime(2026, 1, 1, 9)) == "Good morning"
    assert greeting(datetime(2026, 1, 1, 20)) == "Good evening"


def test_markdown_download_lists_answers_and_sources():
    text = to_markdown("Sales", TURNS, datetime(2026, 12, 8, 9, 30), note="Check November.")
    assert text.startswith("# Sales")
    assert "## Note for the analyst\n\nCheck November." in text
    assert "## 1. What were total sales last month?\n\nSales were £1.44M." in text
    assert "- Sales summary: `sales_summary(period='last_month')`" in text


def test_next_questions_follow_the_last_answer():
    ideas = next_questions(TURNS)
    assert ideas == [
        "Show me the monthly revenue trend in Nov 2011.",
        "Which countries brought in the most revenue in Nov 2011?",
        "Which products sold best in Nov 2011?",
    ]
    countries = ToolStep(
        "top_performers",
        {"category": "country", "period": "2011"},
        {"period": "2011 (2011-01-01 to 2011-12-09)", "items": [
            {"country": "United Kingdom"}, {"country": "Netherlands"}]},
    )  # fmt: skip
    assert next_questions([("Top countries?", Turn("...", [countries]))])[0] == (
        "How did Netherlands do in 2011 compared with the year before?"
    )
    # A greeting used no tool: the starters fill in, without the question just asked.
    greeting_turn = [("What were total sales last month?", Turn("Hello!"))]
    assert "What were total sales last month?" not in next_questions(greeting_turn)
    assert len(next_questions(greeting_turn)) == 3  # four starters, one already asked


def test_thinking_words_change_and_the_clock_reads_like_claude():
    import random

    from src.ui.chat import THINKING_WORDS, clock, thinking_word

    rng = random.Random(0)
    first = thinking_word(rng)
    assert first in THINKING_WORDS
    assert all(thinking_word(rng, first) != first for _ in range(50))
    assert [clock(s) for s in (0, 7.9, 59, 60, 628, -1)] == [
        "0s", "7s", "59s", "1m 00s", "10m 28s", "0s"
    ]  # fmt: skip
