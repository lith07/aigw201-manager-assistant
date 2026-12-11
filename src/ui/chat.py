"""Helpers for one conversation in the app: its title, search, the Markdown download and the
suggested next questions. Plain functions without Streamlit, so they are tested without a browser.
"""

from __future__ import annotations

import random
from datetime import datetime
from typing import Any
from uuid import uuid4

import pandas as pd

from src.agent.graph import ToolStep, Turn
from src.ui.results import TOOL_TITLES, call_label

BRIEF_QUESTION = "Give me a short brief on how the business is doing."
UNUSUAL_QUESTION = "Was anything unusual in our sales over the last 3 months?"
BUNDLES_QUESTION = "Which products are most often bought together?"

# Short starters for an empty conversation: (icon, label, question).
STARTERS = [
    (":material/summarize:", "Brief me", BRIEF_QUESTION),
    (":material/payments:", "Sales last month", "What were total sales last month?"),
    (
        ":material/group:",
        "Top customers at risk",
        "Who were our top 5 customers this year, and are any of them likely to stop buying?",
    ),
    (
        ":material/query_stats:",
        "December forecast",
        "How much revenue will we make in December, and is that better than last year?",
    ),
]
TITLE_LENGTH = 40
SEGMENTS_QUESTION = "What customer segments do we have, and what should we do with each?"


# While an answer is written, a playful shop word next to three moving dots and a clock, the way
# Claude shows it is working. A new word at each step (a tool call, reading its result).
THINKING_WORDS = [
    "Tallying",
    "Restocking",
    "Stocktaking",
    "Price-checking",
    "Browsing the aisles",
    "Counting the till",
    "Checking the shelves",
    "Crunching numbers",
    "Rummaging",
    "Bargain-hunting",
    "Window-shopping",
    "Unboxing",
    "Gift-wrapping",
    "Ringing up",
    "Pondering",
    "Mulling it over",
]


def thinking_word(rng: random.Random, previous: str = "") -> str:
    """A thinking word, never the one shown just before."""
    return rng.choice([word for word in THINKING_WORDS if word != previous])


def clock(seconds: float) -> str:
    """Time since the question, as Claude shows it: 7s, 1m 05s."""
    seconds = max(0, int(seconds))
    return f"{seconds}s" if seconds < 60 else f"{seconds // 60}m {seconds % 60:02d}s"


def new_thread_id() -> str:
    """chat-20261208-093000-1a2b: sortable by start time, unique within a second."""
    return f"chat-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:4]}"


def greeting(now: datetime) -> str:
    part = "morning" if now.hour < 12 else "afternoon" if now.hour < 18 else "evening"
    return f"Good {part}"


def title_of(custom: str | None, turns: list[tuple[str, Turn]]) -> str:
    """The name the user gave the conversation, else its first question, shortened."""
    if custom:
        return custom
    if not turns:
        return "New conversation"
    first = " ".join(turns[0][0].split())
    return first if len(first) <= TITLE_LENGTH else first[: TITLE_LENGTH - 2] + "..."


def matches(query: str, title: str, turns: list[tuple[str, Turn]]) -> bool:
    """Every word of the search appears in the title, a question or an answer."""
    text = " ".join([title, *(f"{q} {t.answer}" for q, t in turns)]).lower()
    return all(word in text for word in query.lower().split())


def to_markdown(
    title: str,
    turns: list[tuple[str, Turn]],
    exported: datetime,
    note: str = "",
) -> str:
    """The conversation as a Markdown file: to keep, or to send to an analyst with a note."""
    lines = [
        f"# {title}",
        "",
        f"Exported from the Retail Manager Assistant on {exported:%d %b %Y at %H:%M}.  ",
        'Data: Online Retail II, 1 Dec 2009 to 9 Dec 2011 ("today" is 9 Dec 2011).',
        "",
    ]
    if note.strip():
        lines += ["## Note for the analyst", "", note.strip(), ""]
    for number, (question, turn) in enumerate(turns, start=1):
        lines += [f"## {number}. {question}", "", turn.answer or "_(no answer)_", ""]
        if turn.steps:
            lines.append("Sources:")
            for step in turn.steps:
                name = TOOL_TITLES.get(step.name, step.name)
                lines.append(f"- {name}: `{call_label(step.name, step.args)}`")
            lines.append("")
    return "\n".join(lines)


# --- suggested next questions --------------------------------------------------------------
# Each one is a question the tools can answer, built from what the last answer looked at.


def _when(result: dict) -> str:
    """' in Nov 2011' from the result's period, or '' for all the data."""
    label = str(result.get("period", "")).split(" (")[0]
    return "" if label in ("", "All data") else f" in {label}"


def _month_name(label: str) -> str:
    """'2011-11' -> 'November 2011'; other labels are kept."""
    try:
        return pd.Period(label, freq="M").strftime("%B %Y") if len(label) == 7 else label
    except ValueError:
        return label


def _ideas(step: ToolStep) -> list[str]:
    result: dict[str, Any] = step.result if isinstance(step.result, dict) else {}
    if not result or "error" in result:
        return []
    when = _when(result)
    country = result.get("country", "All countries")
    items = result.get("items") or []

    if step.name == "sales_summary":
        if country != "All countries":
            return [
                f"Show me the monthly revenue trend for {country}{when}.",
                f"Which products sold best in {country}{when}?",
                f"Who were our top customers in {country}{when}?",
            ]
        return [
            f"Show me the monthly revenue trend{when}.",
            f"Which countries brought in the most revenue{when}?",
            f"Which products sold best{when}?",
        ]
    if step.name == "sales_trend":
        best = _month_name(str(result.get("highest", {}).get("period", "")))
        ideas = [f"Which products sold best in {best}?"] if best else []
        return [*ideas, "How much revenue will we make this month and next month?"]
    if step.name == "top_performers":
        category = step.args.get("category", "product")
        if category == "country" and len(items) > 1:
            second = items[1].get("country", "")
            return [
                f"How did {second} do{when} compared with the year before?",
                f"Which products sold best in {second}{when}?",
            ]
        if category == "customer":
            return ["Which of our customers are most at risk of leaving?", SEGMENTS_QUESTION]
        return [
            f"Which countries brought in the most revenue{when}?",
            f"Who were our top customers{when}?",
        ]
    if step.name == "customer_segments":
        names = [s.get("segment", "") for s in result.get("segments", [])]
        champions = "Which of our Champions are most at risk of leaving?"
        ideas = [champions] if "Champions" in names else []
        return [*ideas, *(f"Who are the top customers in the {n} segment?" for n in names[1:2])]
    if step.name == "churn_risk":
        customers = result.get("customers") or []
        ideas = [f"Why is customer {customers[0]['customer_id']} at risk?"] if customers else []
        return [*ideas, SEGMENTS_QUESTION]
    if step.name == "revenue_forecast":
        return [
            "Show me the monthly revenue trend for the last 12 months.",
            "What were total sales last month?",
        ]
    if step.name == "customer_profile":
        favourites = result.get("top_products") or []
        ideas = (
            [f"What do customers buy with the {favourites[0]['product']}?"] if favourites else []
        )
        return [*ideas, "Which of our customers are most at risk of leaving?"]
    if step.name == "bought_together":
        if result.get("also_bought"):
            other = result["also_bought"][0]["product"]
            return [f"What do customers buy with the {other}?", BUNDLES_QUESTION]
        pairs = result.get("top_pairs") or []
        ideas = [f"What do customers buy with the {pairs[0]['if_bought']}?"] if pairs else []
        return [*ideas, f"Which products sold best{when}?"]
    if step.name == "unusual_activity":
        days = result.get("days") or []
        customer = (days[0].get("largest_order") or {}).get("customer_id") if days else None
        ideas = [f"Tell me about customer {customer}."] if customer else []
        return [*ideas, "Show me daily sales for the last 30 days."]
    if step.name == "business_brief":
        at_risk = (result.get("customers_at_risk") or {}).get("most_valuable_at_risk") or []
        ideas = [f"Tell me about customer {at_risk[0]['customer_id']}."] if at_risk else []
        return [*ideas, UNUSUAL_QUESTION, "Which of our customers are most at risk of leaving?"]
    return []


def next_questions(turns: list[tuple[str, Turn]], limit: int = 3) -> list[str]:
    """Up to `limit` follow-up questions for the last answer, none asked before."""
    if not turns:
        return []
    asked = {" ".join(q.lower().split()) for q, _ in turns}
    ideas = [idea for step in turns[-1][1].steps for idea in _ideas(step)]
    ideas += [question for _, _, question in STARTERS]  # fill up, e.g. after a greeting
    fresh = [idea for idea in dict.fromkeys(ideas) if " ".join(idea.lower().split()) not in asked]
    return fresh[:limit]
