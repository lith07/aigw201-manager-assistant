"""Tests for the app (app.py with its pages) with Streamlit's AppTest: the real page scripts, a
scripted fake LLM that streams its answers, a tiny tool, fixed start figures and alerts, and a
temporary memory database (no Ollama server and no real data needed)."""

import json
import re
from types import SimpleNamespace

import pandas as pd
import pytest
import streamlit as st
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.tools import tool
from streamlit.testing.v1 import AppTest

import src.agent.graph as graph
import src.tools as tools
from src.agent import llm
from src.config import PROJECT_ROOT
from src.ui import overview, resources
from src.ui.chat import BRIEF_QUESTION
from src.ui.history import History


@tool
def top_performers(category: str = "product", period: str = "all") -> dict:
    """Top products, countries or customers."""
    return {
        "category": category,
        "period": period,
        "ranked_by": "revenue",
        "items": [
            {"rank": 1, "country": "United Kingdom", "revenue_gbp": 7623904.66},
            {"rank": 2, "country": "Netherlands", "revenue_gbp": 274689.01},
        ],
    }


class ScriptedLLM(GenericFakeChatModel):
    """Replays prepared replies; streams text word by word, like ChatOllama does."""

    def bind_tools(self, tools, **kwargs):
        return self

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        message = self._generate(messages, stop=stop, **kwargs).generations[0].message
        if message.tool_calls:
            chunks = [
                {"name": c["name"], "args": json.dumps(c["args"]), "id": c["id"], "index": i}
                for i, c in enumerate(message.tool_calls)
            ]
            yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=chunks))
            return
        for word in re.split(r"(\s)", message.content):
            yield ChatGenerationChunk(message=AIMessageChunk(content=word))


class DownLLM(ScriptedLLM):
    def _generate(self, *args, **kwargs):
        raise ConnectionError("Failed to connect to Ollama")


TOOL_CALL = AIMessage(
    "",
    tool_calls=[
        {"name": "top_performers", "args": {"category": "country", "period": "2011"}, "id": "c1"}
    ],
)
ANSWER = "The United Kingdom brought in £7.62M, far ahead of the Netherlands (£275K)."


def start_app(monkeypatch, tmp_path, *replies, model=None, online=True) -> AppTest:
    monkeypatch.setenv("MEMORY_DB_PATH", str(tmp_path / "memory.sqlite"))
    store = SimpleNamespace(
        churn_scores=None, today=pd.Timestamp("2011-12-09"), data_start=pd.Timestamp("2009-12-01")
    )
    monkeypatch.setattr(tools, "get_store", lambda: store)
    cards = [overview.Card("Revenue, Nov 2011", "£1.44M", "+34.1%", "vs Oct 2011")]
    monkeypatch.setattr(overview, "headline", lambda store: ("Nov 2011", cards))
    alert = overview.Alert(
        "query_stats",
        "#5c74f0",
        "Dec 2011 forecast: £953K",
        "Likely ...",
        "How much revenue will we make this month and next month?",
    )
    monkeypatch.setattr(overview, "alerts", lambda store: [alert])
    status = (True, "qwen2.5:7b is on the server") if online else (False, "Cannot reach it.")
    monkeypatch.setattr(llm, "server_status", lambda settings=None: status)
    model = model or ScriptedLLM(messages=iter(replies))
    real_build_agent = graph.build_agent
    monkeypatch.setattr(
        graph,
        "build_agent",
        lambda checkpointer: real_build_agent(
            llm=model, tools=[top_performers], checkpointer=checkpointer, prompt="RULES"
        ),
    )
    st.cache_resource.clear()  # build the agent again with the patched parts
    st.cache_data.clear()
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60)
    app.run()
    assert not app.exception
    return app


def conversations(app: AppTest) -> list[str]:
    """The conversation titles listed in the sidebar."""
    return [b.label for b in app.sidebar.button if b.key and b.key.startswith("open-")]


def ask(app: AppTest, question: str) -> AppTest:
    box = app.chat_input(key="chat") if any(c.key == "chat" for c in app.chat_input) else None
    return (box or app.chat_input(key="first")).set_value(question).run()


def answers(app: AppTest) -> list[str]:
    return [m.markdown[0].value for m in app.chat_message if m.name == "assistant"]


def test_empty_conversation_opens_on_a_greeting_and_four_suggestions(monkeypatch, tmp_path):
    app = start_app(monkeypatch, tmp_path)
    assert app.title[0].value == "Assistant"
    assert any(m.value.endswith(("morning", "afternoon", "evening")) for m in app.markdown)
    assert [c.key for c in app.chat_input] == ["first"]  # the big box in the middle
    [suggestions] = app.get("button_group")
    assert len(suggestions.options) == 4
    assert "qwen2.5:7b online" in " ".join(c.value for c in app.caption)
    assert conversations(app) == []  # nothing saved yet


def test_a_question_gets_a_streamed_answer_with_its_sources(monkeypatch, tmp_path):
    app = start_app(monkeypatch, tmp_path, TOOL_CALL, AIMessage(ANSWER))
    ask(app, "Top countries in 2011?")

    assert not app.exception
    assert [m.name for m in app.chat_message] == ["user", "assistant"]
    assert answers(app) == [ANSWER]
    sources = app.expander[0]
    assert sources.label == "Sources (1): Top performers"
    assert "top_performers(category='country', period='2011')" in sources.markdown[0].value
    assert [t.label for t in sources.tabs] == ["Chart", "Table", "JSON"]
    assert list(sources.dataframe[0].value["Country"]) == ["United Kingdom", "Netherlands"]
    # The chat box moved to the bottom, the conversation is listed, its time is shown.
    assert [c.key for c in app.chat_input] == ["chat"]
    assert conversations(app) == ["Top countries in 2011?"]
    assert any(c.value.endswith(" s") for c in app.caption)
    # Suggested next questions follow the last answer (built from its top_performers call).
    next_questions = app.get("button_group")[-1].options
    assert any("Netherlands" in q for q in next_questions)


def test_suggestions_ask_their_question(monkeypatch, tmp_path):
    app = start_app(monkeypatch, tmp_path, AIMessage("£1.44M."))
    app.get("button_group")[0].set_value("What were total sales last month?").run()
    assert app.chat_message[0].markdown[0].value == "What were total sales last month?"
    assert answers(app) == ["£1.44M."]


def test_ratings_are_saved_and_retry_replaces_the_answer(monkeypatch, tmp_path):
    app = start_app(monkeypatch, tmp_path, AIMessage("First try."), AIMessage("Second try."))
    ask(app, "Sales last month?")
    thread = app.session_state["thread"]
    app.get("feedback")[0].set_value(1).run()  # thumbs up on the answer
    saved = History(tmp_path / "memory.sqlite")
    assert saved.ratings(thread) == {0: 1}

    app.button(key="retry").click().run()
    assert answers(app) == ["Second try."]
    assert saved.ratings(thread) == {}  # the rating was for the old answer


def test_new_conversations_are_listed_and_searchable(monkeypatch, tmp_path):
    app = start_app(monkeypatch, tmp_path, AIMessage("First answer."), AIMessage("Second."))
    ask(app, "First question")
    next(b for b in app.sidebar.button if b.label == "New chat").click().run()
    assert len(app.chat_message) == 0 and app.chat_input[0].key == "first"
    assert conversations(app) == ["First question"]  # listed once it has a question
    ask(app, "Second question")
    assert conversations(app) == ["Second question", "First question"]  # most recent first

    app.text_input(key="search").set_value("first").run()
    assert conversations(app) == ["First question"]
    app.sidebar.button(key=f"open-{conversations_ids(app)[0]}").click().run()
    assert answers(app) == ["First answer."]


def conversations_ids(app: AppTest) -> list[str]:
    return [
        b.key.removeprefix("open-") for b in app.sidebar.button if (b.key or "").startswith("open-")
    ]


def test_server_down_shows_what_to_do(monkeypatch, tmp_path):
    app = start_app(monkeypatch, tmp_path, model=DownLLM(messages=iter([])), online=False)
    assert "model offline" in " ".join(c.value for c in app.caption)
    ask(app, "Sales last month?")
    assert not app.exception
    assert "OLLAMA_BASE_URL" in app.error[0].value
    # The question stays in the conversation with a short note instead of an answer.
    assert answers(app) == [graph.NO_ANSWER]


def test_alerts_ask_their_question_in_a_new_conversation(monkeypatch, tmp_path):
    app = start_app(monkeypatch, tmp_path, AIMessage("About £953K."))
    assert "Dec 2011 forecast: £953K" in [m.value.strip("*") for m in app.markdown]
    app.button(key="alert-0").click().run()
    assert app.chat_message[0].markdown[0].value.startswith("How much revenue will we make")
    assert answers(app) == ["About £953K."]


def test_quick_question_box_opens_a_new_conversation(monkeypatch, tmp_path):
    app = start_app(monkeypatch, tmp_path, AIMessage("First."), AIMessage("Second."))
    ask(app, "First question")
    first = app.session_state["thread"]
    app.text_input(key="quick-question").input("Top products in 2011?").run()
    assert app.session_state["thread"] != first
    assert app.chat_message[0].markdown[0].value == "Top products in 2011?"


def test_settings_page_shows_the_model_and_the_ratings(monkeypatch, tmp_path):
    app = start_app(monkeypatch, tmp_path, online=False)
    app.switch_page("views/settings.py").run()
    assert not app.exception
    assert app.title[0].value == "Settings"
    assert [m.label for m in app.metric] == ["Thumbs up", "Thumbs down"]
    assert any(b.label == "Test the connection" for b in app.button)
    instruction = app.code[0].value
    assert instruction.startswith("You are the Retail Manager Assistant")
    assert "always answer in English" in instruction
    assert "Today is Friday 09 December 2011" in instruction


def test_dashboard_page_shows_without_the_model(monkeypatch, tmp_path):
    import src.ui.dashboard as dashboard

    app = start_app(monkeypatch, tmp_path, AIMessage("Paper chains sold best."), online=False)
    result = {
        "period": "Last 12 months",
        "items": [{"rank": 1, "product": "A", "revenue_gbp": 1.0}],
    }
    panels = {
        "trend": {"points": [{"period": "2011-10", "revenue_gbp": 1.0, "orders": 1},
                             {"period": "2011-11", "revenue_gbp": 2.0, "orders": 2}]},
        "products": result, "countries": {"items": [{"rank": 1, "country": "France",
                                                     "revenue_gbp": 1.0}]},
        "customers": {"items": [{"rank": 1, "customer_id": 1, "revenue_gbp": 1.0}]},
        "segments": {"segments": [{"segment": "Champions", "customers": 1,
                                   "share_of_customers_pct": 20.0, "share_of_revenue_pct": 60.0,
                                   "suggested_action": "Reward and keep them."}]},
        "at_risk": {"customers": [{"customer_id": 1, "churn_probability": 0.9}]},
        "forecast": {"forecasts": [{"month": "Dec 2011", "forecast_total_gbp": 1.0,
                                    "likely_range_gbp": [0.9, 1.1]}]},
    }  # fmt: skip
    monkeypatch.setattr(dashboard, "panels", lambda store, period: panels)
    days = pd.DataFrame(
        {"revenue": [1.0, 5.0], "usual_revenue": [1.0, 1.0], "unusual": [False, True]},
        index=pd.to_datetime(["2011-11-11", "2011-11-14"]),
    )
    monkeypatch.setattr(resources, "watch", lambda: dashboard.watch_frame(days))
    monkeypatch.setattr(resources, "basket_products", lambda: ["85123A"])
    monkeypatch.setattr(resources, "product_name", lambda code: "WHITE HANGING HEART")
    pairs = {"orders_analysed": 100, "top_pairs": [
        {"if_bought": "JUMBO BAG PINK", "also_bought": "JUMBO BAG RED", "orders_together": 8,
         "lift": 6.3}]}  # fmt: skip
    monkeypatch.setattr(resources, "bought_together", lambda product="": pairs)
    app.switch_page("views/dashboard.py").run()
    assert not app.exception
    assert app.title[0].value == "Insights"
    assert app.button(key="ask-products").label == "Ask"
    assert app.button(key="ask-unusual").label == "Ask"
    assert app.selectbox(key="basket-product").value == ""  # the top pairs of all products
    assert any("Mon 14 Nov" in c.value for c in app.caption)  # the flagged day
    assert app.get("segmented_control")[0].value == "12M"  # the period for the rankings
    # An "Ask" button opens a new conversation with the card's question on the Assistant page.
    app.button(key="ask-products").click().run()
    assert app.title[0].value == "Assistant"
    assert (
        app.chat_message[0].markdown[0].value == "Which products sold best in the last 12 months?"
    )
    assert answers(app) == ["Paper chains sold best."]


PROFILE = {
    "customer_id": 1, "country": "France", "segment": "Champions", "meaning": "Buy often.",
    "suggested_action": "Reward and keep them.", "first_order": "2010-01-04",
    "last_order": "2011-12-01", "days_since_last_order": 8,
    "all_time": {"orders": 40, "spend_gbp": 12000.0, "average_order_value_gbp": 300.0,
                 "different_products": 25, "spend_rank": "3 of 70 customers"},
    "last_12_months": {"orders": 20, "spend_gbp": 6000.0, "spend_change_vs_year_before_pct": 5.0},
    "monthly_spend": [{"month": "2011-11", "spend_gbp": 500.0},
                      {"month": "2011-12", "spend_gbp": 200.0}],
    "top_products": [{"stock_code": "22423", "product": "REGENCY CAKESTAND", "units": 12,
                      "orders": 6, "spend_gbp": 153.0}],
    "churn": {"churn_probability": 0.12, "risk": "low", "raises_risk": [],
              "lowers_risk": ["orders in the last 12 months: 20"]},
}  # fmt: skip


def test_customers_page_shows_a_profile_and_asks_about_it(monkeypatch, tmp_path):
    app = start_app(monkeypatch, tmp_path, AIMessage("A loyal French customer."), online=False)
    options = pd.DataFrame(
        {"country": ["France", "Germany"], "segment": ["Champions", "Hibernating"]}, index=[1, 2]
    )
    monkeypatch.setattr(resources, "customer_options", lambda: options)
    monkeypatch.setattr(resources, "customer_profile", lambda customer_id: PROFILE)
    app.switch_page("views/customers.py").run()
    assert not app.exception
    assert app.title[0].value == "Customers"
    assert app.selectbox(key="customer").value == 1  # the biggest spender first
    assert any("Reward and keep them." in c.value for c in app.caption)
    app.button(key="ask-profile").click().run()
    assert app.title[0].value == "Assistant"
    assert app.chat_message[0].markdown[0].value == "Tell me about customer 1."
    assert answers(app) == ["A loyal French customer."]


def test_brief_button_asks_for_a_brief_in_a_new_conversation(monkeypatch, tmp_path):
    app = start_app(monkeypatch, tmp_path, AIMessage("Sales were £1.44M in November."))
    app.button(key="header-brief").click().run()
    assert app.chat_message[0].markdown[0].value == BRIEF_QUESTION
    assert answers(app) == ["Sales were £1.44M in November."]


@pytest.fixture(autouse=True)
def _fresh_cache():
    yield
    st.cache_resource.clear()
    st.cache_data.clear()
