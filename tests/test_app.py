"""Tests for app.py with Streamlit's AppTest: the real page script, a scripted fake LLM, a tiny
tool, fixed start-screen cards and a temporary memory database (no Ollama server and no real
data needed)."""

from types import SimpleNamespace

import pytest
import streamlit as st
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from streamlit.testing.v1 import AppTest

import src.agent.graph as graph
import src.tools as tools
from src.agent import llm
from src.config import PROJECT_ROOT
from src.ui import overview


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
    def bind_tools(self, tools, **kwargs):
        return self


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
CARDS = (
    "Nov 2011",
    [
        overview.Card("Revenue, Nov 2011", "£1.44M", "+34.1%", "vs Oct 2011", trend=[1.0, 2.0]),
        overview.Card("High churn risk", "1,388", "33%", "of active customers", neutral=True),
    ],
)


def start_app(monkeypatch, tmp_path, model, online=True) -> AppTest:
    monkeypatch.setenv("MEMORY_DB_PATH", str(tmp_path / "memory.sqlite"))
    monkeypatch.setattr(tools, "get_store", lambda: SimpleNamespace(churn_scores=None))
    monkeypatch.setattr(overview, "headline", lambda store: CARDS)
    status = (True, "qwen2.5:7b is on the server") if online else (False, "Cannot reach it.")
    monkeypatch.setattr(llm, "server_status", lambda settings=None: status)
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


def badges(app: AppTest) -> str:
    return " ".join(m.value for m in app.markdown if "badge" in m.value)


def test_start_screen_shows_the_headline_cards_and_starter_questions(monkeypatch, tmp_path):
    app = start_app(monkeypatch, tmp_path, ScriptedLLM(messages=iter([])))
    assert [(m.label, m.value) for m in app.metric] == [
        ("Revenue, Nov 2011", "£1.44M"),
        ("High churn risk", "1,388"),
    ]
    starters = [b.label for b in app.button if b.key and b.key.startswith("starter-")]
    assert len(starters) == 6 and starters[0] == "What were total sales last month?"
    assert "qwen2.5:7b online" in badges(app)
    assert conversations(app) == []  # nothing saved yet


def test_a_question_gets_an_answer_with_its_tool_trace(monkeypatch, tmp_path):
    app = start_app(
        monkeypatch, tmp_path, ScriptedLLM(messages=iter([TOOL_CALL, AIMessage(ANSWER)]))
    )
    app.chat_input[0].set_value("Top countries in 2011?").run()

    assert not app.exception
    assert not app.metric  # the start screen gives way to the conversation
    assert [m.name for m in app.chat_message] == ["user", "assistant"]
    assert ANSWER in app.chat_message[1].markdown[0].value
    trace = app.expander[0]
    assert trace.label == "Data behind this answer: Top performers"
    assert "top_performers(category='country', period='2011')" in trace.markdown[0].value
    assert [t.label for t in trace.tabs] == ["Chart", "Table", "JSON"]
    assert list(trace.dataframe[0].value["Country"]) == ["United Kingdom", "Netherlands"]
    # The conversation is saved and listed in the sidebar under its first question.
    assert conversations(app) == ["Top countries in 2011?"]


def test_starter_buttons_ask_their_question(monkeypatch, tmp_path):
    app = start_app(monkeypatch, tmp_path, ScriptedLLM(messages=iter([AIMessage("£1.44M.")])))
    app.button(key="starter-0").click().run()
    assert app.chat_message[0].markdown[0].value == "What were total sales last month?"
    assert app.chat_message[1].markdown[0].value == "£1.44M."


def test_new_and_deleted_conversations(monkeypatch, tmp_path):
    replies = iter([AIMessage("First answer."), AIMessage("Second answer.")])
    app = start_app(monkeypatch, tmp_path, ScriptedLLM(messages=replies))
    app.chat_input[0].set_value("First question").run()

    new = next(b for b in app.sidebar.button if b.label == "New conversation")
    new.click().run()
    assert len(app.chat_message) == 0 and app.metric  # an empty conversation: the start screen
    assert conversations(app) == ["First question"]  # listed once it has a question
    app.chat_input[0].set_value("Second question").run()
    assert conversations(app) == ["Second question", "First question"]  # most recent first

    first = next(b for b in app.sidebar.button if b.label == "First question")
    first.click().run()
    assert app.chat_message[1].markdown[0].value == "First answer."
    second = next(b for b in app.sidebar.button if b.label == "Second question")
    second.click().run()

    app.button(key="delete").click().run()
    assert conversations(app) == ["First question"]
    assert app.chat_message[1].markdown[0].value == "First answer."


def test_server_down_shows_what_to_do(monkeypatch, tmp_path):
    app = start_app(monkeypatch, tmp_path, DownLLM(messages=iter([])), online=False)
    assert "Model offline" in badges(app)
    app.chat_input[0].set_value("Sales last month?").run()
    assert not app.exception
    assert "OLLAMA_BASE_URL" in app.error[0].value
    # The question stays in the conversation with a short note instead of an answer.
    assert app.chat_message[1].markdown[0].value == graph.NO_ANSWER


@pytest.fixture(autouse=True)
def _fresh_cache():
    yield
    st.cache_resource.clear()
    st.cache_data.clear()
