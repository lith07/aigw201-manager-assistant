"""Tests for app.py with Streamlit's AppTest: the real page script, a scripted fake LLM, a tiny
tool and a temporary memory database (no Ollama server and no real data needed)."""

from types import SimpleNamespace

import pytest
import streamlit as st
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from streamlit.testing.v1 import AppTest

import src.agent.graph as graph
import src.tools as tools
from src.config import PROJECT_ROOT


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


def start_app(monkeypatch, tmp_path, llm) -> AppTest:
    monkeypatch.setenv("MEMORY_DB_PATH", str(tmp_path / "memory.sqlite"))
    monkeypatch.setattr(tools, "get_store", lambda: SimpleNamespace(churn_scores=None))
    real_build_agent = graph.build_agent
    monkeypatch.setattr(
        graph,
        "build_agent",
        lambda checkpointer: real_build_agent(
            llm=llm, tools=[top_performers], checkpointer=checkpointer, prompt="RULES"
        ),
    )
    st.cache_resource.clear()  # build the agent again with the patched parts
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60)
    app.run()
    assert not app.exception
    return app


def conversations(app: AppTest) -> list[str]:
    """The conversation titles listed in the sidebar."""
    return [b.label for b in app.sidebar.button if b.key and b.key.startswith("open-")]


def test_a_question_gets_an_answer_with_its_tool_trace(monkeypatch, tmp_path):
    app = start_app(
        monkeypatch, tmp_path, ScriptedLLM(messages=iter([TOOL_CALL, AIMessage(ANSWER)]))
    )
    app.chat_input[0].set_value("Top countries in 2011?").run()

    assert not app.exception
    assert [m.name for m in app.chat_message] == ["user", "assistant"]
    assert ANSWER in app.chat_message[1].markdown[0].value
    trace = app.expander[0]
    assert trace.label.startswith("Tools used (1): top_performers")
    assert "top_performers(category='country', period='2011')" in trace.markdown[0].value
    assert list(trace.dataframe[0].value["Country"]) == ["United Kingdom", "Netherlands"]
    # The conversation is saved and listed in the sidebar under its first question.
    assert conversations(app) == ["Top countries in 2011?"]


def test_example_buttons_ask_their_question(monkeypatch, tmp_path):
    app = start_app(monkeypatch, tmp_path, ScriptedLLM(messages=iter([AIMessage("£1.44M.")])))
    example = next(b for b in app.sidebar.button if b.label.startswith("What were total sales"))
    example.click().run()
    assert app.chat_message[0].markdown[0].value == "What were total sales last month?"
    assert app.chat_message[1].markdown[0].value == "£1.44M."


def test_new_and_deleted_conversations(monkeypatch, tmp_path):
    replies = iter([AIMessage("First answer."), AIMessage("Second answer.")])
    app = start_app(monkeypatch, tmp_path, ScriptedLLM(messages=replies))
    app.chat_input[0].set_value("First question").run()

    new = next(b for b in app.sidebar.button if b.label == "New conversation")
    new.click().run()
    assert len(app.chat_message) == 0  # an empty conversation
    assert conversations(app) == ["New conversation", "First question"]
    app.chat_input[0].set_value("Second question").run()
    assert conversations(app) == ["Second question", "First question"]  # most recent first

    first = next(b for b in app.sidebar.button if b.label == "First question")
    first.click().run()
    assert app.chat_message[1].markdown[0].value == "First answer."
    second = next(b for b in app.sidebar.button if b.label == "Second question")
    second.click().run()

    delete = next(b for b in app.sidebar.button if b.label == "Delete this conversation")
    delete.click().run()
    assert conversations(app) == ["First question"]
    assert app.chat_message[1].markdown[0].value == "First answer."


def test_server_down_shows_what_to_do(monkeypatch, tmp_path):
    app = start_app(monkeypatch, tmp_path, DownLLM(messages=iter([])))
    app.chat_input[0].set_value("Sales last month?").run()
    assert not app.exception
    assert "OLLAMA_BASE_URL" in app.error[0].value
    # The question stays in the conversation with a short note instead of an answer.
    assert app.chat_message[1].markdown[0].value == graph.NO_ANSWER


@pytest.fixture(autouse=True)
def _fresh_cache():
    yield
    st.cache_resource.clear()
