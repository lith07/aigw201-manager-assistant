"""Tests for src/agent/graph.py with a scripted fake LLM (no Ollama server needed).

The fake LLM replays prepared replies: first a tool call, then a final answer. This checks the
graph's wiring (LLM -> tools -> LLM), the memory in SQLite, the history trimming and the
tool-call trace that the UI shows.
"""

from itertools import cycle

import pandas as pd
import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from src.agent import graph
from src.agent.graph import ask, build_agent, latest_turn, make_checkpointer, trim_history
from src.agent.prompts import system_prompt


@tool
def sales_summary(period: str = "last_month") -> dict:
    """Total revenue for a period."""
    if period == "next month":
        return {"error": "'next month' is in the future. Use the revenue_forecast tool."}
    return {"period": period, "revenue_gbp": 1439148.89}


class ScriptedLLM(GenericFakeChatModel):
    """A fake chat model that also records what it was sent."""

    seen: list = []

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, *args, **kwargs):
        self.seen.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


def tool_call(period: str, call_id: str = "call_1") -> AIMessage:
    args = {"period": period}
    return AIMessage("", tool_calls=[{"name": "sales_summary", "args": args, "id": call_id}])


def make_agent(replies, checkpointer=None):
    llm = ScriptedLLM(messages=iter(replies), seen=[])
    agent = build_agent(llm=llm, tools=[sales_summary], checkpointer=checkpointer, prompt="RULES")
    return agent, llm


def test_tool_call_then_answer(tmp_path):
    agent, llm = make_agent(
        [tool_call("last_month"), AIMessage("Sales last month were £1.44M.")],
        make_checkpointer(tmp_path / "memory.sqlite"),
    )
    turn = ask(agent, "What were total sales last month?", "t1")
    assert turn.answer == "Sales last month were £1.44M."
    assert [(s.name, s.args) for s in turn.steps] == [("sales_summary", {"period": "last_month"})]
    assert turn.steps[0].result == {"period": "last_month", "revenue_gbp": 1439148.89}
    # The second LLM call saw the system prompt, the question, its tool call and the result.
    second_call = llm.seen[1]
    assert isinstance(second_call[0], SystemMessage) and second_call[0].content == "RULES"
    assert [type(m) for m in second_call[1:]] == [HumanMessage, AIMessage, ToolMessage]


def test_memory_survives_a_restart(tmp_path):
    db = tmp_path / "memory.sqlite"
    agent, _ = make_agent([AIMessage("Hello! How can I help?")], make_checkpointer(db))
    ask(agent, "Hi, I'm the manager.", "t2")

    # A new agent with the same database file: the conversation is still there.
    agent, llm = make_agent([AIMessage("You told me you are the manager.")], make_checkpointer(db))
    ask(agent, "Who am I?", "t2")
    sent = [m.content for m in llm.seen[0] if isinstance(m, HumanMessage | AIMessage)]
    assert sent == ["Hi, I'm the manager.", "Hello! How can I help?", "Who am I?"]

    # Another thread has its own, empty memory.
    agent, llm = make_agent([AIMessage("Hi!")], make_checkpointer(db))
    ask(agent, "Hello", "another-thread")
    assert [m.content for m in llm.seen[0] if isinstance(m, HumanMessage)] == ["Hello"]


def test_calls_in_one_reply_all_run_and_a_failed_one_can_be_retried():
    """The model may ask for two tools at once. If the second one fails (e.g. made-up
    arguments), its error goes back to the model, which calls it again with better ones."""
    both_at_once = AIMessage(
        "",
        tool_calls=[
            {"name": "sales_summary", "args": {"period": "last_month"}, "id": "call_1"},
            {"name": "sales_summary", "args": {"period": "next month"}, "id": "call_2"},
        ],
    )
    agent, llm = make_agent(
        [both_at_once, tool_call("2011-10", "call_3"), AIMessage("Up 34% on October.")]
    )
    turn = ask(agent, "Compare last month with the month before")
    assert [s.args["period"] for s in turn.steps] == ["last_month", "next month", "2011-10"]
    assert "error" in turn.steps[1].result
    assert len(llm.seen) == 3 and turn.answer == "Up 34% on October."


def test_tool_errors_go_back_to_the_llm():
    agent, llm = make_agent([tool_call("next month"), AIMessage("I can forecast that instead.")])
    turn = ask(agent, "Sales next month?")
    assert "revenue_forecast" in turn.steps[0].result["error"]
    assert turn.answer == "I can forecast that instead."


def test_endless_tool_loop_is_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(graph, "MAX_STEPS", 5)
    replies = (tool_call("last_month", f"call_{i}") for i in cycle(range(100)))
    agent, _ = make_agent(replies, make_checkpointer(tmp_path / "memory.sqlite"))
    turn = ask(agent, "Loop forever", "t3")
    assert turn.answer == graph.GAVE_UP
    assert 1 <= len(turn.steps) <= 3


def long_conversation(turns: int = 10) -> list:
    messages = []
    for i in range(turns):
        messages += [
            HumanMessage(f"question {i} " + "word " * 10),
            AIMessage("", tool_calls=[{"name": "sales_summary", "args": {}, "id": f"c{i}"}]),
            ToolMessage("result " * 10, tool_call_id=f"c{i}"),
            AIMessage(f"answer {i}"),
        ]
    return messages


def test_trimming_keeps_the_latest_turns_and_starts_on_a_question(monkeypatch):
    monkeypatch.setattr(graph, "HISTORY_TOKENS", 300)
    messages = long_conversation()
    kept = trim_history(messages)
    assert kept[-1].content == "answer 9"
    assert isinstance(kept[0], HumanMessage)
    assert 4 < len(kept) < len(messages)  # more than the last turn, less than everything


def test_trimming_never_drops_the_current_question(monkeypatch):
    monkeypatch.setattr(graph, "HISTORY_TOKENS", 10)  # smaller than one turn
    kept = trim_history(long_conversation())
    assert [m.content for m in kept][::3] == ["question 9 " + "word " * 10, "answer 9"]


def test_latest_turn_ignores_earlier_questions():
    messages = [
        HumanMessage("first"),
        tool_call("2010"),
        ToolMessage('{"revenue_gbp": 1}', tool_call_id="call_1"),
        AIMessage("old answer"),
        HumanMessage("second"),
        AIMessage("new answer"),
    ]
    turn = latest_turn(messages)
    assert turn.answer == "new answer" and turn.steps == []


def test_system_prompt_states_the_date_rule():
    prompt = system_prompt(pd.Timestamp("2011-12-09"), pd.Timestamp("2009-12-01"))
    assert "Today is Friday 09 December 2011" in prompt
    assert '"last month" is November 2011' in prompt
    assert "Never guess or invent numbers" in prompt
    assert "likely range" in prompt


def test_real_tools_have_room_in_the_context():
    """The 6 tool schemas + prompt + trimmed history must fit the model's context window."""
    import json

    from langchain_core.utils.function_calling import convert_to_openai_tool

    from src.tools import ALL_TOOLS

    schemas = json.dumps([convert_to_openai_tool(t) for t in ALL_TOOLS])
    prompt = system_prompt(pd.Timestamp("2011-12-09"), pd.Timestamp("2009-12-01"))
    fixed = (len(schemas) + len(prompt)) / 4  # about 4 characters per token
    assert fixed + graph.HISTORY_TOKENS + 2_000 < graph.CONTEXT_TOKENS


@pytest.fixture(autouse=True)
def _no_real_store(monkeypatch):
    """These tests never load the real data: build_agent always gets a prompt here."""
    monkeypatch.setattr(graph, "get_store", lambda: pytest.fail("real store loaded"))


def test_progress_messages_arrive_in_order_and_turns_split(tmp_path):
    seen = []
    agent, _ = make_agent(
        [tool_call("last_month"), AIMessage("£1.44M."), AIMessage("Hello again!")],
        make_checkpointer(tmp_path / "memory.sqlite"),
    )
    ask(agent, "Sales last month?", "t4", on_message=lambda m: seen.append(type(m).__name__))
    assert seen == ["AIMessage", "ToolMessage", "AIMessage"]  # call, result, answer
    ask(agent, "Thanks!", "t4")
    turns = graph.conversation(agent, "t4")
    assert [(q, t.answer, len(t.steps)) for q, t in turns] == [
        ("Sales last month?", "£1.44M.", 1),
        ("Thanks!", "Hello again!", 0),
    ]
    assert graph.conversation(agent, "never-used") == []


def test_a_failing_server_leaves_a_note_and_raises(tmp_path):
    class DownLLM(ScriptedLLM):
        def _generate(self, *args, **kwargs):
            raise ConnectionError("Failed to connect to Ollama")

    llm = DownLLM(messages=iter([]), seen=[])
    agent = build_agent(llm=llm, tools=[sales_summary], prompt="RULES",
                        checkpointer=make_checkpointer(tmp_path / "memory.sqlite"))  # fmt: skip
    with pytest.raises(ConnectionError):
        ask(agent, "Sales last month?", "t5")
    [(question, turn)] = graph.conversation(agent, "t5")
    assert question == "Sales last month?" and turn.answer == graph.NO_ANSWER


def test_saved_conversations_are_listed_most_recent_first(tmp_path):
    checkpointer = make_checkpointer(tmp_path / "memory.sqlite")
    assert graph.thread_ids(checkpointer) == []  # works on a new, empty database
    agent, _ = make_agent([AIMessage("a"), AIMessage("b"), AIMessage("c")], checkpointer)
    for thread in ("first", "second", "first"):
        ask(agent, "hi", thread)
    assert graph.thread_ids(checkpointer) == ["first", "second"]
    checkpointer.delete_thread("first")
    assert graph.thread_ids(checkpointer) == ["second"]
