"""The agent: a LangGraph loop in which the LLM decides when to call a tool (function calling).

    START -> agent --(tool calls?)--> tools -> agent -> ... --(no tool calls)--> english -> END

- agent: the LLM (qwen2.5:7b on Ollama) sees the system prompt, the conversation and the tool
  schemas. It either answers or asks for one or more tool calls.
- tools: LangGraph's ToolNode runs the requested tools and adds their results to the
  conversation; the LLM then reads them and answers, or calls more tools (chaining).
- english: the answer must be in English (language.py). One that is not is rewritten in
  English here, whatever the question asked for.

Memory: a SqliteSaver checkpointer stores every message of a conversation (a "thread") in
data/memory.sqlite, so follow-up questions work and a conversation survives an app restart.
Before each LLM call the history is trimmed to the latest messages that fit the context window.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.utils import count_tokens_approximately, trim_messages
from langchain_core.tools import BaseTool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from src.agent.language import REWRITE_PROMPT, EnglishGate, is_english, with_reminder
from src.agent.llm import client_kwargs
from src.agent.prompts import system_prompt
from src.config import Settings, get_settings
from src.tools import ALL_TOOLS, get_store

CONTEXT_TOKENS = 16_384  # same as OLLAMA_CONTEXT_LENGTH in notebooks/03_ollama_server.ipynb
HISTORY_TOKENS = 8_000  # leaves room for the system prompt, the tool schemas and the answer
MAX_STEPS = 13  # graph steps per question (about 5 rounds of tool calls): stops endless loops
GAVE_UP = (
    "Sorry, I could not finish this answer with the data tools. "
    "Could you ask it in a simpler or more specific way?"
)
NO_ANSWER = "(No answer: the language model server could not be reached.)"
STOPPED = "(Stopped before the answer was finished.)"
NOT_RUN = "Not run: the answer was stopped first."


def make_llm(settings: Settings | None = None) -> ChatOllama:
    settings = settings or get_settings()
    return ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        client_kwargs=client_kwargs(settings),  # Bearer token for the ngrok tunnel
        temperature=0,  # the same question gives the same tool calls
        num_ctx=CONTEXT_TOKENS,
    )


def make_checkpointer(path: Path | None = None) -> SqliteSaver:
    """Conversation memory in a SQLite file (one row per saved step of each thread)."""
    path = Path(path or get_settings().memory_db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Streamlit answers from worker threads, so the connection is shared between threads.
    return SqliteSaver(sqlite3.connect(path, check_same_thread=False))


def trim_history(messages: list[BaseMessage]) -> list[BaseMessage]:
    """The latest messages that fit HISTORY_TOKENS, starting at a user question
    (so a tool result is never separated from the tool call that asked for it).
    The current question and its tool results are always kept, even if they alone are larger."""
    kept = trim_messages(
        messages,
        max_tokens=HISTORY_TOKENS,
        token_counter=count_tokens_approximately,
        strategy="last",
        start_on="human",
    )
    questions = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    current_turn = messages[questions[-1] :] if questions else messages
    return kept if len(kept) >= len(current_turn) else current_turn


def build_agent(
    llm: BaseChatModel | None = None,
    tools: list[BaseTool] | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    prompt: str | None = None,
):
    """Compile the agent graph. Every argument has a default, so build_agent() is the real app."""
    tools = tools or ALL_TOOLS
    if prompt is None:
        store = get_store()
        prompt = system_prompt(store.today, store.data_start)
    base = llm or make_llm()
    model = base.bind_tools(tools)

    def agent(state: MessagesState) -> dict:
        history = with_reminder(trim_history(state["messages"]))
        return {"messages": [model.invoke([SystemMessage(prompt), *history])]}

    def english(state: MessagesState) -> dict:
        """The answer stays as it is if it is in English; otherwise it is rewritten in English
        and replaces the first one (same message id)."""
        answer = state["messages"][-1]
        text = str(answer.content)
        if not text.strip() or is_english(text):
            return {}
        rewritten = base.invoke([SystemMessage(REWRITE_PROMPT), HumanMessage(text)])
        return {"messages": [AIMessage(str(rewritten.content).strip(), id=answer.id)]}

    def route(state: MessagesState) -> str:
        """Tool calls -> "tools", an answer -> "english" (then the end). An empty
        conversation, after Retry removed its only question, ends at once."""
        last = state["messages"][-1] if state["messages"] else None
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return "english" if isinstance(last, AIMessage) else END

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent)
    # handle_tool_errors: a failing tool returns an error message to the LLM instead of crashing.
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    graph.add_node("english", english)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, ["tools", "english", END])
    graph.add_edge("tools", "agent")
    graph.add_edge("english", END)
    return graph.compile(checkpointer=checkpointer)


# --- one question and its answer, for the UI, the terminal chat and the evaluation ----------


@dataclass
class ToolStep:
    name: str
    args: dict
    result: Any  # the tool's JSON result (a dict), or its text if it is not JSON


@dataclass
class Turn:
    answer: str
    steps: list[ToolStep] = field(default_factory=list)


def _parse(content: Any) -> Any:
    try:
        return json.loads(content) if isinstance(content, str) else content
    except json.JSONDecodeError:
        return content


def _turn(messages: list[BaseMessage]) -> Turn:
    """The tool calls and the final answer in the messages that followed one user question."""
    calls: dict[str, dict] = {}
    steps = []
    for message in messages:
        if isinstance(message, AIMessage):
            calls.update({call["id"]: call for call in message.tool_calls})
        elif isinstance(message, ToolMessage):
            call = calls.get(message.tool_call_id, {})
            name = call.get("name", message.name or "?")
            steps.append(ToolStep(name, call.get("args", {}), _parse(message.content)))
    last = messages[-1] if messages else None
    answer = last.content if isinstance(last, AIMessage) and not last.tool_calls else ""
    return Turn(answer=str(answer).strip(), steps=steps)


def split_turns(messages: list[BaseMessage]) -> list[tuple[str, Turn]]:
    """A whole conversation as (question, answer with its tool steps) pairs, for the chat view."""
    starts = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    ends = [*starts[1:], len(messages)] if starts else []
    return [
        (str(messages[start].content), _turn(messages[start + 1 : end]))
        for start, end in zip(starts, ends, strict=True)
    ]


def latest_turn(messages: list[BaseMessage]) -> Turn:
    """The tool calls and the final answer that followed the last user question."""
    return split_turns(messages)[-1][1]


def thread_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": MAX_STEPS}


def _unanswered_calls(messages: list[BaseMessage]) -> list[dict]:
    """Tool calls after the last question that have no result yet."""
    starts = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    turn = messages[starts[-1] :] if starts else messages
    answered = {m.tool_call_id for m in turn if isinstance(m, ToolMessage)}
    calls = [c for m in turn if isinstance(m, AIMessage) for c in m.tool_calls]
    return [c for c in calls if c["id"] not in answered]


def ask(
    agent,
    question: str,
    thread_id: str = "default",
    on_message: Callable[[BaseMessage], None] | None = None,
    on_token: Callable[[str], None] | None = None,
) -> Turn:
    """Send one question in a conversation thread and return the answer with its tool steps.

    on_message is called with each new message as soon as it exists (a tool call, a tool
    result, the answer), so the app can show progress while the model works. on_token is
    called with each piece of text the LLM writes, so the app can show the answer as it is
    written; an answer that does not start in English is not passed on (EnglishGate), since
    the "english" node replaces it.
    If the LLM server fails, a short note is saved as the answer (the conversation stays
    question/answer/question...) and the error is raised for the caller to explain. If the run
    is stopped (the app's Stop button, Ctrl+C), the text written so far is saved with a note.
    """
    config = thread_config(thread_id)
    messages: list[BaseMessage] = [HumanMessage(question)]
    written: list[str] = []  # the text of the LLM reply being written now
    gate = EnglishGate(on_token) if on_token else None

    def finish_with(text: str) -> None:
        saved = agent.get_state(config).values.get("messages", []) if agent.checkpointer else []
        # A stop between a tool call and its result would leave a call without an answer,
        # which the LLM cannot read next time: close it with a short note.
        notes = [
            ToolMessage(NOT_RUN, tool_call_id=call["id"], name=call["name"])
            for call in _unanswered_calls(saved or messages)
        ]
        messages.extend([*notes, AIMessage(text)])
        if agent.checkpointer:  # keep the saved conversation the same as what was shown
            agent.update_state(config, {"messages": [*notes, messages[-1]]}, as_node="english")

    modes = ["updates", "messages"] if on_token else ["updates"]
    stream = agent.stream({"messages": messages[:1]}, config, stream_mode=modes)
    try:
        for mode, chunk in stream:  # a list of modes: LangGraph yields (mode, chunk) pairs
            if mode == "messages":
                piece, meta = chunk
                if isinstance(piece, AIMessageChunk) and meta.get("langgraph_node") == "agent":
                    text = str(piece.text)
                    if text:
                        written.append(text)
                        gate.feed(text)
                continue
            for change in chunk.values():
                for message in (change or {}).get("messages", []):
                    if gate:
                        gate.end()  # a short English answer is passed on now
                    written.clear()  # that reply is complete; the next one starts empty
                    messages.append(message)
                    if on_message:
                        on_message(message)
    except GraphRecursionError:
        finish_with(GAVE_UP)
    except Exception:
        stream.close()
        finish_with(NO_ANSWER)
        raise
    except BaseException:  # stopped by the user: keep what was already written
        stream.close()
        so_far = "".join(written).strip()
        finish_with(f"{so_far}\n\n{STOPPED}" if so_far else STOPPED)
        raise
    return latest_turn(messages)


def forget_last_turn(agent, thread_id: str) -> str | None:
    """Remove the last question and everything after it, so it can be asked again (the app's
    Retry and Edit buttons). Returns that question, or None for an empty conversation."""
    config = thread_config(thread_id)
    messages = agent.get_state(config).values.get("messages", [])
    starts = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    if not starts:
        return None
    removed = messages[starts[-1] :]
    agent.update_state(
        config, {"messages": [RemoveMessage(id=m.id) for m in removed]}, as_node="english"
    )
    return str(removed[0].content)


# --- the list of saved conversations (for the app's sidebar) --------------------------------


def thread_ids(checkpointer: SqliteSaver) -> list[str]:
    """Saved conversations, the most recently used first."""
    checkpointer.setup()
    rows = checkpointer.conn.execute(
        "SELECT thread_id FROM checkpoints GROUP BY thread_id ORDER BY MAX(checkpoint_id) DESC"
    )
    return [row[0] for row in rows]


def conversation(agent, thread_id: str) -> list[tuple[str, Turn]]:
    state = agent.get_state(thread_config(thread_id))
    return split_turns(state.values.get("messages", []))
