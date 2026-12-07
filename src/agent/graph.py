"""The agent: a LangGraph loop in which the LLM decides when to call a tool (function calling).

    START -> agent --(tool calls?)--> tools -> agent -> ... --(no tool calls)--> END

- agent: the LLM (qwen2.5:7b on Ollama) sees the system prompt, the conversation and the tool
  schemas. It either answers or asks for one or more tool calls.
- tools: LangGraph's ToolNode runs the requested tools and adds their results to the
  conversation; the LLM then reads them and answers, or calls more tools (chaining).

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
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately, trim_messages
from langchain_core.tools import BaseTool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from src.agent.llm import client_kwargs
from src.agent.prompts import system_prompt
from src.config import Settings, get_settings
from src.tools import ALL_TOOLS, get_store

CONTEXT_TOKENS = 16_384  # same as OLLAMA_CONTEXT_LENGTH in notebooks/03_ollama_server.ipynb
HISTORY_TOKENS = 8_000  # leaves room for the system prompt, the tool schemas and the answer
MAX_STEPS = 12  # graph steps per question (about 5 rounds of tool calls): stops endless loops
GAVE_UP = (
    "Sorry, I could not finish this answer with the data tools. "
    "Could you ask it in a simpler or more specific way?"
)
NO_ANSWER = "(No answer: the language model server could not be reached.)"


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
    model = (llm or make_llm()).bind_tools(tools)

    def agent(state: MessagesState) -> dict:
        history = trim_history(state["messages"])
        return {"messages": [model.invoke([SystemMessage(prompt), *history])]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent)
    # handle_tool_errors: a failing tool returns an error message to the LLM instead of crashing.
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)  # tool calls -> "tools", else END
    graph.add_edge("tools", "agent")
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


def ask(
    agent,
    question: str,
    thread_id: str = "default",
    on_message: Callable[[BaseMessage], None] | None = None,
) -> Turn:
    """Send one question in a conversation thread and return the answer with its tool steps.

    on_message is called with each new message as soon as it exists (a tool call, a tool
    result, the answer), so the app can show progress while the model works.
    If the LLM server fails, a short note is saved as the answer (the conversation stays
    question/answer/question...) and the error is raised for the caller to explain.
    """
    config = thread_config(thread_id)
    messages: list[BaseMessage] = [HumanMessage(question)]

    def finish_with(text: str) -> None:
        messages.append(AIMessage(text))
        if agent.checkpointer:  # keep the saved conversation the same as what was shown
            agent.update_state(config, {"messages": [messages[-1]]})

    try:
        for update in agent.stream({"messages": messages[:1]}, config, stream_mode="updates"):
            for change in update.values():
                for message in (change or {}).get("messages", []):
                    messages.append(message)
                    if on_message:
                        on_message(message)
    except GraphRecursionError:
        finish_with(GAVE_UP)
    except Exception:
        finish_with(NO_ANSWER)
        raise
    return latest_turn(messages)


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
