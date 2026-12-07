"""Retail Manager Assistant: the chat app.

    streamlit run app.py

The app, the data, the ML models and the conversation memory run on this computer. The LLM
(qwen2.5:7b) runs on a Kaggle GPU (notebooks/03_ollama_server.ipynb), reached through the
OLLAMA_BASE_URL and OLLAMA_API_TOKEN settings in .env.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from uuid import uuid4

import streamlit as st
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from src.agent.graph import (
    ToolStep,
    Turn,
    ask,
    build_agent,
    conversation,
    make_checkpointer,
    thread_ids,
)
from src.agent.llm import explain_error, masked_url, run_checks
from src.config import get_settings
from src.tools import get_store
from src.ui.results import call_label, error_of, has_partial_point, result_chart, result_table

EXAMPLES = [
    "What were total sales last month?",
    "Show me the monthly revenue trend for 2011.",
    "Who were our top 5 customers this year, and are any of them likely to stop buying?",
    "Which of our Champions are most at risk of leaving?",
    "How much revenue will we make in December, and is that better than last year?",
]
MAX_LISTED = 30  # conversations shown in the sidebar

st.set_page_config(
    page_title="Retail Manager Assistant", page_icon=":material/storefront:", layout="wide"
)


@st.cache_resource(show_spinner="Loading the sales data and the ML models (about 20 seconds)...")
def load_agent():
    """Built once and shared by every rerun: the data, the models and the memory database."""
    store = get_store()
    _ = store.churn_scores  # the slowest part: score every active customer now, not mid-chat
    checkpointer = make_checkpointer()
    return build_agent(checkpointer=checkpointer), checkpointer


agent, checkpointer = load_agent()
settings = get_settings()
server = masked_url(settings.ollama_base_url)  # screenshots never show the full tunnel address


def hide_url(text: str) -> str:
    return text.replace(settings.ollama_base_url, server)


# --- conversations ------------------------------------------------------------------------


def new_thread_id() -> str:
    return f"chat-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:4]}"


def title(thread_id: str) -> str:
    turns = conversation(agent, thread_id)
    if not turns:
        return "New conversation"
    first = turns[0][0]
    return first if len(first) <= 40 else first[:38] + "..."


def open_thread(thread_id: str) -> None:
    st.session_state.thread = thread_id


def start_new() -> None:
    st.session_state.thread = new_thread_id()


def delete_current() -> None:
    checkpointer.delete_thread(st.session_state.thread)
    remaining = thread_ids(checkpointer)
    st.session_state.thread = remaining[0] if remaining else new_thread_id()


def queue_question(question: str) -> None:
    st.session_state.pending = question


if "thread" not in st.session_state:
    saved = thread_ids(checkpointer)
    st.session_state.thread = saved[0] if saved else new_thread_id()

# --- sidebar ------------------------------------------------------------------------------

with st.sidebar:
    st.header("Conversations")
    st.button("New conversation", icon=":material/add:", on_click=start_new, width="stretch")
    saved = thread_ids(checkpointer)[:MAX_LISTED]
    current = st.session_state.thread
    # One button per conversation (the open one is outlined), most recent first.
    for thread_id in saved if current in saved else [current, *saved]:
        st.button(
            title(thread_id),
            key=f"open-{thread_id}",
            icon=":material/chat_bubble:",
            on_click=open_thread,
            args=(thread_id,),
            type="secondary" if thread_id == current else "tertiary",
            width="stretch",
        )
    if current in saved:
        st.button(
            "Delete this conversation",
            icon=":material/delete:",
            on_click=delete_current,
            type="tertiary",
        )

    st.divider()
    st.subheader("Try asking")
    for example in EXAMPLES:
        st.button(example, on_click=queue_question, args=(example,), width="stretch")

    st.divider()
    st.subheader("Language model")
    st.caption(f"{settings.ollama_model} on {server}")
    if st.button("Check connection", icon=":material/wifi_tethering:"):
        with st.spinner("Asking the server..."):
            checks = run_checks(settings)
        for passed, message in checks:
            (st.success if passed else st.error)(hide_url(message))

# --- chat -----------------------------------------------------------------------------------


def show_step(step: ToolStep) -> None:
    st.markdown(f"`{call_label(step.name, step.args)}`")
    error = error_of(step.result)
    if error:
        st.warning(f"The tool returned an error, which the model read: {error}")
        return
    chart = result_chart(step.name, step.result)
    if chart is not None:
        st.altair_chart(chart, width="stretch")
        if has_partial_point(step.result):
            st.caption(
                "A hollow point covers only part of its period (the data ends on 9 Dec 2011)."
            )
    table = result_table(step.name, step.result)
    if table is not None:
        st.dataframe(table, hide_index=True)
    st.json(step.result, expanded=False)


def show_answer(turn: Turn) -> None:
    # Streamlit reads $...$ as maths; the answers are in £, but a stray $ must stay a $.
    st.markdown(turn.answer.replace("$", "\\$") or "_(no answer)_")
    if turn.steps:
        label = f"Tools used ({len(turn.steps)}): " + ", ".join(s.name for s in turn.steps)
        with st.expander(label, icon=":material/build:"):
            for step in turn.steps:
                show_step(step)


st.title("Retail Manager Assistant")
st.caption(
    'Sales data: Online Retail II, 1 Dec 2009 to 9 Dec 2011. "Today" is 9 Dec 2011, the last '
    'day in the data. Every figure comes from a data tool or an ML model: open "Tools used" '
    "under an answer to check it."
)

thread = st.session_state.thread
for question, turn in conversation(agent, thread):
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        show_answer(turn)

if "error" in st.session_state:
    st.error(st.session_state.pop("error"), icon=":material/cloud_off:")

question = st.chat_input("Ask about sales, products, customers or forecasts")
question = question or st.session_state.pop("pending", None)
if question:
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        status = st.status("Thinking...", expanded=True)

        def on_message(message: BaseMessage) -> None:
            if isinstance(message, AIMessage):
                for call in message.tool_calls:
                    status.write(f"Calling `{call_label(call['name'], call['args'])}`")
                    status.update(label=f"Using {call['name']}...")
            elif isinstance(message, ToolMessage):
                status.update(label="Reading the result...")

        try:
            ask(agent, question, thread, on_message)
        except Exception as error:  # noqa: BLE001 - shown to the user with a next step
            safe = replace(settings, ollama_base_url=server)
            st.session_state.error = "No answer: " + explain_error(error, safe)
        st.rerun()  # redraw from memory, so the answer and the sidebar list are up to date
