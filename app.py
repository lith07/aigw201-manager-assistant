"""Retail Manager Assistant: the chat app.

    streamlit run app.py

The app, the data, the ML models and the conversation memory run on this computer. The LLM
(qwen2.5:7b) runs on a Kaggle GPU (notebooks/03_ollama_server.ipynb), reached through the
OLLAMA_BASE_URL and OLLAMA_API_TOKEN settings in .env. The look (colours, font, light and dark
theme) is in .streamlit/config.toml.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from uuid import uuid4

import streamlit as st
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from src.agent import llm
from src.agent.graph import (
    ToolStep,
    Turn,
    ask,
    build_agent,
    conversation,
    make_checkpointer,
    thread_ids,
)
from src.config import get_settings
from src.tools import get_store
from src.ui import overview
from src.ui.results import (
    TOOL_TITLES,
    call_label,
    error_of,
    has_partial_point,
    number_columns,
    result_chart,
    result_table,
)

STARTERS = [  # (icon, question) on the start screen
    (":material/payments:", "What were total sales last month?"),
    (":material/show_chart:", "Show me the monthly revenue trend for 2011."),
    (
        ":material/workspace_premium:",
        "Who were our top 5 customers this year, and are any of them likely to stop buying?",
    ),
    (":material/person_remove:", "Which of our Champions are most at risk of leaving?"),
    (
        ":material/query_stats:",
        "How much revenue will we make in December, and is that better than last year?",
    ),
    (
        ":material/donut_small:",
        "What customer segments do we have, and what should we do with each?",
    ),
]
AVATARS = {"user": ":material/person:", "assistant": ":material/insights:"}
MAX_LISTED = 30  # conversations shown in the sidebar
STYLE = """
<style>
/* A readable line length for the chat on wide screens (the chat box follows). */
[data-testid="stMainBlockContainer"], [data-testid="stBottomBlockContainer"] {
    max-width: 68rem;
    padding-left: 2.5rem;
    padding-right: 2.5rem;
}
[data-testid="stMainBlockContainer"] {
    padding-top: 3rem;
}
/* Starter questions: cards of one height, text on the left. */
.st-key-starters button {
    min-height: 4.75rem;
    justify-content: flex-start;
    text-align: left;
}
.st-key-starters button > div, .st-key-starters button > div > span {
    justify-content: flex-start;
}
</style>
"""

st.set_page_config(
    page_title="Retail Manager Assistant",
    page_icon=":material/storefront:",
    layout="wide",
    menu_items={"About": "Retail Manager Assistant: AIGW201 coursework (LangGraph + Ollama)."},
)
st.html(STYLE)


@st.cache_resource(show_spinner="Loading the sales data and the ML models (about 20 seconds)...")
def load_agent():
    """Built once and shared by every rerun: the data, the models and the memory database."""
    store = get_store()
    _ = store.churn_scores  # the slowest part: score every active customer now, not mid-chat
    checkpointer = make_checkpointer()
    return build_agent(checkpointer=checkpointer), checkpointer


@st.cache_data(show_spinner=False)
def headline() -> tuple[str, list[overview.Card]]:
    return overview.headline(get_store())


@st.cache_data(ttl=30, show_spinner=False)
def model_status() -> tuple[bool, str]:
    """Checked again at most every 30 seconds, so the header never waits on the server."""
    return llm.server_status(get_settings())


agent, checkpointer = load_agent()
settings = get_settings()
server = llm.masked_url(settings.ollama_base_url)  # screenshots never show the tunnel address


def hide_url(text: str) -> str:
    return text.replace(settings.ollama_base_url, server)


def plain(text: str) -> str:
    """Streamlit reads $...$ as maths; the answers are in £, but a stray $ must stay a $."""
    return text.replace("$", "\\$")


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


def check_connection() -> None:
    with st.spinner("Asking the server..."):
        st.session_state.checks = llm.run_checks(settings)
    model_status.clear()  # the header shows the new result too


if "thread" not in st.session_state:
    saved = thread_ids(checkpointer)
    st.session_state.thread = saved[0] if saved else new_thread_id()

# --- sidebar: conversations, then the language model ----------------------------------------

with st.sidebar:
    st.button(
        "New conversation",
        icon=":material/edit_square:",
        type="primary",
        on_click=start_new,
        width="stretch",
    )
    st.caption("Recent conversations")
    saved = thread_ids(checkpointer)[:MAX_LISTED]
    current = st.session_state.thread
    if not saved:
        st.caption("Your conversations will appear here.")
    # One button per saved conversation, most recent first; the open one is outlined.
    for thread_id in saved:
        with st.container(horizontal=True, gap="xxsmall", vertical_alignment="center", wrap=False):
            st.button(
                title(thread_id),
                key=f"open-{thread_id}",
                icon=":material/chat_bubble:",
                on_click=open_thread,
                args=(thread_id,),
                type="secondary" if thread_id == current else "tertiary",
                width="stretch",
            )
            if thread_id == current:
                st.button(
                    "",
                    key="delete",
                    icon=":material/delete:",
                    help="Delete this conversation",
                    on_click=delete_current,
                    type="tertiary",
                )

    st.space("medium")
    with st.expander("Language model", icon=":material/memory:"):
        st.caption(f"**{settings.ollama_model}** on {server}")
        st.button(
            "Test the connection",
            icon=":material/network_check:",
            on_click=check_connection,
            width="stretch",
        )
        for passed, message in st.session_state.pop("checks", []):
            (st.success if passed else st.error)(hide_url(message))
    st.caption(
        'Data: Online Retail II, 1 Dec 2009 to 9 Dec 2011. "Today" is 9 Dec 2011, the last day '
        "in the data."
    )

# --- main area --------------------------------------------------------------------------------


def show_header() -> None:
    online, detail = model_status()
    with st.container(
        horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"
    ):
        st.markdown("#### :material/storefront: Retail Manager Assistant", width="content")
        if online:
            st.badge(
                f"{settings.ollama_model} online", icon=":material/check_circle:", color="green"
            )
        else:
            st.badge(
                "Model offline", icon=":material/cloud_off:", color="red", help=hide_url(detail)
            )


def show_start_screen() -> None:
    st.space("small")
    st.markdown("## What would you like to know?")
    st.caption(
        "Ask about sales, products, customers or forecasts in plain English. The answers come "
        "from the sales data and three ML models, and each one shows the data behind it."
    )
    month, cards = headline()
    st.markdown(f"**{month} at a glance**")
    for card, column in zip(cards, st.columns(len(cards)), strict=True):
        with column:
            st.metric(
                card.label,
                card.value,
                card.delta,
                help=card.help,
                border=True,
                chart_data=card.trend or None,
                chart_type="area",
                delta_description=card.compared_with,
                delta_color="off" if card.neutral else "normal",
                delta_arrow="off" if card.neutral else "auto",
                height="stretch",
            )
    st.markdown("**Try asking**")
    with st.container(key="starters"):
        columns = st.columns(3)
        for i, (icon, question) in enumerate(STARTERS):
            columns[i % 3].button(
                question,
                key=f"starter-{i}",
                icon=icon,
                on_click=queue_question,
                args=(question,),
                width="stretch",
                wrap=True,
            )


def show_step(step: ToolStep) -> None:
    name = TOOL_TITLES.get(step.name, step.name)
    st.markdown(f"**{name}** &nbsp; `{call_label(step.name, step.args)}`")
    error = error_of(step.result)
    if error:
        st.warning(f"The tool returned an error, which the model read: {error}")
        return
    chart = result_chart(step.name, step.result)
    table = result_table(step.name, step.result)
    views = [v for v, shown in (("Chart", chart), ("Table", table)) if shown is not None]
    for view, tab in zip([*views, "JSON"], st.tabs([*views, "JSON"]), strict=True):
        with tab:
            if view == "Chart":
                st.altair_chart(chart, width="stretch")
                if has_partial_point(step.result):
                    st.caption(
                        "A hollow point covers only part of its period "
                        "(the data ends on 9 Dec 2011)."
                    )
            elif view == "Table":
                readable = st.column_config.NumberColumn(format="localized")
                columns = dict.fromkeys(number_columns(table), readable)
                st.dataframe(table, hide_index=True, column_config=columns)
            else:
                st.json(step.result, expanded=1)


def show_answer(turn: Turn) -> None:
    st.markdown(plain(turn.answer) or "_(no answer)_")
    if turn.steps:
        names = dict.fromkeys(TOOL_TITLES.get(s.name, s.name) for s in turn.steps)
        label = "Data behind this answer: " + ", ".join(names)
        with st.expander(label, icon=":material/database:"):
            for step in turn.steps:
                show_step(step)


thread = st.session_state.thread
turns = conversation(agent, thread)
question = st.chat_input("Ask about sales, products, customers or forecasts")
question = question or st.session_state.pop("pending", None)

show_header()
if not turns and not question:
    show_start_screen()

for asked, turn in turns:
    st.chat_message("user", avatar=AVATARS["user"]).markdown(plain(asked))
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        show_answer(turn)

if "error" in st.session_state:
    st.error(st.session_state.pop("error"), icon=":material/cloud_off:")

if question:
    st.chat_message("user", avatar=AVATARS["user"]).markdown(plain(question))
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        status = st.status("Thinking...", expanded=True)

        def on_message(message: BaseMessage) -> None:
            if isinstance(message, AIMessage):
                for call in message.tool_calls:
                    name = TOOL_TITLES.get(call["name"], call["name"])
                    status.write(f"{name}: `{call_label(call['name'], call['args'])}`")
                    status.update(label=f"Looking up the {name.lower()}...")
            elif isinstance(message, ToolMessage):
                status.update(label="Reading the results...")

        try:
            ask(agent, question, thread, on_message)
        except Exception as error:  # noqa: BLE001 - shown to the user with a next step
            safe = replace(settings, ollama_base_url=server)
            st.session_state.error = "No answer: " + llm.explain_error(error, safe)
            model_status.clear()
        st.rerun()  # redraw from memory, so the answer and the sidebar list are up to date
