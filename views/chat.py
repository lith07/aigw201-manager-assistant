"""The assistant page: a chat with memory, in the style of Claude's own app.

- An empty conversation opens on a greeting, a large chat box in the middle and three short
  suggestions. After the first question the chat box moves to the bottom.
- Answers are written word by word under a "thinking" line (moving dots, a shop word and a
  clock) and one line per tool call; the Stop button keeps what was written so far.
- Under each answer: its sources (the tool calls, with chart, table and JSON), copy, thumbs
  up or down, the time it took, and for the last one Retry and Edit, plus suggested next
  questions.
- The sidebar lists the saved conversations with a search box; the menu at the top of a
  conversation renames, downloads, sends to an analyst or deletes it.
- The page header (src/ui/layout.py) has a new-chat button, alerts, a quick question box and the
  user menu, the same on every page.
"""

from __future__ import annotations

import html
import random
import time
from dataclasses import replace
from datetime import datetime

import streamlit as st
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from src.agent import graph, llm
from src.agent.graph import ToolStep, Turn
from src.config import PROJECT_ROOT, get_settings
from src.ui import export, layout, resources, theme
from src.ui.chat import (
    STARTERS,
    clock,
    greeting,
    matches,
    new_thread_id,
    next_questions,
    thinking_word,
    title_of,
    to_markdown,
)
from src.ui.results import (
    TOOL_TITLES,
    call_label,
    error_of,
    has_partial_point,
    number_columns,
    result_chart,
    result_table,
)

# The user's own questions get Streamlit's default avatar, which the page CSS hides: they show
# as bubbles on the right (src/ui/theme.py).
AVATARS = {"user": None, "assistant": str(PROJECT_ROOT / "assets" / "3d" / "chat-bubble.png")}
PLACEHOLDER = "Ask about sales, products, customers or forecasts"
MAX_LISTED = 30  # conversations shown in the sidebar
MENU = {
    "rename": ":material/edit: Rename",
    "download": ":material/download: Download as Markdown",
    "excel": ":material/table_view: Download the tables (Excel)",
    "analyst": ":material/forward_to_inbox: Send to an analyst",
    "delete": ":material/delete: Delete",
}

agent, checkpointer = resources.agent_and_memory()
history = resources.history()
settings = get_settings()


def plain(text: str) -> str:
    """Streamlit reads $...$ as maths; the answers are in £, but a stray $ must stay a $."""
    return text.replace("$", "\\$")


def tool_name(name: str) -> str:
    return TOOL_TITLES.get(name, name)


# --- state changes (button callbacks run before the page is drawn again) ----------------------


def open_thread(thread_id: str) -> None:
    st.session_state.thread = thread_id


def start_new() -> None:
    st.session_state.thread = new_thread_id()


def queue(question: str, source: str) -> None:
    if question and question.strip():
        st.session_state.pending = question.strip()
        st.session_state.source = source  # which box asked: the Stop button depends on it


def from_widget(key: str, source: str) -> None:
    queue(st.session_state.get(key) or "", source)
    if source in ("start", "next"):  # a suggestion: unselect it again
        st.session_state[key] = None


def save_rating(thread_id: str, turn: int, question: str, answer: str) -> None:
    score = st.session_state.get(f"rate-{thread_id}-{turn}")
    history.rate(thread_id, turn, score, question, answer)


def ask_again(thread_id: str, turn: int, edited_key: str | None = None) -> None:
    """Retry (same question) or Edit (the text in the edit box): the last answer is replaced."""
    question = graph.forget_last_turn(agent, thread_id)
    history.forget_turn(thread_id, turn)
    if edited_key:
        question = st.session_state.get(edited_key) or question
    queue(question or "", "retry")


def delete_thread(thread_id: str) -> None:
    checkpointer.delete_thread(thread_id)
    history.delete(thread_id)
    remaining = graph.thread_ids(checkpointer)
    st.session_state.thread = remaining[0] if remaining else new_thread_id()


if "thread" not in st.session_state:
    saved = graph.thread_ids(checkpointer)
    st.session_state.thread = saved[0] if saved else new_thread_id()
thread = st.session_state.thread
turns = graph.conversation(agent, thread)
pending = st.session_state.pop("pending", None)
source = st.session_state.pop("source", "chat")
online, status_detail = resources.model_status()

# --- sidebar: conversations, search, the language model -------------------------------------

with st.sidebar:
    st.button(
        "New chat",
        icon=":material/edit_square:",
        type="primary",
        on_click=start_new,
        width="stretch",
        shortcut="Ctrl+Shift+O",
    )
    search = st.text_input(
        "Search conversations",
        placeholder="Search conversations",
        icon=":material/search:",
        label_visibility="collapsed",
        key="search",
    )
    saved = graph.thread_ids(checkpointer)[:MAX_LISTED]
    listed = []
    for thread_id in saved:
        thread_turns = turns if thread_id == thread else graph.conversation(agent, thread_id)
        if thread_id == thread and not turns and pending:  # its only question is asked again
            thread_turns = [(pending, Turn(""))]
        name = title_of(history.title(thread_id), thread_turns)
        if not search or matches(search, name, thread_turns):
            listed.append((thread_id, name))
    st.caption("Recent chats" if not search else f"{len(listed)} found")
    if not saved:
        st.caption("Your conversations will appear here.")
    with st.container(key="conversation-list", gap="xxsmall"):
        for thread_id, name in listed:
            st.button(
                name,
                key=f"open-{thread_id}",
                on_click=open_thread,
                args=(thread_id,),
                type="secondary" if thread_id == thread else "tertiary",
                width="stretch",
            )
layout.sidebar_footer()


# --- the empty conversation: greeting, chat box in the middle, three suggestions ------------


def show_start() -> None:
    layout.page_header(
        "Assistant", "Ask about sales, products, customers and forecasts.", on_chat_page=True
    )
    with st.container(key="start-body"):
        st.space(40)
        with st.container(horizontal=True, horizontal_alignment="center"):
            st.html(theme.icon3d("chat-bubble", 112), width="content")
        st.markdown(f"# {greeting(datetime.now())}", text_alignment="center")
        st.markdown("What would you like to know about the shop?", text_alignment="center")
        with st.container(key="composer"):
            st.chat_input(
                PLACEHOLDER,
                key="first",
                on_submit=from_widget,
                args=("first", "start"),
                height=104,
            )
        with st.container(horizontal=True, horizontal_alignment="center"):
            st.pills(
                "Suggestions",
                [question for _, _, question in STARTERS],
                format_func={q: f"{icon} {label}" for icon, label, q in STARTERS}.get,
                key="starter",
                on_change=from_widget,
                args=("starter", "start"),
                label_visibility="collapsed",
            )
        state = f":green[●] {settings.ollama_model} online" if online else ":red[●] model offline"
        with st.container(horizontal=True, horizontal_alignment="center", gap="medium"):
            detail = None if online else resources.masked(status_detail)
            st.caption(f"Data up to 9 Dec 2011 · {state}", help=detail)
            st.page_link(
                "views/dashboard.py", label="Open Insights", icon=":material/space_dashboard:"
            )


# --- a conversation ---------------------------------------------------------------------------


@st.dialog("Rename conversation")
def rename_dialog(thread_id: str, current: str) -> None:
    name = st.text_input("Name", value=current, max_chars=60)
    if st.button("Save", type="primary"):
        history.rename(thread_id, name)
        st.rerun()


@st.dialog("Download conversation")
def download_dialog(name: str, markdown: str) -> None:
    st.caption("A Markdown file with every question, answer and the tool calls behind it.")
    st.download_button(
        "Download",
        markdown,
        file_name=f"{name[:40].strip().replace(' ', '-').lower() or 'conversation'}.md",
        mime="text/markdown",
        icon=":material/download:",
        type="primary",
        on_click="ignore",
    )


@st.dialog("Download the tables")
def excel_dialog(name: str, turns: list[tuple[str, Turn]]) -> None:
    sheets = export.conversation_tables(turns)
    if not sheets:
        st.caption("No answer in this conversation used a table yet.")
        return
    st.caption(
        f"An Excel workbook with {len(sheets)} sheet{'s' * (len(sheets) > 1)}: the table behind "
        "each answer, named by question number."
    )
    st.download_button(
        "Download",
        export.to_excel(sheets),
        file_name=f"{name[:40].strip().replace(' ', '-').lower() or 'conversation'}.xlsx",
        mime=export.EXCEL_MIME,
        icon=":material/download:",
        type="primary",
        on_click="ignore",
    )


@st.dialog("Send to an analyst")
def analyst_dialog(name: str) -> None:
    st.markdown(
        "When an answer needs a person, download the conversation with a note and send it to "
        "your data analyst (for example by email). The file lists the tool call behind every "
        "answer, so they can check each figure."
    )
    note = st.text_area("Note for the analyst", placeholder="What should they look into?")
    st.download_button(
        "Download for the analyst",
        to_markdown(name, turns, datetime.now(), note),
        file_name="for-the-analyst.md",
        mime="text/markdown",
        icon=":material/download:",
        type="primary",
        on_click="ignore",
    )


@st.dialog("Delete this conversation?")
def delete_dialog(thread_id: str, name: str) -> None:
    st.markdown(f"**{name}** and its ratings will be removed. This cannot be undone.")
    with st.container(horizontal=True, horizontal_alignment="right"):
        if st.button("Cancel"):
            st.rerun()
        if st.button("Delete", type="primary", icon=":material/delete:"):
            delete_thread(thread_id)
            st.rerun()


def show_conversation_header(name: str) -> None:
    """The page header with the conversation's name under the title, its model badge and its
    menu (rename, download, send to an analyst, delete)."""

    def badge_and_menu() -> None:
        if online:
            st.badge(f"{settings.ollama_model}", icon=":material/check_circle:", color="green")
        else:
            st.badge(
                "Model offline",
                icon=":material/cloud_off:",
                color="red",
                help=resources.masked(status_detail),
            )
        if turns:
            choice = st.menu_button(
                "",
                list(MENU),
                format_func=MENU.get,
                icon=":material/more_horiz:",
                type="tertiary",
                key="conversation-menu",
                help="Rename, download, send to an analyst or delete",
            )
            if choice == "rename":
                rename_dialog(thread, name)
            elif choice == "download":
                download_dialog(name, to_markdown(name, turns, datetime.now()))
            elif choice == "excel":
                excel_dialog(name, turns)
            elif choice == "analyst":
                analyst_dialog(name)
            elif choice == "delete":
                delete_dialog(thread, name)

    layout.page_header("Assistant", name, extra=badge_and_menu, on_chat_page=True)


def show_step(step: ToolStep, key: str) -> None:
    st.markdown(f"**{tool_name(step.name)}** &nbsp; `{call_label(step.name, step.args)}`")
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
                download_table(step.name, table, key)
            else:
                st.json(step.result, expanded=1)


def download_table(name: str, table, key: str) -> None:
    """CSV and Excel copies of a Sources table."""
    file = name.replace("_", "-")
    with st.container(horizontal=True, gap="small"):
        st.download_button(
            "CSV",
            export.to_csv(table),
            file_name=f"{file}.csv",
            mime="text/csv",
            icon=":material/download:",
            type="tertiary",
            on_click="ignore",
            key=f"csv-{key}",
        )
        st.download_button(
            "Excel",
            export.to_excel({tool_name(name): table}),
            file_name=f"{file}.xlsx",
            mime=export.EXCEL_MIME,
            icon=":material/download:",
            type="tertiary",
            on_click="ignore",
            key=f"xlsx-{key}",
        )


def copy_button(text: str) -> None:
    """Claude-style copy icon: the browser copies the answer, no rerun needed."""
    st.html(
        f'<button class="copy-answer" title="Copy" aria-label="Copy the answer" '
        f'data-text="{html.escape(text, quote=True)}" onclick="navigator.clipboard.writeText('
        "this.dataset.text).then(() => { this.classList.add('done'); "
        "setTimeout(() => this.classList.remove('done'), 1500); })\">"
        "<span>content_copy</span></button>",
        width="content",
        unsafe_allow_javascript=True,
    )


def show_actions(index: int, question: str, turn: Turn, seconds: float | None) -> None:
    last = index == len(turns) - 1
    with st.container(horizontal=True, vertical_alignment="center", gap="xsmall"):
        copy_button(turn.answer)
        key = f"rate-{thread}-{index}"
        if key not in st.session_state and index in ratings:
            st.session_state[key] = ratings[index]
        st.feedback(
            "thumbs",
            key=key,
            on_change=save_rating,
            args=(thread, index, question, turn.answer),
        )
        if last:
            st.button(
                "",
                key="retry",
                icon=":material/refresh:",
                help="Retry: ask this question again",
                type="tertiary",
                on_click=ask_again,
                args=(thread, index),
            )
            with st.popover("", icon=":material/edit:", help="Edit the question", type="tertiary"):
                edited = f"edited-{thread}-{index}"
                st.text_area("Question", value=question, key=edited, height=90)
                st.button(
                    "Send",
                    type="primary",
                    icon=":material/send:",
                    on_click=ask_again,
                    args=(thread, index, edited),
                )
        if seconds is not None:
            st.caption(f"{seconds:.1f} s")


def show_answer(index: int, question: str, turn: Turn, seconds: float | None) -> None:
    st.markdown(plain(turn.answer) or "_(no answer)_")
    if turn.steps:
        names = ", ".join(dict.fromkeys(tool_name(s.name) for s in turn.steps))
        with st.expander(f"Sources ({len(turn.steps)}): {names}", icon=":material/database:"):
            for number, step in enumerate(turn.steps):
                show_step(step, f"{index}-{number}")
    show_actions(index, question, turn, seconds)


def show_next_questions() -> None:
    ideas = next_questions(turns)
    if not ideas:
        return
    key = f"next-{thread}-{len(turns)}"
    st.pills(
        "Ask next",
        ideas,
        key=key,
        on_change=from_widget,
        args=(key, "next"),
        label_visibility="collapsed",
    )


# Ticks the clock of the thinking line in the browser, so it keeps counting while Python waits for
# the model. One timer for the page; it reads the start time from the line itself.
CLOCK_SCRIPT = """<script>
if (!window.thinkingClock) {
  window.thinkingClock = setInterval(() => {
    for (const line of document.querySelectorAll(".thinking[data-start]")) {
      const s = Math.max(0, Math.floor((Date.now() - Number(line.dataset.start)) / 1000));
      line.querySelector(".clock").textContent =
        s < 60 ? `${s}s` : `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, "0")}s`;
    }
  }, 500);
}
</script>"""


def thinking_line(word: str, started: float) -> str:
    """Three moving dots, a shop word and a clock: the assistant is working (styles in app.py)."""
    return (
        f'<div class="thinking" role="status" data-start="{int(started * 1000)}">'
        '<span class="dots" aria-hidden="true"><i></i><i></i><i></i></span>'
        f'<span class="word">{html.escape(word)}</span>'
        f'<span class="clock">{clock(time.time() - started)}</span></div>{CLOCK_SCRIPT}'
    )


def answer(question: str) -> None:
    """Ask the agent and show its progress and its answer as it is written."""
    st.chat_message("user", avatar=AVATARS["user"]).markdown(plain(question))
    reply = st.chat_message("assistant", avatar=AVATARS["assistant"])
    st.empty()  # clears what the page showed below (old suggestions) while the answer is written
    with reply:
        steps = st.container(gap="xxsmall")  # one line per tool call
        box = st.empty()  # the answer, word by word
        with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
            thinking = st.empty()
            if source != "chat":  # the chat box shows its own Stop button only for its questions
                st.button("Stop", key="stop", icon=":material/stop:", type="tertiary")
        written: list[str] = []
        rng = random.Random()
        started = time.time()
        word = [thinking_word(rng)]

        def think(new_word: bool = True) -> None:
            if new_word:
                word[0] = thinking_word(rng, word[0])
            thinking.html(
                thinking_line(word[0], started), width="content", unsafe_allow_javascript=True
            )

        def on_token(text: str) -> None:
            written.append(text)
            box.markdown(plain("".join(written)) + " ▍")

        def on_message(message: BaseMessage) -> None:
            if isinstance(message, AIMessage) and message.tool_calls:
                written.clear()
                box.empty()
                for call in message.tool_calls:
                    label = call_label(call["name"], call["args"])
                    steps.caption(f":material/database: {tool_name(call['name'])} &nbsp;`{label}`")
                think()
            elif isinstance(message, ToolMessage):
                think()
            elif isinstance(message, AIMessage) and message.content:
                box.markdown(plain(str(message.content)))  # also an answer rewritten in English

        think(new_word=False)
        start = time.perf_counter()
        try:
            graph.ask(agent, question, thread, on_message, on_token)
            history.record_time(thread, len(turns), time.perf_counter() - start)
        except Exception as error:  # noqa: BLE001 - shown to the user with a next step
            safe = replace(settings, ollama_base_url=llm.masked_url(settings.ollama_base_url))
            st.session_state.error = "No answer: " + llm.explain_error(error, safe)
            resources.model_status.clear()
    st.rerun()  # redraw from memory: the answer with its sources and actions, the sidebar list


if not turns and not pending:
    with st.container(key="start"):  # one block, so the next page can replace all of it at once
        show_start()
    st.stop()

# An element where the start screen's block was: the start screen goes at once, instead of
# fading out only after the first answer is written.
st.empty()
name = title_of(history.title(thread), turns)
show_conversation_header(name if turns else pending[:60])
st.chat_input(
    PLACEHOLDER,
    key="chat",
    on_submit=from_widget,
    args=("chat", "chat"),
    submit_mode="stop",
)
ratings = history.ratings(thread)
times = history.times(thread)
for index, (question, turn) in enumerate(turns):
    st.chat_message("user", avatar=AVATARS["user"]).markdown(plain(question))
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        show_answer(index, question, turn, times.get(index))

if "error" in st.session_state:
    st.error(st.session_state.pop("error"), icon=":material/cloud_off:")

if pending:
    answer(pending)
elif turns:
    show_next_questions()
