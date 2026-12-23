"""What every page draws: the page header (title and round icon buttons) and the sidebar footer.

The header's buttons: a new chat, the alerts (read from the data and the ML models, no LLM),
a quick question box and the user menu. A question asked from any page opens a new
conversation on the Assistant page.
"""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

from src.config import get_settings
from src.ui import resources, theme
from src.ui.chat import BRIEF_QUESTION, new_thread_id

CHAT_PAGE = "views/chat.py"
INSIGHTS_PAGE = "views/dashboard.py"
CUSTOMERS_PAGE = "views/customers.py"
SETTINGS_PAGE = "views/settings.py"


def ask_in_new_chat(question: str, source: str = "dashboard") -> None:
    """Open a new conversation that asks `question` (a button callback)."""
    if question and question.strip():
        st.session_state.thread = new_thread_id()
        st.session_state.pending = question.strip()
        st.session_state.source = source
        st.session_state.go_to_chat = True


def start_new_chat() -> None:
    st.session_state.thread = new_thread_id()
    st.session_state.go_to_chat = True


def _ask_from_box() -> None:
    ask_in_new_chat(st.session_state.get("quick-question") or "", "dashboard")
    st.session_state["quick-question"] = ""


def _alerts() -> None:
    alerts = resources.alerts()
    with st.popover("", icon=":material/notifications:", help="Alerts", key="alerts"):
        st.markdown("**Alerts**")
        st.caption("From the sales data and the ML models, up to 9 Dec 2011.")
        for number, alert in enumerate(alerts):
            with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                st.html(
                    f'<div class="tile" style="background:{alert.colour}">'
                    f'<span class="material-symbols-rounded" style="font-family:'
                    f"'Material Symbols Rounded';font-size:1.3rem\">{alert.icon}</span></div>",
                    width="content",
                )
                with st.container(gap=None):
                    st.markdown(f"**{alert.title}**")
                    st.caption(alert.detail)
                st.button(
                    "Ask",
                    key=f"alert-{number}",
                    icon=":material/auto_awesome:",
                    type="tertiary",
                    on_click=ask_in_new_chat,
                    args=(alert.question,),
                    help=alert.question,
                )


def _quick_question() -> None:
    with st.popover("", icon=":material/search:", help="Ask the assistant", key="quick-ask"):
        st.text_input(
            "Ask the assistant",
            placeholder="e.g. Which products sold best in Germany?",
            key="quick-question",
            on_change=_ask_from_box,
            icon=":material/auto_awesome:",
        )
        st.caption("Press Enter: the answer opens in a new conversation.")


def _user_menu() -> None:
    with st.popover("RM", key="avatar", help="Your menu"):
        st.markdown("**Retail manager**")
        st.caption("Online Retail II · data up to 9 Dec 2011")
        st.page_link(INSIGHTS_PAGE, label="Insights", icon=":material/space_dashboard:")
        st.page_link(CUSTOMERS_PAGE, label="Customers", icon=":material/badge:")
        st.page_link(CHAT_PAGE, label="Assistant", icon=":material/smart_toy:")
        st.page_link(SETTINGS_PAGE, label="Settings", icon=":material/settings:")
        st.divider()
        st.caption("Light or dark: open the ⋮ menu at the top right, then Settings.")


def page_header(
    title: str,
    subtitle: str = "",
    extra: Callable[[], None] | None = None,
    on_chat_page: bool = False,
) -> None:
    """The page title on the left and the icon buttons on the right. `extra` draws more
    controls just before the icons (for example the conversation menu)."""
    with st.container(
        key="page-header",
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
    ):
        with st.container(width="content", gap=None):
            st.title(title, anchor=False)
            if subtitle:
                st.caption(subtitle)
        with st.container(
            horizontal=True, width="content", vertical_alignment="center", gap="small"
        ):
            if extra:
                extra()
            st.button(
                "Brief me",
                key="header-brief",
                icon=":material/summarize:",
                type="primary",
                help="A short brief on the business, written by the assistant",
                on_click=ask_in_new_chat,
                args=(BRIEF_QUESTION,),
            )
            st.button(
                "",
                key="header-new-chat",
                icon=":material/add_box:",
                type="tertiary",
                help="New chat",
                on_click=start_new_chat,
            )
            _alerts()
            _quick_question()
            _user_menu()
    # A button callback asked for the Assistant page (callbacks cannot switch pages).
    if st.session_state.pop("go_to_chat", False) and not on_chat_page:
        st.switch_page(CHAT_PAGE)


def card_title(title: str, icon: str) -> None:
    """A card's title with its 3D icon (assets/3d) in front."""
    with st.container(horizontal=True, width="content", vertical_alignment="center", gap="small"):
        st.html(theme.icon3d(icon), width="content")
        st.subheader(title, anchor=False, width="content")


def sidebar_footer() -> None:
    """The language model's status, at the bottom of the sidebar."""
    online, detail = resources.model_status()
    settings = get_settings()
    with st.sidebar:
        st.space("large")
        st.html(theme.model_chip(online, settings.ollama_model))
        if not online:
            st.caption(resources.masked(detail))
